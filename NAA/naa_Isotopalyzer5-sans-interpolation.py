######################################
# naa_isotopalyzer.py
######################################

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import re
import time
import logging
import analysis_methods as am
import naa_np_reactions
import naa_peak_effects
from uncertainties import nominal_value, UFloat
from becquerel.tools import nndc
from becquerel.tools.nndc import fetch_decay_radiation  # Import NNDC fetch tool
import itertools
import math
import traceback
from scipy.optimize import lsq_linear

logger = logging.getLogger(__name__)


###################################################
# 1) Flag energies: raw vs. sub energies
###################################################
def flag_energies(raw_energies, sub_energies):
    """
    Compare raw_energies vs. sub_energies for each spectrum to find
    which peaks appear newly in sub_energies only (flagged) vs. which
    are matched in both.

    Args:
        raw_energies (list of list of float): energies from each raw spec
        sub_energies (list of list of float): energies from each sub spec

    Returns:
        flagged_energies: dict { 'Spectrum i': [energies flagged] }
        matching_energies: dict { 'Spectrum i': [energies matched] }
    """
    flagged_energies = {}
    matching_energies = {}

    for i, (raw_list, sub_list) in enumerate(zip(raw_energies, sub_energies)):
        spec_id = f"Spectrum {i+1}"
        # Let's use am.compare_peaks, which returns matched, raw_only, sub_only
        matches, raw_only, sub_only = am.compare_peaks(raw_list, sub_list)
        flagged_energies[spec_id] = sub_only
        # matched => list of (raw_e, sub_e)
        matching_energies[spec_id] = [x[1] for x in matches]
    return flagged_energies, matching_energies


###################################################
# 2) Validate peaks across multiple methods
###################################################
def validate_peaks(sub_energies, methods, flagged_energies, matching_energies, snr_threshold=2.0):
    """
    For each subtracted peak, gather net counts & uncertainties from multiple methods
    (PF, ROI, sideband...). Evaluate SNR, see if it's flagged, etc.

    Args:
        sub_energies : list[list[float]]
        methods : dict, e.g. {
           "PF": (pf_counts, pf_unc),
           "ROI": (roi_counts, roi_unc),
           "Sideband": (sideband_counts, sideband_unc)
        }
        flagged_energies: from flag_energies
        matching_energies: from flag_energies
        snr_threshold : float

    Returns:
        matched_df, flagged_df
    """
    matched_rows = []
    flagged_rows = []

    for i, sub_list in enumerate(sub_energies):
        spec_id = f"Spectrum {i+1}"
        for energy in sub_list:
            row = {'Spectrum': spec_id, 'Energy (keV)': energy}
            method_snrs = []
            method_flags = []

            for method_name, (counts_arr, uncs_arr) in methods.items():
                idx = list(sub_list).index(energy)
                net_counts = counts_arr[i][idx] if idx < len(counts_arr[i]) else None
                unc = uncs_arr[i][idx] if idx < len(uncs_arr[i]) else None

                row[f"{method_name} Counts"] = net_counts
                row[f"{method_name} Uncertainty"] = unc

                if (unc is None) or (unc <= 0):
                    method_flags.append(f"{method_name} Invalid Uncertainty")
                else:
                    snr = (net_counts / unc) if (net_counts is not None) else 0
                    row[f"{method_name} SNR"] = snr
                    method_snrs.append(snr)

            max_snr = max(method_snrs) if method_snrs else 0
            row['Max SNR'] = max_snr

            valid_methods_count = sum(s >= snr_threshold for s in method_snrs)
            # decision
            if any("Invalid Uncertainty" in f for f in method_flags):
                if energy in flagged_energies[spec_id]:
                    row['Flag'] = 'Flagged'
                    row['Flag Reason'] = 'Invalid Unc + SubSpec Peak'
                else:
                    row['Flag'] = 'Flagged'
                    row['Flag Reason'] = 'Invalid Unc'
                flagged_rows.append(row)
            elif energy in flagged_energies[spec_id] and valid_methods_count < len(methods)//2:
                row['Flag'] = 'Flagged'
                row['Flag Reason'] = 'SubSpec Peak & Low SNR'
                flagged_rows.append(row)
            elif energy in flagged_energies[spec_id]:
                row['Flag'] = 'Valid'
                row['Flag Reason'] = 'SubSpec Peak but High SNR'
                matched_rows.append(row)
            elif energy in matching_energies[spec_id] and valid_methods_count < len(methods)//2:
                row['Flag'] = 'Flagged'
                row['Flag Reason'] = 'Low SNR across methods'
                flagged_rows.append(row)
            else:
                row['Flag'] = 'Valid'
                row['Flag Reason'] = 'Matched and Valid'
                matched_rows.append(row)

    matched_df = pd.DataFrame(matched_rows)
    flagged_df = pd.DataFrame(flagged_rows)
    return matched_df, flagged_df


# Global cache for NNDC queries
nndc_cache = {}


def safe_fetch_decay_radiation(e_range, t_range, i_range, retries=3, delay=2):
    """
    Attempt to fetch NNDC data with retries and caching.

    Params:
        e_range : (min_energy, max_energy) in keV
        t_range : (min_half_life, max_half_life) in seconds or None
        i_range : (min_branching_ratio, max_branching_ratio) in %
        retries : Number of attempts before giving up
        delay   : Time to wait (in seconds) between retries (exponential backoff)

    Returns:
        DataFrame of NNDC decay radiation info (can be empty on failure).
    """
    key = (tuple(e_range), t_range, i_range)
    if key in nndc_cache:
        logger.debug(f"Using cached NNDC result for range {e_range}")
        return nndc_cache[key]

    attempt = 0
    while attempt < retries:
        try:
            logger.debug(f"Fetching NNDC decay data: e_range={e_range}, t_range={t_range}, i_range={i_range}")
            df = fetch_decay_radiation(
                e_range=e_range,
                t_range=t_range,
                i_range=i_range
            )
            if df is None or df.empty:
                logger.info(f"NNDC query returned empty for e_range={e_range}")
            else:
                logger.debug(f"NNDC query successful: {len(df)} rows")

            # Cache and return
            nndc_cache[key] = df
            return df

        except Exception as e:
            attempt += 1
            logger.warning(f"NNDC query failed for range {e_range} (attempt {attempt}/{retries}): {e}")
            time.sleep(delay * attempt)

    logger.error(f"NNDC query ultimately failed for energy range {e_range}")
    return pd.DataFrame()


def map_energies_with_escape_flags(
    matched_df,
    delta_e=2.0,
    hl_cutoff=1.0,
    br_cutoff=1.0
):
    """
    For each peak E in matched_df:

      1) If E is near 511 keV -> label as "annihilation"
         and skip any NNDC matching entirely.

      2) Otherwise, for E, identify:
         - Single-Escape: if there's a bigger peak G>1022
                          with G-E ~ 511 (± delta_e)
         - Double-Escape: if G-E ~ 1022
         - Then query NNDC for E in ± delta_e,
           keeping only lines with Radiation=='G',
           half-life >= hl_cutoff, branching ratio >= br_cutoff.

      3) We produce one row per matched gamma line, or a single row
         with Isotope="NoMatchFound" if none matched.

      4) At the end, we split the data into:
         - normal_df: peaks that are not flagged as annihilation or escape
         - special_df: peaks that are flagged as annihilation or escape

    Returns:
      normal_df, special_df
      Each has columns:
        "Spectrum",
        "Energy (keV)",
        "IsAnnihilation",
        "SingleEscapeParents",
        "DoubleEscapeParents",
        "Isotope",
        "Branching Ratio (%)",
        "Half-Life (s)"
    """

    big_rows = []

    grouped = matched_df.groupby("Spectrum")
    for spectrum_id, group in grouped:
        energies_in_spec = sorted(group["Energy (keV)"].values)

        for _, peak_row in group.iterrows():
            E = peak_row["Energy (keV)"]

            # 1) Check if near 511 => treat purely as annihilation
            is_annihilation = bool(np.isclose(E, 511.0, atol=delta_e))

            if is_annihilation:
                # We'll store it in big_rows with no isotope query
                big_rows.append({
                    "Spectrum": spectrum_id,
                    "Energy (keV)": E,
                    "IsAnnihilation": True,
                    "SingleEscapeParents": [],
                    "DoubleEscapeParents": [],
                    "Isotope": "NoMatchFound",  # or "Annihilation" if you prefer
                    "Branching Ratio (%)": None,
                    "Half-Life (s)": None
                })
                continue

            # 2) If not annihilation, find possible single/double-escape parents
            single_parents = []
            double_parents = []
            for G in energies_in_spec:
                if G <= 1022 or G <= E:
                    continue
                diff = abs(G - E)
                if abs(diff - 511.0) <= delta_e:
                    single_parents.append(G)
                if abs(diff - 1022.0) <= delta_e:
                    double_parents.append(G)

            # 3) Query NNDC for E ± delta_e, skip lines not "Gamma"
            energy_range = (E - delta_e, E + delta_e)
            isotope_data = safe_fetch_decay_radiation(
                e_range=energy_range,
                t_range=(hl_cutoff, None),
                i_range=(br_cutoff, None)
            )
            if not isotope_data.empty:
                gamma_mask = (isotope_data["Radiation"] == "G")
                isotope_data = isotope_data[gamma_mask]

            # If none left => "NoMatchFound"
            if isotope_data.empty:
                big_rows.append({
                    "Spectrum": spectrum_id,
                    "Energy (keV)": E,
                    "IsAnnihilation": False,
                    "SingleEscapeParents": single_parents,
                    "DoubleEscapeParents": double_parents,
                    "Isotope": "NoMatchFound",
                    "Branching Ratio (%)": None,
                    "Half-Life (s)": None
                })
                continue

            # 4) Store a row for each matched gamma line
            for _, nrow in isotope_data.iterrows():
                try:
                    val = nrow.get("Radiation Intensity (%)", 0)
                    if hasattr(val, "nominal_value"):
                        val = val.nominal_value
                    br = float(val)

                    iso_name = f"{nrow['Element']}{nrow['A']}"
                    hl_val = nrow.get("T1/2 (s)", None)

                    big_rows.append({
                        "Spectrum": spectrum_id,
                        "Energy (keV)": E,
                        "IsAnnihilation": False,
                        "SingleEscapeParents": single_parents,
                        "DoubleEscapeParents": double_parents,
                        "Isotope": iso_name,
                        "Branching Ratio (%)": br,
                        "Half-Life (s)": hl_val
                    })
                except Exception as e:
                    logger.error(f"[{spectrum_id}] parse error @ E={E:.1f} keV: {e}")

    # Build final DataFrame
    df_all = pd.DataFrame(big_rows, columns=[
        "Spectrum",
        "Energy (keV)",
        "IsAnnihilation",
        "SingleEscapeParents",
        "DoubleEscapeParents",
        "Isotope",
        "Branching Ratio (%)",
        "Half-Life (s)"
    ])

    # 5) Split out "special" peaks: annihilation or escape
    def is_special(row):
        return (
            row["IsAnnihilation"] or
            len(row["SingleEscapeParents"]) > 0 or
            len(row["DoubleEscapeParents"]) > 0
        )

    mask_special = df_all.apply(is_special, axis=1)
    special_df = df_all[mask_special].copy()
    normal_df = df_all[~mask_special].copy()

    # Sort
    normal_df.sort_values(
        by=["Spectrum", "Energy (keV)", "Isotope"], inplace=True, ignore_index=True
    )
    special_df.sort_values(
        by=["Spectrum", "Energy (keV)", "Isotope"], inplace=True, ignore_index=True
    )

    return normal_df, special_df

def aggregate_normal_isotopes(normal_df):
    """
    Aggregates the normal_df so you get one row per (Spectrum, Isotope),
    collecting all detected energies and branching ratios into lists.
    Also picks a single half-life from the group if available.

    Returns:
        pd.DataFrame with columns:
          [
            "Spectrum",
            "Isotope",
            "DetectedEnergies",
            "BranchingRatios",
            "HalfLife"
          ]
    """

    # 1) Filter out rows that are "NoMatchFound"
    df_use = normal_df[normal_df["Isotope"] != "NoMatchFound"].copy()
    if df_use.empty:
        # Return an empty frame with the final schema
        return pd.DataFrame(
            columns=[
                "Spectrum", "Isotope",
                "DetectedEnergies", "BranchingRatios", "HalfLife"
            ]
        )

    def combine_isotope_rows(grp):
        """
        Summarizes a single group (Spectrum, Isotope).
        - Gathers all energies into a list
        - Gathers all branching ratios into a list
        - Pulls the first valid half-life from the group (if any)
        """
        energies = grp["Energy (keV)"].tolist()
        brs = grp["Branching Ratio (%)"].tolist()  # might contain NaN
        # Half-life can be different across lines if Nudat data differs,
        # so we pick the first non-null value. If none => None
        hl_series = grp["Half-Life (s)"].dropna()
        half_life = hl_series.iloc[0] if not hl_series.empty else None

        return pd.Series({
            "DetectedEnergies": energies,
            "BranchingRatios": brs,
            "HalfLife": half_life
        })

    # 2) Group by (Spectrum, Isotope)
    grouped = df_use.groupby(["Spectrum", "Isotope"], as_index=False)
    df_agg = grouped.apply(combine_isotope_rows)

    # 3) The groupby+apply call returns a DataFrame that includes
    #    the group columns plus the aggregated ones. It's fully formed.
    #    We can reorder columns for readability if desired:
    df_agg = df_agg[
        [
            "Spectrum",
            "Isotope",
            "DetectedEnergies",
            "BranchingRatios",
            "HalfLife"
        ]
    ].reset_index(drop=True)

    return df_agg

def attach_expected_lines(df_agg, br_cutoff=10.0):
    """
    For each row in df_agg (which has columns like
      Spectrum, Isotope, DetectedEnergies, BranchingRatios, HalfLife),
    fetch all gamma lines for that isotope from Nudat, filter to only
    gamma lines, and then keep only those lines with a branching ratio
    (parsed from "Radiation Intensity (%)") >= br_cutoff.
    The function then extracts:
      - The nominal gamma energy (as a float) from "Radiation Energy (keV)"
      - The nominal branching ratio (as a float) from "Radiation Intensity (%)"
    It sorts the results by energy and stores them as new columns:
      - "ExpectedEnergies": list of expected gamma energies (floats)
      - "ExpectedBranchingRatios": list of the corresponding expected branching ratios (floats)

    Returns a new DataFrame with the added columns.
    """
    out_rows = []

    for i, row in df_agg.iterrows():
        spectrum = row["Spectrum"]
        isotope = row["Isotope"]
        # Copy the existing row fields
        out_row = row.to_dict()

        # Attempt to fetch Nudat data for the isotope
        try:
            df_nudat = nndc.fetch_decay_radiation(nuc=isotope, type='Gamma')
            if df_nudat.empty:
                out_row["ExpectedEnergies"] = []
                out_row["ExpectedBranchingRatios"] = []
                out_rows.append(out_row)
                continue
        except Exception as e:
            print(f"Failed Nudat fetch for {isotope}: {e}")
            out_row["ExpectedEnergies"] = []
            out_row["ExpectedBranchingRatios"] = []
            out_rows.append(out_row)
            continue

        # 1) Filter to gamma lines only
        mask_g = (df_nudat["Radiation"] == "G")
        df_nudat = df_nudat[mask_g].copy()
        if df_nudat.empty:
            out_row["ExpectedEnergies"] = []
            out_row["ExpectedBranchingRatios"] = []
            out_rows.append(out_row)
            continue

        # 2) Parse the "Radiation Intensity (%)" to a nominal float and filter by br_cutoff
        df_nudat["BR"] = df_nudat["Radiation Intensity (%)"].apply(_extract_nominal_float)
        df_nudat = df_nudat[df_nudat["BR"] >= br_cutoff]
        if df_nudat.empty:
            out_row["ExpectedEnergies"] = []
            out_row["ExpectedBranchingRatios"] = []
            out_rows.append(out_row)
            continue

        # 3) Parse out the energies
        df_nudat["Energy_keV"] = df_nudat["Radiation Energy (keV)"].apply(_extract_nominal_float)
        df_nudat = df_nudat.dropna(subset=["Energy_keV"])

        # 4) Sort by Energy (optional, but makes comparisons easier)
        df_nudat.sort_values(by="Energy_keV", inplace=True)

        # 5) Collect the expected energies and their branching ratios
        expected_energies = df_nudat["Energy_keV"].tolist()
        expected_brs = df_nudat["BR"].tolist()

        out_row["ExpectedEnergies"] = expected_energies
        out_row["ExpectedBranchingRatios"] = expected_brs
        out_rows.append(out_row)

    final_df = pd.DataFrame(out_rows)
    return final_df


def _extract_nominal_float(val):
    """
    Nudat often has a string like "99.9826+/-0.0006" or "2.60e-05" or "X+0.0".
    We parse out just the nominal float if possible, else return np.nan.
    """
    import numpy as np

    try:
        if hasattr(val, "nominal_value"):
            return val.nominal_value

        s = str(val)
        s = s.replace("(", "").replace(")", "").replace("+/-", "±")
        if "X+0.0" in s:
            return np.nan
        if "±" in s:
            s = s.split("±")[0].strip()
        return float(s)
    except:
        return np.nan


#this is a really broad and rough evaluation

def evaluate_isotope_fits(df_with_expected, energy_tol=5.0, min_fraction_matched=0.10):
    """
    For each row in df_with_expected, which must have the following columns:
      - 'DetectedEnergies': list of floats (detected gamma energies)
      - 'ExpectedEnergies': list of floats (expected gamma energies from NNDC)
      - 'BranchingRatios': list of floats (detected branching ratios)
      - 'ExpectedBranchingRatios': list of floats (expected branching ratios from NNDC)
    we check how many of the expected energies are matched by a detected energy
    within ±energy_tol (keV). For each matched expected energy, we record the
    corresponding expected and detected branching ratios.

    If the fraction of matched expected lines is >= min_fraction_matched,
    we mark GoodFit as True; otherwise, False.

    The function adds three new columns:
      - "GoodFit": Boolean flag for a good overall match.
      - "MatchedExpectedBRs": List of expected BRs for each matched expected energy.
      - "MatchedDetectedBRs": List of detected BRs corresponding to those matches.

    Returns:
      - df_fits: The original DataFrame with the new columns.
      - df_good: A filtered DataFrame containing only rows where GoodFit == True.
    """
    goodfit_flags = []
    matched_expected_br_list = []
    matched_detected_br_list = []

    # Loop through each row (each isotope in a given spectrum)
    for _, row in df_with_expected.iterrows():
        detected = row["DetectedEnergies"]
        expected = row["ExpectedEnergies"]
        # Get detected and expected branching ratios; if not present, assume empty lists.
        detected_br = row.get("BranchingRatios", [])
        expected_br = row.get("ExpectedBranchingRatios", [])

        # If no expected energies are present, we cannot match so mark as not good.
        if not expected:
            goodfit_flags.append(False)
            matched_expected_br_list.append([])
            matched_detected_br_list.append([])
            continue

        matched_count = 0
        matched_expected_brs = []
        matched_detected_brs = []

        # For each expected energy, check if a detected energy is within tolerance.
        for i, e_exp in enumerate(expected):
            for j, e_det in enumerate(detected):
                if abs(e_exp - e_det) <= energy_tol:
                    matched_count += 1
                    # Append expected and detected BR values if available, else NaN.
                    if i < len(expected_br):
                        matched_expected_brs.append(expected_br[i])
                    else:
                        matched_expected_brs.append(np.nan)
                    if j < len(detected_br):
                        matched_detected_brs.append(detected_br[j])
                    else:
                        matched_detected_brs.append(np.nan)
                    break  # Only count one detected match per expected energy.

        ratio = matched_count / len(expected)
        goodfit_flags.append(ratio >= min_fraction_matched)
        matched_expected_br_list.append(matched_expected_brs)
        matched_detected_br_list.append(matched_detected_brs)

    df_fits = df_with_expected.copy()
    df_fits["GoodFit"] = goodfit_flags
    df_fits["MatchedExpectedBRs"] = matched_expected_br_list
    df_fits["MatchedDetectedBRs"] = matched_detected_br_list

    df_good = df_fits[df_fits["GoodFit"]].reset_index(drop=True)
    return df_fits, df_good


def calculate_isotope_activities(possible_isotopes_df, matched_peaks_df, energy_isotope_df,
                                   eff_func, specs, rel_diff_threshold=0.3, methods_to_use=["PF", "Interpolation", "Sideband"]):
    """
    For each isotope (from possible_isotopes_df), compute the activity for each detected energy
    using counts from each method (PF, Interpolation, Sideband) and then check for consistency
    within each method and across methods.

    Parameters:
      possible_isotopes_df: DataFrame (e.g. from aggregate_normal_isotopes) that contains columns:
           "Spectrum", "Isotope", "DetectedEnergies", "BranchingRatios"
      matched_peaks_df: DataFrame from validate_peaks (must contain for each energy:
           "PF Counts", "PF Uncertainty", "Interpolation Counts", "Interpolation Uncertainty",
           "Sideband Counts", "Sideband Uncertainty", and "Spectrum")
      energy_isotope_df: DataFrame mapping energies to isotopes (must contain "Energy (keV)" and "Branching Ratio (%)")
      eff_func: Efficiency object with methods get_eff(energy) and get_eff_error(energy)
      specs: list of spectrum objects (each must have .livetime)
      rel_diff_threshold: relative difference threshold (default 0.3 for 30%) to flag inconsistency

    Returns:
      DataFrame with one row per isotope that includes:
         - "Spectrum": the spectrum label (e.g. "Spectrum 1")
         - "Isotope": isotope label
         - "DetectedEnergies": list of energies (floats)
         - "PerEnergyActivities": list of dicts (one per detected energy) with keys:
               "energy", "PF", "Interpolation", "Sideband" where each value is a (activity, uncertainty) tuple.
         - "MethodAverages": dict of average activity per method.
         - "MethodStd": dict of standard deviations per method.
         - "ConsistencyFlags": dict with Boolean flags per method (True if the spread is too high).
         - "CrossMethodFlag": Boolean flag if the method averages disagree beyond the threshold.
         - "CrossMethodReason": A text string summarizing any cross-method disagreement.
    """
    import numpy as np
    updated_isotopes = []

    # Loop over each aggregated isotope row
    for _, row in possible_isotopes_df.iterrows():
        # Preserve the spectrum label from the aggregated DF:
        spectrum_label = row["Spectrum"]
        iso = row["Isotope"]
        detected_energies = row["DetectedEnergies"]
        detected_brs = row.get("BranchingRatios", [])
        per_energy_activities = []  # list of dicts per detected energy

        for idx, energy in enumerate(detected_energies):
            # Look up matching peak row(s) in matched_peaks_df by energy.
            matched_rows = matched_peaks_df[matched_peaks_df["Energy (keV)"] == energy]
            if matched_rows.empty:
                per_energy_activities.append({
                    "energy": energy,
                    "PF": (None, None),
                    "Interpolation": (None, None),
                    "Sideband": (None, None)
                })
                continue
            # For simplicity, take the first match.
            matched_row = matched_rows.iloc[0]
            try:
                # Get the spectrum index from the "Spectrum" label in the matched row.
                # (Assuming labels like "Spectrum 1", "Spectrum 2", etc.)
                spectrum_id = int(matched_row["Spectrum"].split()[-1]) - 1
            except Exception:
                spectrum_id = 0
            livetime = specs[spectrum_id].livetime
            eff = eff_func.get_eff(energy)
            eff_err = eff_func.get_eff_error(energy)

            # Get branching ratio from energy_isotope_df for the given isotope and energy.
            br_df = energy_isotope_df[
                (energy_isotope_df["Energy (keV)"] == energy) &
                (energy_isotope_df["Isotope"] == iso)
            ]
            if not br_df.empty:
                branching_ratio = br_df.iloc[0]["Branching Ratio (%)"] / 100.0
            else:
                branching_ratio = None

            method_dict = {}
            for method in methods_to_use:
                count = matched_row.get(f"{method} Counts", None)
                count_unc = matched_row.get(f"{method} Uncertainty", None)
                if (count is None or count <= 0 or count_unc is None or count_unc <= 0 or
                    eff is None or eff <= 0 or branching_ratio is None or branching_ratio <= 0):
                    method_dict[method] = (None, None)
                else:
                    activity = count / (eff * branching_ratio * livetime)
                    # Propagate relative uncertainties: sqrt((count_unc/count)^2 + (eff_err/eff)^2)
                    rel_unc = np.sqrt((count_unc / count) ** 2 + (eff_err / eff) ** 2)
                    act_unc = activity * rel_unc
                    method_dict[method] = (activity, act_unc)
            per_energy_activities.append({"energy": energy, **method_dict})

        # Now, for each method, aggregate the activity values (ignoring None values)
        method_activities = {"PF": [], "Interpolation": [], "Sideband": []}
        for entry in per_energy_activities:
            for method in method_activities.keys():
                act, _ = entry[method]
                if act is not None:
                    method_activities[method].append(act)
        method_averages = {}
        method_std = {}
        consistency_flags = {}
        for method, acts in method_activities.items():
            if acts:
                avg = np.mean(acts)
                std = np.std(acts)
                method_averages[method] = avg
                method_std[method] = std
                # Flag inconsistency if the standard deviation is more than rel_diff_threshold times the average.
                consistency_flags[method] = (std / avg > rel_diff_threshold)
            else:
                method_averages[method] = None
                method_std[method] = None
                consistency_flags[method] = True

        # Compare averages across methods:
        methods_with_values = {m: method_averages[m] for m in method_averages if method_averages[m] is not None}
        cross_method_flag = False
        cross_method_reason = ""
        if len(methods_with_values) < 2:
            cross_method_flag = True
            cross_method_reason = "Not enough methods with activity data"
        else:
            disagreements = []
            keys = list(methods_with_values.keys())
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a = method_averages[keys[i]]
                    b = method_averages[keys[j]]
                    rel_diff = abs(a - b) / np.mean([a, b])
                    if rel_diff > rel_diff_threshold:
                        disagreements.append(f"{keys[i]} vs {keys[j]}: {a:.2f} vs {b:.2f} (rel diff {rel_diff:.2f})")
            if disagreements:
                cross_method_flag = True
                cross_method_reason = "; ".join(disagreements)
            else:
                cross_method_reason = "Across-method activities are consistent"

        updated_isotopes.append({
            "Spectrum": spectrum_label,
            "Isotope": iso,
            "DetectedEnergies": detected_energies,
            "PerEnergyActivities": per_energy_activities,
            "MethodAverages": method_averages,
            "MethodStd": method_std,
            "ConsistencyFlags": consistency_flags,
            "CrossMethodFlag": cross_method_flag,
            "CrossMethodReason": cross_method_reason
        })

    return pd.DataFrame(updated_isotopes)


def plot_isotope_activities(df_activities):
    """
    Create a Plotly scatter plot for each isotope showing the per-energy activity estimates
    for each counting method (PF, Interpolation, Sideband). Each plot will include error bars,
    method average and standard deviation info, and will have the Spectrum label in the title.

    Parameters:
       df_activities: DataFrame returned by calculate_isotope_activities. Expected columns include:
         - "Spectrum"
         - "Isotope"
         - "DetectedEnergies"
         - "PerEnergyActivities": a list of dicts (one per energy) with keys "energy", "PF", "Interpolation", "Sideband"
         - "MethodAverages": dict with average activity per method
         - "MethodStd": dict with standard deviation per method
         - "CrossMethodFlag": overall flag if method averages disagree significantly
         - "CrossMethodReason": explanation of the cross-method differences

    Returns:
       A list of Plotly figure objects (one per isotope), and displays each figure.
    """
    import plotly.graph_objects as go

    figs = []
    # Define a color mapping for the methods.
    colors = {"PF": "blue", "Interpolation": "orange", "Sideband": "green"}

    # Loop over each isotope row in the activities DF
    for _, row in df_activities.iterrows():
        iso = row["Isotope"]
        spectrum = row["Spectrum"]
        per_energy = row["PerEnergyActivities"]
        method_avgs = row["MethodAverages"]
        method_std = row["MethodStd"]
        cross_flag = row["CrossMethodFlag"]
        cross_reason = row["CrossMethodReason"]

        # Prepare lists for each method.
        methods = ["PF", "Interpolation", "Sideband"]
        method_data = {m: {"energies": [], "activities": [], "uncertainties": []} for m in methods}

        for entry in per_energy:
            energy_val = entry.get("energy")
            for m in methods:
                act, unc = entry.get(m, (None, None))
                if act is not None:
                    method_data[m]["energies"].append(energy_val)
                    method_data[m]["activities"].append(act)
                    method_data[m]["uncertainties"].append(unc)

        # Create a Plotly figure for this isotope.
        fig = go.Figure()
        for m in methods:
            if method_data[m]["energies"]:
                fig.add_trace(go.Scatter(
                    x=method_data[m]["energies"],
                    y=method_data[m]["activities"],
                    mode="markers",
                    name=f"{m} (Avg: {method_avgs[m]:.2f} ± {method_std[m]:.2f})",
                    error_y=dict(
                        type="data",
                        array=method_data[m]["uncertainties"],
                        visible=True
                    ),
                    marker=dict(color=colors[m])
                ))

        fig.update_layout(
            title=f"Activities for {iso} ({spectrum})<br>Cross-Method Flag: {cross_flag} ({cross_reason})",
            xaxis_title="Detected Energy (keV)",
            yaxis_title="Activity (Bq)",
            template="plotly_white"
        )
        figs.append(fig)
        fig.show()

    return figs

def filter_isotopes_missing_expected_lines(df_activities, df_with_expected,
                                           energy_tol=5.0,
                                           expected_br_threshold=50.0,
                                           missing_ratio_threshold=0.5,
                                           anchor_method="PF"):
    """
    This function merges the detailed activities dataframe (df_activities) with the aggregate
    expected-data dataframe (df_with_expected) so that for each isotope (identified by Spectrum and Isotope)
    we know the expected gamma energies and expected branching ratios. Then, for each expected gamma line
    having an expected BR above `expected_br_threshold`, it checks whether a detected gamma (from the detailed
    "DetectedEnergies" / "PerEnergyActivities") is present within ±energy_tol.

    It computes the fraction of strong expected lines that are missing. If that fraction exceeds
    missing_ratio_threshold, the isotope is flagged as “MissingExpectedLines.”

    Parameters:
      - df_activities: DataFrame (detailed activity info) with columns:
           "Spectrum", "Isotope", "DetectedEnergies", "PerEnergyActivities", etc.
      - df_with_expected: DataFrame (aggregate expected info) with columns:
           "Spectrum", "Isotope", "ExpectedEnergies", "ExpectedBranchingRatios"
      - energy_tol: energy tolerance (keV) for matching detected to expected gamma energies.
      - expected_br_threshold: only expected gamma lines with expected BR >= this (in %) are considered.
      - missing_ratio_threshold: if the fraction of strong expected lines missing is greater than
                                 this value, the isotope is marked as missing expected lines.
      - anchor_method: (unused here) can be used if one wants to compare activities.

    Returns:
      A tuple of two DataFrames:
         - df_merged: original df_activities merged with expected info plus two new columns:
               "MissingExpectedLines" (bool) and "MissingLinesDetail" (list of missing expected line details)
         - df_filtered: df_merged filtered to include only rows where MissingExpectedLines is False.
    """
    import numpy as np

    # Merge on Spectrum and Isotope so that we have the expected energies/BRs for each isotope.
    df_merged = pd.merge(df_activities,
                         df_with_expected[['Spectrum', 'Isotope', 'ExpectedEnergies', 'ExpectedBranchingRatios']],
                         on=["Spectrum", "Isotope"],
                         how="left")

    missing_flags = []
    missing_details = []

    # Loop over each isotope row
    for idx, row in df_merged.iterrows():
        exp_energies = row.get("ExpectedEnergies", [])
        exp_brs = row.get("ExpectedBranchingRatios", [])
        # We assume that strong expected lines are those with expected BR >= threshold.
        strong_expected = []
        for e, br in zip(exp_energies, exp_brs):
            if br >= expected_br_threshold:
                strong_expected.append({"energy": e, "expected_br": br})

        # Check if each strong expected line is “detected” in the detailed activities.
        detected_energies = row.get("DetectedEnergies", [])
        missing_info = []
        for exp_line in strong_expected:
            e_exp = exp_line["energy"]
            # Look for a detected energy within tolerance.
            found = any(abs(e_det - e_exp) <= energy_tol for e_det in detected_energies)
            if not found:
                missing_info.append(exp_line)

        # Compute the fraction of strong expected lines that are missing.
        if strong_expected:
            frac_missing = len(missing_info) / len(strong_expected)
        else:
            frac_missing = 0.0

        missing_flag = frac_missing > missing_ratio_threshold
        missing_flags.append(missing_flag)
        missing_details.append(missing_info)

    df_merged["MissingExpectedLines"] = missing_flags
    df_merged["MissingLinesDetail"] = missing_details

    # Filter out isotopes that are flagged as missing expected lines.
    df_filtered = df_merged[~df_merged["MissingExpectedLines"]].reset_index(drop=True)

    return df_merged, df_filtered


def plot_detailed_isotope_activities(df_activities):
    """
    Given the detailed activities dataframe (df_activities) that has (at least) the following columns:
      - "Spectrum": e.g., "Spectrum 1"
      - "Isotope": e.g., "BR82"
      - "MethodAverages": a dictionary with keys "PF", "Interpolation", "Sideband" (average activity per method)
      - "MethodStd": a dictionary with the corresponding standard deviations (uncertainties)

    This function creates a grouped bar chart (using Plotly) that shows, for each isotope (with its spectrum),
    the average activity from each method with error bars.
    """
    import plotly.graph_objects as go

    # Define the methods to plot.
    methods = ["PF", "Interpolation", "Sideband"]

    # Build the x-axis labels from Spectrum and Isotope.
    x_labels = []
    # For each method, store its values and error bars.
    method_values = {m: [] for m in methods}
    method_errors = {m: [] for m in methods}

    for _, row in df_activities.iterrows():
        spec = row["Spectrum"]
        iso = row["Isotope"]
        label = f"{spec}-{iso}"
        x_labels.append(label)
        averages = row.get("MethodAverages", {})
        stds = row.get("MethodStd", {})
        for m in methods:
            # If no value is available, use 0 (or you might prefer to skip)
            value = averages.get(m, 0)
            error = stds.get(m, 0)
            method_values[m].append(value)
            method_errors[m].append(error)

    # Create the grouped bar chart.
    fig = go.Figure()
    for m in methods:
        fig.add_trace(go.Bar(
            x=x_labels,
            y=method_values[m],
            name=m,
            error_y=dict(type='data', array=method_errors[m], visible=True)
        ))

    fig.update_layout(
        title="Isotope Activities by Counting Method",
        xaxis_title="Isotope (Spectrum)",
        yaxis_title="Activity (Bq)",
        barmode='group',
        xaxis_tickangle=-45
    )
    fig.show()
