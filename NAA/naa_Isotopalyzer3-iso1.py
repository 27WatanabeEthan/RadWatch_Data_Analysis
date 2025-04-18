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
from becquerel.tools.nndc import fetch_decay_radiation  # Import NNDC fetch tool
import itertools
import math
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


def verify_isotopes_in_normal_df(
    normal_df,
    br_threshold=10.0,
    peak_ratio_threshold=0.5,
    energy_tolerance=2.0,
    hl_min=1.0,
    max_kev=3000,
    chunk_size=300
):
    """
    For each (Spectrum, Isotope) in your normal_df,
      - gather all the energies we found,
      - fetch the full Nudat lines for that isotope (≥hl_min,≥br_min) via chunked queries,
      - see how many lines appear in ± energy_tolerance,
      - ratio = (# matched) / (# total lines),
      - "Good Fit" if ratio >= peak_ratio_threshold.

    Returns a DataFrame with columns:
      [
        "Spectrum",
        "Isotope",
        "DetectedEnergies",
        "ExpectedLines",
        "Detected/Expected",
        "Good Fit"
      ]
    """

    results = []

    # filter out rows with Isotope=="NoMatchFound" if you like:
    df_use = normal_df[normal_df["Isotope"]!="NoMatchFound"].copy()
    if df_use.empty:
        return pd.DataFrame(columns=[
            "Spectrum","Isotope","DetectedEnergies",
            "ExpectedLines","Detected/Expected","Good Fit"
        ])

    # group by (Spectrum, Isotope)
    grouped = df_use.groupby(["Spectrum","Isotope"])
    for (spectrum, isotope), group in grouped:
        # collect the unique energies we found
        detected_energies = sorted(group["Energy (keV)"].unique())

        # fetch Nudat lines for that isotope
        df_nudat = fetch_all_gammas_for_isotope_chunked(
            isotope=isotope,
            hl_min=hl_min,
            br_min=br_threshold,
            max_kev=3000,
            chunk_size=300
        )
        if df_nudat.empty:
            # means no lines found => ratio=0
            results.append({
                "Spectrum": spectrum,
                "Isotope": isotope,
                "DetectedEnergies": detected_energies,
                "ExpectedLines": [],
                "Detected/Expected": 0.0,
                "Good Fit": False
            })
            continue

        expected_energies = df_nudat["Radiation Energy (keV)"].values
        matched_count = 0
        for e_exp in expected_energies:
            if any(abs(e_det - e_exp) <= energy_tolerance for e_det in detected_energies):
                matched_count += 1

        total_expected = len(expected_energies)
        ratio = matched_count / total_expected if total_expected>0 else 0.0
        good_fit = (ratio >= peak_ratio_threshold)

        results.append({
            "Spectrum": spectrum,
            "Isotope": isotope,
            "DetectedEnergies": detected_energies,
            "ExpectedLines": list(expected_energies),
            "Detected/Expected": ratio,
            "Good Fit": good_fit
        })

    return pd.DataFrame(results)


def calculate_isotope_activities(possible_isotopes_df, matched_peaks_df, energy_isotope_df, eff_func, specs, sigma_threshold=2.0):
    """
    Calculate activities for isotopes and flag inconsistencies.

    Args:
        possible_isotopes_df (pd.DataFrame): Possible isotopes with detected energies.
        matched_peaks_df (pd.DataFrame): Matched peaks data with counts and uncertainties.
        energy_isotope_df (pd.DataFrame): Energy-to-isotope mapping with branching ratios.
        eff_func (Efficiency): Efficiency function instance.
        specs (list): List of spectrum objects with live times.
        sigma_threshold (float): Threshold for activity consistency (e.g., 2.0).

    Returns:
        pd.DataFrame: Updated isotopes table with activities and flags.
    """
    updated_isotopes = []

    for _, row in possible_isotopes_df.iterrows():
        isotope = row["Isotope"]
        detected_energies = row["Detected Energies"]
        activities = []
        flag = False

        for energy in detected_energies:
            try:
                # Get matching peak data
                matched_row = matched_peaks_df[matched_peaks_df["Energy (keV)"] == energy]
                if matched_row.empty:
                    activities.append(None)
                    continue

                spectrum_id = int(matched_row.iloc[0]["Spectrum"].split()[-1]) - 1
                counts = matched_row.iloc[0]["PF Counts"]
                uncertainty = matched_row.iloc[0]["PF Uncertainty"]

                if counts <= 0 or uncertainty <= 0:
                    activities.append(None)
                    continue

                # Get spectrum-specific live time
                livetime = specs[spectrum_id].livetime

                # Calculate efficiency
                efficiency = eff_func.get_eff(energy)
                if efficiency <= 0:
                    activities.append(None)
                    continue

                # Get branching ratio
                br_row = energy_isotope_df[
                    (energy_isotope_df["Energy (keV)"] == energy) &
                    (energy_isotope_df["Isotope"] == isotope)
                ]
                if br_row.empty:
                    activities.append(None)
                    continue

                branching_ratio = br_row.iloc[0]["Branching Ratio (%)"] / 100.0
                if branching_ratio <= 0:
                    activities.append(None)
                    continue

                # Calculate activity
                activity = counts / (efficiency * branching_ratio * livetime)
                activities.append(activity)

            except Exception as e:
                print(f"Error processing energy {energy} for isotope {isotope}: {e}")
                activities.append(None)

        # Check for activity consistency
        valid_activities = [a for a in activities if a is not None]
        if len(valid_activities) > 1:
            mean_activity = np.mean(valid_activities)
            std_activity = np.std(valid_activities)
            for activity in valid_activities:
                if abs(activity - mean_activity) > sigma_threshold * std_activity:
                    flag = True
                    break

        updated_isotopes.append({
            "Isotope": isotope,
            "Detected Energies": detected_energies,
            "Activities": activities,
            "Flagged": flag
        })

    return pd.DataFrame(updated_isotopes)


def clean_isotope_data(isotopes_df, energy_tolerance=2.0):
    """
    Deduplicate and combine close energy peaks for each isotope.

    Args:
        isotopes_df (pd.DataFrame): Isotopes table with detected energies and activities.
        energy_tolerance (float): Tolerance for grouping similar energies (in keV).

    Returns:
        pd.DataFrame: Cleaned isotopes table.
    """
    cleaned_data = []

    for _, row in isotopes_df.iterrows():
        isotope = row["Isotope"]
        energies = row["Detected Energies"]
        activities = row["Activities"]

        # Skip rows with empty energies or activities
        if not energies or not activities:
            cleaned_data.append(row)
            continue

        # Deduplicate exact matches and remove None values
        unique_data = [
            (e, a) for e, a in zip(energies, activities) if e is not None and a is not None
        ]
        unique_data = sorted(set(unique_data), key=lambda x: x[0])
        if not unique_data:  # Skip if no valid data after deduplication
            cleaned_data.append(row)
            continue

        unique_energies, unique_activities = zip(*unique_data)

        # Combine close energies
        grouped_energies = []
        grouped_activities = []

        while unique_energies:
            base_energy = unique_energies[0]
            close_indices = [
                i for i, e in enumerate(unique_energies) if abs(e - base_energy) <= energy_tolerance
            ]

            # Combine energies and activities
            close_energies = [unique_energies[i] for i in close_indices]
            close_activities = [unique_activities[i] for i in close_indices]

            # Ensure valid data for mean calculation
            if close_energies and close_activities:
                combined_energy = np.mean(close_energies)
                combined_activity = np.mean(close_activities)

                # Append combined values
                grouped_energies.append(combined_energy)
                grouped_activities.append(combined_activity)

            # Remove grouped entries
            unique_energies = [
                e for i, e in enumerate(unique_energies) if i not in close_indices
            ]
            unique_activities = [
                a for i, a in enumerate(unique_activities) if i not in close_indices
            ]

        # Append cleaned row
        cleaned_data.append({
            "Isotope": isotope,
            "Detected Energies": grouped_energies,
            "Activities": grouped_activities,
            "Flagged": row["Flagged"]
        })

    return pd.DataFrame(cleaned_data)


def plot_isotope_activities(cleaned_isotopes_df, spectra_labels):
    """
    Plot activities for each spectrum and isotope to visually compare their agreement.

    Args:
        cleaned_isotopes_df (pd.DataFrame): Cleaned isotopes table with activities and detected energies.
        spectra_labels (list): List of spectrum labels (e.g., ["Spectrum 1", "Spectrum 2", "Spectrum 3"]).
    """
    # Initialize the plot
    num_spectra = len(spectra_labels)
    fig, axs = plt.subplots(num_spectra, 1, figsize=(10, 5 * num_spectra), sharex=True)

    # Ensure axs is iterable
    if num_spectra == 1:
        axs = [axs]

    # Iterate through spectra
    for i, spectrum_label in enumerate(spectra_labels):
        ax = axs[i]
        ax.set_title(f"Activities for {spectrum_label}", fontsize=14)
        ax.set_ylabel("Activity (Bq)", fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.7)

        # Plot activities for isotopes in this spectrum
        for _, row in cleaned_isotopes_df.iterrows():
            isotope = row["Isotope"]
            energies = row["Detected Energies"]
            activities = row["Activities"]

            # Plot each isotope's activities
            ax.plot(
                energies,
                activities,
                marker="o",
                linestyle="-",
                label=f"{isotope}",
                alpha=0.7,
            )

        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=10)
        ax.set_xlabel("Energy (keV)", fontsize=12)

    # Adjust layout for readability
    plt.tight_layout()
    plt.show()


def flag_mismatching_activities(cleaned_isotopes_df, sigma_threshold=2.0):
    flagged_rows = []

    for _, row in cleaned_isotopes_df.iterrows():
        activities = row["Activities"]

        # Skip rows with None or empty activities
        if activities is None or len(activities) == 0:
            flagged_rows.append({
                "Isotope": row["Isotope"],
                "Detected Energies": row["Detected Energies"],
                "Activities": activities,
                "Flagged": True,  # Automatically flag these rows
            })
            continue

        # Skip isotopes with only one activity
        if len(activities) == 1:
            flagged_rows.append({
                "Isotope": row["Isotope"],
                "Detected Energies": row["Detected Energies"],
                "Activities": activities,
                "Flagged": False,  # No need to flag single activity
            })
            continue

        # Filter out NaN values
        activities = [a for a in activities if not pd.isna(a)]  # Filter out NaN values
        if len(activities) == 0:  # If all activities were NaN
            flagged_rows.append({
                "Isotope": row["Isotope"],
                "Detected Energies": row["Detected Energies"],
                "Activities": activities,
                "Flagged": True,  # Automatically flag these rows
            })
            continue

        # Calculate mean and standard deviation
        mean_activity = np.nanmean(activities)
        std_activity = np.nanstd(activities)

        # Flag isotopes with activities that deviate significantly from the mean
        flagged = any(
            abs(activity - mean_activity) > sigma_threshold * std_activity
            for activity in activities
        )
        flagged_rows.append({
            "Isotope": row["Isotope"],
            "Detected Energies": row["Detected Energies"],
            "Activities": activities,
            "Flagged": flagged
        })

    # Return a new DataFrame with flagged information
    flagged_df = pd.DataFrame(flagged_rows)
    return flagged_df




def analyze_flagged_isotopes(cleaned_isotopes_df, energy_isotope_df, eff_func):
    """
    Investigates flagged isotopes by dropping outliers and checking for consistency.

    Args:
        cleaned_isotopes_df (pd.DataFrame): The cleaned isotopes table.
        energy_isotope_df (pd.DataFrame): The energy-to-isotope mapping table.
        eff_func (Efficiency): The efficiency function for activity calculation.

    Returns:
        pd.DataFrame: Updated isotopes table after resolving flagged isotopes.
    """
    for idx, row in cleaned_isotopes_df.iterrows():
        if not row["Flagged"]:
            continue

        activities = np.array(row["Activities"])
        energies = np.array(row["Detected Energies"])

        # Drop outliers
        mean_activity = np.mean(activities)
        std_activity = np.std(activities)
        valid_indices = [
            i for i, a in enumerate(activities)
            if abs(a - mean_activity) <= 2.0 * std_activity
        ]
        filtered_activities = activities[valid_indices]
        filtered_energies = energies[valid_indices]

        # Recalculate mean and flag if unresolved
        if len(filtered_activities) > 1:
            updated_mean = np.mean(filtered_activities)
            updated_std = np.std(filtered_activities)
            if any(abs(a - updated_mean) > 2.0 * updated_std for a in filtered_activities):
                row["Flagged"] = True
            else:
                row["Flagged"] = False
                row["Detected Energies"] = list(filtered_energies)
                row["Activities"] = list(filtered_activities)
        else:
            row["Flagged"] = True

        # Check if flagged energy aligns with another isotope
        if row["Flagged"]:
            for energy in energies:
                possible_isotopes = energy_isotope_df[
                    energy_isotope_df["Energy (keV)"] == energy
                ]["Isotope"]
                # Logic to cross-check isotopes and counts could be added here

    return cleaned_isotopes_df
