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
import PF as pf
import SideBand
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

# reference energies in keV (now including Annihilation)
REFERENCE_PEAKS = {
    'Annihilation': 511.0,
    'Cs-137':      661.7,
    'Na-24':      1368.6,
    'K-40':       1460.8,
}

def find_closest_peak(peaks, target):
    """Find the peak in `peaks` nearest to `target`."""
    return min(peaks, key=lambda E: abs(E - target))

def calibrate_peaks(peaks, reference_peaks=REFERENCE_PEAKS, tolerance=10.0):
    """
    First attempt a two‑point linear calibration using:
      - the annihilation peak (511 keV)
      - + the first available ref in [Na-24, Cs-137, K-40]
    if both observed peaks lie within `tolerance` keV of their true values.
    Otherwise fall back to a simple constant offset (using Na-24 or the first ref).

    Returns:
        calibrated (list of float): shifted energies.
        params (tuple):
            - linear: (slope, intercept, 'Annihilation', ref_name)
            - offset: ('offset', offset_keV, ref_name)
    """
    # 1) build observed→true matches
    matches = {
        name: (find_closest_peak(peaks, true_E), true_E)
        for name, true_E in reference_peaks.items()
    }

    # 2) try linear with annihilation + secondary ref
    obs_a, true_a = matches['Annihilation']
    if abs(obs_a - true_a) <= tolerance:
        for sec in ('Na-24', 'Cs-137', 'K-40'):
            if sec in matches:
                obs_s, true_s = matches[sec]
                if abs(obs_s - true_s) <= tolerance:
                    # compute slope & intercept
                    m = (true_s - true_a) / (obs_s - obs_a)
                    c = true_a - m * obs_a
                    calibrated = [m * E + c for E in peaks]
                    return calibrated, (m, c, 'Annihilation', sec)

    # 3) fallback → simple offset
    if 'Na-24' in matches:
        obs, true = matches['Na-24']
        ref_used = 'Na-24'
    else:
        ref_used, (obs, true) = next(matches.items())
    offset = true - obs
    calibrated = [E + offset for E in peaks]
    return calibrated, ('offset', offset, ref_used)


###################################################
# 2) Validate peaks across multiple methods
###################################################
def validate_peaks(sub_energies, methods, flagged_energies, matching_energies, snr_threshold):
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

def evaluate_isotope_fits(df_with_expected, energy_tol, min_fraction_matched=0.10):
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


def calculate_isotope_activities_combined(normal_isotopes_df, flagged_isotopes_df,
                                          good_peaks_df, flagged_peaks_df,
                                          energy_isotope_df,  # not used for BR lookup now
                                          eff_func, specs,
                                          rel_diff_threshold=0.3,
                                          methods_to_use=["PF", "Sideband"]):
    """
    For each aggregated isotope (from both normal and flagged groups), compute the activity for each
    detected energy using counts from each method (e.g. PF and Sideband) based on the corresponding
    validated peaks data frames. Each activity is computed as:

         activity = count / (efficiency * branching_ratio * livetime)

    with uncertainty propagated as:

         act_unc = activity * sqrt((count_unc/count)**2 + (eff_err/efficiency)**2)

    The function returns a DataFrame with one row per aggregated isotope (with a "Group" column indicating
    "normal" or "flagged") containing:
       - "Spectrum": the spectrum label (string)
       - "Isotope": the isotope label (string)
       - "DetectedEnergies": list of detected energies (floats)
       - "PerEnergyActivities": list of dicts, one per detected energy, where each dict has one key per
              method (e.g. "PF" and "Sideband") with a tuple (activity, uncertainty)
       - "MethodAverages": dict of average activity per method (averaged over detected energies)
       - "MethodStd": dict of standard deviation per method
       - "ConsistencyFlags": dict with boolean flags per method (True if std/avg > rel_diff_threshold)
       - "CrossMethodFlag": boolean flag if the method averages disagree significantly (relative diff > threshold)
       - "CrossMethodReason": string summarizing any cross–method disagreement
       - "Group": either "normal" or "flagged"

    Note: The branching ratios for each detected energy are taken directly from the aggregated DataFrame
          (assumed to be in the column "BranchingRatios", as a list of percentages).

    Parameters:
       normal_isotopes_df: Aggregated DF for normal (unflagged) isotopes.
       flagged_isotopes_df: Aggregated DF for flagged isotopes.
       good_peaks_df: Validated peaks DF for normal peaks (with columns "spectrum", "energy",
                      "pf_final_count", "pf_final_unc", etc.).
       flagged_peaks_df: Validated peaks DF for flagged peaks.
       energy_isotope_df: (Not used for branching ratio lookup in this version.)
       eff_func: Efficiency object with get_eff(energy) and get_eff_error(energy).
       specs: Dictionary mapping spectrum labels (e.g. "Spec 03") to Spectrum objects.
       rel_diff_threshold: Relative difference threshold for flagging inconsistencies.
       methods_to_use: List of method names to include (e.g. ["PF", "Sideband"]).

    Returns:
       combined_df: DataFrame as described.
    """
    import numpy as np
    results = []

    # Helper function: process one aggregated row.
    def _calculate_activity_for_row(agg_row, peaks_df, group_label):
        # Extract aggregated information.
        spectrum_label = agg_row["Spectrum"]
        iso = agg_row["Isotope"]
        detected_energies = agg_row["DetectedEnergies"]
        # The aggregated DF includes a list of branching ratios corresponding to each energy.
        detected_brs = agg_row.get("BranchingRatios", [])

        # Get the Spectrum object from specs.
        if spectrum_label not in specs:
            raise ValueError(f"Spectrum {spectrum_label} not found in the spectra dictionary.")
        livetime = specs[spectrum_label].livetime

        per_energy_activities = []  # one dict per detected energy.
        for idx, energy in enumerate(detected_energies):
            # Look up the validated peak in peaks_df.
            # (Assumes peaks_df has columns "spectrum" and "energy", where energy is a float)
            peak_match = peaks_df[(peaks_df["spectrum"] == spectrum_label) &
                                  (peaks_df["energy"] == energy)]
            if peak_match.empty:
                # If no match is found, assign (None, None) for each method.
                method_results = {method: (None, None) for method in methods_to_use}
                per_energy_activities.append({"energy": energy, **method_results})
                continue
            else:
                peak_row = peak_match.iloc[0]

            # Get efficiency and its uncertainty.
            eff = eff_func.get_eff(energy)
            eff_err = eff_func.get_eff_error(energy)

            # Get the branching ratio from the aggregated row (by index).
            if len(detected_brs) > idx:
                # Assume the branching ratio is given as a percentage.
                branching_ratio = detected_brs[idx] / 100.0
            else:
                branching_ratio = None

            method_results = {}
            for method in methods_to_use:
                # Use lower-case column names in the validated peaks DF.
                method_lower = method.lower()
                count_col = f"{method_lower}_final_count"
                unc_col = f"{method_lower}_final_unc"
                if count_col not in peak_row or unc_col not in peak_row:
                    method_results[method] = (None, None)
                    continue
                count = peak_row[count_col]
                count_unc = peak_row[unc_col]
                # Check that all values are valid.
                if (count is None or count <= 0 or count_unc is None or count_unc <= 0 or
                    eff is None or eff <= 0 or branching_ratio is None or branching_ratio <= 0):
                    method_results[method] = (None, None)
                else:
                    activity = count / (eff * branching_ratio * livetime)
                    rel_unc = np.sqrt((count_unc / count) ** 2 + (eff_err / eff) ** 2)
                    act_unc = activity * rel_unc
                    method_results[method] = (activity, act_unc)
            per_energy_activities.append({"energy": energy, **method_results})

        # Now aggregate across detected energies for each method.
        method_activities = {method: [] for method in methods_to_use}
        for entry in per_energy_activities:
            for method in methods_to_use:
                act, _ = entry.get(method, (None, None))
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
                consistency_flags[method] = (std / avg > rel_diff_threshold)
            else:
                method_averages[method] = None
                method_std[method] = None
                consistency_flags[method] = True

        # Cross–method comparison.
        methods_with_values = {m: method_averages[m] for m in methods_to_use if method_averages[m] is not None}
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
                    mean_val = np.mean([a, b])
                    if mean_val != 0:
                        rel_diff = abs(a - b) / mean_val
                        if rel_diff > rel_diff_threshold:
                            disagreements.append(f"{keys[i]} vs {keys[j]}: {a:.2f} vs {b:.2f} (rel diff {rel_diff:.2f})")
            if disagreements:
                cross_method_flag = True
                cross_method_reason = "; ".join(disagreements)
            else:
                cross_method_reason = "Across-method activities are consistent"

        return {
            "Spectrum": spectrum_label,
            "Isotope": iso,
            "DetectedEnergies": detected_energies,
            "PerEnergyActivities": per_energy_activities,
            "MethodAverages": method_averages,
            "MethodStd": method_std,
            "ConsistencyFlags": consistency_flags,
            "CrossMethodFlag": cross_method_flag,
            "CrossMethodReason": cross_method_reason,
            "Group": group_label
        }

    # Process the normal aggregated isotopes using the good peaks DF.
    normal_results = normal_isotopes_df.apply(lambda row: _calculate_activity_for_row(row, good_peaks_df, "normal"), axis=1)
    # Process the flagged aggregated isotopes using the flagged peaks DF.
    flagged_results = flagged_isotopes_df.apply(lambda row: _calculate_activity_for_row(row, flagged_peaks_df, "flagged"), axis=1)

    combined_df = pd.concat([normal_results, flagged_results], ignore_index=True)
    return combined_df



def plot_all_isotopes_activities(df_activities, methods_to_use=None, log_y=False):
    """
    Create a Plotly scatter plot showing per-energy activity estimates for each isotope.
    Each trace corresponds to one (Spectrum–Isotope–Method) combination. For each row in
    df_activities, we assume the following keys are present:
      - "Spectrum": Spectrum label.
      - "Isotope": Assigned isotope.
      - "PerEnergyActivities": a list of dictionaries. Each dictionary must have:
           "energy": the detected energy (float)
         and one key per method (e.g., "PF", "Sideband"), whose value is a tuple (activity, uncertainty)
      - "MethodAverages": dictionary mapping each method to the average activity.
      - "MethodStd": dictionary mapping each method to the standard deviation.

    Parameters:
       df_activities: DataFrame of combined isotope activities.
       methods_to_use: Optional list of method names to include (e.g. ["PF", "Sideband"]).
                       If None, the function will attempt to infer from the first row’s MethodAverages.
       log_y: If True, the y-axis will be set to log scale.

    Returns:
       A Plotly Figure object.
    """
    import plotly.graph_objects as go

    # Determine which methods to plot.
    if methods_to_use is None:
        if not df_activities.empty:
            # Expecting "MethodAverages" to be a dict in the first row.
            methods_to_use = list(df_activities.iloc[0].get("MethodAverages", {}).keys())
        else:
            methods_to_use = ["PF", "Sideband"]

    # Define default colors for each method.
    default_colors = {"PF": "blue", "Sideband": "green"}

    fig = go.Figure()

    # Loop over each aggregated isotope row.
    for _, row in df_activities.iterrows():
        spectrum = row["Spectrum"]
        isotope = row["Isotope"]
        per_energy_activities = row["PerEnergyActivities"]  # list of dicts
        method_avgs = row["MethodAverages"]
        method_std = row["MethodStd"]

        # Prepare data container for each method.
        method_data = {m: {"energies": [], "activities": [], "uncertainties": []}
                       for m in methods_to_use}

        # Loop over each detected energy (each entry in the list).
        for entry in per_energy_activities:
            # Here we assume the detected energy is stored under the key "energy"
            energy_val = entry.get("energy")
            for m in methods_to_use:
                # Each method key should contain a tuple (activity, uncertainty)
                if m in entry:
                    activity, unc = entry[m]
                    if activity is not None:
                        method_data[m]["energies"].append(energy_val)
                        method_data[m]["activities"].append(activity)
                        method_data[m]["uncertainties"].append(unc)

        # For each method, add a separate trace to the plot.
        for m in methods_to_use:
            energies = method_data[m]["energies"]
            activities = method_data[m]["activities"]
            uncertainties = method_data[m]["uncertainties"]
            if not energies:
                continue  # Skip if no data for this method.

            # Build a trace label that shows the average and standard deviation.
            avg_val = method_avgs.get(m, 0)
            std_val = method_std.get(m, 0)
            trace_label = f"{spectrum} - {isotope} - {m} (Avg: {avg_val:.2f} ± {std_val:.2f})"

            # Create custom hover text for each point.
            hover_texts = []
            for e, a, u in zip(energies, activities, uncertainties):
                hover_texts.append(
                    f"<b>Spectrum</b>: {spectrum}<br>"
                    f"<b>Isotope</b>: {isotope}<br>"
                    f"<b>Method</b>: {m}<br>"
                    f"<b>Energy</b>: {e:.1f} keV<br>"
                    f"<b>Activity</b>: {a:.2f} Bq<br>"
                    f"<b>Uncertainty</b>: {u:.2f} Bq"
                )

            fig.add_trace(
                go.Scatter(
                    x=energies,
                    y=activities,
                    mode="markers",
                    name=trace_label,
                    error_y=dict(type="data", array=uncertainties, visible=True),
                    marker=dict(color=default_colors.get(m, "black")),
                    text=hover_texts,
                    hovertemplate="%{text}<extra></extra>",
                )
            )

    # Update layout of the figure.
    fig.update_layout(
        title="Isotope Activities by Counting Method",
        xaxis_title="Detected Energy (keV)",
        yaxis_title="Activity (Bq)",
        template="plotly_white",
        legend=dict(
            title="Legend (Spectrum - Isotope - Method)",
            itemclick="toggleothers",
            itemdoubleclick="toggle"
        )
    )
    if log_y:
        fig.update_yaxes(type="log")

    return fig



def filter_isotopes_missing_expected_lines(df_activities, df_with_expected,
                                           energy_tol=5.0,
                                           expected_br_threshold=50.0,
                                           missing_ratio_threshold=0.5,
                                           anchor_method="PF"):
    """
    Merges the detailed activities dataframe (df_activities) with the aggregate
    expected-data dataframe (df_with_expected) so that for each isotope (identified by Spectrum and Isotope)
    we know the expected gamma energies and expected branching ratios. Then, for each expected gamma line
    having an expected BR above `expected_br_threshold`, it checks whether a detected gamma (from the detailed
    "DetectedEnergies") is present within ±energy_tol.

    It computes the fraction of strong expected lines that are missing. If that fraction exceeds
    missing_ratio_threshold, the isotope is flagged as “MissingExpectedLines.”

    Parameters:
      - df_activities: DataFrame (detailed activity info) with columns:
           "Spectrum", "Isotope", "DetectedEnergies", etc.
      - df_with_expected: DataFrame (aggregate expected info) with columns:
           "Spectrum", "Isotope", "ExpectedEnergies", "ExpectedBranchingRatios"
      - energy_tol: energy tolerance (keV) for matching detected to expected gamma energies.
      - expected_br_threshold: only expected gamma lines with expected BR >= this (in %) are considered.
      - missing_ratio_threshold: if the fraction of strong expected lines missing is greater than
                                 this value, the isotope is marked as missing expected lines.
      - anchor_method: (unused here) can be used if one wants to compare activities.

    Returns:
      A tuple of two DataFrames:
         - df_merged: the original df_activities merged with expected info plus two new columns:
               "MissingExpectedLines" (bool) and "MissingLinesDetail" (list of missing expected line details)
         - df_filtered: df_merged filtered to include only rows where MissingExpectedLines is False.
    """
    import numpy as np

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
        strong_expected = []
        for e, br in zip(exp_energies, exp_brs):
            if br >= expected_br_threshold:
                strong_expected.append({"energy": e, "expected_br": br})

        detected_energies = row.get("DetectedEnergies", [])
        missing_info = []
        for exp_line in strong_expected:
            e_exp = exp_line["energy"]
            found = any(abs(e_det - e_exp) <= energy_tol for e_det in detected_energies)
            if not found:
                missing_info.append(exp_line)

        frac_missing = len(missing_info) / len(strong_expected) if strong_expected else 0.0
        missing_flag = frac_missing > missing_ratio_threshold
        missing_flags.append(missing_flag)
        missing_details.append(missing_info)

    df_merged["MissingExpectedLines"] = missing_flags
    df_merged["MissingLinesDetail"] = missing_details

    df_filtered = df_merged[~df_merged["MissingExpectedLines"]].reset_index(drop=True)

    return df_merged, df_filtered



def plot_detailed_isotope_activities(df_activities, methods_to_use=None):
    """
    Given the detailed activities dataframe (df_activities) that has (at least) the following columns:
      - "Spectrum": e.g., "Spectrum 1"
      - "Isotope": e.g., "BR82"
      - "MethodAverages": a dictionary with average activity per method (e.g., {"PF": ..., "Sideband": ...})
      - "MethodStd": a dictionary with the corresponding standard deviations (uncertainties)
      - "CrossMethodFlag": overall flag if method averages disagree significantly
      - "CrossMethodReason": explanation of the cross-method differences

    This function creates a grouped bar chart (using Plotly) that shows, for each isotope (with its spectrum),
    the average activity from each method with error bars.

    Parameters:
       df_activities: DataFrame returned by calculate_isotope_activities.
       methods_to_use: list of method names to include (if None, will try to infer from the first row).

    Returns:
       A Plotly figure object.
    """
    import plotly.graph_objects as go

    # If no methods list is provided, try to infer from the first row's MethodAverages.
    if methods_to_use is None:
        if not df_activities.empty:
            methods_to_use = list(df_activities.iloc[0].get("MethodAverages", {}).keys())
        else:
            methods_to_use = ["PF", "Interpolation", "Sideband"]

    # Define a default color mapping (you can extend this as needed)
    default_colors = {"PF": "blue", "Interpolation": "orange", "Sideband": "green"}
    colors = {m: default_colors.get(m, "black") for m in methods_to_use}

    # Build the x-axis labels from Spectrum and Isotope.
    x_labels = []
    method_values = {m: [] for m in methods_to_use}
    method_errors = {m: [] for m in methods_to_use}

    for _, row in df_activities.iterrows():
        spec = row["Spectrum"]
        iso = row["Isotope"]
        label = f"{spec}-{iso}"
        x_labels.append(label)
        averages = row.get("MethodAverages", {})
        stds = row.get("MethodStd", {})
        for m in methods_to_use:
            # If no value is available, use 0
            value = averages.get(m, 0)
            error = stds.get(m, 0)
            method_values[m].append(value)
            method_errors[m].append(error)

    fig = go.Figure()
    for m in methods_to_use:
        fig.add_trace(go.Bar(
            x=x_labels,
            y=method_values[m],
            name=m,
            error_y=dict(type='data', array=method_errors[m], visible=True),
            marker=dict(color=colors[m])
        ))

    fig.update_layout(
        title="Isotope Activities by Counting Method",
        xaxis_title="Isotope (Spectrum)",
        yaxis_title="Activity (Bq)",
        barmode='group',
        xaxis_tickangle=-45
    )
    #fig.show()
    return fig


def filter_energies_dict(energies_dict, lower_limit, upper_limit):
    """
    Given a dictionary of spectra energies, return a new dictionary with only
    energies within [lower_limit, upper_limit].
    """
    filtered = {}
    for label, energies in energies_dict.items():
        filtered[label] = [e for e in energies if lower_limit <= e <= upper_limit]
    return filtered

def flag_energies_dict(raw_energies_dict, sub_energies_dict, tolerance=0.5):
    """
    Compare raw and subtracted energies for each spectrum in the dictionary and return:
      - flagged_dict: peaks in subtracted data that did not match the raw peaks
      - matching_dict: peaks that are matched (taken from the raw peaks)

    Args:
        raw_energies_dict (dict): Keys are spectrum labels; values are lists/arrays of raw peak energies.
        sub_energies_dict (dict): Same structure for background-subtracted energies.
        tolerance (float): Tolerance (in keV) for matching peaks.

    Returns:
        flagged_dict (dict): For each spectrum label, list of peaks flagged.
        matching_dict (dict): For each spectrum label, list of matched peaks.
    """
    import numpy as np
    flagged_dict = {}
    matching_dict = {}

    for label in raw_energies_dict:
        raw_array = np.array(raw_energies_dict[label])
        sub_array = np.array(sub_energies_dict.get(label, []))
        # Use your compare_peaks function from analysis_methods (or a similar logic)
        matches, raw_only, sub_only = am.compare_peaks(raw_array, sub_array, tolerance)
        flagged_dict[label] = sub_only
        matching_dict[label] = [m[1] for m in matches]

    return flagged_dict, matching_dict


def map_energies_with_escape_flags_dict(matched_dict, delta_e, hl_cutoff, hl_upper_limit, br_cutoff, energy_range=None):
    """
    For each spectrum (key) in the matched_dict, process each peak energy.

    *Any energy that is near 511 keV (within delta_e) is disregarded entirely.*
    For each remaining energy, the function marks whether it is a candidate for a single escape
    (another peak ~511 keV higher) or a double escape (~1022 keV higher). It then queries NNDC
    for gamma lines near the energy (within ±delta_e) that meet the half-life and branching ratio criteria.

    Args:
        matched_dict (dict): Dictionary mapping spectrum label to list of matched energies.
        delta_e (float): Energy tolerance for matching and escape checks.
        hl_cutoff (float): Lower half-life limit (s).
        hl_upper_limit (float): Upper half-life limit (s).
        br_cutoff (float): Branching Ratio cutoff (in %).
        energy_range (tuple, optional): If provided, a tuple (min_energy, max_energy) to filter peaks.

    Returns:
        result_dict (dict): Keys are spectrum labels. Each value is a list of dictionaries,
            one per processed (non-511) peak, with keys:
              "Energy (keV)", "IsSingleEscapeCandidate", "IsDoubleEscapeCandidate",
              "Isotope", "Branching Ratio (%)", "Half-Life (s)"
    """
    result_dict = {}
    for label, energies in matched_dict.items():
        # Optionally filter the energies based on energy_range.
        if energy_range is not None:
            energies = [e for e in energies if energy_range[0] <= e <= energy_range[1]]
        energies = sorted(energies)
        output_list = []

        # Process each energy in the sorted list.
        for E in energies:
            # Skip any energy that is within ±delta_e of 511 keV.
            if np.isclose(E, 511.0, atol=delta_e):
                continue

            # Determine if E is a candidate for escape peaks.
            is_single_escape = False
            is_double_escape = False
            for G in energies:
                if G <= E:
                    continue
                diff = G - E  # Since G > E, diff is positive.
                if abs(diff - 511.0) <= delta_e:
                    is_single_escape = True
                if abs(diff - 1022.0) <= delta_e:
                    is_double_escape = True

            # Query NNDC for gamma lines near E.
            iso_data = safe_fetch_decay_radiation(
                e_range=(E - delta_e, E + delta_e),
                t_range=(hl_cutoff, hl_upper_limit),
                i_range=(br_cutoff, None)
            )
            if not iso_data.empty:
                gamma_mask = (iso_data["Radiation"] == "G")
                iso_data = iso_data[gamma_mask]
            # If no data returned from NNDC, record as NoMatchFound.
            if iso_data.empty:
                nn_result = {"Isotope": "NoMatchFound", "Branching Ratio (%)": None, "Half-Life (s)": None}
                output_list.append({
                    "Energy (keV)": E,
                    "IsSingleEscapeCandidate": is_single_escape,
                    "IsDoubleEscapeCandidate": is_double_escape,
                    **nn_result
                })
            else:
                # For each NNDC gamma line, record its details.
                for _, nrow in iso_data.iterrows():
                    try:
                        val = nrow.get("Radiation Intensity (%)", 0)
                        if hasattr(val, "nominal_value"):
                            val = val.nominal_value
                        br = float(val)
                        iso_name = f"{nrow['Element']}{nrow['A']}"
                        hl_val = nrow.get("T1/2 (s)", None)
                        output_list.append({
                            "Energy (keV)": E,
                            "IsSingleEscapeCandidate": is_single_escape,
                            "IsDoubleEscapeCandidate": is_double_escape,
                            "Isotope": iso_name,
                            "Branching Ratio (%)": br,
                            "Half-Life (s)": hl_val
                        })
                    except Exception as e:
                        logger.error(f"[{label}] parse error @ E={E:.1f} keV: {e}")
        result_dict[label] = output_list
    return result_dict


def dict_to_dataframe(result_dict):
    """
    Given a dictionary mapping spectrum labels to lists of dictionaries (each representing a processed peak),
    flatten the structure into a single DataFrame with a column for the spectrum label.
    """
    rows = []
    for label, entries in result_dict.items():
        for entry in entries:
            entry["Spectrum"] = label
            rows.append(entry)
    return pd.DataFrame(rows)

def update_flagged_isotopes_combined(isotopesdf1, isotopesdf2=None):
    """
    Update the flagged isotopes by combining the “normal” peaks DataFrame (isotopesdf1)
    with the separately flagged peaks DataFrame (isotopesdf2), and then computing detailed
    flag information based on the new data structure.

    The input DataFrames must include at least the following columns:
        "Energy (keV)", "IsSingleEscapeCandidate", "IsDoubleEscapeCandidate",
        "Isotope", "Branching Ratio (%)", "Half-Life (s)", "Spectrum"

    For each row, the function builds a flag string (stored in "FlagOrigin") as follows:
      - Adds "NoMatchFound" if Isotope equals "NoMatchFound"
      - Adds "Single Escape" if IsSingleEscapeCandidate is True
      - Adds "Double Escape" if IsDoubleEscapeCandidate is True

    It then creates a Boolean column "IsFlagged" that is True if any flag is present.

    Finally, the function returns two DataFrames:
      - updated_normal: rows that are not flagged (IsFlagged == False)
      - updated_flagged: rows that are flagged (IsFlagged == True)

    Parameters:
      isotopesdf1 (pd.DataFrame): DataFrame of normal (matched) isotope peaks.
      isotopesdf2 (pd.DataFrame, optional): DataFrame of flagged isotope peaks (e.g. from subspec processing).
          If None, an empty DataFrame is created with the same columns as isotopesdf1 plus "FlagOrigin".

    Returns:
      (updated_normal, updated_flagged): Tuple of DataFrames.
    """
    # If no flagged DataFrame is provided, create an empty one with the same columns plus "FlagOrigin".
    if isotopesdf2 is None:
        isotopesdf2 = pd.DataFrame(columns=list(isotopesdf1.columns) + ["FlagOrigin"])
    else:
        # Ensure isotopesdf2 has a "FlagOrigin" column.
        if "FlagOrigin" not in isotopesdf2.columns:
            isotopesdf2["FlagOrigin"] = "SubSpec Peak"
        else:
            isotopesdf2["FlagOrigin"] = isotopesdf2["FlagOrigin"].fillna("SubSpec Peak")

    # Combine the two DataFrames.
    combined_df = pd.concat([isotopesdf1, isotopesdf2], ignore_index=True)

    # Define a function to compute the flag string for each row.
    def compute_flags(row):
        flags = []
        if row["Isotope"] == "NoMatchFound":
            flags.append("NoMatchFound")
        if row.get("IsSingleEscapeCandidate", False):
            flags.append("Single Escape")
        if row.get("IsDoubleEscapeCandidate", False):
            flags.append("Double Escape")
        return "; ".join(flags)

    # Compute the flag string and a Boolean flag.
    combined_df["FlagOrigin"] = combined_df.apply(compute_flags, axis=1)
    combined_df["IsFlagged"] = combined_df["FlagOrigin"].apply(lambda x: True if x.strip() != "" else False)

    # Split into non-flagged ("normal") and flagged DataFrames.
    updated_normal = combined_df[~combined_df["IsFlagged"]].copy()
    updated_flagged = combined_df[combined_df["IsFlagged"]].copy()

    # Optionally, sort both DataFrames by Spectrum and Energy.
    updated_normal.sort_values(by=["Spectrum", "Energy (keV)"], inplace=True, ignore_index=True)
    updated_flagged.sort_values(by=["Spectrum", "Energy (keV)"], inplace=True, ignore_index=True)

    return updated_normal, updated_flagged


def attach_expected_lines(df_agg, br_cutoff, half_life_tol=0.1):
    """
    Tacks on two columns to df_agg:
      - ExpectedEnergies
      - ExpectedBranchingRatios

    Only gamma lines whose parent half‑life (from Nudat) matches
    the cluster’s HalfLife within ±half_life_tol (relative) are kept.
    """
    out = []
    for _, row in df_agg.iterrows():
        r         = row.to_dict()
        iso       = r["Isotope"]
        target_hl = r["HalfLife"]

        # fetch Nudat decay lines
        try:
            df_n = nndc.fetch_decay_radiation(nuc=iso, type="Gamma")
        except Exception:
            df_n = pd.DataFrame()

        if df_n.empty:
            r["ExpectedEnergies"]        = []
            r["ExpectedBranchingRatios"] = []
            out.append(r)
            continue

        # only gammas
        df_n = df_n[df_n["Radiation"] == "G"].copy()
        if df_n.empty:
            r["ExpectedEnergies"]        = []
            r["ExpectedBranchingRatios"] = []
            out.append(r)
            continue

        # parse half‑life and keep only lines whose parent HL matches
        df_n["HL_s"] = df_n["T1/2 (s)"].apply(_extract_nominal_float)
        if pd.notna(target_hl):
            mask_hl = (
                df_n["HL_s"].notnull() &
                (abs(df_n["HL_s"] - target_hl) / target_hl <= half_life_tol)
            )
            df_n = df_n[mask_hl]
        if df_n.empty:
            r["ExpectedEnergies"]        = []
            r["ExpectedBranchingRatios"] = []
            out.append(r)
            continue

        # parse & filter by branching ratio
        df_n["BR"] = df_n["Radiation Intensity (%)"].apply(_extract_nominal_float)
        df_n = df_n[df_n["BR"] >= br_cutoff]
        if df_n.empty:
            r["ExpectedEnergies"]        = []
            r["ExpectedBranchingRatios"] = []
            out.append(r)
            continue

        # parse energies, sort, collect
        df_n["Energy_keV"] = df_n["Radiation Energy (keV)"].apply(_extract_nominal_float)
        df_n = df_n.dropna(subset=["Energy_keV"]).sort_values("Energy_keV")

        r["ExpectedEnergies"]        = df_n["Energy_keV"].tolist()
        r["ExpectedBranchingRatios"] = df_n["BR"].tolist()
        out.append(r)

    return pd.DataFrame(out)


def group_isotopes_and_attach_expected_lines(
    isotopes_df,
    br_cutoff,
    group_only_known=True,
    energy_range=None,
    half_life_tol=0.1
):
    """
    1) (Optional) drop NoMatchFound
    2) group by Spectrum+Isotope
    3) cluster by Half‑Life (tol=half_life_tol)
    4) aggregate lists of DetectedEnergies, Counts, Uncertainties,
       BranchingRatios, and pick one HalfLife
    5) attach_expected_lines → adds ExpectedEnergies &
       ExpectedBranchingRatios (with half‑life filtering)
    6) (Optional) filter expected lines outside energy_range
       or near 511 keV
    """
    # --- 1) filter out unmatched peaks if requested ---
    if group_only_known:
        df = isotopes_df[isotopes_df["Isotope"] != "NoMatchFound"].copy()
    else:
        df = isotopes_df.copy()
    if df.empty:
        return pd.DataFrame(columns=[
            "Spectrum","Isotope","DetectedEnergies","Counts","Uncertainties",
            "BranchingRatios","HalfLife","ExpectedEnergies","ExpectedBranchingRatios"
        ])

    # --- helper: cluster by half‑life ---
    def cluster_by_hl(subdf):
        valid   = subdf[subdf["Half-Life (s)"].notna()].sort_values("Half-Life (s)")
        missing = subdf[subdf["Half-Life (s)"].isna()]
        clusters = []
        if not valid.empty:
            buf = [valid.iloc[0]]
            ref = valid.iloc[0]["Half-Life (s)"]
            for _, r in valid.iloc[1:].iterrows():
                hl = r["Half-Life (s)"]
                if ref != 0 and abs(hl - ref)/abs(ref) <= half_life_tol:
                    buf.append(r)
                else:
                    clusters.append(pd.DataFrame(buf))
                    buf = [r]
                    ref = hl
            clusters.append(pd.DataFrame(buf))
        if not missing.empty:
            clusters.append(missing)
        return clusters

    # --- 2–4) group + aggregate each half‑life cluster ---
    rows = []
    for (spec, iso), grp in df.groupby(["Spectrum","Isotope"], sort=False):
        for cluster in cluster_by_hl(grp):
            rows.append({
                "Spectrum":        spec,
                "Isotope":         iso,
                "DetectedEnergies":   cluster["Energy (keV)"].tolist(),
                "Counts":             cluster["Counts"].tolist(),
                "Uncertainties":      cluster["Uncertainty"].tolist(),
                "BranchingRatios":    cluster["Branching Ratio (%)"].tolist(),
                "HalfLife": (
                    cluster["Half-Life (s)"].dropna().iloc[0]
                    if not cluster["Half-Life (s)"].dropna().empty else None
                )
            })
    df_agg = pd.DataFrame(rows)

    # --- 5) attach expected lines, now WITH half‑life filtering! ---
    df_final = attach_expected_lines(df_agg, br_cutoff, half_life_tol)

    # --- 6) optional filter of expected lines ---
    if energy_range is not None:
        low, high = energy_range
        tol511 = 2.0
        def _filter(r):
            Es, BRs = [], []
            for e, br in zip(r["ExpectedEnergies"], r["ExpectedBranchingRatios"]):
                if low <= e <= high and abs(e - 511.0) > tol511:
                    Es.append(e)
                    BRs.append(br)
            r["ExpectedEnergies"]        = Es
            r["ExpectedBranchingRatios"] = BRs
            return r
        df_final = df_final.apply(_filter, axis=1)

    return df_final



def run_pf_method(energies, spec):
    # Create a PF object with the provided energies and spectrum, then get counts.
    peak_fitter = pf.PF(source_energies=energies, spectrum=spec)
    return peak_fitter.get_counts()

def run_sideband_method(energies, spec, env_bg):
    # Create a SideBand object with the provided spectrum, environmental background, and energies.
    sideband_object = SideBand.SideBand(
        spec=spec,
        env_bg=env_bg,
        e_peaks=energies,
        sub_type=0  # Change this if needed
    )
    return sideband_object.get_counts(verbose=True)

def get_counts_for_dict(energy_dict, spectra_dict, methods_to_use, env_bg=None, round_counts=False):
    """
    For each spectrum (key) in energy_dict, run the appropriate get_counts routine
    for each method in methods_to_use and return a dictionary mapping each method
    name to a tuple: (counts_dict, uncertainties_dict).

    Parameters:
      energy_dict (dict): Keys are spectrum labels; values are lists of peak energies.
      spectra_dict (dict): Keys are spectrum labels; values are Spectrum objects.
      methods_to_use (list): List of method names to use, e.g. ["PF", "Sideband"].
      env_bg: Environmental background Spectrum (required for the SideBand method).
      round_counts (bool): If True, round counts to the nearest integer.

    Returns:
      results (dict): Dictionary where each key is a method name and each value is a tuple:
                      (counts_dict, uncertainties_dict) where each of these is a dictionary
                      mapping spectrum labels to NumPy arrays of counts/uncertainties.
    """
    results = {}
    for method in methods_to_use:
        counts_dict = {}
        uncs_dict = {}
        for label, energies in energy_dict.items():
            spec = spectra_dict[label]
            if method.upper() == "PF":
                peak_fitter = pf.PF(source_energies=energies, spectrum=spec)
                counts, uncertainties = peak_fitter.get_counts()
            elif method.lower() == "sideband":
                sideband_object = SideBand.SideBand(
                    spec=spec,
                    env_bg=env_bg,
                    e_peaks=energies,
                    sub_type=0  # adjust if needed
                )
                counts, uncertainties = sideband_object.get_counts(verbose=True)
            elif method.lower() == "interpolation":
                raise NotImplementedError("Interpolation method not implemented yet.")
            else:
                raise ValueError(f"Unknown method: {method}")

            # Convert lists to NumPy arrays.
            counts_arr = np.array(counts, dtype=float)
            uncs_arr = np.array(uncertainties, dtype=float)
            if round_counts:
                counts_arr = np.rint(counts_arr).astype(int)
            counts_dict[label] = counts_arr
            uncs_dict[label] = uncs_arr
        results[method] = (counts_dict, uncs_dict)
    return results


def combine_counts_and_flags(raw_results, sub_results, raw_energy_dict, sub_energy_dict,
                             sigma_threshold=2.0, energy_tol=1.0):
    """
    Combine count results from raw and subtracted energy dictionaries and flag discrepancies.

    Parameters:
      raw_results (dict): Output from get_counts_for_dict for raw energies.
      sub_results (dict): Output from get_counts_for_dict for subtracted energies.
      raw_energy_dict (dict): Keys are spectrum labels; values are lists/arrays of energies from raw peakfinding.
      sub_energy_dict (dict): Keys are spectrum labels; values are lists/arrays of energies from subtracted peakfinding.
      sigma_threshold (float): Threshold in sigma for deciding if counts agree.
      energy_tol (float): Energy tolerance (in keV) for matching peaks between raw and sub lists.

    Returns:
      combined_results (dict): Dictionary keyed by method. Each method maps to a dictionary where keys are spectrum
                               labels and values are lists of dictionaries with combined peak info.
    """
    combined_results = {}

    # Iterate over each method (e.g. "PF", "Sideband")
    for method in raw_results.keys():
        combined_results[method] = {}
        raw_counts_dict, raw_unc_dict = raw_results[method]
        sub_counts_dict, sub_unc_dict = sub_results[method]

        # Process each spectrum label
        for spec_label in raw_counts_dict.keys():
            combined_peaks = []
            raw_energies = np.array(raw_energy_dict[spec_label])
            sub_energies = np.array(sub_energy_dict[spec_label])
            raw_counts = np.array(raw_counts_dict[spec_label])
            raw_unc = np.array(raw_unc_dict[spec_label])
            sub_counts = np.array(sub_counts_dict[spec_label])
            sub_unc = np.array(sub_unc_dict[spec_label])

            # Flags to keep track of which indices are matched
            raw_matched = np.full(len(raw_energies), False, dtype=bool)
            sub_matched = np.full(len(sub_energies), False, dtype=bool)

            # Try to match raw energies to sub energies within tolerance
            for i, energy_r in enumerate(raw_energies):
                # Compute differences with all sub energies
                diffs = np.abs(sub_energies - energy_r)
                if np.any(diffs <= energy_tol):
                    j = int(np.argmin(diffs))
                    raw_matched[i] = True
                    sub_matched[j] = True
                    # Use the average energy as the representative energy
                    avg_energy = (energy_r + sub_energies[j]) / 2.0
                    count_r = raw_counts[i]
                    count_s = sub_counts[j]
                    unc_r = raw_unc[i]
                    unc_s = sub_unc[j]
                    # Compute combined uncertainty (in quadrature)
                    combined_unc = np.sqrt(unc_r**2 + unc_s**2)
                    # Compare counts
                    if np.abs(count_r - count_s) <= sigma_threshold * combined_unc:
                        flag = "Counts agree"
                        # Compute weighted average if both uncertainties > 0; otherwise simple average.
                        if (unc_r > 0) and (unc_s > 0):
                            weight_r = 1.0 / (unc_r**2)
                            weight_s = 1.0 / (unc_s**2)
                            combined_count = (count_r*weight_r + count_s*weight_s) / (weight_r + weight_s)
                        else:
                            combined_count = (count_r + count_s) / 2.0
                    else:
                        flag = "Counts disagree"
                        combined_count = None  # indicate discrepancy
                    combined_peaks.append({
                        "energy": avg_energy,
                        "raw_count": count_r,
                        "raw_unc": unc_r,
                        "sub_count": count_s,
                        "sub_unc": unc_s,
                        "combined_count": combined_count,
                        "combined_unc": combined_unc,
                        "flag": flag,
                        "spectrum": spec_label
                    })
                else:
                    # No matching sub peak found for this raw energy
                    combined_peaks.append({
                        "energy": energy_r,
                        "raw_count": raw_counts[i],
                        "raw_unc": raw_unc[i],
                        "sub_count": None,
                        "sub_unc": None,
                        "combined_count": raw_counts[i],
                        "combined_unc": raw_unc[i],
                        "flag": "Only raw",
                        "spectrum": spec_label
                    })
                    raw_matched[i] = True

            # Now add any sub peaks that did not match any raw peak
            for j, energy_s in enumerate(sub_energies):
                if not sub_matched[j]:
                    combined_peaks.append({
                        "energy": energy_s,
                        "raw_count": None,
                        "raw_unc": None,
                        "sub_count": sub_counts[j],
                        "sub_unc": sub_unc[j],
                        "combined_count": sub_counts[j],
                        "combined_unc": sub_unc[j],
                        "flag": "Only sub",
                        "spectrum": spec_label
                    })
                    sub_matched[j] = True

            # Optionally, you might sort the combined peaks by energy
            combined_peaks.sort(key=lambda d: d["energy"])
            combined_results[method][spec_label] = combined_peaks
    return combined_results


def combined_results_to_df(combined_results, energy_tol=1.0):
    """
    Combine the results from multiple methods (e.g. PF and Sideband) into a single DataFrame.

    For each spectrum, match peaks from different methods by energy (within a tolerance)
    and produce one row per unique peak with columns for each method.

    Parameters:
      combined_results (dict): Dictionary with keys for each method, e.g. "PF", "Sideband".
         Each method maps to a dictionary keyed by spectrum label; each value is a list
         of dictionaries with peak info.
      energy_tol (float): Tolerance in keV to decide if two peaks match.

    Returns:
      DataFrame: One row per unique peak (per spectrum) with columns:
         spectrum, energy,
         pf_raw_count, pf_raw_unc, pf_sub_count, pf_sub_unc, pf_combined_count, pf_combined_unc, pf_flag,
         sideband_raw_count, sideband_raw_unc, sideband_sub_count, sideband_sub_unc, sideband_combined_count, sideband_combined_unc, sideband_flag.
    """
    # We'll build a list of rows.
    rows = []

    # Get the set of all spectrum labels from all methods.
    spectra_labels = set()
    for method_data in combined_results.values():
        spectra_labels.update(method_data.keys())

    for spec in spectra_labels:
        # Get the peaks from each method for this spectrum.
        pf_peaks = combined_results.get("PF", {}).get(spec, [])
        sb_peaks = combined_results.get("Sideband", {}).get(spec, [])

        # Keep track of sideband peaks that have been matched.
        matched_sb_indices = set()

        # First, iterate over PF peaks.
        for pf in pf_peaks:
            pf_energy = pf.get("energy")
            # Look for a matching sideband peak.
            matching_sb = None
            match_index = None
            for i, sb in enumerate(sb_peaks):
                if i in matched_sb_indices:
                    continue
                sb_energy = sb.get("energy")
                if abs(pf_energy - sb_energy) <= energy_tol:
                    matching_sb = sb
                    match_index = i
                    matched_sb_indices.add(i)
                    break
            # Determine the combined energy.
            if matching_sb is not None:
                avg_energy = (pf_energy + matching_sb.get("energy")) / 2.0
            else:
                avg_energy = pf_energy

            row = {
                "spectrum": spec,
                "energy": avg_energy,
                # PF columns:
                "pf_raw_count": pf.get("raw_count"),
                "pf_raw_unc": pf.get("raw_unc"),
                "pf_sub_count": pf.get("sub_count"),
                "pf_sub_unc": pf.get("sub_unc"),
                "pf_combined_count": pf.get("combined_count"),
                "pf_combined_unc": pf.get("combined_unc"),
                "pf_flag": pf.get("flag"),
            }
            if matching_sb is not None:
                row["sideband_raw_count"] = matching_sb.get("raw_count")
                row["sideband_raw_unc"] = matching_sb.get("raw_unc")
                row["sideband_sub_count"] = matching_sb.get("sub_count")
                row["sideband_sub_unc"] = matching_sb.get("sub_unc")
                row["sideband_combined_count"] = matching_sb.get("combined_count")
                row["sideband_combined_unc"] = matching_sb.get("combined_unc")
                row["sideband_flag"] = matching_sb.get("flag")
            else:
                row["sideband_raw_count"] = np.nan
                row["sideband_raw_unc"] = np.nan
                row["sideband_sub_count"] = np.nan
                row["sideband_sub_unc"] = np.nan
                row["sideband_combined_count"] = np.nan
                row["sideband_combined_unc"] = np.nan
                row["sideband_flag"] = "Not present"
            rows.append(row)

        # Next, add any sideband peaks that did not match any PF peak.
        for i, sb in enumerate(sb_peaks):
            if i in matched_sb_indices:
                continue
            row = {
                "spectrum": spec,
                "energy": sb.get("energy"),
                # PF columns: no match.
                "pf_raw_count": np.nan,
                "pf_raw_unc": np.nan,
                "pf_sub_count": np.nan,
                "pf_sub_unc": np.nan,
                "pf_combined_count": np.nan,
                "pf_combined_unc": np.nan,
                "pf_flag": "Not present",
                # Sideband columns:
                "sideband_raw_count": sb.get("raw_count"),
                "sideband_raw_unc": sb.get("raw_unc"),
                "sideband_sub_count": sb.get("sub_count"),
                "sideband_sub_unc": sb.get("sub_unc"),
                "sideband_combined_count": sb.get("combined_count"),
                "sideband_combined_unc": sb.get("combined_unc"),
                "sideband_flag": sb.get("flag"),
            }
            rows.append(row)

    # Create DataFrame.
    df = pd.DataFrame(rows)
    # Sort by spectrum and energy.
    df.sort_values(by=["spectrum", "energy"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def finalize_combined_counts_df(df_combined, method_diff_threshold=0.2, min_SNR=3.0):
    """
    Finalize a combined counts DataFrame by:
      - Selecting final count and uncertainty values per method:
            if flag in ["Counts agree", "Only raw"] use raw values,
            else use subtracted values.
      - Computing per-method SNR and SNR flags.
      - Dropping raw and sub-specific columns.
      - Comparing methods (PF and Sideband) per peak (unique spectrum and energy) to compute
        maximum relative difference and an overall methods flag.
      - Computing overall average SNR and overall uncertainty flag.

    Parameters:
      df_combined (pd.DataFrame): Input wide-format DataFrame with columns:
          spectrum, energy,
          pf_raw_count, pf_raw_unc, pf_sub_count, pf_sub_unc, pf_combined_count, pf_combined_unc, pf_flag,
          sideband_raw_count, sideband_raw_unc, sideband_sub_count, sideband_sub_unc, sideband_combined_count, sideband_combined_unc, sideband_flag
      method_diff_threshold (float): Maximum allowed relative difference between methods (default 0.2)
      min_SNR (float): Minimum acceptable SNR per method (default 3.0)

    Returns:
      final_df (pd.DataFrame): A DataFrame (one row per unique peak) with columns:
         spectrum, energy,
         pf_final_count, pf_final_unc, pf_SNR, pf_SNR_flag,
         sideband_final_count, sideband_final_unc, sideband_SNR, sideband_SNR_flag,
         methods_relative_diff, methods_flag,
         overall_SNR, overall_SNR_flag, overall_uncertainty_flag.
    """
    df = df_combined.copy()
    methods = ["pf", "sideband"]  # our two methods

    # --- Step 1: Select final values per method ---
    # For each method, choose final_count and final_unc: use raw values if flag is "Counts agree" or "Only raw",
    # otherwise use subtracted values.
    for m in methods:
        raw_count_col = f"{m}_raw_count"
        raw_unc_col   = f"{m}_raw_unc"
        sub_count_col = f"{m}_sub_count"
        sub_unc_col   = f"{m}_sub_unc"
        flag_col      = f"{m}_flag"
        final_count_col = f"{m}_final_count"
        final_unc_col   = f"{m}_final_unc"

        df[final_count_col] = np.where(df[flag_col].isin(["Counts agree", "Only raw"]),
                                         df[raw_count_col],
                                         df[sub_count_col])
        df[final_unc_col] = np.where(df[flag_col].isin(["Counts agree", "Only raw"]),
                                       df[raw_unc_col],
                                       df[sub_unc_col])

    # --- Step 2: Compute per-method SNR and SNR flag ---
    for m in methods:
        final_count_col = f"{m}_final_count"
        final_unc_col   = f"{m}_final_unc"
        snr_col         = f"{m}_SNR"
        snr_flag_col    = f"{m}_SNR_flag"
        unc_flag_col    = f"{m}_uncertainty_flag"

        # Compute SNR = final_count / final_unc if final_unc > 0; else NaN.
        df[snr_col] = df[final_count_col] / df[final_unc_col]
        df.loc[df[final_unc_col] <= 0, snr_col] = np.nan
        # SNR flag: if SNR is not null and < min_SNR then "Low SNR", else "OK".
        df[snr_flag_col] = np.where(df[snr_col].notnull() & (df[snr_col] < min_SNR),
                                    "Low SNR", "OK")
        # Uncertainty flag: if final_unc is null or <= 0.
        df[unc_flag_col] = np.where((df[final_unc_col].isnull()) | (df[final_unc_col] <= 0),
                                    "Invalid or 0 uncertainty", "OK")

    # --- Step 3: Drop raw and sub columns ---
    cols_to_drop = []
    for m in methods:
        for suffix in ["_raw_count", "_raw_unc", "_sub_count", "_sub_unc", "_combined_count", "_combined_unc", f"_{m}_flag"]:
            # We also drop the original flag column for the method.
            col = f"{m}{suffix}"
            if col in df.columns:
                cols_to_drop.append(col)
        # Also drop the original flag column (e.g. pf_flag, sideband_flag) if not already included.
        if f"{m}_flag" in df.columns:
            cols_to_drop.append(f"{m}_flag")
    # It might be that some column names differ from the ones we use—so we drop only those that exist.
    df.drop(columns=[col for col in cols_to_drop if col in df.columns], inplace=True)

    # --- Step 4: Now compare methods on a per–peak basis.
    # Here each row corresponds to one unique peak already (with spectrum and energy).
    def compare_methods(row):
        vals = {}
        for m in methods:
            fc = row.get(f"{m}_final_count", np.nan)
            fu = row.get(f"{m}_final_unc", np.nan)
            if pd.notnull(fc) and pd.notnull(fu) and fu > 0:
                vals[m] = fc
        if len(vals) == 0:
            return np.nan, "No valid method"
        elif len(vals) == 1:
            return np.nan, "Single valid method"
        else:
            rel_diffs = []
            keys = list(vals.keys())
            for i in range(len(keys)):
                for j in range(i+1, len(keys)):
                    a = vals[keys[i]]
                    b = vals[keys[j]]
                    mean_val = np.mean([a, b])
                    if mean_val != 0:
                        rel_diffs.append(abs(a - b) / mean_val)
            max_rel_diff = max(rel_diffs) if rel_diffs else np.nan
            overall_flag = "Methods agree" if max_rel_diff <= method_diff_threshold else "Methods disagree"
            return max_rel_diff, overall_flag

    comp = df.apply(lambda row: compare_methods(row), axis=1)
    df["methods_relative_diff"] = comp.apply(lambda tup: tup[0])
    df["methods_flag"] = comp.apply(lambda tup: tup[1])

    # --- Step 5: Compute overall average SNR and overall SNR flag ---
    def overall_SNR(row):
        snrs = []
        for m in methods:
            s = row.get(f"{m}_SNR", np.nan)
            if pd.notnull(s):
                snrs.append(s)
        if len(snrs) == 0:
            return np.nan
        else:
            return np.mean(snrs)
    df["overall_SNR"] = df.apply(overall_SNR, axis=1)
    df["overall_SNR_flag"] = np.where(df["overall_SNR"].notnull() & (df["overall_SNR"] < min_SNR),
                                      "Low SNR", "OK")

    # --- Step 6: Create an overall uncertainty flag if any method has invalid uncertainty.
    def overall_unc_flag(row):
        issues = []
        for m in methods:
            uf = row.get(f"{m}_uncertainty_flag", "")
            if uf != "OK":
                issues.append(f"{m.upper()} {uf}")
        return "; ".join(issues) if issues else ""
    df["overall_uncertainty_flag"] = df.apply(overall_unc_flag, axis=1)

    # --- Step 7: Split the final DataFrame into good and flagged peaks.
    # Define a good peak as one with overall_SNR_flag == "OK", methods_flag == "Methods agree", and no uncertainty issues.
    good_mask = (df["overall_SNR_flag"] == "OK") & (df["methods_flag"] == "Methods agree") & (df["overall_uncertainty_flag"] == "")
    good_df = df[good_mask].copy()
    flagged_df = df[~good_mask].copy()

    # Finally, sort the resulting DataFrames by spectrum and energy.
    good_df.sort_values(by=["spectrum", "energy"], inplace=True)
    flagged_df.sort_values(by=["spectrum", "energy"], inplace=True)

    return good_df, flagged_df

def filter_isotopes_by_detection_ratio(df_combined, ratio_threshold=0.5):
    """
    For each isotope (row) in the combined activities DataFrame, compute a weighted detection ratio,
    defined as the sum of detected branching ratios divided by the sum of expected branching ratios.
    (If no expected values are present or the sum is zero, the ratio is set to NaN.)

    Then, add a new column "DetectionRatio" and return two DataFrames:
      - filtered_df: containing only rows where the detection ratio is greater than or equal to the threshold.
      - df_with_ratio: the original DataFrame with the added "DetectionRatio" column.

    Parameters:
      df_combined (pd.DataFrame): DataFrame with aggregated isotope data.
        It must contain:
          - "BranchingRatios": list of detected branching ratios (floats)
          - "ExpectedBranchingRatios": list of expected branching ratios (floats)
      ratio_threshold (float): The minimum fraction (e.g., 0.5 or 0.7) required.

    Returns:
      filtered_df, df_with_ratio
    """
    import numpy as np

    def compute_ratio(row):
        detected = row.get("BranchingRatios", [])
        expected = row.get("ExpectedBranchingRatios", [])
        # Convert to numpy arrays (make sure they are in the same units)
        detected = np.array(detected, dtype=float) if detected else np.array([])
        expected = np.array(expected, dtype=float) if expected else np.array([])
        if expected.size == 0 or np.sum(expected) == 0:
            return np.nan
        return np.sum(detected) / np.sum(expected)

    df_with_ratio = df_combined.copy()
    df_with_ratio["DetectionRatio"] = df_with_ratio.apply(compute_ratio, axis=1)

    filtered_df = df_with_ratio[df_with_ratio["DetectionRatio"] >= ratio_threshold].reset_index(drop=True)
    return filtered_df, df_with_ratio



# phase1_filtering.py

import pandas as pd
import numpy as np

# Use your threshold variables
LOWER_ENERGY_THRESHOLD = 150
UPPER_ENERGY_THRESHOLD = 2550
LOWER_HALF_LIFE_LIMIT = 50000        # in seconds
UPPER_HALF_LIFE_LIMIT = 1e10
BR_CUTOFF = 10.0                     # in %
DELTA_E = 2.5                        # in keV for peak matching
MIN_SNR = 2.0
methods_to_use = ["PF", "Sideband"]

def merge_isotope_aggregates(normal_agg_df, flagged_agg_df):
    """
    Merge the normal and flagged isotope aggregates into one DataFrame,
    tagging each row with a source flag.
    """
    normal_df = normal_agg_df.copy()
    flagged_df = flagged_agg_df.copy()
    normal_df['Source'] = 'normal'
    flagged_df['Source'] = 'flagged'
    combined = pd.concat([normal_df, flagged_df], ignore_index=True)
    combined.sort_values(by=["Spectrum", "Isotope"], inplace=True)
    combined.reset_index(drop=True, inplace=True)
    return combined

def evaluate_candidate_confidence(candidate_row, primary_br_threshold=50.0, min_support_peaks=2):
    """
    Evaluate a single isotope candidate row for confidence based on:
      - Whether at least one expected gamma has a branching ratio >= primary_br_threshold.
      - The number of detected energies present.

    Returns:
      A tuple (confidence_level, evidence) where confidence_level is "Strong", "Moderate", or "Weak".
    """
    evidence = {}
    detected = candidate_row.get("DetectedEnergies", [])
    expected_br = candidate_row.get("ExpectedBranchingRatios", [])

    # Count how many expected lines have a branching ratio above the threshold.
    strong_lines = [br for br in expected_br if br >= primary_br_threshold]
    evidence["n_strong_expected"] = len(strong_lines)
    evidence["n_detected"] = len(detected)

    if evidence["n_strong_expected"] >= 1 and evidence["n_detected"] >= min_support_peaks:
        confidence = "Strong"
    elif evidence["n_strong_expected"] >= 1 or evidence["n_detected"] >= min_support_peaks:
        confidence = "Moderate"
    else:
        confidence = "Weak"
    return confidence, evidence

def tag_isotope_candidates(merged_df, primary_br_threshold=35.0, min_support_peaks=1):
    """
    Process the combined isotope candidate DataFrame and add a 'Confidence_Level'
    column and an 'Evaluation_Evidence' column with supporting details.
    """
    merged_df = merged_df.copy()
    confidences = []
    evidence_list = []
    for idx, row in merged_df.iterrows():
        conf, evid = evaluate_candidate_confidence(row, primary_br_threshold, min_support_peaks)
        confidences.append(conf)
        evidence_list.append(evid)
    merged_df["Confidence_Level"] = confidences
    merged_df["Evaluation_Evidence"] = evidence_list
    return merged_df

def flag_shared_energy_conflicts(merged_df, shared_energy_tol=DELTA_E):
    """
    Flag candidates sharing a detected energy within shared_energy_tol.
    Adds a column "Shared_Energy_Flag" listing any shared peak energies.
    """
    merged_df = merged_df.copy()
    merged_df["Shared_Energy_Flag"] = ""

    # Process candidates for each Spectrum
    for spec, group in merged_df.groupby("Spectrum"):
        peak_refs = []  # list of (index, energy)
        for idx, row in group.iterrows():
            for e in row.get("DetectedEnergies", []):
                peak_refs.append((idx, e))
        # Compare pairs of peaks
        for i in range(len(peak_refs)):
            idx_i, e_i = peak_refs[i]
            for j in range(i + 1, len(peak_refs)):
                idx_j, e_j = peak_refs[j]
                if abs(e_i - e_j) <= shared_energy_tol:
                    merged_df.at[idx_i, "Shared_Energy_Flag"] += f"{e_i:.1f} keV; "
                    merged_df.at[idx_j, "Shared_Energy_Flag"] += f"{e_j:.1f} keV; "
    return merged_df

def run_phase_1(good_peaks_df, flagged_peaks_df, normal_isotopes_agg, flagged_isotopes_agg):
    """
    Run Phase I processing for isotopalyzer.
    Merge the aggregated isotopes, tag them for confidence and flag shared energy conflicts.

    Returns a DataFrame with added columns:
      - "Source" ("normal" or "flagged")
      - "Confidence_Level" ("Strong", "Moderate", or "Weak")
      - "Evaluation_Evidence" (dict with counts)
      - "Shared_Energy_Flag" (list of shared energies as a string)
    """
    # Merge the aggregated candidate data frames
    merged = merge_isotope_aggregates(normal_isotopes_agg, flagged_isotopes_agg)

    # Here, one might optionally filter out any rows with detected energies outside the energy limits:
    merged = merged[merged["DetectedEnergies"].apply(lambda energies:
                                                      all(LOWER_ENERGY_THRESHOLD <= e <= UPPER_ENERGY_THRESHOLD for e in energies))]

    # Tag candidates with confidence
    merged_tagged = tag_isotope_candidates(merged, primary_br_threshold=BR_CUTOFF*5, min_support_peaks=2)
    # Here, primary_br_threshold is scaled as needed. In our case, using 50.0 (i.e. 50%) might be a good starting point.

    # Flag shared-energy conflicts using DELTA_E as tolerance.
    merged_final = flag_shared_energy_conflicts(merged_tagged, shared_energy_tol=DELTA_E)

    return merged_final


def calculate_activities_from_summary(
    df_summary: pd.DataFrame,
    eff_func,
    spectra_dict: dict
) -> pd.DataFrame:
    """
    For each row in df_summary (must have columns:
       'Spectrum','DetectedEnergies','Counts','Uncertainties',
       'BranchingRatios','ExpectedBranchingRatios'
    ), compute and append:

      • Activities (per energy)
      • ActivityUncertainties (per energy)
      • ActivityMismatch: True if (max−min) > 2×mean(activity_uncertainties)
      • LikelihoodScore = sum(detected BR) / sum(expected BR)
    """
    out_rows = []
    for _, row in df_summary.iterrows():
        spec     = row["Spectrum"]
        energies = row["DetectedEnergies"]
        counts   = row["Counts"]
        uncs     = row["Uncertainties"]
        det_brs  = row["BranchingRatios"]
        exp_brs  = row["ExpectedBranchingRatios"]

        livetime = spectra_dict[spec].livetime
        acts, act_uncs = [], []

        # 1) compute per‑energy activity & uncertainty
        for E, c, u, br in zip(energies, counts, uncs, det_brs):
            br_frac = (br or 0) / 100.0
            eff     = eff_func.get_eff(E)
            eff_err = eff_func.get_eff_error(E)
            if c and u and eff and eff_err is not None and br_frac > 0:
                A      = c / (eff * br_frac * livetime)
                rel_u  = np.sqrt((u/c)**2 + (eff_err/eff)**2)
                Au     = A * rel_u
            else:
                A, Au = None, None
            acts.append(A)
            act_uncs.append(Au)

        # 2) 2‑σ mismatch: span of valid activities > 2×mean valid uncertainties
        valid_acts = [a for a in acts if a is not None]
        valid_uncs = [u for u in act_uncs if u is not None]
        if len(valid_acts) >= 2 and valid_uncs:
            span = max(valid_acts) - min(valid_acts)
            mean_unc = np.mean(valid_uncs)
            mismatch = span > 2 * mean_unc
        else:
            mismatch = False

        # 3) likelihood score
        sum_det = sum(det_brs) if det_brs else 0
        sum_exp = sum(exp_brs) if exp_brs else 0
        likelihood = (sum_det/sum_exp) if sum_exp > 0 else None

        # 4) assemble new row
        new = row.to_dict()
        new.update({
            "Activities":            acts,
            "ActivityUncertainties": act_uncs,
            "ActivityMismatch":      mismatch,
            "LikelihoodScore":       likelihood
        })
        out_rows.append(new)

    return pd.DataFrame(out_rows)

def filter_and_clean_activities(
    activities_df: pd.DataFrame,
    likelihood_threshold: float,
    snr_threshold: float
) -> pd.DataFrame:
    """
    1) Keep only rows with LikelihoodScore >= likelihood_threshold.
    2) Compute SNR = mean(count/unc) and drop rows with SNR < snr_threshold.
    3) Round DetectedEnergies & ExpectedEnergies to 1 dp.
    4) Round other list‐columns to 2 dp.
    5) Add AvgActivity & AvgActivityUncertainty (2 dp).
    6) Round LikelihoodScore & SNR to 2 dp.
    """
    df = activities_df.copy()

    # 1) filter by likelihood
    df = df[df["LikelihoodScore"] >= likelihood_threshold].reset_index(drop=True)

    # helper to round lists
    def _round_list(xs, n):
        return [round(x, n) for x in xs]

    # 2) compute SNR and drop *low*‐SNR rows
    def _compute_snr(counts, uncs):
        vals = [c/u for c,u in zip(counts, uncs) if u and u>0]
        return float(np.mean(vals)) if vals else np.nan

    df["SNR"] = df.apply(lambda r: _compute_snr(r["Counts"], r["Uncertainties"]), axis=1)
    df = df[df["SNR"] >= snr_threshold].reset_index(drop=True)

    # 3) energies → 1 decimal
    for col in ("DetectedEnergies", "ExpectedEnergies"):
        df[col] = df[col].apply(lambda lst: _round_list(lst, 1))

    # 4) other list‐of‐floats → 2 decimals
    for col in (
        "Uncertainties", "BranchingRatios",
        "ExpectedBranchingRatios", "Activities",
        "ActivityUncertainties"
    ):
        df[col] = df[col].apply(lambda lst: _round_list(lst, 2))

    # 5) average activity & its uncertainty
    def _avg(xs):
        vals = [x for x in xs if x is not None]
        return float(np.mean(vals)) if vals else np.nan

    df["AvgActivity"]           = df["Activities"].apply(_avg).round(2)
    df["AvgActivityUncertainty"]= df["ActivityUncertainties"].apply(_avg).round(2)

    # 6) round scalars
    df["LikelihoodScore"] = df["LikelihoodScore"].round(2)
    df["SNR"]             = df["SNR"].round(2)

    return df

import numpy as np
import pandas as pd

def deconvolve_shared_peaks(summary_df, eff_func, spectra_dict):
    """
    For each spectrum in summary_df, build the system
        N_j = sum_i A_i * ε(E_j) * (BR_i_j/100) * t
    where j runs over measured peaks and i over isotopes in that spectrum.
    Solve M A = N in a least‑squares sense and return a DataFrame
    with the “deconvolved” activities A_i for each (Spectrum,Isotope).

    Parameters
    ----------
    summary_df : pd.DataFrame
        Must contain columns
          - 'Spectrum'
          - 'DetectedEnergies' : list of floats
          - 'Counts'            : list of ints or floats
          - 'BranchingRatios'   : list of floats (percent)
    eff_func : object
        has methods get_eff(E) → ε and get_eff_error(E) → σε
    spectra_dict : dict
        spectrum label → Spectrum object with `.livetime`

    Returns
    -------
    pd.DataFrame with columns:
      ['Spectrum','Isotope','DeconvActivity']
    """
    rows = []
    for spec, grp in summary_df.groupby("Spectrum", sort=False):
        # pick one row to read the measured peaks and counts
        meas = grp.iloc[0]
        Es = list(meas["DetectedEnergies"])
        Ns = np.array(meas["Counts"], dtype=float)
        t  = spectra_dict[spec].livetime

        iso_list = list(grp["Isotope"])
        m = len(Es)
        n = len(iso_list)

        # build design matrix M (m x n)
        M = np.zeros((m, n), dtype=float)
        for j, E in enumerate(Es):
            ε   = eff_func.get_eff(E)
            for i, iso in enumerate(iso_list):
                row = grp[grp["Isotope"] == iso].iloc[0]
                # find branching ratio corresponding to E
                try:
                    idx = row["DetectedEnergies"].index(E)
                    br  = row["BranchingRatios"][idx] / 100.0
                except ValueError:
                    br = 0.0
                if ε is not None and ε > 0 and br > 0:
                    M[j, i] = ε * br * t

        # solve M A = N  by least squares
        A, *_ = np.linalg.lstsq(M, Ns, rcond=None)

        # collect
        for iso, a in zip(iso_list, A):
            rows.append({
                "Spectrum": spec,
                "Isotope":  iso,
                "DeconvActivity": a
            })

    return pd.DataFrame(rows)



import plotly.express as px

def plot_activity_trends(
    activities_df,
    spectra_dict,
    sample_masses,
    sample_fish,
    sample_index
):
    """
    activities_df must contain at least:
      - Isotope
      - AvgActivity
      - AvgActivityUncertainty
      - Spectrum
      - LikelihoodScore

    spectra_dict maps spectrum → Spectrum object with `.livetime` in seconds.
    sample_masses, sample_fish, sample_index as described.

    Returns a Plotly Figure.
    """
    activities_df = activities_df.copy()
    activities_df["Spec (t)"] = activities_df["Spectrum"].map(
        lambda s: f"{s} (t={spectra_dict[s].livetime:.0f}s)"
    )

    fig = px.bar(
        activities_df,
        x="Isotope",
        y="AvgActivity",
        error_y="AvgActivityUncertainty",
        color="LikelihoodScore",
        color_continuous_scale="Viridis",
        pattern_shape="Spec (t)",
        pattern_shape_sequence=["", "/", "x"],
        barmode="group",
        category_orders={
            "Spec (t)": sorted(
                activities_df["Spec (t)"].unique(),
                key=lambda t: spectra_dict[t.split(" (")[0]].livetime
            )
        }
    )

    mass = sample_masses[sample_index]
    fish = sample_fish[sample_index]
    fig.update_layout(
        title={
            "text": f"Neutron Activated Isotope Activity in {mass:.1f} g of {fish}",
            "y": 0.96,
            "x": 0.5,
            "xanchor": "center"
        },
        yaxis_type="log",
        yaxis_title="Average Activity (Bq)",
        legend_title="Spectrum (livetime)",
        margin=dict(t=100, b=60, l=80, r=200)
    )

    fig.update_coloraxes(
        colorbar=dict(
            thickness=30,
            lenmode="fraction", len=0.6,
            title=dict(
                text="Likelihood = ∑(BR's det) / ∑(BR's exp)",
                side="bottom"
            ),
            tickfont=dict(size=10)
        )
    )

    return fig


def deconvolve_shared_peaks(df, eff_func, spectra_dict):
    """
    For each (spectrum, energy) group in df, subtract off the counts
    explained by 'anchored' isotopes (those with >1 detected energy)
    and then allocate the remainder to the 'unanchored' ones (len==1),
    splitting among them if needed.  Returns a copy of df with two new
    columns:
      - DeconvActivities: list of A_j for each DetectedEnergies
      - DeconvUncertainties: list of σ(A_j)
    """
    out = df.copy().reset_index(drop=True)
    # prepare empty lists
    out["DeconvActivities"]    = [[] for _ in range(len(out))]
    out["DeconvUncertainties"] = [[] for _ in range(len(out))]

    # helper to append to our lists
    def _append(idx, a, ua):
        out.at[idx, "DeconvActivities"].append(a)
        out.at[idx, "DeconvUncertainties"].append(ua)

    # loop over spectra
    for spec, sub in out.groupby("Spectrum", sort=False):
        t = spectra_dict[spec].livetime

        # build a map: (energy) → all row‐indices that see it
        energy_map = {}
        for idx, row in sub.iterrows():
            for E in row["DetectedEnergies"]:
                energy_map.setdefault(E, []).append(idx)

        # for each energy in this spectrum
        for E, idx_list in energy_map.items():
            # take counts & σ from *any* one row (they should be the same)
            first = out.loc[idx_list[0]]
            pos   = first["DetectedEnergies"].index(E)
            N_tot = first["Counts"][pos]
            σN_tot= first["Uncertainties"][pos]

            # split into anchored vs unanchored
            anchored   = [i for i in idx_list if len(out.loc[i,"DetectedEnergies"])>1]
            unanchored = [i for i in idx_list if len(out.loc[i,"DetectedEnergies"])==1]

            # 1) subtract anchored contributions
            N_anch_sum = 0.0
            var_anch    = 0.0
            for i in anchored:
                r     = out.loc[i]
                j     = r["DetectedEnergies"].index(E)
                br    = r["BranchingRatios"][j] / 100.0
                A     = r["AvgActivity"]
                σA    = r["AvgActivityUncertainty"]
                ε     = eff_func.get_eff(E)
                Ni    = A * ε * br * t
                σNi   = σA * ε * br * t
                N_anch_sum += Ni
                var_anch    += σNi**2
                # anchored stay at their original AvgActivity
                _append(i, A, σA)

            # 2) what's left?
            N_rem    = N_tot - N_anch_sum
            var_rem  = σN_tot**2 + var_anch
            σN_rem   = np.sqrt(var_rem) if var_rem>0 else 0.0

            # 3) allocate to unanchored
            if unanchored:
                # sum of their branching‐fractions
                sum_br = sum(
                    out.loc[i,"BranchingRatios"][out.loc[i,"DetectedEnergies"].index(E)]/100.0
                    for i in unanchored
                )
                for i in unanchored:
                    r  = out.loc[i]
                    j  = r["DetectedEnergies"].index(E)
                    br = r["BranchingRatios"][j] / 100.0
                    ε  = eff_func.get_eff(E)

                    if len(unanchored)==1:
                        A_j   = N_rem / (ε * br * t)
                        σA_j  = σN_rem / (ε * br * t)
                    else:
                        # split by branching ratio weights
                        A_j  = N_rem / (ε * sum_br * t)
                        σA_j = σN_rem / (ε * sum_br * t)

                    _append(i, A_j, σA_j)

    return out


import plotly.express as px

def plot_deconv_vs_avg(
    df,
    spectra_dict,
    sample_masses,
    sample_fish,
    sample_index
):
    """
    Compares average vs deconvolved activities.

    df must contain at least:
      - 'Spectrum'
      - 'AvgActivity', 'AvgActivityUncertainty'
      - 'DeconvActivities', 'DeconvUncertainties'
      - 'LikelihoodScore'

    spectra_dict maps spectrum → Spectrum object (with .livetime in seconds).
    sample_masses, sample_fish, sample_index as before.

    Returns a Plotly Figure.
    """
    df = df.copy()
    # build legend helper
    df["Spec (t)"] = df["Spectrum"].map(
        lambda s: f"{s} (t={spectra_dict[s].livetime:.0f}s)"
    )

    fig = px.scatter(
        df,
        x="AvgActivity",
        y="DeconvActivities",            # plural
        error_x="AvgActivityUncertainty",
        error_y="DeconvUncertainties",    # plural
        color="LikelihoodScore",
        color_continuous_scale="Viridis",
        symbol="Spec (t)",
        symbol_sequence=["circle", "square", "diamond", "cross"],
        category_orders={
            "Spec (t)": sorted(
                df["Spec (t)"].unique(),
                key=lambda t: spectra_dict[t.split(" (")[0]].livetime
            )
        }
    )

    # title with sample info
    mass = sample_masses[sample_index]
    fish = sample_fish[sample_index]
    fig.update_layout(
        title={
            "text": f"Neutron Activated Isotope Activity in {mass:.1f} g of {fish}",
            "y": 0.96, "x": 0.5, "xanchor": "center"
        },
        xaxis_title="Average Activity (Bq)",
        yaxis_title="Deconvolved Activity (Bq)",
        yaxis_type="log",
        legend_title="Spectrum (livetime)",
        margin=dict(t=100, b=60, l=80, r=200)
    )

    # tweak colorbar for likelihood
    fig.update_coloraxes(
        colorbar=dict(
            thickness=30,
            lenmode="fraction", len=0.6,
            title=dict(
                text="Likelihood = ∑(det BR) / ∑(exp BR)",
                side="bottom"
            ),
            tickfont=dict(size=10)
        )
    )

    return fig
