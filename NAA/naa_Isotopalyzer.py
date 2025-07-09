######################################
# naa_isotopalyzer.py
######################################
import sys
sys.path.append("..")
sys.path.append(".")
import numpy as np
import pandas as pd
import time
import logging
import analysis_methods as am
import PF as pf
import SideBand
from becquerel.tools import nndc
from becquerel.tools.nndc import fetch_decay_radiation
from scipy.optimize import lsq_linear
import plotly.express as px
from naa_Isotopic_Abundance import natural_isotope_dict
from naa_background import background_iso
from pyteomics.mass import nist_mass
from scipy.stats import chi2
import re
import os
from carsus.io.nuclear import NNDCReader
from carsus.io.nuclear.nndc import DECAY_DATA_SOURCE_DIR
import warnings
warnings.filterwarnings(
    "ignore",
    message="Failed to clone the repository",
    category=UserWarning,
    module="carsus.io.nuclear.nndc"
)


# if the on-disk CSV dump is already present, don’t try to re-clone it
_has_local = os.path.isdir(DECAY_DATA_SOURCE_DIR)

try:
    _nndc_reader = NNDCReader(remote=not _has_local)
    _decay_df     = _nndc_reader.decay_data
    print(f"🚀 carsus in — total rows: {len(_decay_df)} (local={_has_local})")
except Exception as e:
    _decay_df = None
    print("⚠️ carsus not available:", e)


logger = logging.getLogger(__name__)
# Global cache for NNDC queries
nndc_cache = {}

def _extract_nominal_float(val):
    try:
        s = str(val).replace('(', '').replace(')', '').replace('+/-', '±')
        if '±' in s:
            s = s.split('±')[0].strip()
        return float(s)
    except:
        return np.nan

# reference energies in keV (now including Annihilation)
REFERENCE_PEAKS = {
    'Annihilation': 511.0,
    'Cs-137':      661.7,
    'Na-24':      1368.6,
    'K-40':       1460.8,
#    'Na-24':      2754.0,
}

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
      - matching_dict: peaks that are matched (taken from the raw peaks

    Args:
        raw_energies_dict (dict): Keys are spectrum labels; values are lists/arrays of raw peak energies.
        sub_energies_dict (dict): Same structure for background-subtracted energies.
        tolerance (float): Tolerance (in keV) for matching peaks.

    Returns:
        flagged_dict (dict): For each spectrum label, list of peaks flagged.
        matching_dict (dict): For each spectrum label, list of matched peaks.
    """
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


def safe_fetch_decay_radiation(e_range, t_range, i_range, *args, **kwargs):
    if _decay_df is not None:
        e0, e1 = e_range
        t0, t1 = t_range
        i0      = i_range[0]
        i1      = np.inf if i_range[1] is None else i_range[1]

        df = _decay_df.copy()
        # first, filter on energy & intensity & gamma‐only:
        df = df[(df["Rad Energy"] >= e0) & (df["Rad Energy"] <= e1)]
        df = df[(df["Rad Intensity"] >= i0) & (df["Rad Intensity"] <= i1)]
        df = df[df["Radiation"].str.lower() == "g"]

        # now split metastables from ground‐state entries:
        #   Metastable column is True/False in Carsus
        df_meta    = df[df["Metastable"] == True]
        df_ground  = df[df["Metastable"] == False]

        # *only* apply the T1/2 cut to the ground‐state rows
        df_ground  = df_ground[
            (df_ground["T1/2 (sec)"] >= t0) &
            (df_ground["T1/2 (sec)"] <= t1)
        ]

        # recombine — all metastables + only those ground states in your half-life window
        result = pd.concat([df_meta, df_ground], ignore_index=True)
        return result


    # --- web path (fallback) ---
    key = (tuple(e_range), t_range, i_range)
    if key in nndc_cache:
        return nndc_cache[key]

    for attempt in range(1, 4):
        try:
            df = fetch_decay_radiation(
                e_range=e_range,
                t_range=t_range,
                i_range=i_range
            )
            # ensure Metastable column is present
            if 'Metastable' not in df.columns:
                df['Metastable'] = False
            nndc_cache[key] = df
            return df
        except Exception as e:
            wait = 2 * attempt
            logger.warning(f"NNDC web fetch failed (#{attempt}): {e}; sleeping {wait}s")
            time.sleep(wait)

    logger.error(f"NNDC web fetch ultimately failed for {e_range}")
    return pd.DataFrame(columns=["Element","A","Rad Energy","Rad Intensity","T1/2 (sec)","Radiation","Metastable"])  # empty but consistent


def map_energies_with_escape_flags_dict(
    matched_dict, delta_e,
    hl_cutoff, hl_upper_limit,
    br_cutoff, energy_range=None
):
    """
    For each spectrum in matched_dict, flag escape candidates and
    look up matching gamma lines; append 'm' to metastable names.
    """
    result_dict = {}
    for label, energies in matched_dict.items():
        # 1) apply energy window if requested
        if energy_range is not None:
            emin, emax = energy_range
            energies = [e for e in energies if emin <= e <= emax]
        energies = sorted(energies)

        output_list = []
        for E in energies:
            # skip annihilation
            if np.isclose(E, 511.0, atol=delta_e):
                continue

            # escape flags
            is_single_escape = any(
                np.isclose(G - E, 511.0, atol=delta_e) for G in energies if G > E
            )
            is_double_escape = any(
                np.isclose(G - E, 1022.0, atol=delta_e) for G in energies if G > E
            )

            # fetch decay data around this peak
            iso_data = safe_fetch_decay_radiation(
                e_range=(E - delta_e, E + delta_e),
                t_range=(hl_cutoff, hl_upper_limit),
                i_range=(br_cutoff, None),
            )

            if iso_data.empty:
                # no match
                output_list.append({
                    "Energy (keV)": E,
                    "IsSingleEscapeCandidate": is_single_escape,
                    "IsDoubleEscapeCandidate": is_double_escape,
                    "Isotope": "NoMatchFound",
                    "Metastable": False,
                    "Branching Ratio (%)": None,
                    "Half-Life (s)": None,
                })
            else:
                # one or more matches
                for _, row in iso_data.iterrows():
                    symbol = row["Element"]
                    A      = int(row["A"])
                    # detect metastable flag (Carsus will have a column "Metastable", NNDC fallback will default to False)
                    metastable = bool(row.get("Metastable", False))

                    # build isotope name
                    iso_name = f"{symbol}{A}"
                    if metastable:
                        iso_name += "m"

                    # pick branching ratio
                    br = row.get("Radiation Intensity (%)",
                                 row.get("Rad Intensity", np.nan))
                    if isinstance(br, str):
                        br = float(br)
                    # pick half-life
                    hl = row.get("T1/2 (s)",
                                 row.get("T1/2 (sec)",
                                         row.get("Parent Half-Life (s)", np.nan)))
                    if isinstance(hl, str):
                        hl = float(hl)

                    output_list.append({
                        "Energy (keV)": E,
                        "IsSingleEscapeCandidate": is_single_escape,
                        "IsDoubleEscapeCandidate": is_double_escape,
                        "Isotope": iso_name,
                        "Metastable": metastable,
                        "Branching Ratio (%)": br,
                        "Half-Life (s)": hl,
                    })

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

def annotate_counts(isotopes_df, combined_counts, calibrated_dict, method='PF'):
    """
    Add measured counts and uncertainties to the isotope‐candidate DataFrame.

    Parameters
    ----------
    isotopes_df : pandas.DataFrame
        Must have columns 'Spectrum' and 'Energy (keV)'.
    combined_counts : dict
        As returned by get_counts_for_dict(), e.g.
        { 'PF': (counts_dict, uncs_dict), ... }
    calibrated_dict : dict
        spectrum -> list of calibrated peak energies (floats).
    method : str, optional
        Which method to pull counts from (default 'PF').

    Returns
    -------
    pandas.DataFrame
        A new DataFrame with added 'Counts' and 'Uncertainty' columns.
    """

    counts_dict, uncs_dict = combined_counts[method]

    def find_peak_index(spec, E):
        arr = np.array(calibrated_dict[spec])
        return int(np.argmin(np.abs(arr - E)))

    # Copy so we don’t modify in place
    df = isotopes_df.copy()

    # Lookup functions
    def _get_count(row):
        i = find_peak_index(row.Spectrum, row['Energy (keV)'])
        return counts_dict[row.Spectrum][i]

    def _get_unc(row):
        i = find_peak_index(row.Spectrum, row['Energy (keV)'])
        return uncs_dict[row.Spectrum][i]

    # Annotate
    df['Counts']      = df.apply(_get_count, axis=1)
    df['Uncertainty'] = df.apply(_get_unc,   axis=1)

    # drop any rows with negative uncertainty
    df = df[df['Uncertainty'] >= 0]

    return df


def fetch_expected_lines(iso, hl, br_cutoff, energy_range, half_life_tol):
    """
    Return (energies, intensities) for iso (e.g. "Cs137" or "Cs137m"), matching
    on half-life and br_cutoff, first via Carsus (_decay_df), then falling back
    to NNDC via safe_fetch_decay_radiation.
    """
    low, high = energy_range
    tol511 = 2.0

    ener, inten = [], []

    # parse element, mass number, metastable flag
    m = re.match(r"^([A-Za-z]+)-?(\d+)(m?)$", iso)
    if not m:
        # if it doesn't match, bail out
        return [], []
    Z, A_str, m_flag = m.groups()
    A = int(A_str)
    want_isomer = (m_flag == "m")

    # 1) Carsus path (if available)
    if "_decay_df" in globals() and _decay_df is not None:
        key = f"{Z}{A}"
        try:
            df_iso = _decay_df.loc[key]
            if isinstance(df_iso, pd.Series):
                df_iso = df_iso.to_frame().T

            # choose only ground or only metastable rows
            df_iso = df_iso[df_iso["Metastable"] == want_isomer]

            # filter by half-life if given
            if hl is not None:
                df_iso = df_iso[
                    ((df_iso["T1/2 (sec)"] - hl).abs() / hl) <= half_life_tol
                ]

            # select only gamma rays above the br_cutoff
            df_iso = df_iso[df_iso["Radiation"].str.lower() == "g"]
            df_iso = df_iso[df_iso["Rad Intensity"] >= br_cutoff]

            # apply energy window & skip annihilation
            if low is not None and high is not None:
                mask = df_iso["Rad Energy"].between(low, high)
                mask &= (df_iso["Rad Energy"] - 511).abs() > tol511
                df_iso = df_iso[mask]

            ener  = df_iso["Rad Energy"].tolist()
            inten = df_iso["Rad Intensity"].tolist()
        except KeyError:
            pass

    # 2) NNDC fallback if nothing from Carsus
    if not ener:
        emin, emax = (low or 0), (high or 1e5)
        try:
            all_df = safe_fetch_decay_radiation(
                e_range=(emin, emax),
                t_range=(0, 1e12),
                i_range=(0, None)
            )
        except Exception:
            all_df = pd.DataFrame()

        if not all_df.empty:
            # pick only this element & A & gamma radiation
            df_n = all_df.query(
                "Element == @Z and A == @A and Radiation == 'G'"
            ).copy()

            # filter by half-life if given
            if hl is not None:
                hl_col = next(
                    (c for c in df_n.columns if re.search(r"(T1/2|Half[- ]Life)", c)),
                    None
                )
                if hl_col:
                    df_n = df_n[
                        df_n[hl_col].notnull() &
                        ((df_n[hl_col] - hl).abs() / hl <= half_life_tol)
                    ]

            # now filter on the isomeric state
            # NNDC puts a column "m" = '' or 'm', and "M" = 0,1,2...
            if want_isomer:
                df_n = df_n[df_n["m"] == "m"]
            else:
                df_n = df_n[df_n["M"] == 0]

            # find the intensity & energy column names dynamically
            br_col = next((c for c in df_n.columns if "Intensity" in c), None)
            en_col = next((c for c in df_n.columns if "Energy"   in c), None)

            if br_col and en_col:
                df_n = df_n[df_n[br_col] >= br_cutoff]
                df_n = df_n[df_n[en_col].between(emin, emax)]
                df_n = df_n[(df_n[en_col] - 511).abs() > tol511]

                ener  = df_n[en_col].tolist()
                inten = df_n[br_col].tolist()

    return ener, inten


def group_isotopes_and_attach_expected_lines(
    isotopes_df, br_cutoff, group_only_known=True,
    energy_range=None, half_life_tol=0.1
):
    """
    1) (optional) drop NoMatchFound rows
    2) cluster by similar half-life within each Spectrum/Isotope
    3) aggregate detected energies, counts, etc.
    4) call fetch_expected_lines() for each cluster
    5) return DataFrame with ExpectedEnergies & ExpectedBranchingRatios attached
    """
    df = (
        isotopes_df.query("Isotope != 'NoMatchFound'")
        if group_only_known
        else isotopes_df.copy()
    )
    if df.empty:
        return pd.DataFrame(columns=[
            "Spectrum","Isotope","DetectedEnergies","Counts","Uncertainties",
            "BranchingRatios","HalfLife","ExpectedEnergies","ExpectedBranchingRatios"
        ])

    def cluster_by_hl(subdf):
        valid   = subdf.dropna(subset=["Half-Life (s)"]) \
                       .sort_values("Half-Life (s)")
        missing = subdf[subdf["Half-Life (s)"].isna()]
        clusters, buf = [], []
        if not valid.empty:
            ref = valid.iloc[0]["Half-Life (s)"]
            buf = [valid.iloc[0]]
            for _, r in valid.iloc[1:].iterrows():
                hl = r["Half-Life (s)"]
                if abs(hl - ref)/ref <= half_life_tol:
                    buf.append(r)
                else:
                    clusters.append(pd.DataFrame(buf))
                    buf = [r]; ref = hl
            clusters.append(pd.DataFrame(buf))
        if not missing.empty:
            clusters.append(missing)
        return clusters

    agg_rows = []
    for (spec, iso), grp in df.groupby(["Spectrum","Isotope"], sort=False):
        for cl in cluster_by_hl(grp):
            # pull out the raw lists
            E_list   = cl["Energy (keV)"].tolist()
            C_list   = cl["Counts"].tolist()
            U_list   = cl["Uncertainty"].tolist()
            BR_list  = cl["Branching Ratio (%)"].tolist()

            # dedupe by energy, keeping first occurrence of each
            seen = {}
            for E, C, U, BR in zip(E_list, C_list, U_list, BR_list):
                if E not in seen:
                    seen[E] = (C, U, BR)

            # unpack back into parallel lists (in insertion order)
            det_E       = list(seen.keys())
            det_counts  = [v[0] for v in seen.values()]
            det_unc     = [v[1] for v in seen.values()]
            det_brs     = [v[2] for v in seen.values()]

            agg_rows.append({
                "Spectrum":         spec,
                "Isotope":          iso,
                "DetectedEnergies": det_E,
                "Counts":           det_counts,
                "Uncertainties":    det_unc,
                "BranchingRatios":  det_brs,
                "HalfLife": (
                    cl["Half-Life (s)"].dropna().iloc[0]
                    if cl["Half-Life (s)"].dropna().any()
                    else None
                )
            })
    df_agg = pd.DataFrame(agg_rows)

    # attach expected lines
    final_rows = []
    for _, row in df_agg.iterrows():
        es, br = fetch_expected_lines(
            iso            = row["Isotope"],
            hl             = row["HalfLife"],
            br_cutoff      = br_cutoff,
            energy_range   = energy_range or (None, None),
            half_life_tol  = half_life_tol
        )
        final_rows.append({
            **row.to_dict(),
            "ExpectedEnergies":        es,
            "ExpectedBranchingRatios": br
        })

    return pd.DataFrame(final_rows)


# ─── helper functions ────────────────────────────────────────────────────────

def _parse_iso(iso_name: str):
    """Parse names like 'Cs-137', 'Cs137', 'Tc99m' → (element, mass, is_meta)."""
    s = iso_name.strip().replace('_', '').replace(' ', '')
    is_meta = s.endswith('m')
    if is_meta:
        s = s[:-1]
    m = re.match(r'^([A-Za-z]+)(\d+)$', s)
    if not m:
        return None, None, False
    elt, mass = m.groups()
    return elt.capitalize(), int(mass), is_meta


def get_natural_abundance(iso_name: str) -> float:
    elt, mass, _ = _parse_iso(iso_name)
    if elt is None:
        return 0.0
    entry = nist_mass.get((elt, mass)) or nist_mass.get(elt, {}).get(mass)
    if entry is None:
        return 0.0
    if isinstance(entry, dict):
        return float(entry.get('abundance', 0.0))
    if isinstance(entry, (tuple, list)) and len(entry) > 1:
        return float(entry[1])
    return 0.0


def get_neutron_parent(iso_name: str) -> str | None:
    elt, mass, _ = _parse_iso(iso_name)
    if elt is None or mass <= 1:
        return None
    return f"{elt}{mass-1}"


def calculate_activities_from_summary(
    df_summary: pd.DataFrame,
    eff_func,
    spectra_dict: dict
) -> pd.DataFrame:
    out_rows = []
    for _, row in df_summary.iterrows():
        spec     = row['Spectrum']
        isotope  = row['Isotope']
        energies = row['DetectedEnergies']
        counts   = row['Counts']
        uncs     = row['Uncertainties']
        det_brs  = row['BranchingRatios']
        exp_brs  = row['ExpectedBranchingRatios']
        livetime = spectra_dict[spec].livetime

        acts, act_uncs = [], []
        for E, c, u, br in zip(energies, counts, uncs, det_brs):
            br_frac = (br or 0) / 100.0
            eff     = eff_func.get_eff(E)
            eff_err = eff_func.get_eff_error(E)
            if c is not None and u is not None and eff and eff_err is not None and br_frac > 0:
                A     = c / (eff * br_frac * livetime)
                rel_u = np.sqrt((u/abs(c) if c!=0 else 0)**2 + (eff_err/eff)**2)
                Au    = abs(A) * rel_u
            else:
                A, Au = None, None
            acts.append(A)
            act_uncs.append(Au)

        valid_acts = [a for a in acts if a is not None]
        valid_uncs = [u for u in act_uncs if u is not None]
        avgA    = float(np.mean(valid_acts)) if valid_acts else np.nan
        avg_unc = float(np.mean(valid_uncs)) if valid_uncs else np.nan

        mismatches = [E for E, A, Au in zip(energies, acts, act_uncs)
                      if A is not None and Au is not None and abs(A - avgA) > 2 * avg_unc]

        sum_det = sum(det_brs) if det_brs else 0
        sum_exp = sum(exp_brs) if exp_brs else 0
        br_score = min(sum_det / sum_exp, 1.0) if sum_exp > 0 else None

        nat_ab    = get_natural_abundance(isotope)
        parent    = get_neutron_parent(isotope)
        parent_ab = get_natural_abundance(parent) if parent else 0.0
        is_bg     = (nat_ab > 0) or background_iso(isotope)

        new = row.to_dict()
        new.update({
            'Activities':             acts,
            'ActivityUncertainties':  act_uncs,
            'AvgActivity':            round(avgA, 2),
            'AvgActivityUncertainty': round(avg_unc, 2),
            'MismatchedEnergies':     mismatches,
            'BRMatchScore':           br_score,
            'is_background':          bool(is_bg),
            'NatAbundance':           round(nat_ab, 4),
            'NeutronParent':          parent,
            'NeutronParentAbun':      round(parent_ab, 4)
        })
        out_rows.append(new)
    return pd.DataFrame(out_rows)

def filter_and_clean_activities(
    activities_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Clean up and compute ConfidenceScore with:
      1) general missing-high-BR penalty
      2) normalized metastable boost/penalty
    """
    df = activities_df.copy()
    def _round_list(xs, n): return [round(x, n) for x in xs]

    # 1 dp for energies, 2 dp for everything else
    for col in ('DetectedEnergies', 'ExpectedEnergies'):
        df[col] = df[col].apply(lambda lst: _round_list(lst, 1))
    for col in ('Uncertainties','BranchingRatios','ExpectedBranchingRatios',
                'Activities','ActivityUncertainties'):
        df[col] = df[col].apply(lambda lst: _round_list(lst, 2))

    # build (Spectrum, Isotope)→row lookup for ground-state finds
    lookup = {(row.Spectrum, row.Isotope): row for _, row in df.iterrows()}

    def _compute_confidence(r):
        # --- base factors ---
        det_ratio   = len(r['DetectedEnergies']) / len(r['ExpectedBranchingRatios']) if r['ExpectedBranchingRatios'] else 0
        consistency = 1 - len(r['MismatchedEnergies']) / len(r['DetectedEnergies']) if r['DetectedEnergies'] else 0
        rel_unc     = (r['AvgActivityUncertainty'] / r['AvgActivity']) if r['AvgActivity'] else 0
        uncertainty = max(0, 1 - rel_unc)
        plaus_score = 1.0 if r.get('plausibility','included')=='included' else 0.5
        nat_score   = 1.0 if r.get('NatAbundance',0) > 0 else 0.0
        parent_score= 1.0 if r.get('NeutronParentAbun',0) > 0 else 0.0
        br_score    = r.get('BRMatchScore',0) or 0

        base_score = (
            0.2 * det_ratio +
            0.2 * consistency +
            0.15 * uncertainty +
            0.2 * br_score +
            0.1 * plaus_score +
            0.075 * nat_score +
            0.075 * parent_score
        )

        # --- general missing-high-BR penalty ---
        exp_e, exp_br = r['ExpectedEnergies'], r['ExpectedBranchingRatios']
        det_e = r['DetectedEnergies']
        miss_br = sum(
            br for E,br in zip(exp_e, exp_br)
            if all(abs(E - d) > 0.1 for d in det_e)
        )
        total_br = sum(exp_br) or 1
        penalty = miss_br / total_br
        penalty_weight = 0.1
        score = base_score * (1 - penalty_weight * penalty)

        # --- metastable normalized adjustment ---
        elt, mass, is_meta = _parse_iso(r['Isotope'])
        if is_meta:
            ground_key = (r['Spectrum'], f"{elt}{mass}")
            if ground_key in lookup:
                gr = lookup[ground_key]
                # detection ratio of ground state
                g_det = len(gr['DetectedEnergies']) / len(gr['ExpectedBranchingRatios']) if gr['ExpectedBranchingRatios'] else 0
                # penalty fraction of missing ground lines
                exp_e_g, exp_br_g = gr['ExpectedEnergies'], gr['ExpectedBranchingRatios']
                det_e_g = gr['DetectedEnergies']
                miss_br_g = sum(
                    br for E,br in zip(exp_e_g, exp_br_g)
                    if all(abs(E - d) > 0.1 for d in det_e_g)
                )
                total_br_g = sum(exp_br_g) or 1
                penalty_g = miss_br_g / total_br_g

                # normalize into ±1 range and apply multiplicative tweak
                meta_factor = g_det - penalty_g
                meta_weight = 0.1
                score = score * (1 + meta_weight * meta_factor)

        return round(max(score, 0), 2)

    df['ConfidenceScore'] = df.apply(_compute_confidence, axis=1)
    return df

def filter_by_confidence(df: pd.DataFrame, min_confidence: float = 0.5) -> pd.DataFrame:
    """
    Return a copy of `df` keeping only rows whose ConfidenceScore ≥ min_confidence.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing a 'ConfidenceScore' column.
    min_confidence : float
        Threshold between 0.0 and 1.0. Rows with a lower score are dropped.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with index reset.
    """
    mask = df['ConfidenceScore'] >= min_confidence
    return df.loc[mask].reset_index(drop=True)


def drop_metastables_without_ground(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove any metastable rows (Isotope ending in 'm') for which the corresponding
    ground-state isotope (same elt+mass, no 'm') does NOT appear in the same Spectrum.
    """
    # build a lookup of what's present
    present = set(zip(df['Spectrum'], df['Isotope']))

    def _keep(row):
        elt, mass, is_meta = _parse_iso(row['Isotope'])
        # always keep ground/non-meta
        if not is_meta:
            return True
        # only keep if ground state is present in same spectrum
        ground = f"{elt}{mass}"
        return (row['Spectrum'], ground) in present

    mask = df.apply(_keep, axis=1)
    return df.loc[mask].reset_index(drop=True)

def branching_consistency_test(
    row,
    alpha: float = 0.05,
    delta_e: float = 1.0        # keV matching tolerance
) -> dict:
    """
    χ² test on BR‐normalized activities,
    with one‐line leave‐out grace.
    Returns dict(chi2, ndof, pvalue, consistent).
    """
    # 1) pull arrays
    try:
        acts  = np.array(row["Activities"],            float)
        errs  = np.array(row["ActivityUncertainties"], float)
        detE  = np.array(row["DetectedEnergies"],      float)
        expE  = np.array(row["ExpectedEnergies"],      float)
        expBR = np.array(row["ExpectedBranchingRatios"], float)
    except Exception:
        return dict(chi2=np.nan, ndof=0, pvalue=1.0, consistent=False)

    # need at least one detected line
    if detE.size < 1:
        return dict(chi2=np.nan, ndof=0, pvalue=1.0, consistent=False)

    # 2) match each detected line to nearest expected within delta_e
    matched = []
    for d in detE:
        idxs = np.where(np.abs(expE - d) <= delta_e)[0]
        if idxs.size:
            best = idxs[np.argmin(np.abs(expE[idxs] - d))]
            matched.append(expBR[best])
    matched = np.array(matched, float)
    if matched.size < 1:
        return dict(chi2=np.nan, ndof=0, pvalue=1.0, consistent=False)

    # 3) if only one line, auto‐pass
    N = matched.size
    if N < 2:
        return dict(chi2=0.0, ndof=0, pvalue=1.0, consistent=True)

    # 4) compute χ² on activities normalized by BR fraction
    frac   = matched / 100.0
    v      = acts[:N] / frac
    sv     = errs[:N] / frac
    w      = 1.0 / sv**2
    vbar   = (v * w).sum() / w.sum()
    chi2_v = ((v - vbar)**2 * w).sum()
    ndof   = N - 1
    pval   = chi2.sf(chi2_v, ndof)
    consistent = (pval > alpha)

    # 5) one‐line leave‐out grace
    if not consistent and N >= 3:
        for j in range(N):
            v_j    = np.delete(v,  j)
            sv_j   = np.delete(sv, j)
            w_j    = 1.0 / sv_j**2
            vbar_j = (v_j * w_j).sum() / w_j.sum()
            chi2_j = ((v_j - vbar_j)**2 * w_j).sum()
            pval_j = chi2.sf(chi2_j, N - 2)
            if pval_j > alpha:
                chi2_v, ndof, pval, consistent = chi2_j, N - 2, pval_j, True
                break

    return {
        "chi2":       float(chi2_v),
        "ndof":       int(ndof),
        "pvalue":     float(pval),
        "consistent": bool(consistent)
    }


def apply_chi2_filters(df, min_ndof=0, min_pvalue=0.01, redchi2_range=(0.0,5.0)):
    df2 = df[df['consistent']]
    df2 = df2[df2['ndof'] >= min_ndof]
    df2 = df2[df2['pvalue'] >= min_pvalue]

    redchi2 = df2['chi2'] / df2['ndof'].replace(0, np.nan)
    lo, hi = redchi2_range

    # keep rows with finite redchi2 in range OR ndof==0
    mask = ((redchi2 >= lo) & (redchi2 <= hi)) | (df2['ndof'] == 0)
    df2 = df2[mask]

    return df2.reset_index(drop=True)


def resolve_shared_peaks(
    df: pd.DataFrame,
    spectra_dict: dict,
    tol: float = 0.5
) -> pd.DataFrame:
    """
    For each overlapping energy, solve A*x = b for included isotopes.
    Backgrounds get fixed first, then included, then flagged.
    Adds df['DeconvActivity'] per isotope.
    """
    df['DeconvActivity'] = 0.0
    # group by spectrum
    for spec, sub in df.groupby('Spectrum'):
        livetime = spectra_dict[spec].livetime
        # collect all unique peak energies
        energies = set(e for lst in sub['DetectedEnergies'] for e in lst)
        for E in energies:
            # find candidates at this energy
            cand = sub[sub['DetectedEnergies'].apply(
                lambda lst: any(abs(e - E) <= tol for e in lst)
            )]
            # priority: background, included, flagged_synthetic
            order = ['is_background','plausibility=="included"','plausibility=="flagged_synthetic"']
            # build list in priority order
            iso_list = []
            for cond in order:
                iso_list += list(cand.query(cond)['Isotope'])
            iso_list = list(dict.fromkeys(iso_list))  # unique preserving order
            if not iso_list:
                continue
            # build b and A
            b = []
            A = []
            for iso in iso_list:
                row = cand[cand['Isotope']==iso].iloc[0]
                # find the matching branch ratio for this E
                idx = [i for i,val in enumerate(row['DetectedEnergies']) if abs(val-E)<=tol][0]
                b.append(row['Counts'][idx])
                # expected BR for that energy
                br = row['ExpectedBranchingRatios'][idx]
                A.append(br/100.)
            b = np.array(b)
            A = np.array(A)[:,None]
            # if only one isotope, assign directly
            if len(iso_list)==1:
                x = b/(A.flatten()*livetime)
                df.loc[(df.Spectrum==spec)&(df.Isotope==iso_list[0]), 'DeconvActivity'] += x[0]
            else:
                # solve least squares for activities
                sol = lsq_linear(A, b, bounds=(0, np.inf)).x
                for iso,val in zip(iso_list, sol):
                    df.loc[(df.Spectrum==spec)&(df.Isotope==iso), 'DeconvActivity'] += val/(livetime)
    return df


def plot_activity_trends(
    activities_df,
    spectra_dict,
    sample_masses,
    sample_fish,
    sample_index,
    lower_energy_thresh,
    upper_energy_thresh,
    lower_half_life_limit,
    upper_half_life_limit,
    br_cutoff,
    sort_by="auto"   # <-- now supports "auto", "count" or "confidence"
):
    df = activities_df.copy()
    df["Spec (t)"] = df["Spectrum"].map(
        lambda s: f"{s} (t={spectra_dict[s].livetime:.0f}s)"
    )

    # 1) build ordering for Spec (t)
    spec_order = sorted(
        df["Spec (t)"].unique(),
        key=lambda t: spectra_dict[t.split(" (")[0]].livetime
    )

    # 2) decide metric if auto
    if sort_by == "auto":
        if df["Spectrum"].nunique() > 1:
            metric = "count"
        else:
            metric = "confidence"
    else:
        metric = sort_by

    # 3) build isotope ordering
    if metric == "count":
        counts = df.groupby("Isotope")["Spectrum"].nunique()
        iso_order = counts.sort_values(ascending=False).index.tolist()
    elif metric == "confidence":
        maxconf = df.groupby("Isotope")["ConfidenceScore"].max()
        iso_order = maxconf.sort_values(ascending=False).index.tolist()
    else:
        iso_order = sorted(df["Isotope"].unique())

    # 4) draw
    fig = px.bar(
        df,
        x="Isotope",
        y="AvgActivity",
        error_y="AvgActivityUncertainty",
        color="ConfidenceScore",
        color_continuous_scale="Viridis",
        pattern_shape="Spec (t)",
        pattern_shape_sequence=["", "/", "x"],
        barmode="group",
        category_orders={
            "Isotope": iso_order,
            "Spec (t)": spec_order
        }
    )

    # title & log‐y
    mass = sample_masses[sample_index]
    fish = sample_fish[sample_index]
    fig.update_layout(
        title={
            "text": f"Neutron‐Activated Isotope Activity in {mass:.1f} g of {fish}",
            "y": 0.96, "x": 0.5, "xanchor": "center"
        },
        yaxis_type="log",
        yaxis_title="Average Activity (Bq)",
        legend_title="Spectrum (livetime)",
        margin=dict(t=100, b=60, l=80, r=200)
    )

    # colorbar = confidence score, annotated with cuts
    fig.update_coloraxes(
        colorbar=dict(
            thickness=30,
            lenmode="fraction", len=0.6,
            title=dict(
                text=(
                    "Confidence Score = composite match metric<br>"
                    f"<span style='font-size:10px;'>"
                    f"Energy: {lower_energy_thresh}–{upper_energy_thresh} keV | "
                    f"Half-life: {lower_half_life_limit:.1e} s–{upper_half_life_limit:.1e} s | "
                    f"BR ≥ {br_cutoff}%"
                    "</span>"
                ),
                side="bottom"
            ),
            tickfont=dict(size=10)
        ),
        cmin=df["ConfidenceScore"].min(),
        cmax=df["ConfidenceScore"].max()
    )

    return fig
