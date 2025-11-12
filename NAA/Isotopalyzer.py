######################################
######################################
# naa_isotopalyzer.py
######################################
import sys, os
# get the directory one level above the notebook
parent = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
if parent not in sys.path:
    sys.path.insert(0, parent)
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
import naa_Isotopic_Abundance as nia
from naa_background import background_isotopes
from carsus.io.nuclear import NNDCReader
from carsus.io.nuclear.nndc import DECAY_DATA_SOURCE_DIR
from pyteomics.mass import nist_mass
import warnings
warnings.filterwarnings(
    "ignore",
    message="Failed to clone the repository",
    category=UserWarning,
    module="carsus.io.nuclear.nndc"
)


_has_local = os.path.isdir(DECAY_DATA_SOURCE_DIR)

try:
    # remote=True will clone into Downloads if it’s missing
    _nndc_reader = NNDCReader(remote=True)
    _decay_df     = _nndc_reader.decay_data
    print("🚀 carsus in — total rows:", len(_decay_df))
except Exception as e:
    _decay_df = None
    print("⚠️ carsus not available:", e)

print("7/2 Reload confirmed")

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
    """
    First try a Carsus in-memory lookup; if that data isn’t present, fall back
    to the old web-based fetch (with caching & retries).  Preserves the 'Metastable'
    column so we can tag ground vs. metastable states later.
    """
    # --- Carsus path ---
    if _decay_df is not None:
        e0, e1 = e_range
        t0, t1 = t_range
        i0      = i_range[0]
        i1      = np.inf if i_range[1] is None else i_range[1]

        df = _decay_df.copy()
        # filter on rad energy
        df = df[(df["Rad Energy"] >= e0) & (df["Rad Energy"] <= e1)]
        # filter on half-life
        df = df[(df["T1/2 (sec)"] >= t0) & (df["T1/2 (sec)"] <= t1)]
        # filter on intensity
        df = df[(df["Rad Intensity"] >= i0) & (df["Rad Intensity"] <= i1)]
        # keep only gamma lines
        df = df[df["Radiation"].str.lower() == "g"]
        # ensure Metastable column exists (default False)
        if 'Metastable' not in df.columns:
            df['Metastable'] = False
        return df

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
        if energy_range is not None:
            emin, emax = energy_range
            energies = [e for e in energies if emin <= e <= emax]
        energies = sorted(energies)
        output_list = []
        for E in energies:
            if np.isclose(E, 511.0, atol=delta_e):
                continue
            is_single_escape = any(
                np.isclose(G - E, 511.0, atol=delta_e) for G in energies if G > E
            )
            is_double_escape = any(
                np.isclose(G - E, 1022.0, atol=delta_e) for G in energies if G > E
            )
            iso_data = safe_fetch_decay_radiation(
                e_range=(E - delta_e, E + delta_e),
                t_range=(hl_cutoff, hl_upper_limit),
                i_range=(br_cutoff, None),
            )
            if iso_data.empty:
                output_list.append({
                    "Energy (keV)": E,
                    "IsSingleEscapeCandidate": is_single_escape,
                    "IsDoubleEscapeCandidate": is_double_escape,
                    "Isotope": "NoMatchFound",
                    "Branching Ratio (%)": None,
                    "Half-Life (s)": None,
                })
            else:
                for _, row in iso_data.iterrows():
                    symbol = row["Element"]
                    A = int(row["A"])
                    iso_name = f"{symbol}{A}"
                    # append 'm' for metastable
                    if row.get("Metastable", False):
                        iso_name += "m"
                    # branching ratio
                    br = float(row.get("Radiation Intensity (%)", row["Rad Intensity"]))
                    # half-life
                    hl = float(row.get("Parent Half-Life (s)",
                        row.get("T1/2 (s)", row.get("T1/2 (sec)"))))
                    output_list.append({
                        "Energy (keV)": E,
                        "IsSingleEscapeCandidate": is_single_escape,
                        "IsDoubleEscapeCandidate": is_double_escape,
                        "Isotope": iso_name,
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
        df_n = df_n[df_n["Radiation"] == "g"].copy()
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
    1) drop NoMatchFound if requested
    2) group by Spectrum+Isotope, cluster by half-life, aggregate
    3) for each (spec,iso) pull its expected gammas from Carsus if we have it,
       otherwise from NNDC via safe_fetch_decay_radiation
    4) filter by half-life tol, BR cutoff, energy_range, skip ~511 keV
    """
    # 1) filter out unmatched peaks
    if group_only_known:
        df = isotopes_df[isotopes_df["Isotope"] != "NoMatchFound"].copy()
    else:
        df = isotopes_df.copy()
    if df.empty:
        return pd.DataFrame(columns=[
            "Spectrum","Isotope","DetectedEnergies","Counts","Uncertainties",
            "BranchingRatios","HalfLife","ExpectedEnergies","ExpectedBranchingRatios"
        ])

    # helper: cluster by half-life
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
                    clusters.append(pd.DataFrame(buf)); buf=[r]; ref=hl
            clusters.append(pd.DataFrame(buf))
        if not missing.empty:
            clusters.append(missing)
        return clusters

    # 2–4) group + aggregate each half-life cluster
    rows = []
    for (spec, iso), grp in df.groupby(["Spectrum","Isotope"], sort=False):
        for cluster in cluster_by_hl(grp):
            rows.append({
                "Spectrum":         spec,
                "Isotope":          iso,
                "DetectedEnergies": cluster["Energy (keV)"].tolist(),
                "Counts":           cluster["Counts"].tolist(),
                "Uncertainties":    cluster["Uncertainty"].tolist(),
                "BranchingRatios":  cluster["Branching Ratio (%)"].tolist(),
                "HalfLife": (
                    cluster["Half-Life (s)"].dropna().iloc[0]
                    if not cluster["Half-Life (s)"].dropna().empty else None
                )
            })
    df_agg = pd.DataFrame(rows)

    # 5) attach expected lines
    exp_rows = []
    low, high = energy_range if energy_range else (None, None)
    tol511 = 2.0

    for _, row in df_agg.iterrows():
        iso      = row["Isotope"]
        hl       = row["HalfLife"]
        exp_es   = []
        exp_br   = []

        # Carsus path:
        if "_decay_df" in globals() and _decay_df is not None:
            key = iso.replace("-", "")
            try:
                df_iso = _decay_df.loc[key]
                if isinstance(df_iso, pd.Series):
                    df_iso = df_iso.to_frame().T
                # HL filter
                if hl is not None:
                    df_iso = df_iso[((df_iso["T1/2 (sec)"]-hl).abs()/hl) <= half_life_tol]
                # gamma lines only
                df_iso = df_iso[df_iso["Radiation"].str.lower()=="g"]
                # BR cutoff
                df_iso = df_iso[df_iso["Rad Intensity"] >= br_cutoff]
                # energy window + skip ~511
                if low is not None:
                    mask = df_iso["Rad Energy"].between(low, high)
                    mask &= (df_iso["Rad Energy"]-511).abs() > tol511
                    df_iso = df_iso[mask]
                exp_es = df_iso["Rad Energy"].tolist()
                exp_br = df_iso["Rad Intensity"].tolist()
            except KeyError:
                # no carsus entry for that nuclide
                pass

        # NNDC‐web fallback
        else:
            emin = low if low is not None else 0
            emax = high if high is not None else 1e5
            all_df = safe_fetch_decay_radiation(
                e_range=(emin, emax),
                t_range=(0, 1e12),
                i_range=(0, None)
            )
            if not all_df.empty:
                # select exactly this isotope
                Z, A = iso.split("-")
                A = int(A)
                mask = (all_df["Element"] == Z) & (all_df["A"].astype(int) == A)
                df_iso = all_df[mask]
                # HL filter
                if hl is not None:
                    df_iso = df_iso[((df_iso["T1/2 (s)"]-hl).abs()/hl) <= half_life_tol]
                # gamma + BR + energy + skip 511
                df_iso = df_iso[df_iso["Radiation"]=="G"]
                df_iso = df_iso[df_iso["Radiation Intensity (%)"]>=br_cutoff]
                df_iso = df_iso[df_iso["Radiation Energy (keV)"].between(emin, emax)]
                df_iso = df_iso[(df_iso["Radiation Energy (keV)"]-511).abs()>tol511]
                exp_es = df_iso["Radiation Energy (keV)"].tolist()
                exp_br = df_iso["Radiation Intensity (%)"].tolist()

        exp_rows.append({
            **row,
            "ExpectedEnergies":        exp_es,
            "ExpectedBranchingRatios": exp_br
        })

    # 6) final DataFrame
    return pd.DataFrame(exp_rows)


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
    6) Round LikelihoodScore & SNR to 2 decimal points.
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


import re

def filter_by_plausibility(
    df: pd.DataFrame,
    min_abundance: float,
    min_xs: float,
    min_half_life: float,
    max_half_life: float
) -> pd.DataFrame:
    # build parent‐abundance & parent‐xsec tables
    abund, xs = {}, {}
    for obj in vars(nia).values():
        if isinstance(obj, nia.Natural_Isotope):
            key = f"{obj.symbol}{obj.mass_number}"
            abund[key] = obj.isotopic_abundance
            xs   [key] = obj.cross_section

    def classify(row):
        name = row["Isotope"]                   # e.g. "NA24"
        m = re.match(r"([A-Za-z]+)(\d+)", name)
        if not m:
            parent_key = name
        else:
            sym, mass = m.groups()
            parent_key = f"{sym}{int(mass)-1}"  # look up Na23 for NA24
        a = abund.get(parent_key, 0.0)
        x = xs   .get(parent_key, 0.0)
        hl = row["HalfLife"] or 0.0

        if a == 0.0:
            return a, x, "flagged_synthetic"
        if a < min_abundance:
            return a, x, "excluded_abundance"
        if x < min_xs:
            return a, x, "excluded_xs"
        if hl < min_half_life or hl > max_half_life:
            return a, x, "excluded_half_life"
        return a, x, "included"

    df[["natural_abundance","cross_section","plausibility"]] = (
        df.apply(classify, axis=1).tolist()
    )
    return df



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
    br_cutoff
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

    lower_energy_thresh, upper_energy_thresh: in keV
    lower_half_life_limit, upper_half_life_limit: in seconds
    br_cutoff: branching ratio cutoff (%)
    """
    # Prepare DataFrame
    df = activities_df.copy()
    df["Spec (t)"] = df["Spectrum"].map(
        lambda s: f"{s} (t={spectra_dict[s].livetime:.0f}s)"
    )

    # Create bar chart
    fig = px.bar(
        df,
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
                df["Spec (t)"].unique(),
                key=lambda t: spectra_dict[t.split(" (")[0]].livetime
            )
        }
    )

    # Main layout
    mass = sample_masses[sample_index]
    fish = sample_fish[sample_index]
    fig.update_layout(
        title={
            "text": f"Neutron Activated Isotope Activity in {mass:.1f} g of {fish}",
            "y": 0.96, "x": 0.5, "xanchor": "center"
        },
        yaxis_type="log",
        yaxis_title="Average Activity (Bq)",
        legend_title="Spectrum (livetime)",
        margin=dict(t=100, b=60, l=80, r=200)
    )

    # Colorbar with thresholds
    fig.update_coloraxes(
    colorbar=dict(
        thickness=30,
        lenmode="fraction", len=0.6,
        title=dict(
            text=(
                "Likelihood = ∑(BR_det)/∑(BR_exp)<br>"
                f"<span style='font-size:10px;'>"
                f"Energy: {lower_energy_thresh}–{upper_energy_thresh} keV | "
                f"Half‑life: {lower_half_life_limit:.1e} s to {upper_half_life_limit:.1e} s | "
                f"BR ≥ {br_cutoff}%"
                "</span>"
            ),
            side="bottom"
        ),
        tickfont=dict(size=10)
    )
)

    fig.update_coloraxes(
    cmin=df["LikelihoodScore"].min(),
    cmax=df["LikelihoodScore"].max()
)



    return fig
