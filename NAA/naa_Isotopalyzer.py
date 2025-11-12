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
from NAA import naa_np_reactions as npr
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
    'Tl-208':    2614.5,
    "Na-24":      2754.0,
}

def combine_filtered_energies(raw_dict, sub_dict, lower_limit, upper_limit, delta_e=1.0):
    """
    Combine and compare raw and background-subtracted peak dictionaries.

    Behavior:
    - Treat subtracted peaks as the main, 'real' dataset.
    - Identify which peaks appear only in raw spectra (likely background).
    - Keep energy filtering and merge tolerance logic.

    Parameters
    ----------
    raw_dict : dict
        Dictionary of raw detected energies by spectrum name.
    sub_dict : dict
        Dictionary of subtracted/sideband detected energies by spectrum name.
    lower_limit : float
        Minimum energy (keV) to include.
    upper_limit : float
        Maximum energy (keV) to include.
    delta_e : float, optional
        Tolerance (keV) for treating two peaks as identical.

    Returns
    -------
    dict
        {
            spectrum_name: {
                "sub_peaks": [...],   # filtered sub peaks (main data)
                "raw_only": [...],    # peaks seen only in raw spectra
                "all_peaks": [...],   # union of both sets
            },
            ...
        }
    """
    result = {}
    all_specs = set(raw_dict) | set(sub_dict)

    def merge_close(vals, tol):
        """Merge values within ±tol by averaging them."""
        if not vals:
            return []
        vals = sorted(vals)
        merged = [vals[0]]
        for v in vals[1:]:
            if abs(v - merged[-1]) <= tol:
                merged[-1] = round((merged[-1] + v) / 2, 3)
            else:
                merged.append(round(v, 3))
        return merged

    for spec in all_specs:
        raw_peaks = [float(e) for e in raw_dict.get(spec, []) if lower_limit <= e <= upper_limit]
        sub_peaks = [float(e) for e in sub_dict.get(spec, []) if lower_limit <= e <= upper_limit]

        raw_peaks.sort()
        sub_peaks.sort()

        # identify raw-only peaks
        raw_only = [round(e, 2) for e in raw_peaks if not any(abs(e - s) <= delta_e for s in sub_peaks)]

        # merge duplicates within each set
        sub_peaks = merge_close(sub_peaks, delta_e)
        raw_only = merge_close(raw_only, delta_e)
        all_peaks = merge_close(sorted(set(raw_peaks + sub_peaks)), delta_e)

        result[spec] = {
            "sub_peaks": sub_peaks,
            "raw_only": raw_only,
            "all_peaks": all_peaks,
        }

    return result

#definitely need to take a look at the get counts behavior of pf
def get_counts_for_dict(
    combined_energy_dict,
    spectra_dict,
    sub_spectra_dict,
    methods_to_use,
    env_bg=None,
    round_counts=False
):
    results = {}

    for method in methods_to_use:
        counts_dict, uncs_dict = {}, {}

        for label, energy_sets in combined_energy_dict.items():
            sub_peaks = energy_sets.get("sub_peaks", [])
            raw_only  = energy_sets.get("raw_only", [])
            all_peaks = energy_sets.get("all_peaks", [])

            spec_raw = spectra_dict[label]
            spec_sub = sub_spectra_dict[label]

            # --- helper for PF integration ---
            def run_pf(spectrum, energies, bg=None):
                if not energies:
                    return np.array([]), np.array([]), np.array([])

                pf_obj = pf.PF(source_energies=energies, spectrum=spectrum, background=bg)
                counts, uncs = pf_obj.get_counts()

                counts = np.asarray(counts, float)
                uncs   = np.asarray(uncs, float)

                if round_counts:
                    counts = np.rint(counts).astype(int)

                # replace invalid or zero uncertainties
                uncs = np.where((uncs <= 0) | ~np.isfinite(uncs), np.sqrt(np.abs(counts)), uncs)

                mask = counts > 0
                energies_used = np.array([e for e, m in zip(energies, mask) if m], float)
                counts = counts[mask]
                uncs   = uncs[mask]

                return counts, uncs, energies_used

            # --- main method switch ---
            if method.upper() == "PF":
                counts_sub, uncs_sub, sub_peaks = run_pf(spec_sub, sub_peaks)
                counts_raw, uncs_raw, raw_only  = run_pf(spec_raw, raw_only, bg=env_bg)

                if all_peaks:
                    counts_all, uncs_all, filtered_all = [], [], []
                    for E in all_peaks:
                        if any(abs(E - s) <= 1.0 for s in sub_peaks):
                            c, u, e_used = run_pf(spec_sub, [E])
                        else:
                            c, u, e_used = run_pf(spec_raw, [E], bg=env_bg)
                        if np.any(c > 0):
                            counts_all.extend(c)
                            uncs_all.extend(u)
                            filtered_all.extend(e_used)
                    counts_all, uncs_all = np.array(counts_all), np.array(uncs_all)
                    all_peaks = filtered_all
                else:
                    counts_all, uncs_all = np.array([]), np.array([])

            elif method.lower() in ("sideband", "interpolation"):
                warnings.warn(f"{method} integration not yet added.")
                counts_sub = uncs_sub = np.zeros(len(sub_peaks))
                counts_raw = uncs_raw = np.zeros(len(raw_only))
                counts_all = uncs_all = np.zeros(len(all_peaks))

            else:
                raise ValueError(f"Unknown method: {method}")

            combined_energy_dict[label].update({
                "sub_peaks": sub_peaks,
                "raw_only":  raw_only,
                "all_peaks": all_peaks
            })

            counts_dict[label] = {
                "sub_peaks": counts_sub,
                "raw_only": counts_raw,
                "all_peaks": counts_all
            }
            uncs_dict[label] = {
                "sub_peaks": uncs_sub,
                "raw_only": uncs_raw,
                "all_peaks": uncs_all
            }

        results[method] = (counts_dict, uncs_dict)

    return results


def calibrate_peaks(peaks, reference_peaks=REFERENCE_PEAKS, delta_e=None, tolerance=5.0):
    """
    Multi-point linear calibration based on all matching reference lines.

    Uses all peaks whose observed energies lie within ±delta_e (or ±tolerance if delta_e is None)
    of known reference energies.  Performs a least-squares fit:
        E_true = m * E_obs + c

    Falls back to a single-point offset if fewer than two reference lines are matched.

    Not necessary if becquerel spec obj is calibrated
    check with spectra.is_calibrated

    Parameters
    ----------
    peaks : list[float]
        Observed peak energies (keV).
    reference_peaks : dict
        Known reference gamma energies, e.g. REFERENCE_PEAKS.
    delta_e : float, optional
        Matching tolerance (global energy window, keV).
        If None, falls back to `tolerance`.
    tolerance : float, optional
        Legacy fallback tolerance in keV.

    Returns
    -------
    calibrated : list[float]
        Calibrated energies.
    params : tuple
        ('linear', slope, intercept, n_points)  or  ('offset', offset_keV, ref_name)
    """

    if delta_e is None:
        delta_e = tolerance

    # --- gather observed <-> true pairs within delta_e ---
    matches = []
    for ref_name, E_true in reference_peaks.items():
        # find observed line closest to the reference energy
        E_obs = min(peaks, key=lambda E: abs(E - E_true))
        if abs(E_obs - E_true) <= delta_e:
            matches.append((E_obs, E_true, ref_name))

    if len(matches) >= 2:
        # build arrays and perform least-squares fit
        E_obs_arr = np.array([m[0] for m in matches])
        E_true_arr = np.array([m[1] for m in matches])
        A = np.vstack([E_obs_arr, np.ones_like(E_obs_arr)]).T
        m, c = np.linalg.lstsq(A, E_true_arr, rcond=None)[0]

        calibrated = [m * E + c for E in peaks]
        ref_names = [m[2] for m in matches]
        print(f"[Calibration] Using {len(matches)} refs → {ref_names} | slope={m:.6f}, intercept={c:.3f}")
        return calibrated, ('linear', m, c, len(matches))

    # --- fallback to offset using closest single reference ---
    if matches:
        E_obs, E_true, ref_name = min(matches, key=lambda m: abs(m[0] - m[1]))
    else:
        # if no match at all, just use the closest reference in table
        ref_name, E_true = next(iter(reference_peaks.items()))
        E_obs = min(peaks, key=lambda E: abs(E - E_true))

    offset = E_true - E_obs
    calibrated = [E + offset for E in peaks]
    print(f"[Calibration] Using offset {offset:+.3f} keV based on {ref_name}")
    return calibrated, ('offset', offset, ref_name)

def make_escape_dict(
    isotopes_df: pd.DataFrame,
    energy_col: str = "Energy (keV)",
    single_flag: str = "IsSingleEscapeCandidate",
    double_flag: str = "IsDoubleEscapeCandidate",
    escape_type_col: str = "EscapeType",
    spectrum_col: str = "Spectrum",
    domain_col: str = "PeakDomain"
) -> dict:
    """
    Build a nested escape lookup dict grouped by Spectrum:
        {
            SpectrumName: {
                energy_keV: {
                    "EscapeType": "single" | "double",
                    "PeakDomain": set(["sub","raw",...])
                },
                ...
            }
        }

    Merges across PeakDomain (sub/raw), so escape peaks found in either
    domain are included together for that spectrum.
    """

    if spectrum_col not in isotopes_df.columns:
        raise KeyError(f"'{spectrum_col}' column not found in dataframe.")
    if energy_col not in isotopes_df.columns:
        raise KeyError(f"'{energy_col}' column not found in dataframe.")

    escape_dict = {}

    for spec_name, spec_df in isotopes_df.groupby(spectrum_col):
        # gather all single/double escape rows across all domains
        mask = spec_df[single_flag] | spec_df[double_flag]
        esc_df = spec_df.loc[mask].copy()
        if esc_df.empty:
            escape_dict[spec_name] = {}
            continue

        esc_df[escape_type_col] = np.where(esc_df[single_flag], "single", "double")

        # merge duplicates of the same energy across domains
        merged = (
            esc_df.groupby(energy_col)
            .agg({
                escape_type_col: "first",
                domain_col: lambda d: sorted(set(d.dropna()))
            })
            .reset_index()
        )

        # build map
        spec_escape_map = {}
        for _, row in merged.iterrows():
            e = float(row[energy_col])
            etype = row[escape_type_col]
            domains = row[domain_col]
            spec_escape_map[e] = {"EscapeType": etype, "PeakDomain": domains}

        escape_dict[spec_name] = spec_escape_map

    return escape_dict



def annotate_counts(isotopes_df, combined_counts, energy_sets_dict, method="PF"):
    """
    Annotate counts/uncertainties onto isotope rows.
    Supports nested combined_counts structures with domains ('sub_peaks', 'raw_only', 'all_peaks').
    """
    counts_dict, uncs_dict = combined_counts[method]

    def _nearest_index(spec, E, domain="all_peaks"):
        sets = energy_sets_dict[spec]
        # fallback to domain or default all_peaks
        if isinstance(sets, dict):
            arr = np.array(sets.get(domain, sets.get("all_peaks", [])))
        else:
            arr = np.array(sets)
        if arr.size == 0:
            return None
        return int(np.argmin(np.abs(arr - E)))

    def _get(row, which):
        spec = row.Spectrum
        domain = row.get("PeakDomain", "all_peaks")
        # if annotated (like 'Unknown Sample [sub]')
        if spec.endswith("]") and "[" in spec:
            spec = spec.split(" [")[0]

        if spec not in counts_dict:
            return np.nan

        c_entry = counts_dict[spec]
        u_entry = uncs_dict[spec]

        # domain-aware
        if isinstance(c_entry, dict):
            c_vec = c_entry.get(domain, c_entry.get("all_peaks", []))
            u_vec = u_entry.get(domain, u_entry.get("all_peaks", []))
        else:
            c_vec = c_entry
            u_vec = u_entry

        idx = _nearest_index(spec, row["Energy (keV)"], domain)
        if idx is None or idx >= len(c_vec):
            return np.nan
        return u_vec[idx] if which == "unc" else c_vec[idx]

    out = isotopes_df.copy()
    out["Counts"] = out.apply(lambda r: _get(r, "cnt"), axis=1)
    out["Uncertainty"] = out.apply(lambda r: _get(r, "unc"), axis=1)
    out = out[np.isfinite(out["Uncertainty"])]
    return out

def dict_to_dataframe(result_dict):
    """
    Given a dictionary mapping spectrum labels to lists of dictionaries (each representing a processed peak),
    flatten the structure into a single DataFrame with a column for the spectrum label.
    Helper function.
    """
    rows = []
    for label, entries in result_dict.items():
        for entry in entries:
            entry["Spectrum"] = label
            rows.append(entry)
    return pd.DataFrame(rows)

def map_energies_with_escape_flags_dict(
    matched_dict: dict,              # {spec: [energies]} OR {spec: {"sub_peaks":[...], "raw_only":[...], "all_peaks":[...]}}
    delta_e: float,
    hl_cutoff: float,
    hl_upper_limit: float,
    br_cutoff: float,
    decay_df: pd.DataFrame = None,
    energy_range: tuple | None = None   # (emin, emax)
):
    """
    Provenance-aware version:
      - accepts either a flat list per spectrum *or* the nested dict from combine_filtered_energies.
      - tags each row with PeakDomain = 'sub' or 'raw'.
      - for 'all_peaks', assigns domain per-energy (if energy is within delta_e of any sub_peak → 'sub' else 'raw').

    Returns: {spectrum_label: [ row_dict, ... ]} ready for DataFrame conversion.
    """
    # ---- decay table prep
    if decay_df is not None:
        decay_df_local = decay_df
    else:
        emin, emax = energy_range if energy_range else (0, 3000)
        decay_df_local = safe_fetch_decay_radiation(
            e_range=(emin, emax),
            t_range=(hl_cutoff, hl_upper_limit),
            i_range=(br_cutoff, None),
            tol_e=delta_e,
            tol511=2.0
        )

    if decay_df_local is None or decay_df_local.empty:
        return {label: [] for label in matched_dict}

    def _domainize(energy_sets):
        """Return iterable of (E, domain) pairs."""
        if isinstance(energy_sets, dict):
            sub_peaks = energy_sets.get("sub_peaks", [])
            all_peaks = energy_sets.get("all_peaks", [])
            subs = list(sub_peaks)
            return [(E, "sub" if any(abs(E - s) <= delta_e for s in subs) else "raw") for E in all_peaks]
        else:
            return [(E, "sub") for E in energy_sets]

    # ---- main loop
    result = {}
    for label, energy_sets in matched_dict.items():
        energies_with_dom = _domainize(energy_sets)

        # filter energy range
        if energy_range:
            emin, emax = energy_range
            energies_with_dom = [(E, d) for (E, d) in energies_with_dom if emin <= E <= emax]

        rows = []
        for E, domain in sorted(energies_with_dom, key=lambda t: t[0]):
            if np.isclose(E, 511.0, atol=delta_e):
                continue

            # escape flags
            same_dom_Es = [e for (e, d) in energies_with_dom if d == domain]
            is_se = any((G > 1022.0) and np.isclose(G - E,  511.0, atol=delta_e) for G in same_dom_Es if G > E)
            is_de = any((G > 1022.0) and np.isclose(G - E, 1022.0, atol=delta_e) for G in same_dom_Es if G > E)

            # find isotope matches
            iso_data = decay_df_local[decay_df_local["Rad Energy"].between(E - delta_e, E + delta_e)]
            if iso_data.empty:
                rows.append({
                    "Spectrum": label,
                    "Energy (keV)": E,
                    "PeakDomain": domain,
                    "IsSingleEscapeCandidate": is_se,
                    "IsDoubleEscapeCandidate": is_de,
                    "Isotope": "NoMatchFound",
                    "Metastable": False,
                    "Branching Ratio (%)": None,
                    "Half-Life (s)": None,
                })
                continue

            for _, r in iso_data.iterrows():
                symbol = r.get("Element")
                A      = int(r.get("A")) if pd.notna(r.get("A")) else None
                meta   = bool(r.get("Metastable", False))
                iso_nm = f"{symbol}{A}{'m' if meta else ''}" if (symbol is not None and A is not None) else None

                try: br = float(r.get("Rad Intensity", np.nan))
                except: br = np.nan
                try: hl = float(r.get("T1/2 (sec)", np.nan))
                except: hl = np.nan

                rows.append({
                    "Spectrum": label,
                    "Energy (keV)": E,
                    "PeakDomain": domain,
                    "IsSingleEscapeCandidate": is_se,
                    "IsDoubleEscapeCandidate": is_de,
                    "Isotope": iso_nm or "NoMatchFound",
                    "Metastable": meta,
                    "Branching Ratio (%)": br,
                    "Half-Life (s)": hl,
                })

        result[label] = rows
    return result


def safe_fetch_decay_radiation(
    e_range,                 # (e0, e1) in keV
    t_range,                 # (t0, t1) in sec
    i_range,                 # (i0, i1) in %; use None for open upper bound
    *,
    tol_e: float = 0.8,      # default to notebook DELTA_E
    tol511: float = 2.0,     # ignore ~511 keV annihilation
    use_fallback: bool = True
):
    """
    Pulls decay lines from Carsus (_decay_df) and keeps only *discrete photon* transitions:
      - 'g'  → discrete gamma transitions
    Filters by energy, intensity, and half-life, removing:
      - 'bm' and 'bm av' (beta minus continuum / average energies)
      - 511 keV annihilation photons
    Deduplicates within (Element, A) for lines closer than tol_e in energy.
    Returns a tidy DataFrame with minimal columns for matching expected lines.
    """

    # --- obtain base decay table ------------------------------------------
    have_local = (
        "_decay_df" in globals()
        and isinstance(_decay_df, pd.DataFrame)
        and not _decay_df.empty
    )
    df = None
    if have_local:
        df = _decay_df.copy()
    elif use_fallback:
        try:
            df = fetch_decay_radiation(e_range=e_range, t_range=t_range, i_range=i_range)
            if "Metastable" not in df.columns:
                df["Metastable"] = False
        except Exception:
            df = None

    # --- guard clause -----------------------------------------------------
    if df is None or df.empty:
        return pd.DataFrame(columns=[
            "Element", "A", "Rad Energy", "Rad Intensity",
            "T1/2 (sec)", "Metastable"
        ])

    # --- numeric filters --------------------------------------------------
    e0, e1 = e_range
    t0, t1 = t_range
    i0 = i_range[0]
    i1 = np.inf if i_range[1] is None else i_range[1]

    df = df[(df["Rad Energy"] >= e0) & (df["Rad Energy"] <= e1)]
    df = df[(df["Rad Intensity"] >= i0) & (df["Rad Intensity"] <= i1)]

    # --- radiation filtering: keep only *true discrete gammas* ------------
    rad = df["Radiation"].str.lower().fillna("")
    # Exclude bm / bm av / e / x etc., keep only 'g'
    df = df[rad.eq("g")]

    # --- split meta / ground; apply half-life window to ground only -------
    df_meta   = df[df["Metastable"] == True]
    df_ground = df[df["Metastable"] == False]
    df_ground = df_ground[
        (df_ground["T1/2 (sec)"] >= t0) & (df_ground["T1/2 (sec)"] <= t1)
    ]
    df_out = pd.concat([df_meta, df_ground], ignore_index=True)

    # --- remove annihilation photons -------------------------------------
    df_out = df_out[(df_out["Rad Energy"] - 511).abs() > tol511]

    # --- sort and deduplicate --------------------------------------------
    df_out = df_out.sort_values(["Element", "A", "Rad Energy"]).reset_index(drop=True)
    deduped_rows = []
    for (elem, mass), g in df_out.groupby(["Element", "A"], sort=False):
        g = g.sort_values("Rad Energy")
        keep_idx, last_e = [], None
        for idx, e in zip(g.index, g["Rad Energy"].values):
            if last_e is None or abs(e - last_e) > tol_e:
                keep_idx.append(idx)
                last_e = e
        deduped_rows.append(df_out.loc[keep_idx])
    df_out = pd.concat(deduped_rows, ignore_index=True)

    # --- enforce consistent schema ---------------------------------------
    cols = ["Element", "A", "Rad Energy", "Rad Intensity", "T1/2 (sec)", "Metastable"]
    for c in cols:
        if c not in df_out.columns:
            df_out[c] = np.nan if c != "Metastable" else False

    return df_out[cols]

def fetch_expected_lines(iso, hl, br_cutoff, energy_range, half_life_tol, delta_e):
    """
    Return (energies, intensities) for a single isotope.
    Uses Carsus data via safe_fetch_decay_radiation().
    Only discrete γ and βγ lines are considered.
    """
    key = (iso, round(hl or 0, 2), br_cutoff, energy_range, half_life_tol, delta_e)
    if key in nndc_cache:
        return nndc_cache[key]

    m = re.match(r"^([A-Za-z]+)-?(\d+)(m?)$", iso)
    if not m:
        return [], []
    Z, A_str, m_flag = m.groups()
    A = int(A_str)
    want_isomer = (m_flag == "m")

    e_low, e_high = energy_range if energy_range else (0, 1e5)
    t_low, t_high = (0, 1e12)
    if hl:
        t_low, t_high = hl * (1 - half_life_tol), hl * (1 + half_life_tol)

    df = safe_fetch_decay_radiation(
        e_range=(e_low, e_high),
        t_range=(t_low, t_high),
        i_range=(br_cutoff, None),
        tol_e=delta_e,         # match to your notebook DELTA_E
        tol511=2.0
    )

    df = df[(df["Element"] == Z) & (df["A"] == A)]
    df = df[df["Metastable"] == want_isomer]

    energies = df["Rad Energy"].tolist()
    intensities = df["Rad Intensity"].tolist()

    # --- store in cache ---
    nndc_cache[key] = (energies, intensities)

    # ---  return ---
    return energies, intensities

def group_isotopes_and_attach_expected_lines(
    isotopes_df, br_cutoff,
    group_only_known=True,
    energy_range=None,
    half_life_tol=0.1,
    delta_e=0.8
):
    """
    Group isotopes by half-life and attach expected gamma lines.
    Keeps PeakDomain ('sub'/'raw') separate and removes 511 keV annihilation lines
    from both detected and expected energy lists.
    """
    df = (
        isotopes_df.query("Isotope != 'NoMatchFound'")
        if group_only_known else isotopes_df.copy()
    )
    if df.empty:
        return pd.DataFrame(columns=[
            "Spectrum","Isotope","PeakDomain",
            "DetectedEnergies","Counts","Uncertainties",
            "BranchingRatios","HalfLife",
            "ExpectedEnergies","ExpectedBranchingRatios"
        ])

    def cluster_by_hl(subdf):
        valid = subdf.dropna(subset=["Half-Life (s)"]).sort_values("Half-Life (s)")
        missing = subdf[subdf["Half-Life (s)"].isna()]
        clusters, buf = [], []
        if not valid.empty:
            ref = valid.iloc[0]["Half-Life (s)"]
            buf = [valid.iloc[0]]
            for _, r in valid.iloc[1:].iterrows():
                hl = r["Half-Life (s)"]
                if abs(hl - ref) / ref <= half_life_tol:
                    buf.append(r)
                else:
                    clusters.append(pd.DataFrame(buf))
                    buf = [r]; ref = hl
            clusters.append(pd.DataFrame(buf))
        if not missing.empty:
            clusters.append(missing)
        return clusters

    agg_rows = []
    for (spec, iso, dom), grp in df.groupby(["Spectrum","Isotope","PeakDomain"], sort=False):
        for cl in cluster_by_hl(grp):
            # --- drop 511 keV annihilation line ---
            cl = cl[~np.isclose(cl["Energy (keV)"], 511.0, atol=delta_e)]
            if cl.empty:
                continue

            E_list = cl["Energy (keV)"].tolist()
            C_list = cl["Counts"].tolist()
            U_list = cl["Uncertainty"].tolist()
            BR_list = cl["Branching Ratio (%)"].tolist()

            seen = {}
            for E, C, U, BR in zip(E_list, C_list, U_list, BR_list):
                if E not in seen:
                    seen[E] = (C, U, BR)
            det_E = list(seen.keys())
            det_counts = [v[0] for v in seen.values()]
            det_unc = [v[1] for v in seen.values()]
            det_brs = [v[2] for v in seen.values()]

            agg_rows.append({
                "Spectrum": spec,
                "Isotope": iso,
                "PeakDomain": dom,
                "DetectedEnergies": det_E,
                "Counts": det_counts,
                "Uncertainties": det_unc,
                "BranchingRatios": det_brs,
                "HalfLife": (
                    cl["Half-Life (s)"].dropna().iloc[0]
                    if cl["Half-Life (s)"].dropna().any()
                    else None
                )
            })

    df_agg = pd.DataFrame(agg_rows)

    # --- attach expected γ lines ---
    rows = []
    for _, row in df_agg.iterrows():
        es, br = fetch_expected_lines(
            iso=row["Isotope"],
            hl=row["HalfLife"],
            br_cutoff=br_cutoff,
            energy_range=energy_range or (0, 1e5),
            half_life_tol=half_life_tol,
            delta_e=delta_e
        )

        # --- drop 511 keV line from expected ---
        mask = [not np.isclose(e, 511.0, atol=delta_e) for e in es]
        es = [e for e, keep in zip(es, mask) if keep]
        br = [b for b, keep in zip(br, mask) if keep]

        row_dict = row.to_dict()
        row_dict.update({
            "ExpectedEnergies": es,
            "ExpectedBranchingRatios": br
        })
        rows.append(row_dict)

    return pd.DataFrame(rows)

def compute_br_match_score(
    detected_energies: list[float],
    detected_brs: list[float],
    expected_energies: list[float],
    expected_brs: list[float],
    eff_func,
    delta_e: float,
    br_heavy_exp: float = 1.0
) -> float:
    """
    Compute a branching-ratio match score between detected and expected gamma lines.

    The score measures how well the detected peaks cover the expected
    gamma intensity distribution, weighting each line by its branching
    ratio and detector efficiency.

    Parameters
    ----------
    detected_energies : list of float
        Energies of detected peaks.
    detected_brs : list of float
        Branching ratios (%) of detected peaks.
    expected_energies : list of float
        Expected gamma energies for the isotope.
    expected_brs : list of float
        Expected branching ratios (%) for the isotope.
    eff_func : object
        Efficiency calibration object with methods `get_eff(E)` and `get_eff_error(E)`.
    delta_e : float
        Energy matching tolerance (keV).
    br_heavy_exp : float, optional
        Exponent that weights high-BR matches more heavily.

    Returns
    -------
    float
        Match score between 0.0 and 1.0, or np.nan if no valid data.
    """
    if not expected_brs or not expected_energies:
        return np.nan

    exp_brs_arr = np.array(expected_brs, dtype=float)
    exp_effs = np.array([eff_func.get_eff(E) for E in expected_energies], dtype=float)
    exp_weights = exp_brs_arr * exp_effs

    detected_weights = 0.0
    for E_det, br_det in zip(detected_energies, detected_brs):
        match_mask = np.isclose(expected_energies, E_det, atol=delta_e)
        if np.any(match_mask):
            detected_weights += np.nansum(exp_brs_arr[match_mask] * exp_effs[match_mask])

    sum_exp = np.nansum(exp_weights)
    if sum_exp <= 0:
        return np.nan

    raw_ratio = detected_weights / sum_exp
    return float(min(raw_ratio ** br_heavy_exp, 1.0))

def append_brmatch_score(df, eff_func, delta_e, br_heavy_exp=1.0):
    """
    Compute and append BRMatchScore for each isotope row in the activity DataFrame.
    """
    df = df.copy()
    scores = []

    for _, row in df.iterrows():
        detE = row.get("DetectedEnergies", []) or []
        detBR = row.get("BranchingRatios", []) or []
        expE = row.get("ExpectedEnergies", []) or []
        expBR = row.get("ExpectedBranchingRatios", []) or []

        score = compute_br_match_score(
            detected_energies=detE,
            detected_brs=detBR,
            expected_energies=expE,
            expected_brs=expBR,
            eff_func=eff_func,
            delta_e=delta_e,
            br_heavy_exp=br_heavy_exp,
        )
        scores.append(score)

    df["BRMatchScore"] = scores
    return df


# ─── helper functions ────────────────────────────────────────────────────────

def _parse_iso(iso_name: str):
    """
    Parse isotope names like 'Cs-137', 'Cs137', 'Tc99m' → (element, mass, is_meta).

    Returns
    -------
    (element: str | None, mass: int | None, is_meta: bool)
    """
    if not isinstance(iso_name, str):
        return None, None, False

    s = iso_name.strip().replace('_', '').replace(' ', '').replace('-', '')
    if not s:
        return None, None, False

    is_meta = s.endswith('m')
    if is_meta:
        s = s[:-1]

    m = re.match(r'^([A-Za-z]+)(\d+)$', s)
    if not m:
        return None, None, is_meta

    elt, mass = m.groups()
    return elt.capitalize(), int(mass), is_meta


def get_natural_abundance(iso_name: str) -> float:
    """
    Returns natural abundance (%) for a given isotope if available.
    Metastable isotopes are assigned 0.0 (no natural abundance).
    Unknown isotopes or parsing failures return np.nan.
    """
    elt, mass, is_meta = _parse_iso(iso_name)

    if elt is None or mass is None:
        return np.nan
    if is_meta:
        return 0.0  # metastables are not naturally abundant

    try:
        entry = nist_mass.get((elt, mass)) or nist_mass.get(elt, {}).get(mass)
    except Exception:
        entry = None

    if entry is None:
        return np.nan

    if isinstance(entry, dict):
        val = entry.get("abundance")
        return float(val) if val not in (None, "", "—") else np.nan

    if isinstance(entry, (tuple, list)) and len(entry) > 1:
        try:
            return float(entry[1])
        except Exception:
            return np.nan

    try:
        return float(entry)
    except Exception:
        return np.nan


def get_ng_parent(iso_name: str) -> str | None:
    """
    Returns the neutron‐capture parent isotope name (n,γ) → product.
    Example: Fe59 → Fe58
    """
    elt, mass, is_meta = _parse_iso(iso_name)
    if elt is None or mass is None or mass <= 1 or is_meta:
        return None
    return f"{elt}{mass - 1}"


def get_np_parent(iso_name: str) -> str | None:
    """
    Returns the neutron‐proton reaction parent isotope name (n,p) → product.
    Example: Co58 ← Fe58 (if such reaction exists).
    Uses naa_np_reactions.np_reaction mapping.
    """
    elt, mass, is_meta = _parse_iso(iso_name)
    if elt is None or mass is None or is_meta:
        return None
    return npr.np_reaction(f"{elt}{mass}") or None


# ─── main function ──────────────────────────────────────────────────
def calculate_activities_from_summary(
    df_summary: pd.DataFrame,
    eff_func,
    DELTA_E,
    spectra_dict: dict,
) -> pd.DataFrame:

#check that act unc is being done right!
#and avg act unc
#add case for single peak avg act unc
    """
    Calculates per-peak activities, uncertainties, and isotope-level summary metrics.

    Physics basis:
        net_counts / live_time = A * Bγ * ε_abs
        → A = (net_counts / live_time) / (Bγ * ε_abs)

    Uncertainty propagation:
        (σA/A)^2 = (σC/C)^2 + (σ_ε/ε)^2  [BR uncertainty neglected]

    Notes:
        - Inverse-variance weighting for isotope-averaged activity
        - PeakDomain ('sub'/'raw') is preserved for provenance
        - Background flag = True for natural/parent isotopes
    """

    def _pos(x):
        return (x is not None) and np.isfinite(x) and (x > 0)

    out_rows = []
    bad_peaks = []

    for _, row in df_summary.iterrows():
        spec      = row["Spectrum"]
        isotope   = row["Isotope"]
        domain    = row.get("PeakDomain", "unknown")
        energies  = row.get("DetectedEnergies", []) or []
        counts    = row.get("Counts", []) or []
        uncs      = row.get("Uncertainties", []) or []
        det_brs   = row.get("BranchingRatios", []) or []
        livetime  = getattr(spectra_dict.get(spec, None), "livetime", None)

        acts, act_uncs = [], []

        # ── per-peak activity computation ────────────────────────────────────────
        for E, c, u, br in zip(energies, counts, uncs, det_brs):
            # skip annihilation (defensive; should already be filtered)
            if np.isclose(E, 511.0, atol=1.0):
                continue

            br_frac = (br or 0.0) / 100.0
            eff     = eff_func.get_eff(E)
            eff_err = eff_func.get_eff_error(E)

            valid = (
                _pos(c) and _pos(u) and _pos(livetime)
                and _pos(eff) and (eff_err is not None)
                and np.isfinite(eff_err) and (eff_err >= 0)
                and (br_frac > 0)
            )

            if valid:
                # activity per peak [Bq] = counts / (livetime * ε_abs * BR)
                A = c / (eff * br_frac * livetime)

                # uncertainty propagation (σC and σ_ε only)
                rel_u = np.sqrt((u / c)**2 + (eff_err / eff)**2)
                Au = abs(A) * rel_u
            else:
                A, Au = None, None
                bad_peaks.append({
                    "Spectrum": spec, "Isotope": isotope, "Energy": float(E),
                    "Counts": c, "Unc": u, "Eff": eff, "EffErr": eff_err,
                    "BR_frac": br_frac, "LiveTime": livetime
                })
            acts.append(A)
            act_uncs.append(Au)

        # ── average activity (inverse-variance weighted) ─────────────────────────
        valid_acts = np.array([a for a in acts if _pos(a)])
        valid_uncs = np.array([u for u in act_uncs if _pos(u)])

        if len(valid_acts) == 1:
            # single-line case → just use that activity and its uncertainty
            avgA = float(valid_acts[0])
            avg_unc = float(valid_uncs[0])
        elif len(valid_acts) and len(valid_uncs) == len(valid_acts):
            # multiple lines → inverse-variance weighted mean
            w = np.where(valid_uncs > 0, 1.0 / np.square(valid_uncs), 0.0)
            if np.sum(w) > 0:
                avgA = float(np.sum(w * valid_acts) / np.sum(w))
                avg_unc = float(np.sqrt(1.0 / np.sum(w)))
            else:
                avgA, avg_unc = np.nan, np.nan
        else:
            avgA, avg_unc = np.nan, np.nan


        # ── isotope + abundance info ─────────────────────────────────────────────
        elt, mass, is_meta = _parse_iso(isotope)
        nat_ab = float(get_natural_abundance(isotope)) if elt else np.nan

        if is_meta:
            ng_parent = np.nan
            np_parent = np.nan
            ng_ab = np.nan
            np_ab = np.nan
        else:
            ng_parent = get_ng_parent(isotope)
            np_parent = get_np_parent(isotope) or np.nan
            ng_ab = float(get_natural_abundance(ng_parent)) if ng_parent else np.nan
            np_ab = float(get_natural_abundance(np_parent)) if np_parent else np.nan

        # ── background logic  ──────────────────────────────────────
        is_bg = (nat_ab > 0) or background_iso(isotope)

        # ── output row construction ──────────────────────────────────────────────
        new = row.to_dict()
        new.update({
            "PeakDomain":             domain,
            "Activities":             acts,
            "ActivityUncertainties":  act_uncs,
            "AvgActivity":            float(np.round(avgA, 3)) if np.isfinite(avgA) else np.nan,
            "AvgActivityUncertainty": float(np.round(avg_unc, 3)) if np.isfinite(avg_unc) else np.nan,
            "is_background":          bool(is_bg),
            "NatAbundance":           nat_ab,
            "NGParent":               ng_parent,
            "NGParentAbun":           ng_ab,
            "NPParent":               np_parent,
            "NPParentAbun":           np_ab,
        })
        out_rows.append(new)

    # ── warn about invalid peaks ────────────────────────────────────────────────
    if bad_peaks:
        import warnings
        example = bad_peaks[0] if isinstance(bad_peaks[0], dict) else bad_peaks[:3]
        warnings.warn(
            f"[isotopalyzer] Skipped {len(bad_peaks)} invalid peaks. Example: {example}"
        )

    return pd.DataFrame(out_rows)


def attach_parent_xs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append thermal & fast (n,γ) and (n,p) cross sections for NGParent and NPParent.
    Uses caching and vectorized mapping to avoid per-row fetch overhead.
    """
    import re, numpy as np
    from analysis_methods import xsec_data

    _ISO_RE = re.compile(r"^([A-Za-z]+)-?(\d+)(m?)$", re.IGNORECASE)

    def _parse_iso_name(s: str):
        if not isinstance(s, str) or not s or s.lower() in ("nan", "none"):
            return None, None
        m = _ISO_RE.match(s.strip())
        return m.groups()[:2] if m else (None, None)

    # four caches: (n,γ)/(n,p) × thermal/fast
    caches = {
        "ng_th": {}, "ng_fast": {},
        "np_th": {}, "np_fast": {}
    }

    def _fetch_single(isotope, reaction, energy, cache):
        if isotope in cache:
            return cache[isotope]
        if not isotope or pd.isna(isotope):
            cache[isotope] = np.nan
            return np.nan
        sym, mass = _parse_iso_name(str(isotope))
        if sym is None:
            cache[isotope] = np.nan
            return np.nan
        try:
            val = xsec_data(sym, int(mass), reaction=reaction, energy=energy)
        except Exception:
            val = np.nan
        cache[isotope] = val
        return val

    ng_parents = sorted(set(df["NGParent"].dropna().astype(str)) - {"", "nan", "None"})
    np_parents = sorted(set(df["NPParent"].dropna().astype(str)) - {"", "nan", "None"})

    # prefetch
    for parent in ng_parents:
        _fetch_single(parent, "(n,γ)", "thermal", caches["ng_th"])
        _fetch_single(parent, "(n,γ)", "fast", caches["ng_fast"])
    for parent in np_parents:
        _fetch_single(parent, "(n,p)", "thermal", caches["np_th"])
        _fetch_single(parent, "(n,p)", "fast", caches["np_fast"])

    df_out = df.copy()
    df_out["NGParent_XSth"]   = df_out["NGParent"].astype(str).map(caches["ng_th"])
    df_out["NGParent_XSfast"] = df_out["NGParent"].astype(str).map(caches["ng_fast"])
    df_out["NPParent_XSth"]   = df_out["NPParent"].astype(str).map(caches["np_th"])
    df_out["NPParent_XSfast"] = df_out["NPParent"].astype(str).map(caches["np_fast"])

    df_out.replace({"nan": np.nan, "None": np.nan, "": np.nan}, inplace=True)

    print(f"[attach_parent_xs] Attached {len(caches['ng_th'])} NG and "
          f"{len(caches['np_th'])} NP parents (thermal + fast).")
    return df_out


def add_snr_columns(df, counts_col="Counts", unc_col="Uncertainties",
                    activities_col="Activities", snr_col="SNRs",
                    avg_snr_col="AvgSNR"):
    df = df.copy()
    snr_lists = []
    avg_snrs = []

    for counts, uncs in zip(df[counts_col], df[unc_col]):
        snrs = []
        for c, u in zip(counts, uncs):
            snr = c / u if (u not in (0, None) and not np.isnan(u) and c is not None) else np.nan
            snrs.append(snr)
        snr_lists.append(snrs)

        valid = [s for s in snrs if np.isfinite(s)]
        avg_snrs.append(float(np.mean(valid)) if valid else np.nan)

    df[snr_col] = snr_lists
    df[avg_snr_col] = avg_snrs
    return df


def plot_activity_trends(
    activities_df,
    spectra_dict,
    sample_masses,
    sample_info,
    sample_index,
    lower_energy_thresh,
    upper_energy_thresh,
    lower_half_life_limit,
    upper_half_life_limit,
    br_cutoff,
    sort_by="auto"   # supports "auto", "count" or "confidence"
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
        metric = "count" if df["Spectrum"].nunique() > 1 else "confidence"
    else:
        metric = sort_by

    # 3) build isotope ordering
    if metric == "count":
        counts    = df.groupby("Isotope")["Spectrum"].nunique()
        iso_order = counts.sort_values(ascending=False).index.tolist()
    elif metric == "confidence":
        maxconf   = df.groupby("Isotope")["Confidence"].max()
        iso_order = maxconf.sort_values(ascending=False).index.tolist()
    else:
        iso_order = sorted(df["Isotope"].unique())

    # 4) draw the bar chart
    fig = px.bar(
        df,
        x="Isotope",
        y="AvgActivity",
        error_y="AvgActivityUncertainty",
        color="Confidence",                      # <— use your new column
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
    info = sample_info[sample_index]
    fig.update_layout(
        title={
            "text": f"Neutron‐Activated Isotope Activity in {mass:.1f} g of {info}",
            "y": 0.96, "x": 0.5, "xanchor": "center"
        },
        yaxis_type="log",
        yaxis_title="Average Activity (Bq)",
        legend_title="Spectrum (livetime)",
        margin=dict(t=100, b=60, l=80, r=200)
    )

    # colorbar (now annotates the confidence score and shows your cut params)
    fig.update_coloraxes(
        colorbar=dict(
            thickness=30,
            lenmode="fraction", len=0.6,
            title=dict(
                text=(
                    "Confidence Score = composite match metric<br>"
                    f"<span style='font-size:10px;'>"
                    f"Energy: {lower_energy_thresh}–{upper_energy_thresh} keV | "
                    f"Half-life: {lower_half_life_limit:.1e} s–"
                    f"{upper_half_life_limit:.1e} s | "
                    f"BR ≥ {br_cutoff}%"
                    "</span>"
                ),
                side="bottom"
            ),
            tickfont=dict(size=10)
        ),
        cmin=df["Confidence"].min(),
        cmax=df["Confidence"].max()
    )

    return fig
