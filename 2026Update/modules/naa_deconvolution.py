"""
Peak deconvolution via activity consistency (EM-like) for NAA.

Extracted from NAA_Sample_Analysis.ipynb (cell 25) and extended
with the tiered workflow: Tier A gets EM deconvolution, Tier B
gets proportional residual assignment.

No circular imports: this module imports only from:
  - naa_utils  (helpers)
  - naa_nuclear_data  (is_background, get_natural_abundance)
  - naa_filter  (compute_parent_rate)
  - numpy, pandas, dataclasses  (stdlib)
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from naa_utils import (
    as_list,
    as_float,
    br_to_frac,
    parse_isotope,
    normalise_isotope_name,
    get_ng_parent,
    get_np_parent,
    make_eff_cache,
)
from naa_nuclear_data import (
    is_background,
    get_natural_abundance,
)

logger = logging.getLogger(__name__)


# =====================================================================
#  Config
# =====================================================================

@dataclass
class DeconvConfig:
    """All tunables for the tiered deconvolution workflow."""

    # --- Energy matching ---
    delta_e: float = 5.0            # keV, peak-to-line matching tolerance

    # --- EM deconvolution ---
    n_iter: int = 10                # inner EM iterations per outer loop
    outer_iters: int = 3            # outer loop: re-tier and prune
    outer_stop_min_removed: int = 1 # stop outer loop if fewer rows pruned

    coh_temp: float = 0.8           # coherence temperature (softens Gaussian)
    w_floor: float = 1e-18          # minimum edge weight to avoid 0/0

    # --- Saturating SNR evidence ---
    snr_s0: float = 1.0             # SNR scale for saturation: w = SNR^2/(SNR^2+s0^2)
    w_min_line: float = 1e-4        # minimum per-line evidence weight

    # --- Escape peaks ---
    downweight_escape: float = 0.10 # multiply escape-peak weights by this

    # --- 511 keV annihilation peak ---
    skip_511: bool = True           # exclude 511 keV from edge table entirely
    tol_511_keV: float = 3.0       # matching window around 511 keV

    # --- Pruning (Tier A rows) ---
    enable_prune: bool = True
    min_lines_for_coherence: int = 2
    chi2red_max: float = 6.0
    evidence_mass_min: float = 300.0   # counts; raise to ~1000 for crowded spectra
    drop_frac_per_iter: float = 0.25   # fraction of bad rows to drop each iter

    # --- Peak-sharing prior ---
    expected_intensity_power: float = 1.5   # (BR*eff)^power weight for sharing

    # --- Tiering ---
    min_lines_tierA: int = 2           # NDetected >= this → Tier A
    multi_spec_min: int = 2            # isotope in >=N spectra → Tier A

    # --- Residual assignment (Tier B) ---
    residual_prior_power: float = 1.0  # (BR*eff)^power for Tier B prior
    residual_parent_rate_alpha: float = 0.5  # parent rate proxy weighting

    # --- Bucketing flags ---
    include_background: bool = False
    include_metastables: bool = True
    include_untraceable: bool = False   # no parent at all

    # --- Parent rate gate ---
    phi_th: float = 1.0            # relative thermal flux weight (ratio)
    phi_fast: float = 0.0          # relative fast flux weight (ratio)
    rate_proxy_abs_floor: float = 1e-8
    rate_proxy_quantile_floor: float = 0.05
    rate_proxy_keep_top_k: int = 1


# =====================================================================
#  Private helpers
# =====================================================================

def get_livetime(spectra_dict: Dict[str, Any], spec_label: str) -> float:
    spec = spectra_dict.get(str(spec_label))
    if spec is None:
        return np.nan
    lt = getattr(spec, "livetime", np.nan)
    try:
        return float(lt)
    except Exception:
        return np.nan


def eff_and_err(eff_func: Any, E: float) -> Tuple[float, float]:
    """Return (eff, eff_err) at energy E, clamped to (1e-12, 1.0)."""
    if eff_func is None:
        return 1.0, 0.0
    if hasattr(eff_func, "get_eff"):
        eff = float(eff_func.get_eff(E))
        eff_err = 0.0
        if hasattr(eff_func, "get_eff_error"):
            try:
                eff_err = float(eff_func.get_eff_error(E))
            except Exception:
                eff_err = 0.0
    else:
        eff = float(eff_func(E))
        eff_err = 0.0

    if not np.isfinite(eff) or eff <= 0:
        eff = 1.0
    if not np.isfinite(eff_err) or eff_err < 0:
        eff_err = 0.0
    eff = float(np.clip(eff, 1e-12, 1.0))
    return eff, eff_err


def line_activity(c: float, u: float, E: float, brf: float, t: float,
                   eff_func: Any) -> Tuple[float, float]:
    """Compute activity and uncertainty from a single line measurement."""
    if not (np.isfinite(c) and np.isfinite(u) and np.isfinite(E)
            and np.isfinite(brf) and np.isfinite(t)):
        return np.nan, np.nan
    if c < 0 or u < 0 or brf <= 0 or t <= 0:
        return np.nan, np.nan

    eff, eff_err = eff_and_err(eff_func, E)
    denom = eff * brf * t
    if not np.isfinite(denom) or denom <= 0:
        return np.nan, np.nan

    A = c / denom
    if c <= 0:
        return A, np.nan

    rel2 = (u / c) ** 2
    if eff > 0 and eff_err > 0:
        rel2 += (eff_err / eff) ** 2

    dA = abs(A) * np.sqrt(rel2) if rel2 > 0 else np.nan
    return A, dA


def snr_saturating_weight(count: float, unc: float,
                            s0: float = 1.0, w_min: float = 1e-6) -> float:
    """Return SNR-saturating evidence weight in (w_min, 1.0]."""
    try:
        c = float(count)
        u = float(unc)
    except Exception:
        return float(w_min)
    if not np.isfinite(c) or not np.isfinite(u) or u <= 0:
        return float(w_min)
    snr2 = (abs(c) / u) ** 2
    w = snr2 / (snr2 + float(s0) ** 2)
    if not np.isfinite(w) or w <= 0:
        return float(w_min)
    return float(np.clip(w, float(w_min), 1.0))


def weighted_mean_and_coherence(
    A: np.ndarray, dA: np.ndarray, w_evd: np.ndarray
) -> Tuple[float, float, float, float, int]:
    """
    Compute inverse-variance weighted mean with SNR-saturating weights.

    w_eff = w_evd / dA^2
    chi2red is normalized by DOF = max(n-1, 1).
    evidence_lines = sum(w_evd) in [0..NLines].

    Returns (Abar, dAbar, chi2red, evidence_lines, n_valid)
    """
    m = (np.isfinite(A) & np.isfinite(dA) & (dA > 0)
         & np.isfinite(w_evd) & (w_evd > 0))
    n = int(m.sum())
    if n == 0:
        return np.nan, np.nan, np.nan, 0.0, 0

    w_eff = w_evd[m] / (dA[m] ** 2)
    wsum = float(np.sum(w_eff))
    if not np.isfinite(wsum) or wsum <= 0:
        return np.nan, np.nan, np.nan, 0.0, 0

    Abar = float(np.sum(w_eff * A[m]) / wsum)
    dAbar = float(np.sqrt(1.0 / wsum))

    dof = max(n - 1, 1)
    chi2 = float(np.sum(w_eff * ((A[m] - Abar) ** 2)))
    chi2red = chi2 / dof

    evidence_lines = float(np.sum(w_evd[m]))
    return Abar, dAbar, chi2red, evidence_lines, n


# =====================================================================
#  build_peaks_df_from_peak_tables  (MISSING FUNCTION — implemented here)
# =====================================================================

def build_peaks_df_from_peak_tables(
    peak_tables: Dict[str, Any],
    method: str = "PF",
    peak_domain: str = "sub_peaks",
    escape_dict: Optional[Dict[str, Any]] = None,
    delta_e: float = 5.0,
) -> pd.DataFrame:
    """
    Build a flat DataFrame of detected peaks from run_peak_extraction() output.

    This is the missing bridge between peak_tables and the deconvolution
    input. It uses combined_peaks energies and the counts dict from the
    requested method to produce one row per (spectrum, peak_energy).

    Parameters
    ----------
    peak_tables : dict
        Output of ``run_peak_extraction()``.
    method : str
        Counting method key: "PF", "SideBand", or "Interpolation".
    peak_domain : str
        Which peak domain to use: "sub_peaks", "raw_only", or "all_peaks".
    escape_dict : dict, optional
        Escape peak map from ``find_escape_peaks()``. Used to flag SE/DE.
    delta_e : float
        Energy tolerance for escape flagging (keV).

    Returns
    -------
    pd.DataFrame with columns:
        Spectrum, PeakEnergy, PeakCounts, PeakUnc, IsEscape
    """
    combined_peaks = peak_tables.get("combined_peaks", {})
    counts_data = peak_tables.get("counts", {})

    if method not in counts_data:
        # Fallback: try the first available method
        available = list(counts_data.keys())
        if not available:
            logger.warning("No counting methods in peak_tables['counts']. "
                           "Returning empty peaks_df.")
            return pd.DataFrame(columns=[
                "Spectrum", "PeakEnergy", "PeakCounts", "PeakUnc", "IsEscape"
            ])
        method = available[0]
        logger.warning(f"Method not found; using '{method}' instead.")

    counts_by_spec, uncs_by_spec = counts_data[method]

    rows = []
    for spec_label, domain_dict in combined_peaks.items():
        energies = domain_dict.get(peak_domain, [])
        if not energies:
            # Fall back to all_peaks
            energies = domain_dict.get("all_peaks", [])

        # Per-spectrum escape map
        esc_energies = np.array([], float)
        if escape_dict and spec_label in escape_dict:
            esc_map = escape_dict[spec_label]
            if isinstance(esc_map, dict):
                esc_energies = np.array(list(esc_map.keys()), float)

        spec_counts = counts_by_spec.get(spec_label, {})
        spec_uncs = uncs_by_spec.get(spec_label, {})

        for E in energies:
            try:
                E = float(E)
            except Exception:
                continue
            if not np.isfinite(E):
                continue

            # Look up counts — peak_tables stores domain-keyed or flat arrays
            # Try domain key first, then sub_peaks, then raw_only
            c = np.nan
            u = np.nan
            for dom_key in [peak_domain, "sub_peaks", "raw_only", "all_peaks"]:
                c_arr = spec_counts.get(dom_key)
                u_arr = spec_uncs.get(dom_key)
                if c_arr is not None and u_arr is not None:
                    c_arr = np.asarray(c_arr, float)
                    u_arr = np.asarray(u_arr, float)
                    e_arr = np.asarray(
                        combined_peaks[spec_label].get(dom_key, energies), float
                    )
                    # Match by energy index
                    idx = np.where(np.abs(e_arr - E) <= delta_e)[0]
                    if idx.size > 0:
                        best = idx[np.argmin(np.abs(e_arr[idx] - E))]
                        if best < len(c_arr):
                            c = float(c_arr[best])
                            u = float(u_arr[best]) if best < len(u_arr) else np.nan
                            break

            # Fallback: if counts still nan, use sqrt(max(c,1))
            if np.isfinite(c) and not np.isfinite(u):
                u = np.sqrt(max(c, 1.0))

            is_escape = bool(esc_energies.size > 0
                             and np.any(np.abs(esc_energies - E) <= delta_e))

            rows.append({
                "Spectrum": spec_label,
                "PeakEnergy": E,
                "PeakCounts": c,
                "PeakUnc": u,
                "IsEscape": is_escape,
            })

    df = pd.DataFrame(rows, columns=[
        "Spectrum", "PeakEnergy", "PeakCounts", "PeakUnc", "IsEscape"
    ])

    # Validation
    n_nan_counts = df["PeakCounts"].isna().sum()
    n_nan_uncs = df["PeakUnc"].isna().sum()
    if n_nan_counts > 0:
        pct = n_nan_counts / max(len(df), 1) * 100
        logger.warning(
            f"build_peaks_df: {n_nan_counts}/{len(df)} ({pct:.0f}%) "
            f"rows have NaN PeakCounts. Check counting method '{method}' and "
            f"peak_domain '{peak_domain}'."
        )

    logger.info(
        f"build_peaks_df: {len(df)} peaks across {df['Spectrum'].nunique()} spectra "
        f"[method={method}, domain={peak_domain}]"
    )
    return df


# =====================================================================
#  Bucketing + Enrichment
# =====================================================================

def enrich_candidates(
    candidates: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    cfg: DeconvConfig,
) -> pd.DataFrame:
    """
    Add enrichment columns to candidates DataFrame.

    Adds: NGParent, NPParent, IsBackground, IsMetastable,
          NGParentAbun, NPParentAbun.

    Parameters
    ----------
    candidates : pd.DataFrame
        Output of build_isotope_candidates().
    nuclear_data : dict
        Output of load_nuclear_data().
    cfg : DeconvConfig
        Config (unused here, kept for signature consistency).

    Returns
    -------
    pd.DataFrame with enrichment columns added.
    """
    df = candidates.copy()
    bg_set = nuclear_data.get("background_isotopes", set())
    abund_dict = nuclear_data.get("natural_abundance", {})

    isos = df["Isotope"].astype(str)

    # IsBackground
    df["IsBackground"] = isos.apply(lambda x: is_background(x, bg_set))

    # IsMetastable — uses parse_isotope from naa_utils
    def _is_meta(iso: str) -> bool:
        _, _, meta = parse_isotope(iso)
        return bool(meta)

    df["IsMetastable"] = isos.apply(_is_meta)

    # NGParent and NPParent
    df["NGParent"] = isos.apply(get_ng_parent)
    df["NPParent"] = isos.apply(get_np_parent)

    # Natural abundances for parents
    def _abun(parent_name):
        if parent_name is None:
            return np.nan
        return get_natural_abundance(parent_name, abund_dict)

    df["NGParentAbun"] = df["NGParent"].apply(_abun)
    df["NPParentAbun"] = df["NPParent"].apply(_abun)

    return df


def assign_buckets(
    df: pd.DataFrame,
    cfg: DeconvConfig,
) -> pd.DataFrame:
    """
    Assign each candidate to a bucket:
        background, metastable, untraceable, traceable_ground.

    Adds column: Bucket
    """
    df = df.copy()

    def _bucket(row):
        if row.get("IsBackground", False):
            return "background"
        if row.get("IsMetastable", False):
            return "metastable"
        has_ng = (row.get("NGParent") is not None
                  and np.isfinite(float(row.get("NGParentAbun") or np.nan))
                  and float(row.get("NGParentAbun") or 0) > 0)
        has_np = (row.get("NPParent") is not None
                  and np.isfinite(float(row.get("NPParentAbun") or np.nan))
                  and float(row.get("NPParentAbun") or 0) > 0)
        if has_ng or has_np:
            return "traceable_ground"
        return "untraceable"

    df["Bucket"] = df.apply(_bucket, axis=1)
    return df


def compute_parent_rate_proxy(
    row: pd.Series,
    xs_lut: pd.DataFrame,
    phi_th: float = 1.0,
    phi_fast: float = 0.0,
) -> float:
    """
    Compute flux-weighted parent reaction rate proxy for one row.

    Rate = Abundance_parent * (phi_th*XSth + phi_fast*XSfast) / (phi_th+phi_fast)

    Uses the max of NG and NP rates when both exist.
    """
    def _xs(parent):
        if parent is None:
            return np.nan, np.nan
        # Normalise to match LUT format (e.g. "Na-23")
        elt, mass, _ = parse_isotope(parent)
        if elt is None or mass is None:
            return np.nan, np.nan
        key_hyph = f"{elt.capitalize()}-{mass}"
        key_norm = normalise_isotope_name(parent)

        xs_th = np.nan
        xs_fast = np.nan
        for key in [key_hyph, key_norm, parent]:
            match = xs_lut[xs_lut["isotope"].astype(str).str.strip() == key]
            if not match.empty:
                row_xs = match.iloc[0]
                xs_col = next(
                    (c for c in ["xs_barns", "XS_barns", "XSth", "thermal_xs"] if c in row_xs.index),
                    None
                )
                fast_col = next(
                    (c for c in ["xs_fast_barns", "XSfast", "fast_xs"] if c in row_xs.index),
                    None
                )
                if xs_col:
                    xs_th = as_float(row_xs[xs_col])
                if fast_col:
                    xs_fast = as_float(row_xs[fast_col])
                break
        return xs_th, xs_fast

    ng_parent = row.get("NGParent")
    np_parent = row.get("NPParent")
    ng_abun = as_float(row.get("NGParentAbun", np.nan))
    np_abun = as_float(row.get("NPParentAbun", np.nan))

    phi_sum = max(phi_th + phi_fast, 1e-20)

    rates = []
    if ng_parent and np.isfinite(ng_abun) and ng_abun > 0:
        xs_th, xs_fast = _xs(ng_parent)
        if not np.isfinite(xs_th):
            xs_th = 0.0
        if not np.isfinite(xs_fast):
            xs_fast = 0.0
        xs_eff = (phi_th * xs_th + phi_fast * xs_fast) / phi_sum
        r = ng_abun * xs_eff
        if np.isfinite(r) and r > 0:
            rates.append(r)

    if np_parent and np.isfinite(np_abun) and np_abun > 0:
        xs_th, xs_fast = _xs(np_parent)
        if not np.isfinite(xs_th):
            xs_th = 0.0
        if not np.isfinite(xs_fast):
            xs_fast = 0.0
        xs_eff = (phi_th * xs_th + phi_fast * xs_fast) / phi_sum
        r = np_abun * xs_eff
        if np.isfinite(r) and r > 0:
            rates.append(r)

    return max(rates) if rates else np.nan


def apply_parent_rate_gate(
    df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    cfg: DeconvConfig,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply parent-rate proxy gate to traceable_ground candidates.

    Metastable and untraceable candidates pass through unchanged.
    Background candidates are already dropped before calling this.

    Returns (gated_df, dropped_df).
    """
    xs_lut = nuclear_data.get("xs_lut", pd.DataFrame())

    traceable = df[df["Bucket"] == "traceable_ground"].copy()
    others = df[df["Bucket"] != "traceable_ground"]

    if traceable.empty:
        return df, pd.DataFrame()

    traceable["ParentRateProxy"] = traceable.apply(
        lambda r: compute_parent_rate_proxy(r, xs_lut, cfg.phi_th, cfg.phi_fast),
        axis=1
    )

    # Per-isotope gate: keep top_k and those above abs_floor + quantile
    keep_idx = set()
    for iso, g in traceable.groupby("Isotope"):
        rates = g["ParentRateProxy"].dropna()
        if rates.empty:
            # No rate computable → keep (data missing, not necessarily bad)
            keep_idx.update(g.index.tolist())
            continue

        q_floor = rates.quantile(cfg.rate_proxy_quantile_floor)
        above_q = g[g["ParentRateProxy"] >= q_floor].index.tolist()
        above_abs = g[g["ParentRateProxy"] >= cfg.rate_proxy_abs_floor].index.tolist()
        top_k = g.nlargest(cfg.rate_proxy_keep_top_k, "ParentRateProxy",
                           keep="all").index.tolist()

        keep_idx.update(above_q)
        keep_idx.update(above_abs)
        keep_idx.update(top_k)

    kept = traceable[traceable.index.isin(keep_idx)]
    dropped = traceable[~traceable.index.isin(keep_idx)]

    n_nan = traceable["ParentRateProxy"].isna().sum()
    n_traceable = len(traceable)
    if verbose:
        logger.info(
            f"  Parent-rate gate: {len(kept)}/{n_traceable} traceable kept, "
            f"{len(dropped)} dropped | {n_nan} had no XS data (kept by default)"
        )
        if n_nan / max(n_traceable, 1) > 0.5:
            logger.warning(
                "  >50% of traceable candidates had no XS data. "
                "Gate effectiveness is reduced. Check xs_lut coverage."
            )

    gated = pd.concat([others, kept], ignore_index=True)
    return gated, dropped


# =====================================================================
#  Tiering
# =====================================================================

def assign_tiers(
    df: pd.DataFrame,
    cfg: DeconvConfig,
) -> pd.DataFrame:
    """
    Assign Tier A or Tier B to each candidate.

    Tier A criteria (any one satisfied):
      1. NDetectedLines >= min_lines_tierA
      2. Isotope appears in >= multi_spec_min spectra (multi-spectrum support)

    Tier B: everything else (primarily single-line candidates).

    Adds columns: Tier, TierReason.
    """
    df = df.copy()

    # Multi-spectrum support lookup
    if "Isotope" in df.columns and "Spectrum" in df.columns:
        spec_count = df.groupby("Isotope")["Spectrum"].nunique()
    else:
        spec_count = pd.Series(dtype=int)

    def _n_detected(det_energies):
        """Count valid detected energies."""
        det = as_list(det_energies)
        return sum(1 for e in det if e is not None and np.isfinite(float(e)))

    # Vectorized tier assignment
    n_det_col = df["DetectedEnergies"].apply(
        lambda x: _n_detected(x) if x is not None else 0
    )
    n_specs_col = df["Isotope"].map(spec_count).fillna(0).astype(int)

    nlines_mask = n_det_col >= cfg.min_lines_tierA
    multispec_mask = (~nlines_mask) & (n_specs_col >= cfg.multi_spec_min)

    df["Tier"] = np.where(nlines_mask | multispec_mask, "A", "B")
    df["TierReason"] = np.where(
        nlines_mask,
        f"NLines>={cfg.min_lines_tierA}",
        np.where(
            multispec_mask,
            "MultiSpec(n=" + n_specs_col.astype(str) + ")",
            "SingleLine",
        ),
    )
    return df


# =====================================================================
#  Edge table building (shared between Tier A and Tier B)
# =====================================================================

def assign_peak_ids(peaks_df: pd.DataFrame) -> pd.DataFrame:
    peaks = peaks_df.copy()
    if "PeakID" not in peaks.columns:
        peaks = peaks.sort_values(["Spectrum", "PeakEnergy"]).reset_index(drop=True)
        peaks["PeakID"] = peaks.groupby("Spectrum").cumcount().astype(int)
    return peaks


def map_lines_to_peaks(
    edges: pd.DataFrame, peaks: pd.DataFrame, delta_e: float,
    delta_e_ext: float = None,
    median_offset: float = 0.0,
) -> pd.DataFrame:
    """Match each candidate line (DetE) to the nearest peak.

    Uses delta_e_ext (if provided) as the acceptance gate so that
    lines slightly beyond delta_e still get matched.  MatchDist is
    recorded so downstream code can penalize wide matches via a
    Gaussian quality factor.

    median_offset : float
        Systematic calibration shift (keV).  Detected peak energies
        are corrected by subtracting this value before computing
        distances.  E.g. offset = -1.79 → peaks shift +1.79 keV.
        The actual PeakEnergy values are NOT modified.
    """
    gate = float(delta_e_ext) if delta_e_ext is not None else float(delta_e)
    _offset = float(median_offset) if median_offset else 0.0
    out = edges.copy()
    out["PeakID"] = -1
    out["MatchDist"] = np.nan

    for spec, g in out.groupby("Spectrum", sort=False):
        p = peaks.loc[peaks["Spectrum"] == spec, ["PeakID", "PeakEnergy"]]
        if p.empty:
            continue
        p = p.sort_values("PeakEnergy").reset_index(drop=True)
        pE = p["PeakEnergy"].values.astype(float) - _offset  # calibration correction
        pID = p["PeakID"].values.astype(int)

        idxs = g.index.values
        detE = g["DetE"].values.astype(float)

        ins = np.searchsorted(pE, detE, side="left")
        ins = np.clip(ins, 0, len(pE) - 1)
        left = np.clip(ins - 1, 0, len(pE) - 1)
        right = ins

        dleft = np.abs(detE - pE[left])
        dright = np.abs(detE - pE[right])

        choose_right = dright <= dleft
        best_idx = np.where(choose_right, right, left)
        best_dist = np.where(choose_right, dright, dleft)

        pid_assigned = np.where(best_dist <= gate, pID[best_idx], -1)
        out.loc[idxs, "PeakID"] = pid_assigned
        out.loc[idxs, "MatchDist"] = best_dist

    out["PeakID"] = out["PeakID"].astype(int)
    out = out[out["PeakID"] >= 0]
    return out


def explode_edges(
    candidates: pd.DataFrame,
    spectra_dict: Dict[str, Any],
    skip_511: bool = False,
    tol_511_keV: float = 3.0,
) -> pd.DataFrame:
    """Explode candidate rows into one row per detected line (edge table)."""
    edges = []
    cdf = candidates.reset_index(drop=True)

    for rid, r in cdf.iterrows():
        spec = r.get("Spectrum")
        iso = r.get("Isotope")
        dom = r.get("PeakDomain")
        tier = r.get("Tier", "B")

        detE = as_list(r.get("DetectedEnergies", []))
        cnts = as_list(r.get("Counts", []))
        uncs = as_list(r.get("Uncertainties", []))
        brs = as_list(r.get("BranchingRatios", []))
        esc = as_list(r.get("EscapeFlags", []))
        quals = as_list(r.get("MatchQualities", []))
        esc_quals = as_list(r.get("EscapeQualities", []))

        n = min(len(detE), len(cnts), len(uncs), len(brs))
        t = get_livetime(spectra_dict, spec)

        for i in range(n):
            try:
                E = float(detE[i])

                # 511 keV annihilation: not diagnostic for any isotope
                if skip_511 and abs(E - 511.0) <= tol_511_keV:
                    continue

                c = float(cnts[i])
                u = float(uncs[i])
                brf = br_to_frac(brs[i])
                eflag = int(esc[i]) if i < len(esc) and esc[i] is not None else 0
                q_val = float(quals[i]) if i < len(quals) and quals[i] is not None else 1.0
                eq_val = float(esc_quals[i]) if i < len(esc_quals) and esc_quals[i] is not None else 1.0
                edges.append((rid, spec, iso, dom, tier, i, E, c, u, brf, t, eflag, q_val, eq_val))
            except Exception:
                continue

    return pd.DataFrame(edges, columns=[
        "RowID", "Spectrum", "Isotope", "PeakDomain", "Tier",
        "LineIdx", "DetE", "Count_raw", "Unc_raw", "BRfrac",
        "Livetime", "EscapeFlag", "MatchQuality", "EscapeQuality",
    ])


# =====================================================================
#  Tier A: EM deconvolution on contested peaks
# =====================================================================

def deconvolve_tier_a(
    candidates: pd.DataFrame,
    peaks_df: pd.DataFrame,
    spectra_dict: Dict[str, Any],
    eff_func: Any,
    cfg: Optional[DeconvConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run EM-like deconvolution on Tier A candidates only.

    Tier B candidates are NOT included in the optimization and cannot
    pull counts away from Tier A.

    Parameters
    ----------
    candidates : pd.DataFrame
        Must have Tier column (assign_tiers() output). Operates per spectrum.
    peaks_df : pd.DataFrame
        From build_peaks_df_from_peak_tables(). Columns: Spectrum, PeakEnergy,
        PeakCounts, PeakUnc.
    spectra_dict : dict
        {spec_label: Spectrum} for livetime.
    eff_func : Any
        Efficiency object with get_eff(E).
    cfg : DeconvConfig, optional
        Defaults to DeconvConfig() if None.

    Returns
    -------
    (refined_df, edges_df, peaks_used)
        refined_df: candidates with added deconv columns
            AvgActivity_refined, AvgActivityUnc_refined, Chi2Red_refined,
            EvidenceLines_refined, EvidenceMass_refined, NLines_refined, Keep
        edges_df: per-line assignments (PeakID, c_assigned, u_assigned, ...)
        peaks_used: peak_df subset that was matched
    """
    if cfg is None:
        cfg = DeconvConfig()

    refined_all = []
    edges_all = []
    peaks_all = []

    peaks_df2 = assign_peak_ids(peaks_df)

    for spec, cand_s in candidates.groupby("Spectrum", sort=False):
        cand_s = cand_s.reset_index(drop=True)
        cand_s["RowID"] = cand_s.index

        peaks_s = peaks_df2.loc[peaks_df2["Spectrum"] == spec]

        # Split into Tier A and Tier B for this spectrum
        tier_a_mask = cand_s.get("Tier", "B") == "A"
        cand_a = cand_s[tier_a_mask]
        cand_b = cand_s[~tier_a_mask]

        if peaks_s.empty or cand_a.empty:
            # No deconv possible: mark all as Keep=True, no deconv metrics
            out = cand_s.drop(columns=["RowID"], errors="ignore")
            for col in [
                "AvgActivity_refined", "AvgActivityUnc_refined",
                "Chi2Red_refined", "EvidenceLines_refined",
                "EvidenceMass_refined", "NLines_refined",
            ]:
                out[col] = np.nan
            out["Keep"] = True
            refined_all.append(out)
            continue

        spec_dict = {spec: spectra_dict.get(spec)}
        edges_a = explode_edges(
            cand_a, spec_dict,
            skip_511=cfg.skip_511, tol_511_keV=cfg.tol_511_keV,
        )
        if edges_a.empty:
            out = cand_s.drop(columns=["RowID"], errors="ignore")
            for col in [
                "AvgActivity_refined", "AvgActivityUnc_refined",
                "Chi2Red_refined", "EvidenceLines_refined",
                "EvidenceMass_refined", "NLines_refined",
            ]:
                out[col] = np.nan
            out["Keep"] = True
            refined_all.append(out)
            continue

        edges_a = map_lines_to_peaks(edges_a, peaks_s, delta_e=cfg.delta_e,
                                      delta_e_ext=getattr(cfg, "delta_e_ext", None),
                                      median_offset=getattr(cfg, "median_offset", 0.0))
        if edges_a.empty:
            out = cand_s.drop(columns=["RowID"], errors="ignore")
            for col in [
                "AvgActivity_refined", "AvgActivityUnc_refined",
                "Chi2Red_refined", "EvidenceLines_refined",
                "EvidenceMass_refined", "NLines_refined",
            ]:
                out[col] = np.nan
            out["Keep"] = True
            refined_all.append(out)
            continue

        edges_a = edges_a.merge(
            peaks_s[["Spectrum", "PeakID", "PeakEnergy", "PeakCounts", "PeakUnc"]],
            on=["Spectrum", "PeakID"],
            how="left",
        ).reset_index(drop=True)

        # Compute per-edge denom = eff * brf * livetime
        effs, efferrs, denoms = [], [], []
        for E, brf, t in zip(
            edges_a["DetE"].values, edges_a["BRfrac"].values, edges_a["Livetime"].values
        ):
            eff, eff_err = eff_and_err(eff_func, float(E))
            effs.append(eff)
            efferrs.append(eff_err)
            den = (
                eff * float(brf) * float(t)
                if (np.isfinite(float(brf)) and float(brf) > 0
                    and np.isfinite(float(t)) and float(t) > 0)
                else np.nan
            )
            denoms.append(den)
        edges_a["eff"] = np.array(effs, float)
        edges_a["eff_err"] = np.array(efferrs, float)
        edges_a["denom"] = np.array(denoms, float)

        # Initial prior weight for peak-sharing: (BR*eff)^power
        base_w = (
            edges_a["BRfrac"].astype(float).clip(lower=0)
            * edges_a["eff"].astype(float).clip(lower=0)
        ) ** float(cfg.expected_intensity_power)
        base_w = (
            base_w.replace([np.inf, -np.inf], np.nan)
            .fillna(0.0).clip(lower=float(cfg.w_floor))
        )
        edges_a["w_edge"] = base_w

        # Initialize fractional peak assignment
        wsum0 = edges_a.groupby("PeakID")["w_edge"].transform("sum")
        edges_a["frac_peak"] = np.where(wsum0 > 0, edges_a["w_edge"] / wsum0, 0.0)
        edges_a["c_assigned"] = edges_a["PeakCounts"] * edges_a["frac_peak"]
        edges_a["u_assigned"] = edges_a["PeakUnc"] * edges_a["frac_peak"]

        keep_rows = np.ones(len(cand_a), dtype=bool)

        # ── Outer loop: re-tier after pruning ──
        for outer_iter in range(cfg.outer_iters):
            rows_removed_this_outer = 0

            # ── Inner EM iterations ──
            for it in range(cfg.n_iter):
                # Vectorized line activity computation
                _c = edges_a["c_assigned"].values.astype(float)
                _u = edges_a["u_assigned"].values.astype(float)
                _eff_arr = edges_a["eff"].values.astype(float)
                _eff_err_arr = edges_a["eff_err"].values.astype(float)
                _brf = edges_a["BRfrac"].values.astype(float)
                _lt = edges_a["Livetime"].values.astype(float)
                _denom_arr = edges_a["denom"].values.astype(float)

                # Activity = c / (eff * brf * livetime) = c / denom
                _valid = (
                    np.isfinite(_c) & np.isfinite(_u) & np.isfinite(_brf)
                    & np.isfinite(_lt) & np.isfinite(_denom_arr)
                    & (_c >= 0) & (_u >= 0) & (_brf > 0) & (_lt > 0)
                    & (_denom_arr > 0)
                )
                A_line = np.where(_valid, _c / _denom_arr, np.nan)
                # Uncertainty: dA = A * sqrt((u/c)^2 + (eff_err/eff)^2)
                _rel2 = np.where((_c > 0) & _valid, (_u / np.where(_c > 0, _c, 1.0)) ** 2, 0.0)
                _eff_rel2 = np.where(
                    (_eff_arr > 0) & (_eff_err_arr > 0),
                    (_eff_err_arr / np.where(_eff_arr > 0, _eff_arr, 1.0)) ** 2,
                    0.0,
                )
                _total_rel2 = _rel2 + _eff_rel2
                dA_line = np.where(
                    _valid & (_total_rel2 > 0) & (_c > 0),
                    np.abs(A_line) * np.sqrt(_total_rel2),
                    np.nan,
                )

                # Vectorized SNR-saturating weight
                _snr2 = np.where(
                    np.isfinite(_c) & np.isfinite(_u) & (_u > 0),
                    (np.abs(_c) / np.where(_u > 0, _u, 1.0)) ** 2,
                    0.0,
                )
                _s0_sq = float(cfg.snr_s0) ** 2
                _w_min = float(cfg.w_min_line)
                w_line = np.where(
                    (_snr2 + _s0_sq) > 0,
                    np.clip(_snr2 / (_snr2 + _s0_sq), _w_min, 1.0),
                    _w_min,
                )
                # Escape flag downweight
                _esc_flags = edges_a["EscapeFlag"].values.astype(int)
                _esc_quals = edges_a["EscapeQuality"].values.astype(float)
                _esc_mask = _esc_flags != 0
                w_line = np.where(
                    _esc_mask,
                    w_line * float(cfg.downweight_escape) * _esc_quals,
                    w_line,
                )
                w_line = np.maximum(w_line, _w_min)
                mass_line = np.maximum(_c, 0.0) * w_line

                edges_a["A_line"] = A_line
                edges_a["dA_line"] = dA_line
                edges_a["w_line_evd"] = w_line
                edges_a["EvidenceMass_line"] = mass_line

                # Row-level metrics
                rows_m = []
                for rid, g in edges_a.groupby("RowID", sort=False):
                    Abar, dAbar, chi2red, ev_lines, n = weighted_mean_and_coherence(
                        g["A_line"].values, g["dA_line"].values,
                        g["w_line_evd"].values,
                    )
                    ev_mass = float(np.nansum(g["EvidenceMass_line"].values))
                    rows_m.append((rid, Abar, dAbar, chi2red, ev_lines, ev_mass, n))
                rm = pd.DataFrame(
                    rows_m,
                    columns=["RowID", "A_row", "dA_row", "Chi2Red",
                             "EvidenceLines", "EvidenceMass", "NLines"],
                ).set_index("RowID")

                # Update edge weights (coherence-softened) — vectorized
                _n_edges = len(edges_a)
                _w_floor = float(cfg.w_floor)
                w_new = np.full(_n_edges, _w_floor, dtype=float)

                _rids = edges_a["RowID"].astype(int).values
                _kept = keep_rows[_rids]                    # bool mask: row still alive
                _denom_arr = edges_a["denom"].astype(float).values.copy()
                _valid_denom = np.isfinite(_denom_arr) & (_denom_arr > 0)
                _active = _kept & _valid_denom              # rows we compute weights for

                # Zero out pruned rows
                w_new[~_kept] = 0.0
                # Non-active but kept rows stay at w_floor (already set)

                if _active.any():
                    # --- w_prior: (BRfrac * eff) ^ power, floored ---
                    _br = edges_a["BRfrac"].astype(float).values.copy()
                    _ef = edges_a["eff"].astype(float).values.copy()
                    _wp = np.power(
                        np.clip(_br, 0, None) * np.clip(_ef, 0, None),
                        float(cfg.expected_intensity_power),
                    )
                    _wp = np.where(np.isfinite(_wp) & (_wp > 0), _wp, _w_floor)

                    # --- Arow lookup via rm index (vectorized reindex) ---
                    _Arow_s = rm["A_row"].reindex(_rids).values if not rm.empty else np.zeros(_n_edges)
                    _Arow = np.where(np.isfinite(_Arow_s), _Arow_s, 0.0)

                    _pred_counts = np.maximum(_Arow, 0.0) * _denom_arr

                    # --- coherence ---
                    _pc = edges_a["PeakCounts"].astype(float).values.copy()
                    _pu = edges_a["PeakUnc"].astype(float).values.copy()
                    _A_full = _pc / np.where(_denom_arr > 0, _denom_arr, np.nan)
                    _dA_full = np.where(
                        np.isfinite(_pu) & (_pu > 0),
                        _pu / np.where(_denom_arr > 0, _denom_arr, np.nan),
                        np.nan,
                    )
                    _coh_temp = max(float(cfg.coh_temp), 1e-18)
                    _can_coh = (
                        np.isfinite(_Arow) & np.isfinite(_dA_full) & (_dA_full > 0)
                    )
                    _rstd = np.where(
                        _can_coh,
                        (_A_full - _Arow) / np.where(_dA_full > 0, _dA_full, 1.0),
                        0.0,
                    )
                    _coh = np.where(
                        _can_coh,
                        np.exp(-0.5 * _rstd ** 2 / _coh_temp),
                        1.0,
                    )

                    # --- escape multiplier ---
                    _eflags = edges_a["EscapeFlag"].fillna(0).astype(int).values
                    _equals = edges_a["EscapeQuality"].fillna(1.0).astype(float).values
                    _esc_mult = np.where(
                        _eflags != 0,
                        float(cfg.downweight_escape) * _equals,
                        1.0,
                    )

                    # --- SNR saturating weight (vectorized) ---
                    _s0 = float(cfg.snr_s0)
                    _w_min_line = float(cfg.w_min_line)
                    _snr2 = np.where(
                        np.isfinite(_pc) & np.isfinite(_pu) & (_pu > 0),
                        (np.abs(_pc) / np.where(_pu > 0, _pu, 1.0)) ** 2,
                        0.0,
                    )
                    _w_peak_evd = np.where(
                        _snr2 > 0,
                        np.clip(_snr2 / (_snr2 + _s0 ** 2), _w_min_line, 1.0),
                        _w_min_line,
                    )
                    _w_peak_evd = np.where(
                        np.isfinite(_w_peak_evd) & (_w_peak_evd > 0),
                        _w_peak_evd,
                        _w_min_line,
                    )

                    # --- combine ---
                    _combined = _wp * _pred_counts * _coh * _esc_mult * _w_peak_evd
                    w_new[_active] = np.maximum(_combined[_active], _w_floor)

                edges_a["w_edge"] = w_new
                wsum = edges_a.groupby("PeakID")["w_edge"].transform("sum")
                edges_a["frac_peak"] = np.where(wsum > 0, edges_a["w_edge"] / wsum, 0.0)
                edges_a["c_assigned"] = edges_a["PeakCounts"] * edges_a["frac_peak"]
                edges_a["u_assigned"] = edges_a["PeakUnc"] * edges_a["frac_peak"]

                # Pruning
                if cfg.enable_prune:
                    bad = (
                        (rm["NLines"] >= int(cfg.min_lines_for_coherence))
                        & (
                            (rm["Chi2Red"] > float(cfg.chi2red_max))
                            | (rm["EvidenceMass"] < float(cfg.evidence_mass_min))
                        )
                    )
                    bad_ids = rm.index[bad].tolist()
                    if bad_ids and float(cfg.drop_frac_per_iter) > 0:
                        score = (
                            rm.loc[bad_ids, "Chi2Red"].fillna(np.inf)
                            / rm.loc[bad_ids, "EvidenceMass"]
                            .replace(0, np.nan).fillna(1e-12)
                        )
                        k = max(1, int(len(score) * float(cfg.drop_frac_per_iter)))
                        drop_ids = (
                            score.sort_values(ascending=False).head(k).index.tolist()
                        )
                    else:
                        drop_ids = bad_ids

                    if drop_ids:
                        for rid in drop_ids:
                            keep_rows[int(rid)] = False
                            rows_removed_this_outer += 1
                    else:
                        break

            # Outer loop stop criterion
            logger.debug(
                f"  Outer iter {outer_iter}: {rows_removed_this_outer} Tier A rows pruned"
            )
            if rows_removed_this_outer < cfg.outer_stop_min_removed:
                logger.debug(
                    f"  Outer loop converged at iter {outer_iter} "
                    f"(removed={rows_removed_this_outer} < stop={cfg.outer_stop_min_removed})"
                )
                break

        # Final row metrics for Tier A
        rows_final = []
        for rid, g in edges_a.groupby("RowID", sort=False):
            Abar, dAbar, chi2red, ev_lines, n = weighted_mean_and_coherence(
                g["A_line"].values, g["dA_line"].values, g["w_line_evd"].values,
            )
            ev_mass = float(np.nansum(g["EvidenceMass_line"].values))
            rows_final.append((rid, Abar, dAbar, chi2red, ev_lines, ev_mass, n))

        rm_final = pd.DataFrame(
            rows_final,
            columns=[
                "RowID", "AvgActivity_refined", "AvgActivityUnc_refined",
                "Chi2Red_refined", "EvidenceLines_refined",
                "EvidenceMass_refined", "NLines_refined",
            ],
        )

        # ── Residual assignment for Tier B ──
        # For each peak, compute residual = PeakCounts - sum(Tier A assigned)
        tier_a_assigned = (
            edges_a.groupby("PeakID")["c_assigned"].sum().rename("TierA_assigned")
        )

        if not cand_b.empty:
            edges_b = explode_edges(
                cand_b, spec_dict,
                skip_511=cfg.skip_511, tol_511_keV=cfg.tol_511_keV,
            )
            if not edges_b.empty:
                edges_b = map_lines_to_peaks(edges_b, peaks_s, delta_e=cfg.delta_e,
                                              delta_e_ext=getattr(cfg, "delta_e_ext", None),
                                              median_offset=getattr(cfg, "median_offset", 0.0))

            if not edges_b.empty:
                edges_b = edges_b.merge(
                    peaks_s[["Spectrum", "PeakID", "PeakEnergy",
                              "PeakCounts", "PeakUnc"]],
                    on=["Spectrum", "PeakID"], how="left",
                ).reset_index(drop=True)

                # Attach eff
                effs_b, denoms_b = [], []
                for E, brf, t in zip(
                    edges_b["DetE"].values, edges_b["BRfrac"].values,
                    edges_b["Livetime"].values
                ):
                    eff_b, _ = eff_and_err(eff_func, float(E))
                    effs_b.append(eff_b)
                    den_b = (
                        eff_b * float(brf) * float(t)
                        if np.isfinite(float(brf)) and float(brf) > 0
                        and np.isfinite(float(t)) and float(t) > 0
                        else np.nan
                    )
                    denoms_b.append(den_b)
                edges_b["eff"] = np.array(effs_b, float)
                edges_b["denom"] = np.array(denoms_b, float)

                # Residual counts per peak
                edges_b["TierA_assigned"] = (
                    edges_b["PeakID"].map(tier_a_assigned).fillna(0.0)
                )
                edges_b["Residual"] = np.maximum(
                    edges_b["PeakCounts"] - edges_b["TierA_assigned"], 0.0
                )

                # Prior weight for Tier B
                w_prior_b = (
                    edges_b["BRfrac"].astype(float).clip(lower=0)
                    * edges_b["eff"].astype(float).clip(lower=0)
                ) ** float(cfg.residual_prior_power)
                w_prior_b = (
                    w_prior_b.replace([np.inf, -np.inf], np.nan)
                    .fillna(float(cfg.w_floor)).clip(lower=float(cfg.w_floor))
                )
                edges_b["w_prior"] = w_prior_b

                # Normalize within peak
                wsum_b = edges_b.groupby("PeakID")["w_prior"].transform("sum")
                edges_b["frac_residual"] = np.where(
                    wsum_b > 0, edges_b["w_prior"] / wsum_b, 0.0
                )
                edges_b["c_assigned"] = edges_b["Residual"] * edges_b["frac_residual"]
                # Propagate original peak uncertainty through residual fraction,
                # with Poisson floor from assigned counts in quadrature
                _u_peak_b = edges_b["PeakUnc"].astype(float) * edges_b["frac_residual"]
                _u_pois_b = np.sqrt(np.maximum(edges_b["c_assigned"], 1.0))
                edges_b["u_assigned"] = np.sqrt(_u_peak_b ** 2 + _u_pois_b ** 2)

                edges_all.append(edges_b)

                # Tier B row metrics (simple, no coherence optimization)
                rows_b = []
                for rid, g in edges_b.groupby("RowID", sort=False):
                    w_evd_b = g["BRfrac"].astype(float).clip(lower=0).values
                    w_evd_b = np.where(w_evd_b > 0, 1.0, float(cfg.w_min_line))
                    A_b, dA_b = [], []
                    for _, rb in g.iterrows():
                        a, da = line_activity(
                            float(rb["c_assigned"]), float(rb["u_assigned"]),
                            float(rb["DetE"]), float(rb["BRfrac"]),
                            float(rb["Livetime"]), eff_func,
                        )
                        A_b.append(a)
                        dA_b.append(da)
                    Abar_b, dAbar_b, chi2_b, evl_b, n_b = weighted_mean_and_coherence(
                        np.array(A_b, float), np.array(dA_b, float), w_evd_b,
                    )
                    ev_mass_b = float(np.nansum(g["c_assigned"].values))
                    rows_b.append((rid, Abar_b, dAbar_b, chi2_b, evl_b, ev_mass_b, n_b))

                rm_b = pd.DataFrame(
                    rows_b,
                    columns=[
                        "RowID", "AvgActivity_refined", "AvgActivityUnc_refined",
                        "Chi2Red_refined", "EvidenceLines_refined",
                        "EvidenceMass_refined", "NLines_refined",
                    ],
                )

                refined_b = cand_b.merge(rm_b, on="RowID", how="left")
                refined_b["Keep"] = True  # Tier B survivors always kept for inspection
                refined_b = refined_b.drop(columns=["RowID"], errors="ignore")
                refined_all.append(refined_b)

        # Finalize Tier A
        refined_a = cand_a.merge(rm_final, on="RowID", how="left")
        refined_a["Keep"] = refined_a["RowID"].apply(
            lambda x: bool(keep_rows[int(x)])
        )
        refined_a = refined_a.drop(columns=["RowID"], errors="ignore")
        refined_all.append(refined_a)
        edges_all.append(edges_a)
        peaks_all.append(peaks_s)

    refined_df = (
        pd.concat(refined_all, ignore_index=True) if refined_all else pd.DataFrame()
    )
    edges_df = (
        pd.concat(edges_all, ignore_index=True) if edges_all else pd.DataFrame()
    )
    peaks_df_out = (
        pd.concat(peaks_all, ignore_index=True)
        if peaks_all else assign_peak_ids(peaks_df2)
    )

    # Conservation check diagnostic
    _check_conservation(edges_df, peaks_df2)

    return refined_df, edges_df, peaks_df_out


def _check_conservation(edges_df: pd.DataFrame, peaks_df: pd.DataFrame) -> None:
    """
    Print conservation diagnostic: for each contested peak, check that
    Tier A assigned counts ≈ PeakCounts within tolerance.
    """
    if edges_df.empty or "c_assigned" not in edges_df.columns:
        return
    tier_a_edges = edges_df[edges_df.get("Tier", "B") == "A"]
    if tier_a_edges.empty:
        return

    assigned = (
        tier_a_edges.groupby(["Spectrum", "PeakID"])["c_assigned"].sum()
        .reset_index(name="TierA_total")
    )
    merged = assigned.merge(
        peaks_df[["Spectrum", "PeakID", "PeakCounts"]], on=["Spectrum", "PeakID"],
        how="left",
    )
    merged["ResidualAbs"] = (merged["PeakCounts"] - merged["TierA_total"]).abs()
    max_err = merged["ResidualAbs"].max()
    mean_err = merged["ResidualAbs"].mean()

    logger.info(
        f"  Conservation check (Tier A): max |residual| = {max_err:.2f} counts, "
        f"mean = {mean_err:.2f} counts across {len(merged)} contested peaks"
    )
    if max_err > 500:
        logger.warning(
            f"  WARNING: Conservation error > 500 counts for some peaks. "
            f"This may indicate a peak-matching mismatch."
        )
