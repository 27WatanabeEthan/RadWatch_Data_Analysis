"""
Pre-scoring filter pipeline for NAA isotope candidates.

TWO-STAGE DESIGN:

  Stage 1 — Bucket Sort (CHEAP, no XS needed):
    filter_gamma_evidence() / bucket_filter()
      1. Calculate per-peak activities
      2. Add SNR columns (diagnostic only)
      3. Bin into buckets → drop background + untraceable
      4. Compute BRMatchScore + coincidence metrics
      5. Coincidence-driven cut
      6. Aggregate domains (1 row per Spectrum×Isotope)

  Stage 2 — Nuclear Data Gate (EXPENSIVE, on survivors only):
    filter_nuclear_data()
      7. Attach parent cross-sections (from LUT — after ensure_xs_coverage)
      8. Annotate hypothesis pathways (columns, not rows)
      9. Apply parent rate proxy gate

  The XS batch scrape (ensure_xs_coverage) goes BETWEEN stages,
  so only ~200-300 survivors need XS lookup instead of ~1800.

Backward compatibility:
  filter_candidates() calls both stages sequentially.
"""

from typing import Any, Dict, List, Optional, Tuple, NamedTuple
from enum import Enum
import numpy as np
import pandas as pd
import warnings
import logging
import ast


# =====================================================================
#  Hypothesis Class Enum — V23 Tag, Don't Filter
# =====================================================================

class HypothesisClass(str, Enum):
    """Classification tag for each hypothesis row.

    Inherits from str so values serialize cleanly into DataFrames.
    """
    ACTIVATED_NG = "activated_ng"
    ACTIVATED_NP = "activated_np"
    METASTABLE   = "metastable"
    DECAY_CHAIN  = "decay_chain"
    BACKGROUND   = "background"
    ESCAPE       = "escape"
    SUMMING      = "summing"
    UNKNOWN      = "unknown"

from naa_utils import (
    parse_isotope,
    normalise_isotope_name,
    isotope_to_upper,
    get_ng_parent,
    get_np_parent,
    safe_divide,
    parse_dt,
)
from naa_nuclear_data import (
    get_natural_abundance,
    get_cross_section,
    is_background,
)
from naa_matrix_priors import (
    get_matrix_prior,
    get_merged_prior,
    is_hard_reject,
    is_physics_impossible,
    score_element,
    DEFAULT_PRIOR,
)

from naa_metrics import (
    calculate_activities,
    add_line_strength_sigma,
    add_snr_columns,
    append_brmatch_score,
    attach_parent_xs,
)


logger = logging.getLogger(__name__)


# =====================================================================
#  Return types
# =====================================================================

class FilterResult(NamedTuple):
    """Container for filter_candidates() output (backward compat)."""
    filtered_df: pd.DataFrame
    filter_log: list
    bucket_summary: dict
    metrics_df: pd.DataFrame


class GammaFilterResult(NamedTuple):
    """Container for filter_gamma_evidence() output."""
    filtered_df: pd.DataFrame
    filter_log: list
    bucket_summary: dict
    metrics_df: pd.DataFrame


class NuclearFilterResult(NamedTuple):
    """Container for filter_nuclear_data() output."""
    filtered_df: pd.DataFrame
    filter_log: list


# =====================================================================
#  STAGE 1: Gamma Evidence Gates — Bucket Sort (CHEAP)
# =====================================================================

def filter_gamma_evidence(
    candidate_df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    spectra_dict: Dict[str, Any],
    eff_func: Any,
    config: "NAAConfig",
) -> GammaFilterResult:
    """
    Bucket Sort: Apply cheap gamma-evidence gates to isotope candidates.

    Steps 1-6 use only gamma-ray coincidence data. No cross-section
    lookups, no network calls. Reduces ~1800 candidates to ~300.

    Parameters
    ----------
    candidate_df : pd.DataFrame
        Output of ``build_isotope_candidates()``.
    nuclear_data : dict
        Output of ``load_nuclear_data()`` (used only for abundances + BG set).
    spectra_dict : dict
        {spec_label: Spectrum} for livetime access.
    eff_func : object
        Efficiency calibration with get_eff(E).
    config : NAAConfig
        Analysis configuration.

    Returns
    -------
    GammaFilterResult
        (filtered_df, filter_log, bucket_summary, metrics_df)

    Guarantees
    ----------
    - One row per (Spectrum, Isotope) -- enforced by domain aggregation.
    - No NGParent_XSth column -- deferred to Nuclear Data Gate stage.
    """
    if candidate_df.empty:
        return GammaFilterResult(
            filtered_df=candidate_df,
            filter_log=[],
            bucket_summary={},
            metrics_df=candidate_df,
        )

    filter_log: List[dict] = []

    # =================================================================
    # Step 1: Calculate per-peak activities + populate parent/abundance
    #         columns (NGParent, NPParent, NGParentAbun, NPParentAbun,
    #         NatAbundance, is_background) via calculate_activities.
    # =================================================================
    logger.info("Bucket sort step 1/4: Calculating activities + parent metadata...")
    df = calculate_activities(candidate_df, eff_func, spectra_dict, nuclear_data)
    logger.info(f"  {len(df)} candidates with activities computed")

    # =================================================================
    # Step 2: LineStrengthSigma -- diagnostic only, NOT used to gate rows.
    #         LineStrengthSigma_i = Counts_i / Uncertainties_i
    # =================================================================
    logger.info("Bucket sort step 2/4: Computing LineStrengthSigma (diagnostic only)...")
    df = add_line_strength_sigma(df)

    # Save full metrics df BEFORE any bucketing drops
    metrics_df = df

    # =================================================================
    # Step 3: Bin into buckets (background / metastable / untraceable /
    #         traceable_ground).  No BRMatch or coincidence logic here.
    # =================================================================
    logger.info("Bucket sort step 3/5: Binning isotope buckets...")
    buckets, df, bucket_dropped = _bin_isotope_buckets(df, config, filter_log)
    logger.info(
        f"  After bucketing: {len(df)} traceable candidates "
        f"({bucket_dropped} dropped as background/untraceable)"
    )

    # =================================================================
    # Step 3b: Coincidence metrics + BRMatchScore + coincidence cut.
    #          Compute MatchedExpLines / TotalExpLines / MaxMatchedBR,
    #          then BRMatchScore, then apply coincidence-driven gate.
    # =================================================================
    delta_e = getattr(config, "delta_e", 2.0) or 2.0
    df = _append_coincidence_metrics(df, delta_e=delta_e)
    df = append_brmatch_score(df, eff_func, delta_e=delta_e)
    before_coinc = len(df)
    df, coinc_dropped = _apply_coincidence_cut(df, config, filter_log)
    logger.info(
        f"  Coincidence cut: {before_coinc} -> {len(df)} "
        f"({coinc_dropped} dropped)"
    )

    # =================================================================
    # Step 4: Aggregate domains -- one row per (Spectrum, Isotope).
    # =================================================================
    aggregate_domains = getattr(config, "filter_aggregate_domains", True)
    if aggregate_domains:
        logger.info("Bucket sort step 5/5: Aggregating domains...")
        before_agg = len(df)
        df = _aggregate_domains(df)
        logger.info(
            f"  Domain aggregation: {before_agg} -> {len(df)} rows"
        )
    else:
        logger.info("Bucket sort step 5/5: Domain aggregation disabled, skipping.")

    logger.info(
        f"Bucket sort complete: {len(df)} candidates retained from "
        f"{len(candidate_df)} original"
    )

    return GammaFilterResult(
        filtered_df=df.reset_index(drop=True),
        filter_log=filter_log,
        bucket_summary=buckets,
        metrics_df=metrics_df,
    )


# =====================================================================
#  STAGE 2: Nuclear Data Gate (EXPENSIVE)
# =====================================================================

def filter_nuclear_data(
    filtered_df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    config: "NAAConfig",
) -> NuclearFilterResult:
    """
    Nuclear Data Gate: Attach cross-sections and apply parent rate gate.

    Call this AFTER:
      1. filter_gamma_evidence() / bucket_filter()
      2. shared-peak reconciliation
      3. ensure_xs_coverage()  (expands the LUT for survivors)

    Parameters
    ----------
    filtered_df : pd.DataFrame
        Output of bucket sort (after shared-peak processing).
    nuclear_data : dict
        Must have expanded xs_lut (from ensure_xs_coverage).
    config : NAAConfig
        Must have irradiation metadata set.

    Returns
    -------
    NuclearFilterResult
        (filtered_df, filter_log)
    """
    if filtered_df.empty:
        return NuclearFilterResult(filtered_df=filtered_df, filter_log=[])

    filter_log: List[dict] = []
    df = filtered_df.copy()

    # =================================================================
    # Step 7: Attach parent cross-sections
    # =================================================================
    logger.info("Nuclear data gate step 1/3: Attaching parent cross-sections...")
    df = attach_parent_xs(df, nuclear_data)

    # Log XS coverage
    if "NGParent_XSth" in df.columns:
        ng_vals = pd.to_numeric(df["NGParent_XSth"], errors="coerce")
        n_has_ng = int((ng_vals.notna() & (ng_vals > 0)).sum())
        logger.info(f"  NG XS coverage: {n_has_ng}/{len(df)} rows")
    if "NPParent_XSth" in df.columns:
        np_vals = pd.to_numeric(df["NPParent_XSth"], errors="coerce")
        n_has_np = int((np_vals.notna() & (np_vals > 0)).sum())
        logger.info(f"  NP XS coverage: {n_has_np}/{len(df)} rows")

    # =================================================================
    # Step 8: Annotate hypothesis pathways
    # =================================================================
    expand_hyp = getattr(config, "filter_expand_hypotheses", False)
    if expand_hyp:
        logger.info("Nuclear data gate step 2/3: Expanding hypothesis groups (legacy mode)...")
        df = _expand_hypothesis_groups(df)
    else:
        logger.info("Nuclear data gate step 2/3: Annotating hypothesis pathways...")
        df = _annotate_hypothesis_pathways(df)

    # =================================================================
    # Step 9: Parent rate proxy gate
    # =================================================================
    logger.info("Nuclear data gate step 3/3: Applying parent rate proxy gate...")
    config.require_irradiation()
    phi_th = config.flux_thermal or 1.0
    phi_fast = config.flux_fast or 0.0
    before_gate = len(df)
    df, gate_dropped = _apply_parent_rate_gate(
        df, phi_th, phi_fast, config, filter_log
    )
    logger.info(
        f"  Parent gate: {len(df)} retained, "
        f"{before_gate - len(df)} dropped"
    )

    logger.info(
        f"Nuclear data gate complete: {len(df)} candidates retained from "
        f"{len(filtered_df)} input"
    )

    return NuclearFilterResult(
        filtered_df=df.reset_index(drop=True),
        filter_log=filter_log,
    )


# =====================================================================
#  ensure_nuclear_data_columns() — standalone pre-solver data population
# =====================================================================

def ensure_nuclear_data_columns(
    df: pd.DataFrame,
    nuclear_data: Optional[Dict[str, Any]],
) -> pd.DataFrame:
    """Populate nuclear data columns if missing, regardless of filter path.

    Chains three existing steps:
      1. _populate_parent_metadata  → NGParent, NPParent, abundances
      2. attach_parent_xs           → NGParent_XSth/fast, NPParent_XSth/fast
      3. _annotate_hypothesis_pathways → ParentType, ParentAbun, XSth, XSfast

    The filter pipeline (filter_nuclear_data) runs these as part of its
    gating logic. This function runs them WITHOUT gating or dropping rows,
    so the solver always has the columns it needs for S7/S9 scoring.

    Safe to call multiple times — already-populated columns are preserved.
    """
    if df.empty or nuclear_data is None:
        return df

    out = df.copy()

    # Step 1: parent metadata (cheap — no XS lookups)
    out = _populate_parent_metadata(out, nuclear_data)

    # Step 2: cross-section columns
    xs_cols = ["NGParent_XSth", "NGParent_XSfast", "NPParent_XSth", "NPParent_XSfast"]
    has_xs = sum(1 for c in xs_cols if c in out.columns and out[c].notna().any())
    if has_xs < 2:
        from naa_metrics import attach_parent_xs
        out = attach_parent_xs(out, nuclear_data)

    # Step 3: pathway annotation (ParentType, ParentAbun, XSth, XSfast)
    if "ParentAbun" not in out.columns or out["ParentAbun"].isna().all():
        out = _annotate_hypothesis_pathways(out)

    return out


# =====================================================================
#  filter_candidates() -- calls Bucket Sort + Nuclear Data Gate
# =====================================================================

def filter_candidates(
    candidate_df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    spectra_dict: Dict[str, Any],
    eff_func: Any,
    config: "NAAConfig",
) -> FilterResult:
    """
    Legacy entry point: runs Bucket Sort and Nuclear Data Gate sequentially.

    NOTE: This does NOT insert ensure_xs_coverage() between stages.
    For best XS coverage, use the two-stage API directly.
    """
    phase1 = filter_gamma_evidence(
        candidate_df, nuclear_data, spectra_dict, eff_func, config
    )

    phase2 = filter_nuclear_data(
        phase1.filtered_df, nuclear_data, config
    )

    combined_log = phase1.filter_log + phase2.filter_log

    return FilterResult(
        filtered_df=phase2.filtered_df,
        filter_log=combined_log,
        bucket_summary=phase1.bucket_summary,
        metrics_df=phase1.metrics_df,
    )


# =====================================================================
#  Coincidence metrics (step 4 supplement)
# =====================================================================

def _append_coincidence_metrics(df: pd.DataFrame, delta_e: float) -> pd.DataFrame:
    """
    Add coincidence-based columns:
      MatchedExpLines, TotalExpLines, MaxMatchedBR
    """
    out = df.copy()

    def _metrics(row):
        detE = row.get("DetectedEnergies", [])
        expE = row.get("ExpectedEnergies", [])
        expBR = row.get("ExpectedBranchingRatios", [])

        if isinstance(detE, str):
            detE = ast.literal_eval(detE)
        if isinstance(expE, str):
            expE = ast.literal_eval(expE)
        if isinstance(expBR, str):
            expBR = ast.literal_eval(expBR)

        if not detE or not expE:
            return 0, len(expE) if expE else 0, 0.0

        detE_arr = np.array([float(e) for e in detE], dtype=float)
        n_exp = min(len(expE), len(expBR)) if expBR else len(expE)

        matched_count = 0
        max_matched_br = 0.0

        for i in range(n_exp):
            E = float(expE[i])
            br = float(expBR[i]) if i < len(expBR) else 0.0
            if np.any(np.abs(detE_arr - E) <= float(delta_e)):
                matched_count += 1
                if br > max_matched_br:
                    max_matched_br = br

        return matched_count, n_exp, max_matched_br

    results = out.apply(_metrics, axis=1, result_type="expand")
    out["MatchedExpLines"] = results[0].astype(int)
    out["TotalExpLines"] = results[1].astype(int)
    out["MaxMatchedBR"] = results[2].astype(float)

    return out


# =====================================================================
#  STEP 3: Isotope Bucketing
# =====================================================================

def bin_isotope_buckets(
    activities_df: pd.DataFrame,
    bg_set: Optional[set] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Sort isotopes into buckets: background, traceable_ground,
    traceable_meta, and untraceable.
    """
    df = activities_df.copy()

    # Normalise column name (accept IsBackground or is_background)
    if "IsBackground" in df.columns and "is_background" not in df.columns:
        df["is_background"] = df["IsBackground"]

    if "is_background" not in df.columns:
        if bg_set:
            df["is_background"] = df["Isotope"].apply(
                lambda iso: is_background(str(iso), bg_set)
            )
        else:
            df["is_background"] = False

    bg_df = df.loc[df["is_background"]].copy()
    nonbg_df = df.loc[~df["is_background"]]

    has_ng = nonbg_df["NGParentAbun"].fillna(0) > 0 if "NGParentAbun" in nonbg_df.columns else pd.Series(False, index=nonbg_df.index)
    has_np = nonbg_df["NPParentAbun"].fillna(0) > 0 if "NPParentAbun" in nonbg_df.columns else pd.Series(False, index=nonbg_df.index)
    has_parent = has_ng | has_np

    is_meta = nonbg_df["Isotope"].astype(str).str.endswith("m", na=False)
    traceable_mask = is_meta | has_parent
    traceable_df = nonbg_df.loc[traceable_mask].reset_index(drop=True)
    untraceable_df = nonbg_df.loc[~traceable_mask].reset_index(drop=True)
    untraceable_df["Reason"] = "No NG/NP parent; not metastable"

    is_meta_t = traceable_df["Isotope"].astype(str).str.endswith("m", na=False)
    meta_df = traceable_df.loc[is_meta_t].copy()
    ground_df = traceable_df.loc[~is_meta_t].copy()

    bg_df["Bucket"] = "background"
    ground_df["Bucket"] = "traceable_ground"
    meta_df["Bucket"] = "traceable_meta"
    untraceable_df["Bucket"] = "untraceable"

    # ── V23: HypothesisClass tagging ──
    bg_df["HypothesisClass"] = HypothesisClass.BACKGROUND
    meta_df["HypothesisClass"] = HypothesisClass.METASTABLE
    untraceable_df["HypothesisClass"] = HypothesisClass.UNKNOWN

    # Ground-state: NG takes priority over NP (use .loc to avoid numpy truncation)
    if not ground_df.empty:
        if "NGParentAbun" in ground_df.columns:
            g_has_ng = ground_df["NGParentAbun"].fillna(0) > 0
            ground_df["HypothesisClass"] = HypothesisClass.ACTIVATED_NP
            ground_df.loc[g_has_ng, "HypothesisClass"] = HypothesisClass.ACTIVATED_NG
        else:
            # No parent abundance columns yet — default to ACTIVATED_NG
            ground_df["HypothesisClass"] = HypothesisClass.ACTIVATED_NG

    logger.info(
        f"  Buckets: background={len(bg_df)}, "
        f"traceable_ground={len(ground_df)}, "
        f"traceable_meta={len(meta_df)}, "
        f"untraceable={len(untraceable_df)}"
    )

    return {
        "background": bg_df.reset_index(drop=True),
        "traceable_ground": ground_df.reset_index(drop=True),
        "traceable_meta": meta_df.reset_index(drop=True),
        "untraceable": untraceable_df.reset_index(drop=True),
    }


def _bin_isotope_buckets(
    df: pd.DataFrame,
    config: "NAAConfig",
    filter_log: list,
) -> Tuple[dict, pd.DataFrame, int]:
    """Apply bucketing and drop background + untraceable."""
    buckets = bin_isotope_buckets(df)

    # v1.0 [workstream 1d]: bg_hypothesis_mode overrides filter_drop_background
    _bg_mode = getattr(config, "bg_hypothesis_mode", "drop")
    if _bg_mode == "individual":
        keep_bg = True
    else:
        keep_bg = not getattr(config, "filter_drop_background", True)
    keep_untraceable = not getattr(config, "filter_drop_untraceable", True)

    parts = []
    dropped_count = 0

    bg_df = buckets["background"]
    if keep_bg and len(bg_df) > 0:
        parts.append(bg_df)
    else:
        if not bg_df.empty:
            log_entries = bg_df[["Spectrum", "Isotope"]].copy()
            log_entries["StageDropped"] = "bucket_background"
            log_entries["ReasonCode"] = "Background isotope (decay chain / K40 / Cs137)"
            filter_log.extend(log_entries.to_dict("records"))
        dropped_count += len(bg_df)

    ground_df = buckets["traceable_ground"]
    parts.append(ground_df)

    # V0.9.6: Filter metastable — only include if ground-state or decay parent is detected
    meta_df = buckets["traceable_meta"]
    if not meta_df.empty and not ground_df.empty:
        _ground_isos = set(ground_df["Isotope"].astype(str).str.strip().str.upper())

        # Build reverse decay map: detected isotope → metastable daughter
        _decay_parents_of_meta = {}
        try:
            from nuclear_data_unified import DECAY_LUT as _DLUT
            for parent_name, info in _DLUT.items():
                daughter = str(info.get("daughter", "")).strip().upper()
                if daughter:
                    _decay_parents_of_meta.setdefault(daughter, set()).add(
                        parent_name.strip().upper()
                    )
        except (ImportError, Exception):
            pass

        def _has_parent(iso: str) -> bool:
            iso = str(iso).strip()
            iso_upper = iso.upper()
            # 1. Ground state: Mn64m → Mn64
            if iso.endswith("m") and iso[:-1].upper() in _ground_isos:
                return True
            # 2. Decay parent: Mo99 → Tc99m
            decay_parents = _decay_parents_of_meta.get(iso_upper, set())
            if decay_parents & _ground_isos:
                return True
            return False

        _parent_mask = meta_df["Isotope"].apply(_has_parent)
        meta_with_parent = meta_df[_parent_mask]
        meta_rejected = meta_df[~_parent_mask]
        if not meta_rejected.empty:
            log_entries = meta_rejected[["Spectrum", "Isotope"]].copy()
            log_entries["StageDropped"] = "metastable_no_parent"
            log_entries["ReasonCode"] = "Metastable without detected parent"
            filter_log.extend(log_entries.to_dict("records"))
            dropped_count += len(meta_rejected)
        parts.append(meta_with_parent)
        logger.info(f"  Metastable parent filter: {len(meta_with_parent)} kept, "
                     f"{len(meta_rejected)} dropped (no detected parent)")
    else:
        parts.append(meta_df)

    ut_df = buckets["untraceable"]
    if keep_untraceable and len(ut_df) > 0:
        parts.append(ut_df)
    else:
        if not ut_df.empty:
            log_entries = ut_df[["Spectrum", "Isotope"]].copy()
            log_entries["StageDropped"] = "bucket_untraceable"
            log_entries["ReasonCode"] = ut_df["Reason"].fillna(
                "No neutron activation production pathway"
            ).values
            filter_log.extend(log_entries.to_dict("records"))
        dropped_count += len(ut_df)

    kept_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return buckets, kept_df, dropped_count


# =====================================================================
#  STEP 5: Coincidence-driven cut
# =====================================================================

def coincidence_gate(
    df: pd.DataFrame,
    min_score: float = 0.15,
    min_matched_lines: int = 2,
    bright_line_floor_pct: float = 50.0,
    bright_line_min_score: float = 0.10,
) -> Tuple[pd.Series, dict]:
    """
    Coincidence-driven gate on BRMatchScore + matched line count.

    Strategy:
        1. PASS if BRMatchScore >= min_score AND matched lines >= min_matched_lines
        2. PASS if matched lines >= 1 AND only 1 expected line exists (single-line isotope)
        3. RESCUE if matched >= 1 AND max matched BR >= bright_line_floor AND
           score >= bright_line_min_score
        4. FAIL otherwise
    """
    brm = pd.to_numeric(df.get("BRMatchScore", pd.Series(dtype=float)), errors="coerce")
    matched = pd.to_numeric(df.get("MatchedExpLines", pd.Series(dtype=int)), errors="coerce").fillna(0).astype(int)
    total_exp = pd.to_numeric(df.get("TotalExpLines", pd.Series(dtype=int)), errors="coerce").fillna(0).astype(int)
    max_br = pd.to_numeric(df.get("MaxMatchedBR", pd.Series(dtype=float)), errors="coerce").fillna(0.0)

    gate_standard = (brm >= min_score) & (matched >= min_matched_lines)
    gate_single_iso = (matched >= 1) & (total_exp <= 1)
    gate_bright = (
        (matched >= 1)
        & (max_br >= bright_line_floor_pct)
        & (brm >= bright_line_min_score)
    )

    keep = gate_standard | gate_single_iso | gate_bright

    info = {
        "method": "coincidence_gate",
        "params": {
            "min_score": min_score,
            "min_matched_lines": min_matched_lines,
            "bright_line_floor_pct": bright_line_floor_pct,
            "bright_line_min_score": bright_line_min_score,
        },
        "gate_standard_pass": int(gate_standard.sum()),
        "gate_single_iso_pass": int(gate_single_iso.sum()),
        "gate_bright_rescue": int(gate_bright.sum()),
        "total_pass": int(keep.sum()),
        "total_fail": int((~keep).sum()),
    }

    return keep, info


def _apply_coincidence_cut(
    df: pd.DataFrame,
    config: "NAAConfig",
    filter_log: list,
) -> Tuple[pd.DataFrame, int]:
    """Apply coincidence-driven cut and log drops."""
    min_score = getattr(config, "brmatch_min_score", 0.15)
    min_matched = getattr(config, "brmatch_min_matched_lines", 2)
    bright_floor = getattr(config, "brmatch_bright_line_floor", 50.0)
    bright_min_score = getattr(config, "brmatch_bright_line_min_score", 0.10)

    keep_mask, info = coincidence_gate(
        df,
        min_score=min_score,
        min_matched_lines=min_matched,
        bright_line_floor_pct=bright_floor,
        bright_line_min_score=bright_min_score,
    )

    logger.info(
        f"  Coincidence gate: standard={info['gate_standard_pass']}, "
        f"single_iso={info['gate_single_iso_pass']}, "
        f"bright_rescue={info['gate_bright_rescue']}, "
        f"total_pass={info['total_pass']}, total_fail={info['total_fail']}"
    )

    dropped_mask = ~keep_mask
    dropped_count = int(dropped_mask.sum())

    if dropped_count > 0:
        dropped_df = df[dropped_mask]
        brm_vals = pd.to_numeric(dropped_df.get("BRMatchScore"), errors="coerce").fillna(np.nan)
        matched_vals = pd.to_numeric(dropped_df.get("MatchedExpLines"), errors="coerce").fillna(0).astype(int)
        total_vals = pd.to_numeric(dropped_df.get("TotalExpLines"), errors="coerce").fillna(0).astype(int)
        maxbr_vals = pd.to_numeric(dropped_df.get("MaxMatchedBR"), errors="coerce").fillna(0.0)
        reason_codes = [
            f"BRMatch={b:.3f}, MatchedLines={m}/{t}, MaxBR={mb:.1f}%"
            for b, m, t, mb in zip(brm_vals, matched_vals, total_vals, maxbr_vals)
        ]
        log_entries = pd.DataFrame({
            "Spectrum": dropped_df["Spectrum"].values,
            "Isotope": dropped_df["Isotope"].values,
            "StageDropped": "coincidence_gate",
            "ReasonCode": reason_codes,
        })
        filter_log.extend(log_entries.to_dict("records"))

    return df[keep_mask].copy(), dropped_count


# =====================================================================
#  STEP 6: Domain Aggregation
# =====================================================================

def _aggregate_domains(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (Spectrum, Isotope), keep only the best PeakDomain row.
    """
    if df.empty or "PeakDomain" not in df.columns:
        return df

    group_cols = ["Spectrum", "Isotope"]
    counts = df.groupby(group_cols).size()
    if (counts <= 1).all():
        return df

    df = df.copy()

    # Ensure coincidence columns exist (may not yet be computed at this stage)
    if "MatchedExpLines" not in df.columns:
        df = _append_coincidence_metrics(df, delta_e=2.0)
    if "BRMatchScore" not in df.columns:
        df["BRMatchScore"] = 0.0

    df["_n_det"] = df["DetectedEnergies"].apply(
        lambda x: len(x) if isinstance(x, (list, tuple, np.ndarray)) else 0
    )
    df = df.sort_values(
        group_cols + ["MatchedExpLines", "BRMatchScore", "_n_det"],
        ascending=[True, True, False, False, False],
    )
    df = df.drop_duplicates(subset=group_cols, keep="first")
    df = df.drop(columns=["_n_det"])
    return df.reset_index(drop=True)


# =====================================================================
#  STEP 8: Hypothesis Annotation (no row duplication)
# =====================================================================

def _annotate_hypothesis_pathways(df: pd.DataFrame) -> pd.DataFrame:
    """
    Annotate each isotope row with hypothesis pathway information
    WITHOUT duplicating rows.

    Adds: ParentType, Hypothesis, ParentIsotope, XSth, XSfast, ParentAbun
    """
    out = df.copy()

    for col in ["NGParent_XSth", "NGParent_XSfast", "NPParent_XSth", "NPParent_XSfast"]:
        if col not in out.columns:
            out[col] = np.nan

    # --- Vectorised hypothesis classification ---
    iso_str = out["Isotope"].astype(str)
    is_meta = iso_str.str.endswith("m", na=False)
    bucket_meta = out.get("Bucket", pd.Series("", index=out.index)).eq("traceable_meta")
    meta_mask = is_meta | bucket_meta

    ng_abun = pd.to_numeric(out.get("NGParentAbun"), errors="coerce")
    np_abun = pd.to_numeric(out.get("NPParentAbun"), errors="coerce")
    has_ng = ng_abun.notna() & (ng_abun > 0) & ~meta_mask
    has_np = np_abun.notna() & (np_abun > 0) & ~meta_mask

    ng_xs_th = pd.to_numeric(out.get("NGParent_XSth"), errors="coerce").fillna(0.0)
    np_xs_th = pd.to_numeric(out.get("NPParent_XSth"), errors="coerce").fillna(0.0)
    ng_xs_fast = pd.to_numeric(out.get("NGParent_XSfast"), errors="coerce").fillna(0.0)
    np_xs_fast = pd.to_numeric(out.get("NPParent_XSfast"), errors="coerce").fillna(0.0)

    ng_rate = ng_abun.fillna(0.0) * ng_xs_th
    np_rate = np_abun.fillna(0.0) * np_xs_th

    both_mask = has_ng & has_np & ~meta_mask
    ng_only = has_ng & ~has_np & ~meta_mask
    np_only = ~has_ng & has_np & ~meta_mask
    unknown_mask = ~has_ng & ~has_np & ~meta_mask

    # For "both": pick best pathway by rate
    ng_wins = ng_rate >= np_rate  # ties go to ng

    # Initialise output columns with NaN / empty
    parent_type = pd.Series("unknown", index=out.index)
    hypothesis = iso_str + "_unknown"
    best_parent = pd.Series(np.nan, index=out.index, dtype=object)
    best_xs_th = pd.Series(np.nan, index=out.index)
    best_xs_fast = pd.Series(np.nan, index=out.index)
    best_abun = pd.Series(np.nan, index=out.index)

    # -- Metastable --
    parent_type[meta_mask] = "metastable"
    hypothesis[meta_mask] = iso_str[meta_mask] + "_meta"
    best_parent[meta_mask] = iso_str[meta_mask].str.rstrip("m")

    # -- Both (ng wins) --
    both_ng = both_mask & ng_wins
    parent_type[both_ng] = "both"
    hypothesis[both_ng] = iso_str[both_ng] + "_both"
    best_parent[both_ng] = out.loc[both_ng, "NGParent"]
    best_xs_th[both_ng] = ng_xs_th[both_ng]
    best_xs_fast[both_ng] = ng_xs_fast[both_ng]
    best_abun[both_ng] = ng_abun[both_ng]

    # -- Both (np wins) --
    both_np = both_mask & ~ng_wins
    parent_type[both_np] = "both"
    hypothesis[both_np] = iso_str[both_np] + "_both"
    best_parent[both_np] = out.loc[both_np, "NPParent"]
    best_xs_th[both_np] = np_xs_th[both_np]
    best_xs_fast[both_np] = np_xs_fast[both_np]
    best_abun[both_np] = np_abun[both_np]

    # -- NG only --
    parent_type[ng_only] = "n,gamma"
    hypothesis[ng_only] = iso_str[ng_only] + "_ng"
    best_parent[ng_only] = out.loc[ng_only, "NGParent"]
    best_xs_th[ng_only] = ng_xs_th[ng_only]
    best_xs_fast[ng_only] = ng_xs_fast[ng_only]
    best_abun[ng_only] = ng_abun[ng_only]

    # -- NP only --
    parent_type[np_only] = "n,p"
    hypothesis[np_only] = iso_str[np_only] + "_np"
    best_parent[np_only] = out.loc[np_only, "NPParent"]
    best_xs_th[np_only] = np_xs_th[np_only]
    best_xs_fast[np_only] = np_xs_fast[np_only]
    best_abun[np_only] = np_abun[np_only]

    # -- Replace zero XSth/XSfast/abun with NaN for cleanliness --
    best_xs_th = best_xs_th.where(best_xs_th != 0.0)
    best_xs_fast = best_xs_fast.where(best_xs_fast != 0.0)
    best_abun = best_abun.where(best_abun != 0.0)

    out["ParentType"] = parent_type
    out["Hypothesis"] = hypothesis
    out["ParentIsotope"] = best_parent
    out["XSth"] = best_xs_th
    out["XSfast"] = best_xs_fast
    out["ParentAbun"] = best_abun

    logger.info(
        f"  Hypothesis annotation: {len(out)} rows "
        f"(no duplication; pathways stored as columns)"
    )
    return out


# =====================================================================
#  STEP 8 (LEGACY): Hypothesis Group Expansion
# =====================================================================

def expand_hypothesis_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy: expand each isotope into (n,gamma) and/or (n,p) rows."""
    if df.empty:
        return pd.DataFrame()

    iso_str = df["Isotope"].astype(str)
    is_meta = iso_str.str.endswith("m", na=False)
    bucket_meta = df.get("Bucket", pd.Series("", index=df.index)).eq("traceable_meta")
    meta_mask = is_meta | bucket_meta

    # -- Vectorise NGParentAbun / NPParentAbun to float arrays --
    ng_abun_raw = df.get("NGParentAbun", pd.Series(dtype=float))
    np_abun_raw = df.get("NPParentAbun", pd.Series(dtype=float))
    ng_abun_vals = pd.to_numeric(ng_abun_raw, errors="coerce")
    np_abun_vals = pd.to_numeric(np_abun_raw, errors="coerce")
    has_ng = ng_abun_vals.notna() & (ng_abun_vals > 0) & ~meta_mask
    has_np = np_abun_vals.notna() & (np_abun_vals > 0) & ~meta_mask
    has_neither = ~has_ng & ~has_np & ~meta_mask

    parts = []

    # --- Metastable rows (no duplication) ---
    if meta_mask.any():
        meta_df = df.loc[meta_mask].copy()
        meta_df["ParentType"] = "metastable"
        meta_df["ParentIsotope"] = iso_str[meta_mask].str.rstrip("m")
        meta_df["XSth"] = np.nan
        meta_df["XSfast"] = np.nan
        meta_df["ParentAbun"] = np.nan
        meta_df["Hypothesis"] = iso_str[meta_mask] + "_meta"
        parts.append(meta_df)

    # --- (n,gamma) rows ---
    if has_ng.any():
        ng_df = df.loc[has_ng].copy()
        ng_df["ParentType"] = "n,gamma"
        ng_df["ParentIsotope"] = ng_df.get("NGParent")
        ng_df["XSth"] = pd.to_numeric(ng_df.get("NGParent_XSth"), errors="coerce")
        ng_df["XSfast"] = pd.to_numeric(ng_df.get("NGParent_XSfast"), errors="coerce")
        ng_df["ParentAbun"] = ng_abun_vals[has_ng]
        ng_df["Hypothesis"] = iso_str[has_ng] + "_ng"
        parts.append(ng_df)

    # --- (n,p) rows ---
    if has_np.any():
        np_df = df.loc[has_np].copy()
        np_df["ParentType"] = "n,p"
        np_df["ParentIsotope"] = np_df.get("NPParent")
        np_df["XSth"] = pd.to_numeric(np_df.get("NPParent_XSth"), errors="coerce")
        np_df["XSfast"] = pd.to_numeric(np_df.get("NPParent_XSfast"), errors="coerce")
        np_df["ParentAbun"] = np_abun_vals[has_np]
        np_df["Hypothesis"] = iso_str[has_np] + "_np"
        parts.append(np_df)

    # --- Unknown fallback (no ng, no np, not metastable) ---
    if has_neither.any():
        unk_df = df.loc[has_neither].copy()
        unk_df["ParentType"] = "unknown"
        unk_df["ParentIsotope"] = np.nan
        unk_df["XSth"] = np.nan
        unk_df["XSfast"] = np.nan
        unk_df["ParentAbun"] = np.nan
        unk_df["Hypothesis"] = iso_str[has_neither] + "_unknown"
        parts.append(unk_df)

    if not parts:
        return pd.DataFrame()

    df_expanded = pd.concat(parts, ignore_index=True)
    logger.info(f"  Hypothesis expansion (LEGACY): {len(df)} -> {len(df_expanded)} rows")
    return df_expanded


def _expand_hypothesis_groups(df: pd.DataFrame) -> pd.DataFrame:
    return expand_hypothesis_groups(df)


# =====================================================================
#  STEP 9: Parent Rate Proxy Gate
# =====================================================================

def compute_parent_rate(
    row: pd.Series,
    phi_th: float = 1.0,
    phi_fast: float = 0.0,
) -> float:
    """Compute flux-weighted reaction rate proxy."""
    try:
        xs_th = float(row.get("XSth", np.nan))
        xs_fast = float(row.get("XSfast", np.nan))
        abun = float(row.get("ParentAbun", np.nan))
    except (TypeError, ValueError):
        return np.nan

    if not np.isfinite(abun) or abun <= 0:
        return np.nan

    if not np.isfinite(xs_th):
        xs_th = 0.0
    if not np.isfinite(xs_fast):
        xs_fast = 0.0

    phi_sum = max(phi_th + phi_fast, 1e-20)
    xs_eff = (phi_th * xs_th + phi_fast * xs_fast) / phi_sum
    rate = abun * xs_eff

    return rate if np.isfinite(rate) and rate > 0 else np.nan


def parent_hypothesis_gate(
    df: pd.DataFrame,
    phi_th: float,
    phi_fast: float,
    abs_floor: float = 1e-8,
    quantile_floor: float = 0.10,
    keep_top_k: int = 1,
    verbose: bool = True,
) -> pd.DataFrame:
    """Drop rows where the parent rate proxy is implausibly small."""
    df = df.copy()

    is_meta = df.get("ParentType", pd.Series(dtype=str)).eq("metastable")

    df["ParentRateProxy"] = np.nan
    non_meta_mask = ~is_meta
    if non_meta_mask.any():
        nm = df.loc[non_meta_mask]
        xs_th = pd.to_numeric(nm.get("XSth"), errors="coerce").fillna(0.0).values
        xs_fast = pd.to_numeric(nm.get("XSfast"), errors="coerce").fillna(0.0).values
        abun = pd.to_numeric(nm.get("ParentAbun"), errors="coerce").values
        phi_sum = max(phi_th + phi_fast, 1e-20)
        xs_eff = (phi_th * xs_th + phi_fast * xs_fast) / phi_sum
        rate = abun * xs_eff
        # Set invalid entries to NaN (abun <= 0 or non-finite)
        invalid = ~np.isfinite(abun) | (abun <= 0) | ~np.isfinite(rate) | (rate <= 0)
        rate[invalid] = np.nan
        df.loc[non_meta_mask, "ParentRateProxy"] = rate

    mask_abs = is_meta | (df["ParentRateProxy"] >= abs_floor)

    keep_idx = set()
    keep_idx.update(df.index[is_meta].tolist())

    for iso, g in df[non_meta_mask].groupby("Isotope"):
        rates = g["ParentRateProxy"].dropna()
        if rates.empty:
            keep_idx.update(g.index.tolist())
            continue
        qcut = rates.quantile(quantile_floor)
        group_keep = g[g["ParentRateProxy"] >= qcut]
        topk = g.nlargest(keep_top_k, "ParentRateProxy", keep="all")
        keep_idx.update(group_keep.index.tolist())
        keep_idx.update(topk.index.tolist())

    mask_group = df.index.isin(list(keep_idx))

    nan_rate_has_abun = (
        non_meta_mask
        & ~np.isfinite(df["ParentRateProxy"])
        & (df.get("ParentAbun", pd.Series(dtype=float)).fillna(0) > 0)
    )

    df_gated = df[mask_abs & mask_group | nan_rate_has_abun]

    if verbose:
        logger.info(
            f"  Parent gate kept {len(df_gated)}/{len(df)} rows | "
            f"abs_floor={abs_floor:.1e}, q_floor={quantile_floor:.2f}"
        )
    return df_gated


def _apply_parent_rate_gate(
    df: pd.DataFrame,
    phi_th: float,
    phi_fast: float,
    config: "NAAConfig",
    filter_log: list,
) -> Tuple[pd.DataFrame, int]:
    """Apply parent rate proxy gate and log drops."""
    abs_floor = getattr(config, "rate_proxy_abs_floor", 1e-8)
    q_floor = getattr(config, "rate_proxy_quantile_floor", 0.10)
    keep_top_k = getattr(config, "rate_proxy_keep_top_k", 1)

    before_idx = set(df.index)
    df_gated = parent_hypothesis_gate(
        df, phi_th, phi_fast,
        abs_floor=abs_floor, quantile_floor=q_floor, keep_top_k=keep_top_k,
    )
    after_idx = set(df_gated.index)
    dropped_idx = before_idx - after_idx

    if dropped_idx:
        dropped_df = df.loc[list(dropped_idx)]
        _raw_rate = dropped_df.get("ParentRateProxy")
        if _raw_rate is None:
            rate_vals = pd.Series(np.nan, index=dropped_df.index)
        else:
            rate_vals = pd.to_numeric(_raw_rate, errors="coerce").fillna(np.nan)
        reason_codes = [
            f"ParentRate={r:.2e} < abs_floor={abs_floor:.1e} or quantile cut"
            for r in rate_vals
        ]
        log_entries = pd.DataFrame({
            "Spectrum": dropped_df["Spectrum"].values,
            "Isotope": dropped_df["Isotope"].values,
            "StageDropped": "parent_rate_gate",
            "ReasonCode": reason_codes,
        })
        filter_log.extend(log_entries.to_dict("records"))

    return df_gated, len(dropped_idx)


# =====================================================================
#  Utility helpers
# =====================================================================

def _safe_float(val, default=None):
    """Convert to float, returning default for NaN/None/non-numeric."""
    if val is None:
        return default
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def summarize_filter_log(filter_log: list) -> pd.DataFrame:
    """Convert the filter_log list of dicts into a summary DataFrame."""
    if not filter_log:
        return pd.DataFrame(
            columns=["Spectrum", "Isotope", "StageDropped", "ReasonCode"]
        )
    return pd.DataFrame(filter_log)


def print_filter_summary(result) -> None:
    """Print a human-readable summary of filtering results.

    Accepts FilterResult, GammaFilterResult, or NuclearFilterResult.
    """
    # Duck-type: check what fields we have
    has_metrics = hasattr(result, "metrics_df")
    has_buckets = hasattr(result, "bucket_summary")

    print("=" * 60)
    print("  NAA FILTER SUMMARY")
    print("=" * 60)

    if has_metrics:
        print(f"  Input candidates (with metrics):  {len(result.metrics_df)}")
    print(f"  Output candidates (for scoring):  {len(result.filtered_df)}")
    print(f"  Total dropped:                    {len(result.filter_log)}")
    print()

    if has_buckets and result.bucket_summary:
        print("  Bucket breakdown:")
        for name, bdf in result.bucket_summary.items():
            print(f"    {name:25s} {len(bdf):>5d}")
        print()

    if result.filter_log:
        log_df = summarize_filter_log(result.filter_log)
        stage_counts = log_df["StageDropped"].value_counts()
        print("  Drops by stage:")
        for stage, count in stage_counts.items():
            print(f"    {stage:25s} {count:>5d}")
    print()

    fdf = result.filtered_df
    if "Hypothesis" in fdf.columns:
        n_hypo = fdf["Hypothesis"].nunique()
        n_iso = fdf["Isotope"].nunique()
        print(f"  Unique isotopes: {n_iso}, Unique hypotheses: {n_hypo}")

    if "ParentRateProxy" in fdf.columns:
        rates = fdf["ParentRateProxy"].dropna()
        if len(rates) > 0:
            print(f"  Rate proxy range: {rates.min():.2e} - {rates.max():.2e}")

    # Duplication check
    if "Spectrum" in fdf.columns and "Isotope" in fdf.columns:
        dups = fdf.groupby(["Spectrum", "Isotope"]).size()
        n_dup = int((dups > 1).sum())
        if n_dup > 0:
            print(f"\n  WARNING: {n_dup} (Spectrum, Isotope) pairs have >1 row!")
            for (s, i), c in dups[dups > 1].items():
                print(f"    {s} / {i}: {c} rows")
        else:
            print(f"\n  OK - No duplicate (Spectrum, Isotope) pairs")

    print("=" * 60)

# =====================================================================
#  UNIFIED BUCKET FILTER: Lightweight Bucket Sort + Physics Gates
# =====================================================================
#
#  Absorbs naa_filter_phase1.py with new gates:
#    - Matrix-impossible element veto (noble gases etc.)
#    - Half-life timing gate (dead isotopes)
#
#  Backward-compatible: works with or without config/matrix_type.
# =====================================================================


class BucketFilterResult(NamedTuple):
    """
    Output of bucket_filter().

    Attributes
    ----------
    traceable_ground : pd.DataFrame
        Main survivor table — one row per (Spectrum, Isotope) candidate
        that passed all gates.
    buckets : dict[str, pd.DataFrame]
        All bins keyed by name.
    filter_log : list[dict]
        One record per dropped row.
    """
    traceable_ground: pd.DataFrame
    buckets: dict
    filter_log: list


# -------------------------------------------------------------------
#  Step A: populate parent metadata columns (lightweight)
# -------------------------------------------------------------------

def _populate_parent_metadata(
    df: pd.DataFrame,
    nuclear_data: Optional[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Add NGParent, NPParent, NGParentAbun, NPParentAbun,
    NatAbundance, and is_background columns.

    Cheap: no eff_func, no spectra, no per-peak math.
    Already-present columns are NOT overwritten.
    """
    df = df.copy()

    abund = nuclear_data.get("natural_abundance") if nuclear_data else None
    bg_set = nuclear_data.get("background_isotopes") if nuclear_data else None

    # v1.0 [workstream 1d]: normalise IsBackground → is_background before
    # populating, so pre-tagged rows (from calculate_activities) are respected.
    if "is_background" not in df.columns and "IsBackground" in df.columns:
        df["is_background"] = df["IsBackground"]
    if "is_background" not in df.columns:
        df["is_background"] = df["Isotope"].apply(
            lambda s: bool(is_background(str(s), bg_set)) if bg_set else False
        )
    if "NatAbundance" not in df.columns:
        df["NatAbundance"] = df["Isotope"].apply(
            lambda s: float(get_natural_abundance(str(s), abund))
            if abund is not None else np.nan
        )
    if "NGParent" not in df.columns:
        df["NGParent"] = df["Isotope"].apply(lambda s: get_ng_parent(str(s)))
    if "NGParentAbun" not in df.columns:
        df["NGParentAbun"] = df["NGParent"].apply(
            lambda p: float(get_natural_abundance(str(p), abund))
            if (p is not None and abund is not None) else 0.0
        )
    if "NPParent" not in df.columns:
        df["NPParent"] = df["Isotope"].apply(lambda s: get_np_parent(str(s)))
    if "NPParentAbun" not in df.columns:
        df["NPParentAbun"] = df["NPParent"].apply(
            lambda p: float(get_natural_abundance(str(p), abund))
            if (p is not None and abund is not None) else 0.0
        )
    return df


# -------------------------------------------------------------------
#  Step B: domain aggregation (one row per Spectrum x Isotope)
# -------------------------------------------------------------------

def _phase1_aggregate_domains(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse multiple PeakDomain rows to one per (Spectrum, Isotope).
    Prefers 'sub' domain over 'raw', then most detected lines.
    """
    if df.empty or "PeakDomain" not in df.columns:
        return df

    group_cols = ["Spectrum", "Isotope"]
    if not all(c in df.columns for c in group_cols):
        return df

    counts = df.groupby(group_cols).size()
    if (counts <= 1).all():
        return df

    df = df.copy()
    df["_dom_rank"] = df["PeakDomain"].map({"sub": 0, "raw": 1}).fillna(2).astype(int)
    df["_n_det"] = df["DetectedEnergies"].apply(
        lambda x: len(x) if isinstance(x, (list, tuple, np.ndarray)) else 0
    )
    df = df.sort_values(
        group_cols + ["_dom_rank", "_n_det"], ascending=[True, True, True, False]
    )
    df = df.drop_duplicates(subset=group_cols, keep="first")
    df = df.drop(columns=["_dom_rank", "_n_det"])
    return df.reset_index(drop=True)


# -------------------------------------------------------------------
#  Step B2: Physics-impossible element veto (V20: decoupled from S_matrix)
# -------------------------------------------------------------------

def _apply_physics_veto(
    df: pd.DataFrame,
    filter_log: list,
) -> pd.DataFrame:
    """
    Remove isotopes whose parent element is physically impossible in NAA.

    V20: Uses is_physics_impossible() (noble gases) instead of checking
    the matrix prior LUT.  This ensures noble gases are always rejected
    regardless of matrix type, including matrix="none".
    """
    if df.empty:
        return df

    def _get_element(iso_str):
        elt, _, _ = parse_isotope(str(iso_str))
        return elt if elt else ""

    elements = df["Isotope"].apply(_get_element)
    reject_mask = elements.apply(is_physics_impossible)

    n_reject = int(reject_mask.sum())
    if n_reject > 0:
        rejected_df = df[reject_mask]
        rejected_elts = elements[reject_mask]
        log_entries = pd.DataFrame({
            "Spectrum": rejected_df["Spectrum"].values,
            "Isotope":  rejected_df["Isotope"].values,
            "Bucket":   "physically_impossible",
            "Reason":   [f"Element {e} is physics-impossible in NAA (noble gas)"
                         for e in rejected_elts],
        })
        filter_log.extend(log_entries.to_dict("records"))
        logger.info(f"  Physics veto: {n_reject} rows removed (noble gases)")

    return df[~reject_mask]


# -------------------------------------------------------------------
#  Step C2: Half-life timing gate
# -------------------------------------------------------------------

def _apply_timing_gate(
    df: pd.DataFrame,
    config: Any,
    spectra_dict: Optional[Dict[str, Any]],
    filter_log: list,
    max_n_hl: float = 10.0,
) -> pd.DataFrame:
    """
    Remove candidates where the isotope has decayed through more than
    max_n_hl half-lives by the time of measurement in that spectrum.

    Parameters
    ----------
    config : NAAConfig
        Must have irr_stop set.
    spectra_dict : dict
        {spec_label: SpectrumObject} with .start_time attribute.
        If None, gate is skipped.
    max_n_hl : float
        Maximum number of half-lives of decay.  Default 10 means
        < 0.1% of original activity remains — certainly noise.
    """
    if df.empty or "HalfLife" not in df.columns:
        return df

    # Parse irradiation end time
    irr_stop_str = getattr(config, "irr_stop", None) if config else None
    irr_stop_dt = parse_dt(irr_stop_str)
    if irr_stop_dt is None:
        logger.info("  Timing gate: skipped (no irr_stop in config)")
        return df

    if spectra_dict is None or len(spectra_dict) == 0:
        logger.info("  Timing gate: skipped (no spectra_dict)")
        return df

    # Pre-compute decay time (seconds) per spectrum label
    spec_decay_s: Dict[str, float] = {}
    for label, spec_obj in spectra_dict.items():
        st = parse_dt(getattr(spec_obj, 'start_time', None))
        if st is not None:
            spec_decay_s[label] = max((st - irr_stop_dt).total_seconds(), 0.0)

    if not spec_decay_s:
        logger.info("  Timing gate: skipped (no spectrum start times found)")
        return df

    # Vectorised: compute n_hl for each row
    half_lives = pd.to_numeric(df["HalfLife"], errors="coerce")
    spectra = df["Spectrum"].astype(str)
    decay_times = spectra.map(spec_decay_s)

    # n_hl = decay_time / half_life; NaN if either is missing/invalid
    n_hl = decay_times / half_lives
    dead_mask = (n_hl > max_n_hl) & n_hl.notna()

    n_dead = int(dead_mask.sum())
    if n_dead > 0:
        dead_df = df[dead_mask]
        dead_hls = half_lives[dead_mask]
        dead_nhls = n_hl[dead_mask]
        reason_strs = [
            f"n_hl={nhl:.1f} > {max_n_hl:.0f} (t1/2={hl:.1f}s)"
            for nhl, hl in zip(dead_nhls, dead_hls)
        ]
        log_entries = pd.DataFrame({
            "Spectrum": dead_df["Spectrum"].values,
            "Isotope":  dead_df["Isotope"].values,
            "Bucket":   "timing_dead",
            "Reason":   reason_strs,
        })
        filter_log.extend(log_entries.to_dict("records"))
        logger.info(f"  Timing gate: {n_dead} rows removed "
                     f"(>{max_n_hl:.0f} half-lives)")

    return df[~dead_mask]


# -------------------------------------------------------------------
#  Bucket filter log builder
# -------------------------------------------------------------------

def _build_bucket_filter_log(buckets: Dict[str, pd.DataFrame]) -> List[dict]:
    """Produce a drop log for the non-survivor buckets."""
    log: List[dict] = []
    reason_map = {
        "background":           "Isotope is in the background set",
        "untraceable":          "No known (n,g) or (n,p) production pathway",
        "traceable_meta":       "Metastable — binned separately from ground state",
        "physically_impossible": "Element physically impossible in this matrix",
        "timing_dead":          "Isotope has decayed beyond detection threshold",
    }
    for bucket_name, reason in reason_map.items():
        bdf = buckets.get(bucket_name, pd.DataFrame())
        if bdf.empty:
            continue
        log_entries = pd.DataFrame({
            "Spectrum": bdf["Spectrum"].values if "Spectrum" in bdf.columns else np.nan,
            "Isotope":  bdf["Isotope"].values if "Isotope" in bdf.columns else np.nan,
            "Bucket":   bucket_name,
            "Reason":   reason,
        })
        log.extend(log_entries.to_dict("records"))
    return log


# -------------------------------------------------------------------
#  Public API: Unified Bucket Filter
# -------------------------------------------------------------------

def bucket_filter(
    candidates_df: pd.DataFrame,
    nuclear_data: Optional[Dict[str, Any]] = None,
    config: Any = None,
    spectra_dict: Optional[Dict[str, Any]] = None,
    max_n_hl: float = 10.0,
    include_metastable: bool = False,
) -> BucketFilterResult:
    """
    Bucket Sort: Bin isotope candidates into buckets with physics gates.

    Steps:
      A.  Populate parent metadata (NGParent, NPParent, abundances)
      B.  Domain aggregation (one row per Spectrum × Isotope)
      B2. Matrix-impossible element veto (prior == 0.0 → drop)
      C.  Bin into standard buckets (background / meta / ground / untraceable)
      C2. Half-life timing gate (dead isotopes → drop)
      D.  Build filter log

    Parameters
    ----------
    candidates_df : pd.DataFrame
        Raw output of build_isotope_candidates().
    nuclear_data : dict, optional
        Output of load_nuclear_data().
    config : NAAConfig, optional
        For matrix_type, irradiation times, timing gate.
        If None, matrix veto and timing gate are skipped.
    spectra_dict : dict, optional
        {spec_label: SpectrumObject} for timing gate.
        If None, timing gate uses config fallback.
    max_n_hl : float
        Maximum half-lives of decay before removal (default: 10).

    Returns
    -------
    BucketFilterResult
        .traceable_ground  — survivor DataFrame
        .buckets           — all bins as dict
        .filter_log        — drop records
    """
    if candidates_df.empty:
        empty = pd.DataFrame()
        return BucketFilterResult(
            traceable_ground=empty,
            buckets={
                "background": empty, "traceable_meta": empty,
                "traceable_ground": empty, "untraceable": empty,
                "physically_impossible": empty, "timing_dead": empty,
            },
            filter_log=[],
        )

    n_in = len(candidates_df)
    n_iso = candidates_df["Isotope"].nunique() if "Isotope" in candidates_df.columns else "?"
    spectra = candidates_df["Spectrum"].unique().tolist() if "Spectrum" in candidates_df.columns else []
    logger.info(
        f"Bucket filter: {n_in} candidates | "
        f"{n_iso} unique isotopes | spectra={spectra}"
    )

    filter_log: List[dict] = []

    # -- A: populate parent metadata (cheap) --
    df = _populate_parent_metadata(candidates_df, nuclear_data)

    # -- B: domain aggregation --
    before_agg = len(df)
    df = _phase1_aggregate_domains(df)
    n_collapsed = before_agg - len(df)
    if n_collapsed > 0:
        logger.info(f"  Domain aggregation: {before_agg} -> {len(df)} rows "
                     f"({n_collapsed} collapsed)")

    # -- B2: physics-impossible element veto (V20: decoupled from S_matrix) --
    # Uses is_physics_impossible() — noble gases are always rejected
    # regardless of matrix type, including matrix="none".
    phys_impossible = pd.DataFrame()
    before_veto = len(df)
    df_after_veto = _apply_physics_veto(df, filter_log)
    phys_impossible = df[~df.index.isin(df_after_veto.index)]
    df = df_after_veto.reset_index(drop=True)

    # -- C: bin into the four standard buckets --
    buckets = bin_isotope_buckets(df)

    # -- C2: half-life timing gate on traceable_ground only --
    timing_dead = pd.DataFrame()
    ground = buckets["traceable_ground"]
    if config is not None and not ground.empty:
        before_timing = len(ground)
        ground = _apply_timing_gate(
            ground, config, spectra_dict, filter_log, max_n_hl=max_n_hl,
        )
        n_timing_dead = before_timing - len(ground)
        if n_timing_dead > 0:
            timing_dead = buckets["traceable_ground"][
                ~buckets["traceable_ground"].index.isin(ground.index)
            ]
            logger.info(f"  Timing gate: {before_timing} -> {len(ground)} "
                         f"({n_timing_dead} timing-dead removed)")
        buckets["traceable_ground"] = ground.reset_index(drop=True)

    # -- C3: Saturation gate — drop isotopes that can't be meaningfully produced --
    # Saturation S = 1 - exp(-λ·T_irr). If S < min_saturation, the isotope's
    # half-life is so long relative to the irradiation time that it barely activates.
    # These hypotheses waste EM solver slots and produce unphysical concentrations.
    saturation_dead = pd.DataFrame()
    min_saturation = 0.01  # 1% — same threshold used in naa_quantification
    ground = buckets["traceable_ground"]
    if config is not None and not ground.empty and "HalfLife" in ground.columns:
        _irr_start = getattr(config, "irr_start", None)
        _irr_stop = getattr(config, "irr_stop", None)
        if _irr_start and _irr_stop:
            from naa_quantification import parse_time
            try:
                _t_irr = (parse_time(_irr_stop) - parse_time(_irr_start)).total_seconds()
                if _t_irr > 0:
                    _hl = ground["HalfLife"].astype(float)
                    _lam = np.log(2) / _hl.where(_hl > 0, np.nan)
                    _sat = 1.0 - np.exp(-_lam * _t_irr)
                    _low_sat = _sat.fillna(1.0) < min_saturation
                    if _low_sat.any():
                        n_low = int(_low_sat.sum())
                        saturation_dead = ground[_low_sat].copy()
                        saturation_dead["SaturationFactor"] = _sat[_low_sat]
                        # Log each dropped isotope
                        for _, r in saturation_dead.iterrows():
                            filter_log.append({
                                "Spectrum": r.get("Spectrum", ""),
                                "Isotope": r.get("Isotope", ""),
                                "StageDropped": "saturation_gate",
                                "ReasonCode": (
                                    f"Saturation={_sat.loc[r.name]:.2e} < {min_saturation:.0%} "
                                    f"(t½={r['HalfLife']:.0f}s, T_irr={_t_irr:.0f}s)"
                                ),
                            })
                        ground = ground[~_low_sat].reset_index(drop=True)
                        buckets["traceable_ground"] = ground
                        logger.info(
                            f"  Saturation gate: {n_low} hypotheses dropped "
                            f"(saturation < {min_saturation:.0%} for T_irr={_t_irr:.0f}s)"
                        )
            except Exception as _sat_exc:
                logger.debug(f"  Saturation gate skipped: {_sat_exc}")

    # -- Add new buckets --
    buckets["physically_impossible"] = phys_impossible.reset_index(drop=True)
    buckets["timing_dead"] = timing_dead.reset_index(drop=True)
    buckets["saturation_dead"] = saturation_dead.reset_index(drop=True)

    # -- D: build unified filter log --
    # The filter_log already has entries from matrix veto and timing gate.
    # Add the standard bucket drops.
    std_log = _build_bucket_filter_log({
        "background": buckets["background"],
        "untraceable": buckets["untraceable"],
        "traceable_meta": buckets["traceable_meta"],
    })
    filter_log.extend(std_log)

    # -- Log summary --
    for name, bdf in buckets.items():
        if len(bdf) > 0:
            logger.info(f"  {name:24s}: {len(bdf):>5d} rows")

    # v1.0 [workstream 1d]: include background isotopes as real hypotheses
    # when bg_hypothesis_mode == "individual". They enter the solver as
    # HypothesisClass.BACKGROUND and compete for counts at their gamma lines
    # instead of being absorbed by the monolithic __BG__ sink.
    _bg_mode = getattr(config, "bg_hypothesis_mode", "drop") if config is not None else "drop"
    bg_survivors = buckets.get("background", pd.DataFrame())
    if _bg_mode == "individual" and not bg_survivors.empty:
        n_bg = len(bg_survivors)
        logger.info(f"  BG hypothesis mode=individual: {n_bg} background "
                     f"isotopes included as real hypotheses")
    else:
        bg_survivors = pd.DataFrame()  # drop them (legacy behavior)

    # V0.9.6: Include metastable hypotheses ONLY if their ground-state
    # parent is also detected.  A metastable state (e.g. Mn64m) can only
    # exist if something produced it — either the ground state (Mn64) or
    # a production parent (e.g. Fe64 via (n,p)).  Without a detected parent,
    # the metastable is almost certainly a false positive from a single
    # accidental peak match.
    survivors = buckets["traceable_ground"]
    if include_metastable:
        meta_survivors = buckets.get("traceable_meta", pd.DataFrame())
        if not meta_survivors.empty and "Isotope" in meta_survivors.columns:
            # Build set of ground-state isotope names present in survivors
            # (across all spectra — parent may be in a different spectrum)
            _ground_isos = set(
                survivors["Isotope"].astype(str).str.strip().str.upper()
            ) if not survivors.empty and "Isotope" in survivors.columns else set()

            # Build reverse decay map: which detected isotopes produce which metastable?
            # e.g. Mo99 → Tc99m via β⁻ (DECAY_LUT: Mo99.daughter = "Tc99m")
            _decay_parents_of_meta = {}  # meta_iso_upper → set of parent iso names
            try:
                from nuclear_data_unified import DECAY_LUT as _DLUT
                for parent_name, info in _DLUT.items():
                    daughter = str(info.get("daughter", "")).strip().upper()
                    if daughter:
                        _decay_parents_of_meta.setdefault(daughter, set()).add(
                            parent_name.strip().upper()
                        )
            except (ImportError, Exception):
                pass

            def _has_detected_parent(meta_iso: str) -> bool:
                """Check if a metastable's ground state or decay parent is detected."""
                meta_iso = str(meta_iso).strip()
                meta_upper = meta_iso.upper()
                # 1. Strip trailing 'm' to get ground state: Mn64m → Mn64
                if meta_iso.endswith("m"):
                    ground = meta_iso[:-1].upper()
                    if ground in _ground_isos:
                        return True
                # 2. Check DECAY_LUT: is any detected isotope a decay parent
                #    that produces this metastable? (e.g. Mo99 → Tc99m)
                decay_parents = _decay_parents_of_meta.get(meta_upper, set())
                if decay_parents & _ground_isos:
                    return True
                return False

            _parent_mask = meta_survivors["Isotope"].apply(_has_detected_parent)
            curated_meta = meta_survivors[_parent_mask]
            n_rejected = len(meta_survivors) - len(curated_meta)

            if not curated_meta.empty:
                survivors = pd.concat(
                    [survivors, curated_meta], ignore_index=True,
                )
            logger.info(
                f"  Metastable filter: {len(curated_meta)} included, "
                f"{n_rejected} rejected (no detected parent) "
                f"from {len(meta_survivors)} total metastable"
            )

    # v1.0 [workstream 1d]: append BG survivors after metastable inclusion
    if not bg_survivors.empty:
        survivors = pd.concat(
            [survivors, bg_survivors], ignore_index=True,
        )

    # -- Verify no dups --
    if "Spectrum" in survivors.columns and "Isotope" in survivors.columns:
        dup_check = survivors.groupby(["Spectrum", "Isotope"]).size()
        n_dup = int((dup_check > 1).sum())
        if n_dup > 0:
            logger.warning(f"  {n_dup} duplicate (Spectrum, Isotope) pairs in survivors!")

    logger.info(f"Bucket filter complete: {len(survivors)} survivors from {n_in} input")

    return BucketFilterResult(
        traceable_ground=survivors.reset_index(drop=True),
        buckets={k: v.reset_index(drop=True) for k, v in buckets.items()},
        filter_log=filter_log,
    )


# -------------------------------------------------------------------
#  Convenience: pretty-print bucket filter summary
# -------------------------------------------------------------------

def print_bucket_summary(result: "BucketFilterResult") -> None:
    """Print a readable summary of bucket filter results."""
    print("=" * 60)
    print("  BUCKET FILTER SUMMARY")
    print("=" * 60)
    total_in = sum(len(v) for v in result.buckets.values())
    for name, bdf in result.buckets.items():
        marker = " <- survivors" if name == "traceable_ground" else ""
        if len(bdf) > 0 or name in ("traceable_ground",):
            print(f"  {name:24s}: {len(bdf):>5d}{marker}")
    print(f"  {'TOTAL':24s}: {total_in:>5d}")
    print()

    fdf = result.traceable_ground
    if "Spectrum" in fdf.columns:
        print("  Survivors per spectrum:")
        for spec, g in fdf.groupby("Spectrum"):
            print(f"    {spec}: {len(g)} rows, {g['Isotope'].nunique()} unique isotopes")
    print()

    # Dup check
    if "Spectrum" in fdf.columns and "Isotope" in fdf.columns:
        dup_check = fdf.groupby(["Spectrum", "Isotope"]).size()
        n_dup = int((dup_check > 1).sum())
        if n_dup > 0:
            print(f"  WARNING: {n_dup} duplicate (Spectrum, Isotope) pairs!")
        else:
            print(f"  OK: No duplicate (Spectrum, Isotope) pairs")
    print()

    if result.filter_log:
        log_df = pd.DataFrame(result.filter_log)
        print("  Dropped by bucket:")
        for bucket, cnt in log_df["Bucket"].value_counts().items():
            print(f"    {bucket:24s}: {cnt}")
    print("=" * 60)


# ── Backward-compatible aliases (old notebooks use these names) ──
Phase1Result = BucketFilterResult
phase1_bucket_filter = bucket_filter
print_phase1_summary = print_bucket_summary
