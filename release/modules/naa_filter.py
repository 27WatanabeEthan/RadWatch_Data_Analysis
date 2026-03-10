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
import numpy as np
import pandas as pd
import warnings
import logging
import ast

from naa_utils import (
    parse_isotope,
    normalise_isotope_name,
    isotope_to_upper,
    get_ng_parent,
    get_np_parent,
    safe_divide,
    _parse_dt,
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
    _calculate_activities,
    _add_line_strength_sigma,
    _add_snr_columns,
    _append_brmatch_score,
    _attach_parent_xs,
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
            filtered_df=candidate_df.copy(),
            filter_log=[],
            bucket_summary={},
            metrics_df=candidate_df.copy(),
        )

    filter_log: List[dict] = []

    # =================================================================
    # Step 1: Calculate per-peak activities + populate parent/abundance
    #         columns (NGParent, NPParent, NGParentAbun, NPParentAbun,
    #         NatAbundance, is_background) via _calculate_activities.
    # =================================================================
    logger.info("Bucket sort step 1/4: Calculating activities + parent metadata...")
    df = _calculate_activities(candidate_df, eff_func, spectra_dict, nuclear_data)
    logger.info(f"  {len(df)} candidates with activities computed")

    # =================================================================
    # Step 2: LineStrengthSigma -- diagnostic only, NOT used to gate rows.
    #         LineStrengthSigma_i = Counts_i / Uncertainties_i
    # =================================================================
    logger.info("Bucket sort step 2/4: Computing LineStrengthSigma (diagnostic only)...")
    df = _add_line_strength_sigma(df)

    # Save full metrics df BEFORE any bucketing drops
    metrics_df = df.copy()

    # =================================================================
    # Step 3: Bin into buckets (background / metastable / untraceable /
    #         traceable_ground).  No BRMatch or coincidence logic here.
    # =================================================================
    logger.info("Bucket sort step 3/4: Binning isotope buckets...")
    buckets, df, bucket_dropped = _bin_isotope_buckets(df, config, filter_log)
    logger.info(
        f"  After bucketing: {len(df)} traceable candidates "
        f"({bucket_dropped} dropped as background/untraceable)"
    )

    # =================================================================
    # Step 4: Aggregate domains -- one row per (Spectrum, Isotope).
    # NOTE: BRMatchScore / coincidence cut removed from bucket sort.
    #       Run those downstream (nuclear data gate / scoring) on survivors only.
    # =================================================================
    aggregate_domains = getattr(config, "filter_aggregate_domains", True)
    if aggregate_domains:
        logger.info("Bucket sort step 4/4: Aggregating domains...")
        before_agg = len(df)
        df = _aggregate_domains(df)
        logger.info(
            f"  Domain aggregation: {before_agg} -> {len(df)} rows"
        )
    else:
        logger.info("Bucket sort step 4/4: Domain aggregation disabled, skipping.")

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
        return NuclearFilterResult(filtered_df=filtered_df.copy(), filter_log=[])

    filter_log: List[dict] = []
    df = filtered_df.copy()

    # =================================================================
    # Step 7: Attach parent cross-sections
    # =================================================================
    logger.info("Nuclear data gate step 1/3: Attaching parent cross-sections...")
    df = _attach_parent_xs(df, nuclear_data)

    # Log XS coverage
    if "NGParent_XSth" in df.columns:
        n_has_ng = df["NGParent_XSth"].apply(
            lambda x: isinstance(x, (int, float)) and np.isfinite(x) and x > 0
        ).sum()
        logger.info(f"  NG XS coverage: {n_has_ng}/{len(df)} rows")
    if "NPParent_XSth" in df.columns:
        n_has_np = df["NPParent_XSth"].apply(
            lambda x: isinstance(x, (int, float)) and np.isfinite(x) and x > 0
        ).sum()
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

    if "is_background" not in df.columns:
        if bg_set:
            df["is_background"] = df["Isotope"].apply(
                lambda iso: is_background(str(iso), bg_set)
            )
        else:
            df["is_background"] = False

    bg_df = df.loc[df["is_background"]].copy()
    nonbg_df = df.loc[~df["is_background"]].copy()

    has_ng = nonbg_df["NGParentAbun"].fillna(0) > 0
    has_np = nonbg_df["NPParentAbun"].fillna(0) > 0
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

    keep_bg = not getattr(config, "filter_drop_background", True)
    keep_untraceable = not getattr(config, "filter_drop_untraceable", True)

    parts = []
    dropped_count = 0

    bg_df = buckets["background"]
    if keep_bg and len(bg_df) > 0:
        parts.append(bg_df)
    else:
        for _, row in bg_df.iterrows():
            filter_log.append({
                "Spectrum": row.get("Spectrum"),
                "Isotope": row.get("Isotope"),
                "StageDropped": "bucket_background",
                "ReasonCode": "Background isotope (decay chain / K40 / Cs137)",
            })
        dropped_count += len(bg_df)

    parts.append(buckets["traceable_ground"])
    parts.append(buckets["traceable_meta"])

    ut_df = buckets["untraceable"]
    if keep_untraceable and len(ut_df) > 0:
        parts.append(ut_df)
    else:
        for _, row in ut_df.iterrows():
            filter_log.append({
                "Spectrum": row.get("Spectrum"),
                "Isotope": row.get("Isotope"),
                "StageDropped": "bucket_untraceable",
                "ReasonCode": row.get("Reason", "No neutron activation production pathway"),
            })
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

    for idx in df.index[dropped_mask]:
        row = df.loc[idx]
        filter_log.append({
            "Spectrum": row.get("Spectrum"),
            "Isotope": row.get("Isotope"),
            "StageDropped": "coincidence_gate",
            "ReasonCode": (
                f"BRMatch={row.get('BRMatchScore', np.nan):.3f}, "
                f"MatchedLines={row.get('MatchedExpLines', 0)}/{row.get('TotalExpLines', 0)}, "
                f"MaxBR={row.get('MaxMatchedBR', 0.0):.1f}%"
            ),
        })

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

    def _classify(row):
        iso = str(row.get("Isotope", ""))
        is_meta = iso.endswith("m")
        bucket = row.get("Bucket", "")

        if is_meta or bucket == "traceable_meta":
            return {
                "ParentType": "metastable",
                "Hypothesis": f"{iso}_meta",
                "BestParentIsotope": iso.rstrip("m"),
                "XSth": np.nan,
                "XSfast": np.nan,
                "ParentAbun": np.nan,
            }

        ng_abun = _safe_float(row.get("NGParentAbun"))
        np_abun = _safe_float(row.get("NPParentAbun"))
        has_ng = ng_abun is not None and ng_abun > 0
        has_np = np_abun is not None and np_abun > 0

        ng_xs = _safe_float(row.get("NGParent_XSth"), 0.0)
        np_xs = _safe_float(row.get("NPParent_XSth"), 0.0)

        ng_rate = (ng_abun or 0.0) * (ng_xs or 0.0) if has_ng else 0.0
        np_rate = (np_abun or 0.0) * (np_xs or 0.0) if has_np else 0.0

        if has_ng and has_np:
            parent_type = "both"
            hyp = f"{iso}_both"
            if ng_rate >= np_rate:
                best_parent = row.get("NGParent")
                best_xs_th = ng_xs
                best_xs_fast = _safe_float(row.get("NGParent_XSfast"), 0.0)
                best_abun = ng_abun
            else:
                best_parent = row.get("NPParent")
                best_xs_th = np_xs
                best_xs_fast = _safe_float(row.get("NPParent_XSfast"), 0.0)
                best_abun = np_abun
        elif has_ng:
            parent_type = "n,gamma"
            hyp = f"{iso}_ng"
            best_parent = row.get("NGParent")
            best_xs_th = ng_xs
            best_xs_fast = _safe_float(row.get("NGParent_XSfast"), 0.0)
            best_abun = ng_abun
        elif has_np:
            parent_type = "n,p"
            hyp = f"{iso}_np"
            best_parent = row.get("NPParent")
            best_xs_th = np_xs
            best_xs_fast = _safe_float(row.get("NPParent_XSfast"), 0.0)
            best_abun = np_abun
        else:
            parent_type = "unknown"
            hyp = f"{iso}_unknown"
            best_parent = np.nan
            best_xs_th = np.nan
            best_xs_fast = np.nan
            best_abun = np.nan

        return {
            "ParentType": parent_type,
            "Hypothesis": hyp,
            "BestParentIsotope": best_parent,
            "XSth": best_xs_th if best_xs_th else np.nan,
            "XSfast": best_xs_fast if best_xs_fast else np.nan,
            "ParentAbun": best_abun if best_abun else np.nan,
        }

    annotations = out.apply(_classify, axis=1, result_type="expand")
    out["ParentType"] = annotations["ParentType"]
    out["Hypothesis"] = annotations["Hypothesis"]
    out["ParentIsotope"] = annotations["BestParentIsotope"]
    out["XSth"] = annotations["XSth"]
    out["XSfast"] = annotations["XSfast"]
    out["ParentAbun"] = annotations["ParentAbun"]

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
    records = []
    for _, row in df.iterrows():
        base = row.to_dict()
        iso = str(base.get("Isotope", ""))
        is_meta = iso.endswith("m")
        bucket = base.get("Bucket", "")

        if is_meta or bucket == "traceable_meta":
            meta_row = base.copy()
            meta_row["ParentType"] = "metastable"
            meta_row["ParentIsotope"] = iso.rstrip("m")
            meta_row["XSth"] = np.nan
            meta_row["XSfast"] = np.nan
            meta_row["ParentAbun"] = np.nan
            meta_row["Hypothesis"] = f"{iso}_meta"
            records.append(meta_row)
            continue

        expanded = False
        ng_abun = _safe_float(base.get("NGParentAbun"))
        if ng_abun is not None and ng_abun > 0:
            ng = base.copy()
            ng["ParentType"] = "n,gamma"
            ng["ParentIsotope"] = base.get("NGParent")
            ng["XSth"] = _safe_float(base.get("NGParent_XSth"))
            ng["XSfast"] = _safe_float(base.get("NGParent_XSfast"))
            ng["ParentAbun"] = ng_abun
            ng["Hypothesis"] = f"{iso}_ng"
            records.append(ng)
            expanded = True

        np_abun = _safe_float(base.get("NPParentAbun"))
        if np_abun is not None and np_abun > 0:
            npv = base.copy()
            npv["ParentType"] = "n,p"
            npv["ParentIsotope"] = base.get("NPParent")
            npv["XSth"] = _safe_float(base.get("NPParent_XSth"))
            npv["XSfast"] = _safe_float(base.get("NPParent_XSfast"))
            npv["ParentAbun"] = np_abun
            npv["Hypothesis"] = f"{iso}_np"
            records.append(npv)
            expanded = True

        if not expanded:
            fallback = base.copy()
            fallback["ParentType"] = "unknown"
            fallback["ParentIsotope"] = np.nan
            fallback["XSth"] = np.nan
            fallback["XSfast"] = np.nan
            fallback["ParentAbun"] = np.nan
            fallback["Hypothesis"] = f"{iso}_unknown"
            records.append(fallback)

    if not records:
        return pd.DataFrame()

    df_expanded = pd.DataFrame(records)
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
        df.loc[non_meta_mask, "ParentRateProxy"] = df.loc[non_meta_mask].apply(
            lambda r: compute_parent_rate(r, phi_th, phi_fast), axis=1
        )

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

    df_gated = df[mask_abs & mask_group | nan_rate_has_abun].copy()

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

    for idx in dropped_idx:
        row = df.loc[idx]
        filter_log.append({
            "Spectrum": row.get("Spectrum"),
            "Isotope": row.get("Isotope"),
            "StageDropped": "parent_rate_gate",
            "ReasonCode": (
                f"ParentRate={row.get('ParentRateProxy', np.nan):.2e} "
                f"< abs_floor={abs_floor:.1e} or quantile cut"
            ),
        })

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
    df["_n_det"] = df.apply(
        lambda row: len(det) if isinstance(
            (det := row.get("DetectedEnergies")), (list, tuple, np.ndarray)
        ) else 0,
        axis=1,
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
        for idx in df.index[reject_mask]:
            row = df.loc[idx]
            elt = _get_element(row["Isotope"])
            filter_log.append({
                "Spectrum": row.get("Spectrum"),
                "Isotope":  row.get("Isotope"),
                "Bucket":   "physically_impossible",
                "Reason":   f"Element {elt} is physics-impossible in NAA (noble gas)",
            })
        logger.info(f"  Physics veto: {n_reject} rows removed (noble gases)")

    return df[~reject_mask].copy()


# -------------------------------------------------------------------
#  Step C2: Half-life timing gate
# -------------------------------------------------------------------

def _apply_timing_gate(
    df: pd.DataFrame,
    config: Any,
    spectra_dict: Optional[Dict[str, Any]],
    filter_log: list,
    max_n_hl: float = 15.0,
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
        Maximum number of half-lives of decay.  Default 15 means
        < 0.003% of original activity remains — certainly noise.
    """
    if df.empty or "HalfLife" not in df.columns:
        return df

    # Parse irradiation end time
    irr_stop_str = getattr(config, "irr_stop", None) if config else None
    irr_stop_dt = _parse_dt(irr_stop_str)
    if irr_stop_dt is None:
        logger.info("  Timing gate: skipped (no irr_stop in config)")
        return df

    if spectra_dict is None or len(spectra_dict) == 0:
        logger.info("  Timing gate: skipped (no spectra_dict)")
        return df

    # Pre-compute decay time (seconds) per spectrum label
    spec_decay_s: Dict[str, float] = {}
    for label, spec_obj in spectra_dict.items():
        st = _parse_dt(getattr(spec_obj, 'start_time', None))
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
        for idx in df.index[dead_mask]:
            row = df.loc[idx]
            hl = float(half_lives.at[idx])
            this_nhl = float(n_hl.at[idx])
            filter_log.append({
                "Spectrum": row.get("Spectrum"),
                "Isotope":  row.get("Isotope"),
                "Bucket":   "timing_dead",
                "Reason":   (f"n_hl={this_nhl:.1f} > {max_n_hl:.0f} "
                             f"(t1/2={hl:.1f}s)"),
            })
        logger.info(f"  Timing gate: {n_dead} rows removed "
                     f"(>{max_n_hl:.0f} half-lives)")

    return df[~dead_mask].copy()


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
        for _, row in bdf.iterrows():
            log.append({
                "Spectrum": row.get("Spectrum"),
                "Isotope":  row.get("Isotope"),
                "Bucket":   bucket_name,
                "Reason":   reason,
            })
    return log


# -------------------------------------------------------------------
#  Public API: Unified Bucket Filter
# -------------------------------------------------------------------

def bucket_filter(
    candidates_df: pd.DataFrame,
    nuclear_data: Optional[Dict[str, Any]] = None,
    config: Any = None,
    spectra_dict: Optional[Dict[str, Any]] = None,
    max_n_hl: float = 15.0,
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
        Maximum half-lives of decay before removal (default: 15).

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
    phys_impossible = df[~df.index.isin(df_after_veto.index)].copy()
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
            ].copy()
            logger.info(f"  Timing gate: {before_timing} -> {len(ground)} "
                         f"({n_timing_dead} timing-dead removed)")
        buckets["traceable_ground"] = ground.reset_index(drop=True)

    # -- Add new buckets --
    buckets["physically_impossible"] = phys_impossible.reset_index(drop=True)
    buckets["timing_dead"] = timing_dead.reset_index(drop=True)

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

    survivors = buckets["traceable_ground"]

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
