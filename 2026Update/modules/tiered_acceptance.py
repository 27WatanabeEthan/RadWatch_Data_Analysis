"""
TIERED ACCEPTANCE — V20 hybrid KDE + fixed-floor tier system
=============================================================

Classifies hypotheses into acceptance tiers using adaptive thresholds.

V20 upgrade: hybrid approach that respects physics constraints:
  1. Hard floor thresholds (physics-based, never go below)
  2. KDE valley detection (data-driven, adapts to confidence distribution)
  3. GMM validation (sanity check on KDE valleys)
  4. Merge rule: effective_threshold = max(hard_floor,
       min(kde_valley, fixed_threshold + adaptive_shift))

The confidence distribution is typically U-shaped (many at 0 from hard
vetoes, continuous tail 0.3-0.9), not bimodal — so a simple valley
approach fails. The KDE approach adapts to actual data quality.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from naa_matrix_priors import is_physics_impossible
from naa_utils import parse_isotope


# =====================================================================
#  V20: KDE Valley Detection + GMM Validation
# =====================================================================

# Hard floor thresholds — physics-based, never go below these
HARD_FLOORS = {
    "confirmed": 0.55,
    "probable": 0.35,
    "possible": 0.15,
}


def _detect_valleys_kde(
    confidences: np.ndarray,
    n_points: int = 200,
    bw_method: Optional[float] = None,
) -> Tuple[List[float], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Find valleys (local minima) in the KDE of the confidence distribution.

    Only considers active hypotheses (conf > 0.05) to avoid the mass at 0
    from hard vetoes dominating the KDE.

    Parameters
    ----------
    confidences : np.ndarray
        Confidence values for all active hypotheses.
    n_points : int
        Number of evaluation points for the KDE.
    bw_method : float, optional
        KDE bandwidth. If None, uses Scott's rule.

    Returns
    -------
    (valleys, x_grid, kde_values)
        valleys: list of confidence values at local minima
        x_grid: evaluation grid (for plotting)
        kde_values: KDE density values (for plotting)
    """
    # Filter to active confidences above the noise floor
    active = confidences[(confidences > 0.05) & (confidences < 1.0)]
    if len(active) < 10:
        return [], None, None

    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(active, bw_method=bw_method or "scott")
        x_grid = np.linspace(0.05, 1.0, n_points)
        kde_vals = kde(x_grid)

        # Find local minima
        valleys = []
        for i in range(1, len(kde_vals) - 1):
            if kde_vals[i] < kde_vals[i - 1] and kde_vals[i] < kde_vals[i + 1]:
                # Only consider valleys in the usable range (0.15 - 0.85)
                if 0.15 <= x_grid[i] <= 0.85:
                    valleys.append(float(x_grid[i]))

        return valleys, x_grid, kde_vals

    except ImportError:
        return [], None, None
    except Exception:
        return [], None, None


def _validate_valleys_gmm(
    confidences: np.ndarray,
    n_components: int = 2,
) -> Tuple[bool, Optional[float]]:
    """
    Validate KDE valleys using a GMM fit.

    If GMM finds clear 2-component separation (BIC improvement > 10),
    return the midpoint between component means as the validated boundary.

    Returns
    -------
    (valid, boundary)
        valid: True if GMM supports 2-component separation
        boundary: midpoint between GMM means, or None
    """
    active = confidences[(confidences > 0.05) & (confidences < 1.0)]
    if len(active) < 15:
        return False, None

    try:
        from sklearn.mixture import GaussianMixture

        gmm1 = GaussianMixture(n_components=1, random_state=42)
        gmm2 = GaussianMixture(n_components=2, random_state=42)

        X = active.reshape(-1, 1)
        gmm1.fit(X)
        gmm2.fit(X)

        # BIC improvement threshold
        bic_delta = gmm1.bic(X) - gmm2.bic(X)
        if bic_delta > 10:
            means = sorted(gmm2.means_.flatten())
            if len(means) == 2 and (means[1] - means[0]) > 0.10:
                boundary = float((means[0] + means[1]) / 2.0)
                return True, boundary

        return False, None

    except ImportError:
        return False, None
    except Exception:
        return False, None


def detect_adaptive_thresholds(
    confidences: np.ndarray,
    fixed_thresholds: Dict[str, float],
    adaptive_shifts: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], Dict[str, any]]:
    """
    Compute effective tier thresholds using hybrid KDE + fixed-floor system.

    Merge rule per threshold:
        effective = max(hard_floor, min(kde_valley, fixed + shift))

    KDE valley can LOWER a threshold (more permissive) but never below
    the hard floor.  KDE valley can RAISE a threshold (more conservative)
    but never above the fixed default.

    Parameters
    ----------
    confidences : np.ndarray
        All confidence values.
    fixed_thresholds : dict
        Base thresholds {confirmed, probable, possible}.
    adaptive_shifts : dict, optional
        Per-tier shifts from S_matrix etc.

    Returns
    -------
    (effective_thresholds, diagnostics)
    """
    diagnostics = {"method": "fixed", "kde_valleys": [], "gmm_valid": False}

    # Start with fixed thresholds
    effective = dict(fixed_thresholds)

    if adaptive_shifts:
        for key in effective:
            effective[key] = effective.get(key, 0.5) - adaptive_shifts.get(key, 0.0)

    # Try KDE valley detection
    valleys, x_grid, kde_vals = _detect_valleys_kde(confidences)
    diagnostics["kde_valleys"] = valleys
    diagnostics["kde_x"] = x_grid
    diagnostics["kde_y"] = kde_vals

    if len(valleys) >= 1:
        # Validate with GMM
        gmm_valid, gmm_boundary = _validate_valleys_gmm(confidences)
        diagnostics["gmm_valid"] = gmm_valid
        diagnostics["gmm_boundary"] = gmm_boundary

        # Sort valleys descending to assign to tiers
        sorted_valleys = sorted(valleys, reverse=True)

        # Try to assign valleys to tier boundaries
        # Highest valley → confirmed/probable boundary
        # Second valley → probable/possible boundary
        if len(sorted_valleys) >= 1:
            v1 = sorted_valleys[0]
            # KDE valley can lower the confirmed threshold but not below floor
            candidate = max(HARD_FLOORS["confirmed"], min(v1, effective["confirmed"]))
            if gmm_valid or abs(v1 - effective["confirmed"]) < 0.15:
                effective["confirmed"] = candidate
                diagnostics["method"] = "kde" if not gmm_valid else "kde+gmm"

        if len(sorted_valleys) >= 2:
            v2 = sorted_valleys[1]
            candidate = max(HARD_FLOORS["probable"], min(v2, effective["probable"]))
            effective["probable"] = candidate

    # Enforce hard floors
    for key in ["confirmed", "probable", "possible"]:
        effective[key] = max(HARD_FLOORS[key], effective[key])

    # Enforce monotonic ordering
    if effective["probable"] >= effective["confirmed"] - 0.05:
        effective["probable"] = effective["confirmed"] - 0.05
    if effective["possible"] >= effective["probable"] - 0.05:
        effective["possible"] = effective["probable"] - 0.05

    # Re-enforce floors after ordering
    effective["probable"] = max(HARD_FLOORS["probable"], effective["probable"])
    effective["possible"] = max(HARD_FLOORS["possible"], effective["possible"])

    diagnostics["effective"] = dict(effective)
    return effective, diagnostics


# =====================================================================
#  Tiered acceptance (replaces valley detection)
# =====================================================================

def classify_tiers(
    df: pd.DataFrame,
    tier_thresholds: Optional[Dict[str, float]] = None,
    multi_spectrum_boost: bool = True,
    matrix_relaxation: float = 0.20,
    pathway_ambiguity_bonus: float = 0.08,
    effective_threshold_range: Tuple[float, float] = (0.20, 0.85),
    use_kde: bool = True,
) -> pd.DataFrame:
    """
    Classify hypotheses into acceptance tiers based on Confidence
    and multi-spectrum corroboration.

    V20: Hybrid KDE + fixed-floor system. KDE valleys from the
    confidence distribution can adjust thresholds (but never below
    physics-based hard floors).

    Per-hypothesis thresholds shift based on S_matrix (sample-matrix
    plausibility) and PathwayAmbiguous flag (always-on adaptive tiers).

    Parameters
    ----------
    df : pd.DataFrame
        Solver output (scored_df) with Confidence column.
    tier_thresholds : dict, optional
        Override thresholds. Keys: 'confirmed', 'probable', 'possible'.
    multi_spectrum_boost : bool
        If True, isotopes detected in 2+ spectra get tier promotion
        (gated on S_matrix >= 0.50 to prevent boosting matrix-
        implausible isotopes).
    matrix_relaxation : float
        How much S_matrix shifts thresholds. Positive = high-S_matrix
        elements get lower thresholds (easier to confirm).
        shift = (S_matrix - 0.50) * matrix_relaxation
    pathway_ambiguity_bonus : float
        Flat threshold reduction for hypotheses flagged PathwayAmbiguous
        (compensates pathway self-competition in EM solver).
    effective_threshold_range : tuple(float, float)
        (min, max) clamp for effective thresholds.
    use_kde : bool
        If True, use KDE valley detection for adaptive thresholds (V20).

    Returns
    -------
    df with new columns: Tier, TierLabel, TierNumeric,
        EffThreshold_Confirmed/Probable/Possible, _kde_diagnostics (attr)
    """
    df = df.copy()

    thresholds = {
        "confirmed": 0.65,
        "probable":  0.50,
        "possible":  0.30,
    }
    if tier_thresholds:
        thresholds.update(tier_thresholds)

    # V20: KDE-based adaptive thresholds
    kde_diag = None
    if use_kde and "Confidence" in df.columns:
        conf_arr = df["Confidence"].values.astype(float)
        kde_thresholds, kde_diag = detect_adaptive_thresholds(
            conf_arr, thresholds
        )
        # Use KDE-adjusted thresholds as the base
        thresholds = kde_thresholds

    eff_lo, eff_hi = effective_threshold_range

    # Count how many spectra each isotope appears in (among active rows)
    active = df[df.get("Active", True) == True] if "Active" in df.columns else df
    if "Spectrum" in df.columns and "Isotope" in df.columns:
        iso_spec_counts = (
            active.groupby("Isotope")["Spectrum"]
            .nunique()
            .to_dict()
        )
    else:
        iso_spec_counts = {}

    tiers = []
    eff_confirmed_list = []
    eff_probable_list = []
    eff_possible_list = []

    for _, row in df.iterrows():
        conf = float(row.get("Confidence", 0.0))
        iso = str(row.get("Isotope", ""))
        n_spectra = iso_spec_counts.get(iso, 1)
        is_active = row.get("Active", True)

        # Hard vetoes → rejected (V20: S_matrix removed from compound vetoes)
        s6 = float(row.get("S6_TimingPlausibility", 1.0))
        s2 = float(row.get("S2_BRMatch", 1.0))
        s8 = float(row.get("S8_DecayConsistency", 1.0))

        # Physics-impossible element check (V20)
        elt = parse_isotope(str(iso))[0] if iso else ""
        phys_impossible = is_physics_impossible(elt) if elt else False

        # Compute per-hypothesis effective thresholds (adaptive, always-on)
        s_matrix = float(row.get("S_matrix", 0.50))
        is_ambig = bool(row.get("PathwayAmbiguous", False))

        matrix_shift = (s_matrix - 0.50) * matrix_relaxation
        pathway_shift = pathway_ambiguity_bonus if is_ambig else 0.0

        eff_conf = thresholds["confirmed"] - matrix_shift - pathway_shift
        eff_prob = thresholds["probable"] - matrix_shift - pathway_shift
        eff_poss = thresholds["possible"] - matrix_shift - pathway_shift

        # Clamp to range
        eff_conf = max(eff_lo, min(eff_hi, eff_conf))
        eff_prob = max(eff_lo, min(eff_hi, eff_prob))
        eff_poss = max(eff_lo, min(eff_hi, eff_poss))

        # Enforce monotonic ordering with min 0.05 gap
        if eff_prob >= eff_conf - 0.05:
            eff_prob = eff_conf - 0.05
        if eff_poss >= eff_prob - 0.05:
            eff_poss = eff_prob - 0.05
        # Re-clamp after gap enforcement
        eff_prob = max(eff_lo, eff_prob)
        eff_poss = max(eff_lo, eff_poss)

        eff_confirmed_list.append(eff_conf)
        eff_probable_list.append(eff_prob)
        eff_possible_list.append(eff_poss)

        if not is_active or conf <= 0:
            tier = 4
        elif phys_impossible:
            tier = 4
        elif s6 == 0 or s2 < 0.05:
            tier = 4
        elif (np.isfinite(s8) and s8 < 0.02):
            tier = 4
        elif conf >= eff_conf:
            tier = 1
        elif conf >= eff_prob:
            tier = 2
        elif conf >= eff_poss:
            tier = 3
        else:
            tier = 4

        # Multi-spectrum boost: promote by 1 tier if seen in 2+ spectra
        # BUT NOT for matrix-implausible isotopes (low S_matrix)
        if multi_spectrum_boost and n_spectra >= 2 and tier > 1 and tier < 4:
            if s_matrix >= 0.50:
                tier -= 1

        tiers.append(tier)

    tier_labels = {1: "CONFIRMED", 2: "PROBABLE", 3: "POSSIBLE", 4: "REJECTED"}
    df["TierNumeric"] = tiers
    df["Tier"] = [tier_labels[t] for t in tiers]

    # V23: TierLabel — annotated with HypothesisClass for non-activated types
    _class_prefix = {
        "background": "Background",
        "metastable": "Metastable",
        "decay_chain": "Decay-Chain",
        "escape": "Escape",
        "summing": "Summing",
        "unknown": "Unknown",
    }
    tier_label_list = []
    for i, t in enumerate(tiers):
        base = tier_labels[t]
        _raw_class = df.iloc[i].get("HypothesisClass", "") if "HypothesisClass" in df.columns else ""
        # Handle both enum objects and raw strings
        hyp_class = getattr(_raw_class, "value", str(_raw_class)).strip()
        prefix = _class_prefix.get(hyp_class, "")
        if prefix:
            tier_label_list.append(f"{prefix} ({base.lower()})")
        else:
            tier_label_list.append(base)
    df["TierLabel"] = tier_label_list

    # Diagnostic columns for adaptive thresholds (always-on)
    df["EffThreshold_Confirmed"] = eff_confirmed_list
    df["EffThreshold_Probable"] = eff_probable_list
    df["EffThreshold_Possible"] = eff_possible_list

    # Stash KDE diagnostics as DataFrame attribute (for notebook plots)
    if kde_diag is not None:
        df.attrs["_kde_diagnostics"] = kde_diag

    return df


def print_tier_summary(
    df: pd.DataFrame,
    target_isos: Optional[List[str]] = None,
) -> None:
    """Print a readable summary of tiered classification."""

    print(f"\n{'='*65}")
    print(f"  TIERED ISOTOPE CLASSIFICATION")
    print(f"{'='*65}")

    for tier_num, tier_label in [(1, "CONFIRMED"), (2, "PROBABLE"),
                                  (3, "POSSIBLE"), (4, "REJECTED")]:
        tier_df = df[df["TierNumeric"] == tier_num]
        n_rows = len(tier_df)
        n_iso = tier_df["Isotope"].nunique() if not tier_df.empty else 0

        marker = ""
        if tier_num <= 2:
            marker = "  ← report these"

        print(f"\n  Tier {tier_num} ({tier_label}): {n_rows} hypotheses, "
              f"{n_iso} unique isotopes{marker}")

        if tier_num <= 3 and not tier_df.empty:
            # Show top entries per tier
            show = tier_df.sort_values("Confidence", ascending=False)
            show = show.drop_duplicates("Isotope").head(15)
            for _, r in show.iterrows():
                iso = r.get("Isotope", "?")
                spec = r.get("Spectrum", "?")
                conf = r.get("Confidence", 0)
                hyp = r.get("Hypothesis", "?")
                s9 = r.get("S9_ProductionRate", 0)
                n_spec = df[df["Isotope"] == iso]["Spectrum"].nunique()
                multi = f" [{n_spec} spectra]" if n_spec > 1 else ""
                eff_t = r.get("EffThreshold_Confirmed", None)
                eff_str = f"  eff_t={eff_t:.2f}" if eff_t is not None else ""
                print(f"    {iso:12s} {spec:8s}  Conf={conf:.3f}  "
                      f"S9={s9:.2f}  ({hyp}){multi}{eff_str}")

    # Target isotope trace
    if target_isos:
        print(f"\n{'='*65}")
        print(f"  TARGET ISOTOPE STATUS")
        print(f"{'='*65}")
        for iso in target_isos:
            iso_df = df[df["Isotope"].astype(str) == iso]
            if iso_df.empty:
                print(f"  {iso:10s}  NOT FOUND")
                continue

            best = iso_df.sort_values("Confidence", ascending=False).iloc[0]
            tier = best.get("Tier", "?")
            conf = best.get("Confidence", 0)
            hyp = best.get("Hypothesis", "?")
            n_spec = iso_df["Spectrum"].nunique()

            # Show all pathways for this isotope
            pathways = iso_df.drop_duplicates("Hypothesis")[
                ["Hypothesis", "Confidence", "S9_ProductionRate"]
            ].sort_values("Confidence", ascending=False)

            if len(pathways) == 1:
                print(f"  {iso:10s}  {tier:12s}  Conf={conf:.3f}  "
                      f"({hyp})  [{n_spec} spectra]")
            else:
                print(f"  {iso:10s}  {tier:12s}  [{n_spec} spectra]")
                for _, p in pathways.iterrows():
                    dominant = " ←" if p["Confidence"] == conf else ""
                    print(f"    {p['Hypothesis']:16s}  "
                          f"Conf={p['Confidence']:.3f}  "
                          f"S9={p['S9_ProductionRate']:.2f}{dominant}")

    print(f"\n{'='*65}")


# =====================================================================
#  Pathway arbitration (ng vs np deduplication)
# =====================================================================

def arbitrate_pathways(
    confident_df: pd.DataFrame,
    s9_dominance_ratio: float = 5.0,
) -> pd.DataFrame:
    """
    For dual-pathway isotopes (ng + np), select the dominant pathway
    for quantification.

    When S9_ng / S9_np > threshold (or vice versa), the dominant
    pathway gets all the counts. When comparable, both are kept
    with a 'PathwayAmbiguous' flag.

    Parameters
    ----------
    confident_df : pd.DataFrame
        Solver confident output.
    s9_dominance_ratio : float
        If S9 ratio exceeds this, pick the winner.

    Returns
    -------
    DataFrame with columns: DominantPathway (bool), PathwayAmbiguous (bool)
    """
    df = confident_df.copy()
    df["DominantPathway"] = True
    df["PathwayAmbiguous"] = False

    if "Isotope" not in df.columns or "Spectrum" not in df.columns:
        return df
    if "S9_ProductionRate" not in df.columns:
        return df

    for (spec, iso), grp in df.groupby(["Spectrum", "Isotope"]):
        if len(grp) <= 1:
            continue

        # Get S9 values for each pathway
        s9_vals = grp["S9_ProductionRate"].values.astype(float)
        max_s9 = float(np.nanmax(s9_vals))
        min_s9 = float(np.nanmin(s9_vals))

        if min_s9 <= 0:
            min_s9 = 0.01  # avoid division by zero

        ratio = max_s9 / min_s9

        if ratio >= s9_dominance_ratio:
            # Clear winner — suppress the loser
            winner_mask = grp["S9_ProductionRate"] == max_s9
            loser_idx = grp.index[~winner_mask]
            df.loc[loser_idx, "DominantPathway"] = False
        else:
            # Ambiguous — always pick exactly one winner to prevent
            # activity starvation from 50/50 count splitting.
            # Tiebreaker: highest Confidence, then highest S9.
            sort_cols = ["Confidence", "S9_ProductionRate"]
            available = [c for c in sort_cols if c in grp.columns]
            if available:
                ranked = grp.sort_values(available, ascending=False)
            else:
                ranked = grp
            winner_idx = ranked.index[0]
            loser_idx = ranked.index[1:]

            # Flag ALL pathways in the group as ambiguous (for diagnostics)
            df.loc[grp.index, "PathwayAmbiguous"] = True
            # Winner keeps DominantPathway=True, losers get False
            df.loc[loser_idx, "DominantPathway"] = False

    return df
