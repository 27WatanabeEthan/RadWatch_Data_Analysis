"""
naa_weight_optimizer.py — Evolutionary optimization of S-function weights.

After the EM solver converges, the per-hypothesis S-scores are fixed numbers.
This module optimizes the weight vector w = {S1: w1, ..., S_deconv: w_d}
to maximize bimodal separation in the resulting confidence distribution.

Four fitness modes, blended automatically:
    1. UNSUPERVISED (always active):
       Maximize bimodal valley via 2-component GMM.
    2. MATRIX-PRIOR (when matrix_prior dict supplied):
       Elements with prior >= 0.5 are "plausible"; others "implausible".
       Reward: mean_plausible > mean_implausible.
    3. SUPERVISED (when expected_isotopes set supplied):
       Ground truth labels.  Reward: mean_true - mean_false.
    4. TIER-SEPARATION (always active):
       Reward clear gaps between tier boundaries (Confirmed/Probable/Possible)
       and tight clustering within Tier 1.  Controlled by cfg.tier_weight.

Architecture:
    Fast reweight: Confidence_i = sum(w_k * S_ik) — no EM re-run
    Optimizer evaluates thousands of weight vectors cheaply.
    Then optionally re-run EM with best weights (outer loop).

Author: RadWatch / NAA Pipeline
Date: 2026-02
"""

import numpy as np
import pandas as pd
import logging
import random
import re
import warnings
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Lazy imports
# ---------------------------------------------------------------------------
_GaussianMixture = None
try:
    from sklearn.mixture import GaussianMixture as _GaussianMixture
except ImportError:
    pass

_deap_available = False
try:
    from deap import base, creator, tools, algorithms
    _deap_available = True
except ImportError:
    pass


# =====================================================================
#  Score column mapping
# =====================================================================

SCORE_COLUMNS = {
    "S1":       "S1_ActivityConsistency",
    "S2":       "S2_BRMatch",
    "S3":       "S3_ActivityRobustness",
    "S4":       "S4_SignalStrength",
    "S5":       "S5_BRepsilonCorrelation",
    "S6":       "S6_TimingPlausibility",
    "S7":       "S7_ParentPlausibility",
    "S8":       "S8_DecayConsistency",
    "S9":       "S9_ProductionRate",
    "S10":      "S10_MetastableFeeding",
    "S11":      "S11_SignalCoverage",
    "S12":      "S12_AssignedCountMass",
    "S_deconv": "S_deconv_CountCompetition",
    "S_matrix": "S_matrix",
}

# Weight search bounds
# V23: S3, S8, S12 pinned to 0 (AUC≈0.50/redundant — see V23_SCORING_OVERHAUL.md)
WEIGHT_BOUNDS = {
    "S1":       (0.05, 0.40),
    "S2":       (0.10, 0.50),
    "S3":       (0.00, 0.00),   # DISABLED: AUC≈0.50 on both datasets
    "S4":       (0.03, 0.25),
    "S5":       (0.02, 0.25),
    "S6":       (0.01, 0.10),
    "S7":       (0.02, 0.25),
    "S8":       (0.00, 0.00),   # DISABLED: AUC≈0.50 on both datasets
    "S9":       (0.01, 0.15),
    "S10":      (0.01, 0.10),
    "S11":      (0.01, 0.15),
    "S12":      (0.00, 0.00),   # DISABLED: r=0.953 with S4 (redundant)
    "S_deconv": (0.01, 0.15),
    "S_matrix": (0.00, 0.20),
}


# =====================================================================
#  Configuration
# =====================================================================

@dataclass
class OptimizationConfig:
    """Configuration for weight optimization."""
    # --- Optimizer settings ---
    pop_size: int = 60
    n_generations: int = 40
    cxpb: float = 0.35
    mutpb: float = 0.55
    mut_sigma: float = 0.08
    mut_indpb: float = 0.25
    tournament_size: int = 3

    # --- Fitness: unsupervised valley component ---
    valley_weight: float = 1.0
    gmm_min_samples: int = 25
    min_upper_frac: float = 0.15
    min_lower_frac: float = 0.10
    f_separation: float = 2.0
    f_valley_depth: float = 1.5
    f_upper_mean: float = 1.0
    f_lower_mean: float = 1.0
    f_balance: float = 0.5
    min_valley_depth: float = 0.15

    # --- Fitness: matrix-prior component ---
    prior_weight: float = 0.4
    prior_plausible_threshold: float = 0.50
    prior_penalty_scale: float = 2.0

    # --- Fitness: tier separation component ---
    tier_weight: float = 0.3

    # --- Fitness: supervised component ---
    supervised_weight: float = 0.6
    supervised_penalty_scale: float = 2.0

    # --- Fitness: direct separation component (v0.9.7) ---
    direct_separation_weight: float = 0.5  # blending weight for direct separation

    # --- Fitness: CRM-anchored component ---
    crm_weight: float = 0.8              # master weight for CRM fitness
    crm_unexpected_penalty: float = 2.0  # penalty scale for unexpected elements
    crm_matrix_type: str = ""            # set by pipeline if matrix known

    # --- Hard vetoes ---
    veto_s6_zero: bool = True
    veto_s2_floor: float = 0.05
    veto_physics_impossible: bool = True  # V20: physics-based (noble gases)
    veto_s_matrix_zero: bool = True       # DEPRECATED alias for veto_physics_impossible

    # --- Which scores to optimize ---
    optimize_keys: Optional[List[str]] = None

    # --- Per-score bound overrides (merged on top of WEIGHT_BOUNDS) ---
    weight_bounds_override: Optional[Dict[str, Tuple[float, float]]] = None

    # --- Seeding ---
    seed_from_current: bool = True
    seed_sigma: float = 0.12
    random_seed: int = 42

    verbose: bool = True


# =====================================================================
#  Helpers
# =====================================================================

from naa_matrix_priors import is_physics_impossible


def _extract_element(isotope_str: str) -> str:
    """'Na24' -> 'Na', 'Br82m' -> 'Br'."""
    m = re.match(r"([A-Z][a-z]?)", str(isotope_str).strip())
    return m.group(1) if m else ""


def extract_score_matrix(
    scored_df: pd.DataFrame,
    active_only: bool = True,
    score_cols: Optional[Dict[str, str]] = None,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Extract N x K score matrix. Returns (S, keys, row_mask).

    V23: NaN values are preserved (not replaced with 0.0) so that
    reweight_confidence() can renormalize per-hypothesis over finite
    scores only — matching the solver's _compose_weighted_scores().
    """
    if score_cols is None:
        score_cols = SCORE_COLUMNS
    df = scored_df
    if active_only and "Active" in df.columns:
        mask = df["Active"].values.astype(bool)
    else:
        mask = np.ones(len(df), dtype=bool)
    df_a = df.loc[mask]
    keys, cols = [], []
    for key, col in score_cols.items():
        if col in df_a.columns:
            vals = df_a[col].values.astype(float)
            # V23: keep NaN — it means "score not applicable to this class"
            keys.append(key)
            cols.append(vals)
    S = np.column_stack(cols) if cols else np.empty((mask.sum(), 0))
    return S, keys, mask


def reweight_confidence(
    S: np.ndarray,
    keys: List[str],
    weights: Dict[str, float],
    scored_df: pd.DataFrame = None,
    mask: np.ndarray = None,
    cfg: OptimizationConfig = None,
) -> np.ndarray:
    """Confidence = sum(w_k * S_k) / sum(active w_k), with hard vetoes.

    V23: per-hypothesis renormalization over finite scores only.
    NaN in S means "score not applicable to this class" — skip it and
    renormalize over the remaining weights, matching the solver's
    _compose_weighted_scores() behavior.
    """
    if cfg is None:
        cfg = OptimizationConfig()
    w = np.array([weights.get(k, 0.0) for k in keys], dtype=float)

    # Per-hypothesis weighted sum with NaN-aware renormalization
    is_finite = np.isfinite(S)                    # (N, K) bool
    S_safe = np.where(is_finite, S, 0.0)          # replace NaN with 0 for matmul
    weighted_sum = S_safe @ w                     # (N,)
    weight_sum = is_finite.astype(float) @ w      # (N,) — sum of weights for finite scores
    safe_wsum = np.where(weight_sum > 0, weight_sum, 1.0)
    conf = np.clip(weighted_sum / safe_wsum, 0.0, 1.0)
    # Zero confidence if no scores were defined at all
    conf = np.where(weight_sum > 0, conf, 0.0)

    if scored_df is not None and mask is not None:
        df_a = scored_df.loc[mask]
        if cfg.veto_s6_zero and "S6_TimingPlausibility" in df_a.columns:
            conf = np.where(df_a["S6_TimingPlausibility"].values == 0.0, 0.0, conf)
        if cfg.veto_s2_floor > 0 and "S2_BRMatch" in df_a.columns:
            s2 = df_a["S2_BRMatch"].values.astype(float)
            conf = np.where(np.where(np.isfinite(s2), s2, 0.0) < cfg.veto_s2_floor, 0.0, conf)
        # V20: physics-based veto (noble gases) — decoupled from S_matrix score
        if cfg.veto_physics_impossible and "Isotope" in df_a.columns:
            elements = df_a["Isotope"].apply(_extract_element).values
            phys_impossible = np.array([is_physics_impossible(e) for e in elements])
            conf = np.where(phys_impossible, 0.0, conf)
    return conf


def _build_label_arrays(
    scored_df, mask, expected_isotopes=None, matrix_prior=None, threshold=0.50,
):
    """Build (is_expected, is_plausible) boolean arrays."""
    df_a = scored_df.loc[mask]
    isos = df_a["Isotope"].values.astype(str) if "Isotope" in df_a.columns else np.array([])
    is_expected = None
    if expected_isotopes and len(isos) > 0:
        is_expected = np.array([iso.strip() in expected_isotopes for iso in isos])
    is_plausible = None
    if matrix_prior and len(isos) > 0:
        is_plausible = np.array([
            matrix_prior.get(_extract_element(iso), 0.30) >= threshold for iso in isos
        ])
    return is_expected, is_plausible


# =====================================================================
#  CRM label builder
# =====================================================================

def _load_crm_lut_raw(lut_path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Load the full CRM LUT JSON (with sources/n_crms), cached."""
    import json
    from pathlib import Path

    search = []
    if lut_path:
        search.append(Path(lut_path))
    search += [
        Path("data/concentration_ranges_lut.json"),
        Path("../data/concentration_ranges_lut.json"),
    ]
    try:
        search += [
            Path(__file__).parent / "data" / "concentration_ranges_lut.json",
            Path(__file__).parent.parent / "data" / "concentration_ranges_lut.json",
        ]
    except NameError:
        pass

    for p in search:
        if p.exists():
            with open(p) as f:
                return json.load(f)
    return {}


_CRM_SOURCES = {"DORM-4", "DOLT-5", "IAEA-436", "IAEA-407"}


def build_crm_labels(
    scored_df: pd.DataFrame,
    matrix_type: str = "fish_tissue",
    lut_path: Optional[str] = None,
    mask: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Build CRM quality weights and expected/unexpected labels for each hypothesis.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Scored hypotheses (full or masked subset).
    matrix_type : str
        Matrix key in the CRM LUT (e.g. "fish_tissue").
    lut_path : str, optional
        Override path to concentration_ranges_lut.json.
    mask : np.ndarray, optional
        Boolean mask for active hypotheses. If None, uses all rows.

    Returns
    -------
    crm_weights : np.ndarray or None
        Per-hypothesis CRM quality weight [0, 1]. None if no LUT.
    is_crm_expected : np.ndarray or None
        Boolean: True for CRM-expected elements. None if no LUT.
    """
    raw_lut = _load_crm_lut_raw(lut_path)
    if not raw_lut or matrix_type not in raw_lut:
        return None, None

    profile = raw_lut[matrix_type]
    df = scored_df.loc[mask] if mask is not None else scored_df

    if "Isotope" not in df.columns or len(df) == 0:
        return None, None

    elements = df["Isotope"].apply(_extract_element).values
    n = len(elements)
    crm_weights = np.zeros(n, dtype=float)
    is_crm_expected = np.zeros(n, dtype=bool)

    for i, elt in enumerate(elements):
        if not elt or elt not in profile:
            # Element not in LUT at all — no label (weight stays 0)
            continue

        entry = profile[elt]
        if not isinstance(entry, dict):
            continue

        sources = entry.get("sources", [])
        n_crms_field = entry.get("n_crms", 0)

        # Count real CRM sources
        real_crm_count = sum(1 for s in sources if s in _CRM_SOURCES)
        if real_crm_count == 0:
            real_crm_count = n_crms_field  # fallback to n_crms field

        if real_crm_count > 0:
            # Real CRM data: 1-CRM=0.3, 2-CRM=0.6, 3+=0.9-1.0
            crm_weights[i] = min(1.0, 0.3 * real_crm_count)
            is_crm_expected[i] = True
        elif "literature_estimate" in sources:
            crm_weights[i] = 0.15
            is_crm_expected[i] = True
        elif "synthetic_expert_curated" in sources:
            # Near-zero in this matrix — mark as UNEXPECTED
            # These are elements we know shouldn't be in this matrix
            crm_weights[i] = 0.0
            is_crm_expected[i] = False

    # Need at least some expected AND some with weight=0 (unexpected)
    has_expected = is_crm_expected.any()
    has_unexpected = (crm_weights == 0.0).any()
    if not has_expected or not has_unexpected:
        return None, None

    return crm_weights, is_crm_expected


# =====================================================================
#  Fitness functions
# =====================================================================

def valley_fitness(confidences, cfg=None):
    """Unsupervised: GMM bimodal valley quality."""
    if cfg is None:
        cfg = OptimizationConfig()
    vals = confidences[np.isfinite(confidences)]
    if len(vals) < cfg.gmm_min_samples or _GaussianMixture is None:
        return -999.0, {"error": "insufficient"}
    details = {}
    try:
        gmm = _GaussianMixture(n_components=2, random_state=cfg.random_seed,
                                max_iter=200, n_init=3)
        gmm.fit(vals.reshape(-1, 1))
        means = gmm.means_.flatten()
        stds = np.sqrt(gmm.covariances_.flatten())
        wts = gmm.weights_.flatten()
        order = np.argsort(means)
        mu_lo, mu_hi = means[order]; s_lo, s_hi = stds[order]; w_lo, w_hi = wts[order]
    except Exception as e:
        return -999.0, {"error": str(e)}

    details.update(mu_lo=float(mu_lo), mu_hi=float(mu_hi),
                   std_lo=float(s_lo), std_hi=float(s_hi),
                   w_lo=float(w_lo), w_hi=float(w_hi))
    sep = mu_hi - mu_lo
    if sep < 0.05:
        return -999.0, {**details, "error": "no_separation"}

    x = np.linspace(mu_lo, mu_hi, 300)
    pdf = (w_lo * np.exp(-0.5*((x-mu_lo)/max(s_lo,1e-6))**2)/max(s_lo,1e-6)
         + w_hi * np.exp(-0.5*((x-mu_hi)/max(s_hi,1e-6))**2)/max(s_hi,1e-6))
    vi = np.argmin(pdf)
    valley_x = float(x[vi])
    peak_d = max(np.max(pdf[:len(x)//3]), np.max(pdf[2*len(x)//3:]))
    depth = float(np.clip(1 - pdf[vi]/peak_d, 0, 1)) if peak_d > 0 else 0.0

    balance = (min(w_hi, w_lo)/max(w_hi, w_lo)
               if w_hi >= cfg.min_upper_frac and w_lo >= cfg.min_lower_frac else 0.1)

    details.update(separation=float(sep), valley_depth=depth,
                   valley_x=valley_x, balance=float(balance))

    fitness = (cfg.f_separation * sep + cfg.f_valley_depth * depth
               + cfg.f_upper_mean * np.clip(mu_hi, 0, 1)
               + cfg.f_lower_mean * np.clip(1-mu_lo, 0, 1)
               + cfg.f_balance * balance)
    if depth < cfg.min_valley_depth:
        fitness -= 2.0 * (cfg.min_valley_depth - depth)
    details["fitness"] = float(fitness)
    return float(fitness), details


def prior_fitness(confidences, is_plausible, cfg=None):
    """Semi-supervised: matrix-prior element separation."""
    if cfg is None: cfg = OptimizationConfig()
    p_c = confidences[is_plausible]; i_c = confidences[~is_plausible]
    if len(p_c) == 0 or len(i_c) == 0:
        return 0.0, {"error": "empty"}
    mp, mi = float(np.mean(p_c)), float(np.mean(i_c))
    sep = mp - mi
    pen = max(0, mi - 0.6) * cfg.prior_penalty_scale
    return float(sep - pen), {"mean_plausible": mp, "mean_implausible": mi,
                               "prior_sep": float(sep), "prior_penalty": float(pen)}


def supervised_fitness(confidences, is_expected, cfg=None):
    """Supervised: ground-truth separation (Lab7 style)."""
    if cfg is None: cfg = OptimizationConfig()
    tc = confidences[is_expected]; fc = confidences[~is_expected]
    if len(tc) == 0 or len(fc) == 0:
        return 0.0, {"error": "empty"}
    mt, mf = float(np.mean(tc)), float(np.mean(fc))
    sep = mt - mf
    pen = max(0, mf - 0.6) * cfg.supervised_penalty_scale
    return float(sep - pen), {"mean_true": mt, "mean_false": mf,
                               "super_sep": float(sep), "super_penalty": float(pen)}


def tier_separation_fitness(confidences, cfg=None):
    """Reward clear gaps between tier boundaries."""
    if cfg is None:
        cfg = OptimizationConfig()
    # Tier thresholds (from tiered_acceptance.py)
    tier1_floor = 0.70   # Confirmed
    tier3_ceiling = 0.40  # Possible

    t1 = confidences[confidences >= tier1_floor]
    t3 = confidences[(confidences >= tier3_ceiling) & (confidences < tier1_floor)]
    t_low = confidences[confidences < tier3_ceiling]

    if len(t1) == 0 or len(t_low) == 0:
        return 0.0, {"error": "insufficient_tiers"}

    # Reward: gap between Tier 1 mean and Tier 3/low mean
    gap = float(np.mean(t1)) - float(np.mean(t_low))
    # Also reward tight clustering within Tier 1
    t1_tightness = 1.0 - float(np.std(t1)) if len(t1) > 1 else 0.5

    fitness = 0.6 * gap + 0.4 * t1_tightness
    return float(fitness), {
        "tier_gap": float(gap),
        "tier1_tightness": float(t1_tightness),
        "n_tier1": len(t1),
        "n_tier3": len(t3),
        "n_low": len(t_low),
    }


def crm_fitness(confidences, crm_weights, is_crm_expected, cfg=None):
    """
    CRM-anchored fitness: reward high confidence for CRM-expected elements,
    penalize high confidence for CRM-unexpected elements.

    Parameters
    ----------
    confidences : np.ndarray
        Confidence values for each hypothesis.
    crm_weights : np.ndarray
        Per-hypothesis CRM quality weight [0, 1].
    is_crm_expected : np.ndarray
        Boolean: True for CRM-expected elements.
    cfg : OptimizationConfig, optional

    Returns
    -------
    fitness : float
    details : dict
    """
    if cfg is None:
        cfg = OptimizationConfig()

    # Expected: weighted mean confidence
    exp_mask = is_crm_expected
    exp_w = crm_weights[exp_mask]
    exp_c = confidences[exp_mask]
    w_sum = exp_w.sum()
    if w_sum > 0:
        score_expected = float(np.sum(exp_w * exp_c) / w_sum)
    else:
        score_expected = 0.0

    # Unexpected: mean confidence of those above 0.3 (only penalize false positives)
    unexp_mask = ~is_crm_expected
    unexp_c = confidences[unexp_mask]
    high_unexp = unexp_c[unexp_c > 0.30]
    score_unexpected = float(np.mean(high_unexp)) if len(high_unexp) > 0 else 0.0

    penalty_scale = cfg.crm_unexpected_penalty
    fitness = score_expected - penalty_scale * score_unexpected

    return float(fitness), {
        "crm_score_expected": score_expected,
        "crm_score_unexpected": score_unexpected,
        "crm_penalty_scale": penalty_scale,
        "n_expected": int(exp_mask.sum()),
        "n_unexpected": int(unexp_mask.sum()),
        "n_high_unexpected": len(high_unexp),
    }


# =====================================================================
#  Fitness strategy pattern
# =====================================================================

class FitnessStrategy(ABC):
    """Base class for fitness evaluation strategies."""

    @abstractmethod
    def is_active(self, confidences, cfg, **ctx) -> bool:
        """Return True if this strategy should contribute to the blend."""
        ...

    @abstractmethod
    def evaluate(self, confidences, cfg, **ctx) -> Tuple[float, dict]:
        """Return (fitness_value, details_dict)."""
        ...

    @abstractmethod
    def weight(self, cfg) -> float:
        """Return the master blending weight from cfg."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Short name used in the mode list and details dict."""
        ...

    @property
    def fallback_fitness(self) -> Optional[float]:
        """Value to use when evaluate() returns a bad result.
        None means skip this strategy entirely on bad result."""
        return None


class UnsupervisedGMMFitness(FitnessStrategy):
    """Maximize bimodal valley via 2-component GMM (always active)."""

    name = "valley"

    def is_active(self, confidences, cfg, **ctx) -> bool:
        return True

    def weight(self, cfg) -> float:
        return cfg.valley_weight

    def evaluate(self, confidences, cfg, **ctx) -> Tuple[float, dict]:
        return valley_fitness(confidences, cfg)

    @property
    def fallback_fitness(self) -> Optional[float]:
        return -2.0


class TierSeparationFitness(FitnessStrategy):
    """Reward clear gaps between tier boundaries (always active)."""

    name = "tier_separation"

    def is_active(self, confidences, cfg, **ctx) -> bool:
        return True

    def weight(self, cfg) -> float:
        return cfg.tier_weight

    def evaluate(self, confidences, cfg, **ctx) -> Tuple[float, dict]:
        return tier_separation_fitness(confidences, cfg)


class MatrixPriorFitness(FitnessStrategy):
    """Semi-supervised element plausibility separation."""

    name = "matrix_prior"

    def is_active(self, confidences, cfg, **ctx) -> bool:
        ip = ctx.get("is_plausible")
        return ip is not None and ip.any() and (~ip).any()

    def weight(self, cfg) -> float:
        return cfg.prior_weight

    def evaluate(self, confidences, cfg, **ctx) -> Tuple[float, dict]:
        return prior_fitness(confidences, ctx["is_plausible"], cfg)


class SupervisedFitness(FitnessStrategy):
    """Ground-truth isotope separation (Lab7 style)."""

    name = "supervised"

    def is_active(self, confidences, cfg, **ctx) -> bool:
        ie = ctx.get("is_expected")
        return ie is not None and ie.any() and (~ie).any()

    def weight(self, cfg) -> float:
        return cfg.supervised_weight

    def evaluate(self, confidences, cfg, **ctx) -> Tuple[float, dict]:
        return supervised_fitness(confidences, ctx["is_expected"], cfg)


class CRMAnchoredFitness(FitnessStrategy):
    """CRM-anchored: reward CRM-expected elements, penalize unexpected."""

    name = "crm_anchored"

    def is_active(self, confidences, cfg, **ctx) -> bool:
        cw = ctx.get("crm_weights")
        ice = ctx.get("is_crm_expected")
        return (cw is not None and ice is not None
                and ice.any() and (~ice).any())

    def weight(self, cfg) -> float:
        return cfg.crm_weight

    def evaluate(self, confidences, cfg, **ctx) -> Tuple[float, dict]:
        return crm_fitness(confidences, ctx["crm_weights"],
                           ctx["is_crm_expected"], cfg)


class DirectSeparationFitness(FitnessStrategy):
    """Direct separation: mean(expected) - mean(unexpected) + floor reward.

    v0.9.7: Simpler alternative to GMM valley when the confidence landscape
    is too flat for GMM to find bimodal structure. Works directly on
    expected vs unexpected labels without assuming distributional shape.
    """

    name = "direct_separation"

    def is_active(self, confidences, cfg, **ctx) -> bool:
        ie = ctx.get("is_expected")
        return ie is not None and ie.any() and (~ie).any()

    def weight(self, cfg) -> float:
        return getattr(cfg, "direct_separation_weight", 0.5)

    def evaluate(self, confidences, cfg, **ctx) -> Tuple[float, dict]:
        ie = ctx["is_expected"]
        exp_c = confidences[ie]
        unexp_c = confidences[~ie]

        if len(exp_c) == 0 or len(unexp_c) == 0:
            return 0.0, {"error": "empty_group"}

        mean_exp = float(np.mean(exp_c))
        mean_unexp = float(np.mean(unexp_c))
        mean_sep = mean_exp - mean_unexp
        min_exp = float(np.min(exp_c))
        q90_unexp = float(np.quantile(unexp_c, 0.9))
        floor_reward = 0.5 * (min_exp - q90_unexp)

        fitness = mean_sep + floor_reward

        return float(fitness), {
            "mean_expected": mean_exp,
            "mean_unexpected": mean_unexp,
            "mean_separation": mean_sep,
            "min_expected": min_exp,
            "q90_unexpected": q90_unexp,
            "floor_reward": float(floor_reward),
            "n_expected": int(ie.sum()),
            "n_unexpected": int((~ie).sum()),
        }


# Canonical strategy ordering — instantiated once, reused everywhere.
_FITNESS_STRATEGIES: List[FitnessStrategy] = [
    UnsupervisedGMMFitness(),
    TierSeparationFitness(),
    MatrixPriorFitness(),
    SupervisedFitness(),
    CRMAnchoredFitness(),
    DirectSeparationFitness(),
]

# Map from strategy name to the details key used in the output dict.
_STRATEGY_DETAIL_KEY = {
    "valley": "valley",
    "tier_separation": "tier",
    "matrix_prior": "prior",
    "supervised": "supervised",
    "crm_anchored": "crm",
    "direct_separation": "direct_sep",
}


def hybrid_fitness(confidences, cfg=None, is_expected=None, is_plausible=None,
                   crm_weights=None, is_crm_expected=None):
    """
    Combined fitness: valley + tier_separation + prior + supervised + crm.
    Active components blended by their master weights.
    When nothing else available, pure valley + tier_separation.
    """
    if cfg is None: cfg = OptimizationConfig()
    details = {"mode": []}
    total = 0.0; wsum = 0.0

    ctx = dict(is_expected=is_expected, is_plausible=is_plausible,
               crm_weights=crm_weights, is_crm_expected=is_crm_expected)

    for strategy in _FITNESS_STRATEGIES:
        if not strategy.is_active(confidences, cfg, **ctx):
            continue

        f, d = strategy.evaluate(confidences, cfg, **ctx)
        detail_key = _STRATEGY_DETAIL_KEY.get(strategy.name, strategy.name)
        details[detail_key] = d
        w = strategy.weight(cfg)

        if np.isfinite(f) and f > -900:
            total += w * f
            wsum += w
        elif strategy.fallback_fitness is not None:
            total += w * strategy.fallback_fitness
            wsum += w
        # else: skip this strategy's contribution

        details["mode"].append(strategy.name)

    if wsum > 0: total /= wsum
    details["total_fitness"] = float(total)
    return float(total), details


# =====================================================================
#  Discriminative power
# =====================================================================

def score_discriminative_power(S, keys, confidences=None):
    """Rank each score by range, conf-correlation, solo GMM separation."""
    results = []
    for j, key in enumerate(keys):
        col = S[:, j]; v = col[np.isfinite(col)]
        if len(v) < 5:
            results.append(dict(score=key, range=0, std=0, corr_conf=0,
                               solo_sep=0, power=0, mean=0, min=0, max=0))
            continue
        rng = float(np.ptp(v)); std = float(np.std(v))
        corr = 0.0
        if confidences is not None:
            c = confidences[np.isfinite(col)]
            if np.std(c) > 0 and np.std(v) > 0:
                corr = float(np.corrcoef(v, c)[0, 1])
        solo = 0.0
        if _GaussianMixture and len(v) >= 25:
            try:
                g = _GaussianMixture(n_components=2, random_state=42)
                g.fit(v.reshape(-1,1))
                solo = float(abs(g.means_[1,0] - g.means_[0,0]))
            except: pass
        power = 0.4*rng + 0.3*abs(corr) + 0.3*solo
        results.append(dict(score=key, range=rng, std=std, corr_conf=corr,
                           solo_sep=solo, power=power,
                           mean=float(np.mean(v)), min=float(np.min(v)),
                           max=float(np.max(v))))
    return pd.DataFrame(results).sort_values("power", ascending=False).reset_index(drop=True)


# =====================================================================
#  DEAP optimizer
# =====================================================================

def optimize_weights_deap(scored_df, current_weights, cfg=None,
                          expected_isotopes=None, matrix_prior=None,
                          crm_weights=None, is_crm_expected=None):
    """Evolutionary weight optimization (DEAP)."""
    if not _deap_available:
        raise ImportError("DEAP not installed")
    if cfg is None: cfg = OptimizationConfig()
    random.seed(cfg.random_seed); np.random.seed(cfg.random_seed)

    S, keys, mask = extract_score_matrix(scored_df)
    is_exp, is_pl = _build_label_arrays(scored_df, mask, expected_isotopes,
                                         matrix_prior, cfg.prior_plausible_threshold)

    # Auto-build CRM labels if matrix_type set but labels not provided
    if crm_weights is None and cfg.crm_matrix_type:
        crm_weights, is_crm_expected = build_crm_labels(
            scored_df, cfg.crm_matrix_type, mask=mask)
    elif crm_weights is not None and len(crm_weights) != mask.sum():
        # Externally-provided labels sized to full scored_df; filter to active rows
        if len(crm_weights) == len(mask):
            crm_weights = crm_weights[mask]
            is_crm_expected = is_crm_expected[mask]
        else:
            crm_weights = None
            is_crm_expected = None

    modes = ["valley"]
    if is_pl is not None and is_pl.any() and (~is_pl).any(): modes.append("matrix_prior")
    if is_exp is not None and is_exp.any() and (~is_exp).any(): modes.append("supervised")
    if (crm_weights is not None and is_crm_expected is not None
            and is_crm_expected.any() and (~is_crm_expected).any()):
        modes.append("crm_anchored")

    if cfg.verbose:
        print(f"\n{'='*60}")
        print(f"  Weight Optimizer (DEAP)  {S.shape[0]} hyp x {S.shape[1]} scores")
        print(f"  Fitness modes: {modes}")
        if is_pl is not None: print(f"  Prior: {is_pl.sum()} plausible / {(~is_pl).sum()} implausible")
        if is_exp is not None: print(f"  Expected: {is_exp.sum()} true / {(~is_exp).sum()} false")
        if crm_weights is not None and is_crm_expected is not None:
            print(f"  CRM: {is_crm_expected.sum()} expected / "
                  f"{(~is_crm_expected).sum()} unexpected  "
                  f"(mean quality={crm_weights[is_crm_expected].mean():.2f})")
        print(f"{'='*60}")

    cur_conf = reweight_confidence(S, keys, current_weights, scored_df, mask, cfg)
    disc = score_discriminative_power(S, keys, cur_conf)

    opt_keys = cfg.optimize_keys or keys
    opt_keys = [k for k in opt_keys if k in keys]
    # Merge per-score bound overrides on top of module defaults
    _bounds = dict(WEIGHT_BOUNDS)
    if cfg.weight_bounds_override:
        _bounds.update(cfg.weight_bounds_override)
    # V23: skip scores with zero-width bounds (disabled scores like S3, S8, S12)
    opt_keys = [k for k in opt_keys
                if _bounds.get(k, (0.01, 0.30))[0] < _bounds.get(k, (0.01, 0.30))[1]]
    ob = {k: _bounds.get(k, (0.01, 0.30)) for k in opt_keys}

    for n in ("FitnessMax", "Individual"):
        if n in creator.__dict__: del creator.__dict__[n]
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    tb = base.Toolbox()
    for k in opt_keys:
        tb.register(f"attr_{k}", random.uniform, ob[k][0], ob[k][1])
    tb.register("individual", tools.initCycle, creator.Individual,
                [tb.__getattribute__(f"attr_{k}") for k in opt_keys], n=1)
    tb.register("population", tools.initRepeat, list, tb.individual)

    def evaluate(ind):
        fw = {**current_weights, **dict(zip(opt_keys, ind))}
        c = reweight_confidence(S, keys, fw, scored_df, mask, cfg)
        f, _ = hybrid_fitness(c, cfg, is_exp, is_pl, crm_weights, is_crm_expected)
        return (f if np.isfinite(f) else -9999.0,)

    def bmut(ind, mu, sigma, indpb):
        for i, k in enumerate(opt_keys):
            if random.random() < indpb:
                ind[i] = np.clip(ind[i]+random.gauss(mu, sigma*(ob[k][1]-ob[k][0])),
                                 ob[k][0], ob[k][1])
        return (ind,)

    tb.register("evaluate", evaluate)
    tb.register("mate", tools.cxBlend, alpha=0.2)
    tb.register("mutate", bmut, mu=0, sigma=cfg.mut_sigma, indpb=cfg.mut_indpb)
    tb.register("select", tools.selTournament, tournsize=cfg.tournament_size)

    if cfg.seed_from_current:
        bv = [current_weights.get(k, 0.1) for k in opt_keys]
        pop = [creator.Individual([
            float(np.clip(bv[i]+np.random.normal(0, cfg.seed_sigma*(ob[k][1]-ob[k][0])),
                          ob[k][0], ob[k][1])) for i,k in enumerate(opt_keys)
        ]) for _ in range(cfg.pop_size)]
        pop[0] = creator.Individual([float(np.clip(current_weights.get(k,0.1),*ob[k])) for k in opt_keys])
    else:
        pop = tb.population(n=cfg.pop_size)

    hof = tools.HallOfFame(3)
    st = tools.Statistics(lambda ind: ind.fitness.values)
    st.register("avg", np.mean); st.register("max", np.max); st.register("min", np.min)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pop, logbook = algorithms.eaSimple(pop, tb, cxpb=cfg.cxpb, mutpb=cfg.mutpb,
                                           ngen=cfg.n_generations, stats=st,
                                           halloffame=hof, verbose=cfg.verbose)

    return _package(hof, opt_keys, current_weights, S, keys, mask, scored_df,
                    cfg, is_exp, is_pl, disc, logbook,
                    crm_weights=crm_weights, is_crm_expected=is_crm_expected)


# =====================================================================
#  SciPy fallback
# =====================================================================

def optimize_weights_scipy(scored_df, current_weights, cfg=None,
                           expected_isotopes=None, matrix_prior=None,
                           crm_weights=None, is_crm_expected=None):
    """Fallback: scipy differential_evolution."""
    from scipy.optimize import differential_evolution
    if cfg is None: cfg = OptimizationConfig()
    np.random.seed(cfg.random_seed)

    S, keys, mask = extract_score_matrix(scored_df)
    is_exp, is_pl = _build_label_arrays(scored_df, mask, expected_isotopes,
                                         matrix_prior, cfg.prior_plausible_threshold)

    # Auto-build CRM labels if matrix_type set but labels not provided
    if crm_weights is None and cfg.crm_matrix_type:
        crm_weights, is_crm_expected = build_crm_labels(
            scored_df, cfg.crm_matrix_type, mask=mask)
    elif crm_weights is not None and len(crm_weights) != mask.sum():
        # Externally-provided labels sized to full scored_df; filter to active rows
        if len(crm_weights) == len(mask):
            crm_weights = crm_weights[mask]
            is_crm_expected = is_crm_expected[mask]
        else:
            crm_weights = None
            is_crm_expected = None

    modes = ["valley"]
    if is_pl is not None and is_pl.any() and (~is_pl).any(): modes.append("matrix_prior")
    if is_exp is not None and is_exp.any() and (~is_exp).any(): modes.append("supervised")
    if (crm_weights is not None and is_crm_expected is not None
            and is_crm_expected.any() and (~is_crm_expected).any()):
        modes.append("crm_anchored")

    if cfg.verbose:
        print(f"\n{'='*60}")
        print(f"  Weight Optimizer (scipy)  {S.shape[0]} hyp x {S.shape[1]} scores")
        print(f"  Fitness modes: {modes}")
        print(f"{'='*60}")

    cur_conf = reweight_confidence(S, keys, current_weights, scored_df, mask, cfg)
    disc = score_discriminative_power(S, keys, cur_conf)

    opt_keys = cfg.optimize_keys or keys
    opt_keys = [k for k in opt_keys if k in keys]
    # Merge per-score bound overrides on top of module defaults
    _bounds = dict(WEIGHT_BOUNDS)
    if cfg.weight_bounds_override:
        _bounds.update(cfg.weight_bounds_override)
    # V23: skip scores with zero-width bounds (disabled scores like S3, S8, S12)
    opt_keys = [k for k in opt_keys
                if _bounds.get(k, (0.01, 0.30))[0] < _bounds.get(k, (0.01, 0.30))[1]]
    bounds = [_bounds.get(k, (0.01, 0.30)) for k in opt_keys]

    def neg_f(x):
        fw = {**current_weights, **dict(zip(opt_keys, x))}
        c = reweight_confidence(S, keys, fw, scored_df, mask, cfg)
        f, _ = hybrid_fitness(c, cfg, is_exp, is_pl, crm_weights, is_crm_expected)
        return -f if np.isfinite(f) else 9999.0

    res = differential_evolution(neg_f, bounds, seed=cfg.random_seed,
                                  maxiter=cfg.n_generations*2,
                                  popsize=max(cfg.pop_size//5, 10), tol=1e-4)

    class _FI(list):
        class _F:
            values = (-res.fun,)
        fitness = _F()
    return _package([_FI(res.x.tolist())], opt_keys, current_weights, S, keys, mask,
                    scored_df, cfg, is_exp, is_pl, disc, None,
                    crm_weights=crm_weights, is_crm_expected=is_crm_expected)


# =====================================================================
#  Result packaging
# =====================================================================

def _package(hof, opt_keys, cur_w, S, keys, mask, scored_df,
             cfg, is_exp, is_pl, disc, logbook,
             crm_weights=None, is_crm_expected=None):
    best = hof[0]
    full = {**cur_w, **dict(zip(opt_keys, best))}
    t = sum(full.values())
    if t > 0: full = {k: v/t for k, v in full.items()}

    fc = reweight_confidence(S, keys, full, scored_df, mask, cfg)
    ff, fd = hybrid_fitness(fc, cfg, is_exp, is_pl, crm_weights, is_crm_expected)
    bc = reweight_confidence(S, keys, cur_w, scored_df, mask, cfg)
    bf, bd = hybrid_fitness(bc, cfg, is_exp, is_pl, crm_weights, is_crm_expected)

    if cfg.verbose:
        print(f"\n{'='*60}")
        print(f"  Optimization complete — modes: {fd.get('mode',[])}")
        print(f"{'='*60}")
        print(f"  Baseline fitness:  {bf:.4f}")
        bv = bd.get("valley", {})
        print(f"    valley: depth={bv.get('valley_depth',0):.3f}  "
              f"sep={bv.get('separation',0):.3f}  "
              f"mu=[{bv.get('mu_lo',0):.3f}, {bv.get('mu_hi',0):.3f}]")
        if "tier" in bd:
            tr = bd["tier"]
            if "error" not in tr:
                print(f"    tier:   gap={tr.get('tier_gap',0):.3f}  "
                      f"tight={tr.get('tier1_tightness',0):.3f}  "
                      f"n1={tr.get('n_tier1',0)} n3={tr.get('n_tier3',0)} "
                      f"nlow={tr.get('n_low',0)}")
        if "prior" in bd:
            p = bd["prior"]
            print(f"    prior:  plaus={p.get('mean_plausible',0):.3f}  "
                  f"implaus={p.get('mean_implausible',0):.3f}  "
                  f"sep={p.get('prior_sep',0):.3f}")
        if "supervised" in bd:
            s = bd["supervised"]
            print(f"    super:  true={s.get('mean_true',0):.3f}  "
                  f"false={s.get('mean_false',0):.3f}  "
                  f"sep={s.get('super_sep',0):.3f}")
        if "crm" in bd:
            c = bd["crm"]
            print(f"    crm:    expected={c.get('crm_score_expected',0):.3f}  "
                  f"unexpected={c.get('crm_score_unexpected',0):.3f}  "
                  f"n_exp={c.get('n_expected',0)} n_unexp={c.get('n_unexpected',0)}")

        print(f"\n  Optimized fitness: {ff:.4f}")
        fv = fd.get("valley", {})
        print(f"    valley: depth={fv.get('valley_depth',0):.3f}  "
              f"sep={fv.get('separation',0):.3f}  "
              f"mu=[{fv.get('mu_lo',0):.3f}, {fv.get('mu_hi',0):.3f}]")
        if "tier" in fd:
            tr = fd["tier"]
            if "error" not in tr:
                print(f"    tier:   gap={tr.get('tier_gap',0):.3f}  "
                      f"tight={tr.get('tier1_tightness',0):.3f}  "
                      f"n1={tr.get('n_tier1',0)} n3={tr.get('n_tier3',0)} "
                      f"nlow={tr.get('n_low',0)}")
        if "prior" in fd:
            p = fd["prior"]
            print(f"    prior:  plaus={p.get('mean_plausible',0):.3f}  "
                  f"implaus={p.get('mean_implausible',0):.3f}  "
                  f"sep={p.get('prior_sep',0):.3f}")
        if "supervised" in fd:
            s = fd["supervised"]
            print(f"    super:  true={s.get('mean_true',0):.3f}  "
                  f"false={s.get('mean_false',0):.3f}  "
                  f"sep={s.get('super_sep',0):.3f}")
        if "crm" in fd:
            c = fd["crm"]
            print(f"    crm:    expected={c.get('crm_score_expected',0):.3f}  "
                  f"unexpected={c.get('crm_score_unexpected',0):.3f}  "
                  f"n_exp={c.get('n_expected',0)} n_unexp={c.get('n_unexpected',0)}")

        print(f"\n  Weights:")
        for k in sorted(full.keys()):
            o = cur_w.get(k,0); n = full[k]; d = n-o
            a = "↑" if d>0.005 else ("↓" if d<-0.005 else "→")
            print(f"    {k:14s}: {o:.4f} → {n:.4f}  {a} ({d:+.4f})")

    return full, {
        "logbook": logbook,
        "best_fitness": float(best.fitness.values[0]),
        "baseline_fitness": bf, "baseline_details": bd,
        "final_fitness": ff, "final_details": fd,
        "discriminative_power": disc,
        "n_generations": cfg.n_generations, "pop_size": cfg.pop_size,
        "hall_of_fame": [dict(zip(opt_keys, ind)) for ind in hof],
        "modes": fd.get("mode", []),
    }


# =====================================================================
#  Unified entry point
# =====================================================================

def optimize_weights(scored_df, current_weights, cfg=None,
                     expected_isotopes=None, matrix_prior=None, method="auto",
                     crm_weights=None, is_crm_expected=None):
    """
    Optimize S-function weights to maximize bimodal valley separation.

    Five fitness modes, blended automatically:
      - valley (always): unsupervised GMM bimodal quality
      - tier_separation (always): reward clear gaps between tier boundaries
      - matrix_prior (if given): element plausibility separation
      - supervised (if given): ground-truth isotope separation
      - crm_anchored (if CRM labels given or matrix_type set): CRM ground truth

    Parameters
    ----------
    scored_df : from iterative_solve().scored_df
    current_weights : current solver weight dict
    cfg : OptimizationConfig, optional
    expected_isotopes : set of str, optional — ground truth labels
    matrix_prior : dict {element: float}, optional — from get_matrix_prior()
    method : "deap", "scipy", or "auto"
    crm_weights : np.ndarray, optional — per-hypothesis CRM quality weights
    is_crm_expected : np.ndarray, optional — boolean CRM expected labels

    Returns (best_weights, info)
    """
    if cfg is None: cfg = OptimizationConfig()
    if method == "auto": method = "deap" if _deap_available else "scipy"
    if method == "deap":
        return optimize_weights_deap(scored_df, current_weights, cfg,
                                     expected_isotopes, matrix_prior,
                                     crm_weights, is_crm_expected)
    elif method == "scipy":
        return optimize_weights_scipy(scored_df, current_weights, cfg,
                                      expected_isotopes, matrix_prior,
                                      crm_weights, is_crm_expected)
    raise ValueError(f"Unknown method: {method}")


# =====================================================================
#  Plotting
# =====================================================================

def plot_optimization_results(scored_df, original_weights, optimized_weights, info,
                              cfg=None, expected_isotopes=None, matrix_prior=None,
                              figsize=(18, 14)):
    """4-5 panel diagnostic: histograms, weights, evolution, power, separation."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    if cfg is None: cfg = OptimizationConfig()

    S, keys, mask = extract_score_matrix(scored_df)
    cb = reweight_confidence(S, keys, original_weights, scored_df, mask, cfg)
    ca = reweight_confidence(S, keys, optimized_weights, scored_df, mask, cfg)
    ie, ip = _build_label_arrays(scored_df, mask, expected_isotopes, matrix_prior,
                                  cfg.prior_plausible_threshold)

    has_labels = ie is not None or ip is not None
    nr = 3 if has_labels else 2
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(nr, 2, hspace=0.40, wspace=0.30)

    # P1: Histograms
    ax1 = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0, 1, 35)
    ax1.hist(cb, bins=bins, alpha=0.45, label="Before", color="tab:orange", edgecolor="white")
    ax1.hist(ca, bins=bins, alpha=0.45, label="After", color="tab:green", edgecolor="white")
    bv = info.get("baseline_details",{}).get("valley",{})
    fv = info.get("final_details",{}).get("valley",{})
    if "valley_x" in bv:
        ax1.axvline(bv["valley_x"], color="tab:orange", ls="--", lw=1.5,
                    label=f"Valley: {bv['valley_x']:.3f}")
    if "valley_x" in fv:
        ax1.axvline(fv["valley_x"], color="tab:green", ls="--", lw=1.5,
                    label=f"Valley: {fv['valley_x']:.3f}")
    ax1.set_xlabel("Confidence"); ax1.set_ylabel("Count")
    ax1.set_title("Confidence: Before vs After"); ax1.legend(fontsize=7)

    # P2: Weights
    ax2 = fig.add_subplot(gs[0, 1])
    ak = sorted(set(list(original_weights)+list(optimized_weights)))
    xp = np.arange(len(ak)); bw = 0.35
    ax2.bar(xp-bw/2, [original_weights.get(k,0) for k in ak], bw,
            label="Before", color="tab:orange", alpha=0.7)
    ax2.bar(xp+bw/2, [optimized_weights.get(k,0) for k in ak], bw,
            label="After", color="tab:green", alpha=0.7)
    ax2.set_xticks(xp); ax2.set_xticklabels(ak, rotation=45, ha="right", fontsize=7)
    ax2.set_ylabel("Weight"); ax2.set_title("S-Function Weights"); ax2.legend(fontsize=8)

    # P3: Evolution
    ax3 = fig.add_subplot(gs[1, 0])
    lb = info.get("logbook")
    if lb:
        ax3.plot(lb.select("gen"), lb.select("avg"), "o-", color="tab:blue",
                label="Avg", alpha=0.7, ms=3)
        ax3.plot(lb.select("gen"), lb.select("max"), "o--", color="tab:green",
                label="Max", alpha=0.7, ms=3)
        ax3.set_xlabel("Generation"); ax3.set_ylabel("Fitness")
        ms = " + ".join(info.get("modes",[])); ax3.set_title(f"Evolution [{ms}]")
        ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, "scipy", ha="center", va="center",
                transform=ax3.transAxes, fontsize=12, alpha=0.5)

    # P4: Power
    ax4 = fig.add_subplot(gs[1, 1])
    disc = info.get("discriminative_power")
    if disc is not None and len(disc):
        d = disc.sort_values("power", ascending=True)
        y = np.arange(len(d))
        ax4.barh(y, d["power"].values, color=plt.cm.viridis(
            d["power"].values/max(d["power"].max(),1e-6)), edgecolor="white")
        ax4.set_yticks(y); ax4.set_yticklabels(d["score"].values, fontsize=8)
        ax4.set_xlabel("Power"); ax4.set_title("Score Discriminative Power")

    # P5: Prior/supervised separation
    if has_labels:
        ax5 = fig.add_subplot(gs[2, :])
        xlbl, bb, ab, bc2 = [], [], [], []
        if ip is not None:
            xlbl += ["Plausible\n(prior)", "Implausible\n(prior)"]
            bb += [np.mean(cb[ip]), np.mean(cb[~ip])]
            ab += [np.mean(ca[ip]), np.mean(ca[~ip])]
            bc2 += ["tab:blue", "tab:red"]
        if ie is not None:
            xlbl += ["Expected\n(truth)", "Unexpected\n(truth)"]
            bb += [np.mean(cb[ie]), np.mean(cb[~ie])]
            ab += [np.mean(ca[ie]), np.mean(ca[~ie])]
            bc2 += ["tab:green", "tab:orange"]
        x = np.arange(len(xlbl)); bw2 = 0.30
        ax5.bar(x-bw2/2, bb, bw2, label="Before", alpha=0.5, color="gray")
        ax5.bar(x+bw2/2, ab, bw2, label="After", color=bc2, alpha=0.8)
        ax5.set_xticks(x); ax5.set_xticklabels(xlbl, fontsize=9)
        ax5.set_ylabel("Mean Confidence"); ax5.set_ylim(0,1)
        ax5.set_title("Group Separation: Before vs After"); ax5.legend(fontsize=8)
        ax5.grid(axis="y", alpha=0.3)

    ms = " + ".join(info.get("modes",["valley"]))
    fig.suptitle(f"NAA Weight Optimization  [{ms}]", fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.show()
    return fig


# =====================================================================
#  Outer loop
# =====================================================================

def outer_loop_optimize(hypotheses_df, peaks_df, spectra_dict, eff_func,
                        config, solver_cfg, meta_bin_isotopes=None,
                        opt_cfg=None, expected_isotopes=None, matrix_prior=None,
                        n_rounds=3, verbose=True):
    """
    Optimize → re-run EM → repeat.
    Returns (final_result, final_weights, round_history).
    """
    from naa_iterative_solver import iterative_solve
    if opt_cfg is None: opt_cfg = OptimizationConfig()
    history = []; cur_w = dict(solver_cfg.weights); result = None

    for rnd in range(n_rounds):
        if verbose:
            print(f"\n{'#'*60}\n  OUTER LOOP round {rnd+1}/{n_rounds}\n{'#'*60}")
        solver_cfg.weights = dict(cur_w)
        result = iterative_solve(hypotheses_df=hypotheses_df, peaks_df=peaks_df,
                                 spectra_dict=spectra_dict, eff_func=eff_func,
                                 config=config, solver_cfg=solver_cfg,
                                 meta_bin_isotopes=meta_bin_isotopes, verbose=verbose)
        try:
            nw, info = optimize_weights(result.scored_df, cur_w, opt_cfg,
                                        expected_isotopes, matrix_prior)
        except Exception as e:
            if verbose: print(f"  ⚠ {e}")
            history.append({"round": rnd+1, "error": str(e)}); break

        imp = info["final_fitness"] - info["baseline_fitness"]
        history.append({"round": rnd+1, "improvement": imp,
                        "weights_after": dict(nw), "modes": info.get("modes",[]),
                        "valley": info["final_details"].get("valley",{})})
        if imp > 0.01:
            cur_w = dict(nw)
            if verbose: print(f"  ✓ Updated (Δ={imp:+.4f})")
        else:
            if verbose: print(f"  → Converged (Δ={imp:+.4f})")
            break

    if result and history and "weights_after" in history[-1]:
        solver_cfg.weights = dict(history[-1]["weights_after"])
        if verbose: print(f"\n{'#'*60}\n  FINAL EM RUN\n{'#'*60}")
        result = iterative_solve(hypotheses_df=hypotheses_df, peaks_df=peaks_df,
                                 spectra_dict=spectra_dict, eff_func=eff_func,
                                 config=config, solver_cfg=solver_cfg,
                                 meta_bin_isotopes=meta_bin_isotopes, verbose=verbose)
    return result, cur_w, history
