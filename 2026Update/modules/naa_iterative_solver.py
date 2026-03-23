"""
naa_iterative_solver.py
========================
Iterative Confidence-Deconvolution EM Solver for NAA.

Couples confidence scoring with peak-count deconvolution in a feedback loop
to produce bimodal separation of true vs. false isotope hypotheses.

Architecture
------------
The solver operates on the hypothesis DataFrame produced by
``naa_parent_hypotheses.expand_parent_hypotheses()`` (typically ~360 rows
after Phase 1 + pathway expansion).

Each iteration:
  E-step: Compute per-line activities from current count assignments.
  Score:  Recompute dynamic subscores (S1, S2, S3, S4, S5, S8, S11, S12)
          from deconvolved counts. Static scores (S6, S7, S9, S10, S_matrix)
          are computed once up front.
  Prune:  Drop weakest hypotheses after a grace period.
  M-step: Redistribute peak counts using physics-weighted sharing:
              w_edge = Conf^α * (rate*timing*BR*eff)^β * coherence * snr

The positive feedback loop causes real isotopes (consistent activities)
to gain confidence and claim larger peak shares, while false isotopes
(inconsistent) lose share and confidence, producing a bimodal valley.

Valley Detection
----------------
Three methods (tried in priority order):
  1. GMM (Gaussian Mixture Model) -- sklearn, best for clean data
  2. KDE + local minima -- scipy, more robust
  3. Otsu's method -- histogram-based fallback

Dependencies (NO circular imports)
-----------------------------------
  naa_deconvolution : explode_edges, map_lines_to_peaks, assign_peak_ids,
                      line_activity, weighted_mean_and_coherence,
                      eff_and_err, snr_saturating_weight, get_livetime,
                      DeconvConfig
  naa_scoring       : (no longer imported -- S6 computed inline)
  naa_utils         : as_list, as_float, br_to_frac, parse_dt,
                      parse_isotope, make_eff_cache
  naa_nuclear_data  : (none -- accessed indirectly via hypothesis columns)
  numpy, pandas, dataclasses, logging
  sklearn.mixture   : GaussianMixture (optional, for GMM valley)
  scipy.stats       : gaussian_kde (optional, for KDE valley)
  scipy.signal      : argrelextrema (optional, for KDE valley)
  scipy.stats       : spearmanr (for S5)

Usage
-----
    from naa_iterative_solver import iterative_solve, IterativeSolverConfig

    solver_cfg = IterativeSolverConfig(
        max_iters=15,
        conf_weight_power=1.5,
    )
    result = iterative_solve(
        hypotheses_df=hypotheses_df,
        peaks_df=peaks_df,
        spectra_dict=spectra_dict,
        eff_func=eff,
        config=config,
        solver_cfg=solver_cfg,
    )
    print(result.valley_cutoff)
    print(result.confident_df)
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

# -- Local imports (no circular deps) --
from naa_utils import (
    as_list,
    as_float,
    br_to_frac,
    parse_dt,
    parse_isotope,
    make_eff_cache,
)
from naa_matrix_priors import get_merged_prior, score_element, is_physics_impossible, DEFAULT_PRIOR
from naa_deconvolution import (
    explode_edges,
    map_lines_to_peaks,
    assign_peak_ids,
    line_activity,
    weighted_mean_and_coherence,
    eff_and_err,
    snr_saturating_weight,
    get_livetime,
    DeconvConfig,
)
# naa_scoring: S6 now computed inline (no _timing_score_dynamic dependency)

# -- Metastable decay LUT (for S10 scoring) --
try:
    from nuclear_data_unified import get_decay_parent, get_decay_daughter, get_decay_mode
    _HAS_DECAY_LUT = True
except ImportError:
    _HAS_DECAY_LUT = False
    def get_decay_parent(iso): return None
    def get_decay_daughter(iso): return None
    def get_decay_mode(iso): return None

# -- Optional imports (graceful degradation) --
try:
    from scipy.stats import spearmanr as _spearmanr
except ImportError:
    _spearmanr = None

try:
    from sklearn.mixture import GaussianMixture as _GaussianMixture
except ImportError:
    _GaussianMixture = None

try:
    from scipy.stats import gaussian_kde as _gaussian_kde
    from scipy.signal import argrelextrema as _argrelextrema
except ImportError:
    _gaussian_kde = None
    _argrelextrema = None


logger = logging.getLogger(__name__)


# =====================================================================
#  V23: Class-specific active score sets
# =====================================================================
# Scores outside the active set are treated as NaN (not applicable).
# The confidence weighted sum renormalizes over active scores only.
# S3, S8, S12 are REMOVED from ALL classes (dead weight / redundant).

CLASS_ACTIVE_SCORES = {
    "activated_ng": {"S1", "S2", "S4", "S5", "S6", "S7", "S9", "S10",
                     "S11", "S_deconv", "S_matrix"},
    "activated_np": {"S1", "S2", "S4", "S5", "S6", "S7", "S9", "S10",
                     "S11", "S_deconv", "S_matrix"},
    "metastable":   {"S2", "S4", "S6", "S10", "S11", "S_deconv"},
    "background":   {"S1", "S2", "S4", "S5", "S6", "S11", "S_matrix"},
    "decay_chain":  {"S2", "S4", "S6", "S10", "S11", "S_deconv"},
    "escape":       {"S4"},
    "unknown":      {"S2", "S4", "S5", "S11"},
    "summing":      {"S4"},
}

# Default for unrecognized classes: full activated_ng set
_DEFAULT_ACTIVE = CLASS_ACTIVE_SCORES["activated_ng"]


# =====================================================================
#  Config
# =====================================================================

@dataclass
class IterativeSolverConfig:
    """All tunables for the iterative confidence-deconvolution solver."""

    # -- Iteration control --
    max_iters: int = 15
    min_iters: int = 3
    convergence_tol: float = 0.01       # max |delta Conf| to declare converged
    convergence_window: int = 2          # must be below tol for N consecutive iters

    # -- Pruning --
    prune_grace_iters: int = 5           # no pruning before this iteration
    prune_abs_floor: float = 0.05        # only prune below this after grace
    prune_max_per_iter: int = 10         # cap rows pruned per iteration
    prune_freeze_delta: float = 0.03     # freeze pruning when max|dConf| < this
    prune_frozen: bool = False           # internal state: pruning frozen?

    # -- Confidence-weighted deconvolution (M-step) --
    conf_weight_power: float = 1.0       # alpha: Conf^alpha in w_edge (linear)
    br_eff_power: float = 1.0            # beta: (rate*timing*BR*eff)^beta
    coherence_temp: float = 0.8          # softens coherence Gaussian
    w_floor: float = 1e-18               # minimum edge weight

    # -- SNR evidence --
    snr_s0: float = 1.0                  # saturation scale
    w_min_line: float = 1e-4             # minimum per-line evidence weight
    downweight_escape: float = 0.10      # escape peak discount

    # -- Scoring weights: FALLBACK ONLY --
    # These are overridden at runtime by NAAConfig.confidence_weights.
    # Edit weights there, not here.  (WeightOptimizer.ipynb writes there.)
    weights: Dict[str, float] = field(default_factory=lambda: {
        # ── DEAP-optimized weights (CRM-augmented, 10 fish samples median) ──
        # Source: Weight_Calibration.ipynb Stage 2 → crm_augmented_weights.json
        "S1": 0.152,
        "S2": 0.173,
        "S3": 0.000,       # DISABLED (AUC≈0.50)
        "S4": 0.053,
        "S5": 0.124,
        "S6": 0.019,
        "S7": 0.034,
        "S8": 0.000,       # DISABLED (AUC≈0.50)
        "S9": 0.021,
        "S10": 0.018,
        "S11": 0.017,
        "S12": 0.000,      # DISABLED (r=0.953 with S4)
        "S_deconv": 0.050,
        "S_matrix": 0.338,
    })

    # -- Multi-line coherence bonus --
    multiline_coherence_bonus: bool = True    # boost multi-line isotopes with consistent activities
    # -- Background sink hypothesis --
    inject_background_sink: bool = True      # add __BG__ edges to absorb unassignable counts
    bg_prior_frac: float = 0.05             # initial bg weight per peak (5% prior)
    # v1.0 [workstream 1d]: when True, real BG isotope hypotheses compete for
    # their own gamma lines; the __BG__ sink is reduced to Compton-only duty.
    bg_hypotheses_active: bool = False

    # -- EMA damping on frac_peak (M-step) --
    damping_enabled: bool = True
    damping_alpha_final: float = 0.50       # blend weight at steady state (0.5 = equal old/new)
    damping_decay_rate: float = 0.30        # exponential schedule decay rate
    damping_grace_iters: int = 1            # no damping before this iteration

    # -- Sliding-window variance convergence --
    convergence_window_width: int = 5       # number of iterations in variance window
    convergence_var_tol: float = 5e-5       # max per-hypothesis conf variance to declare converged
                                            # negative value → fall back to legacy max|dConf| criterion

    # -- Per-hypothesis oscillation detection --
    osc_lookback: int = 6                   # sign-flip lookback window
    osc_min_flips: int = 3                  # minimum flips to flag as oscillating
    osc_gate_convergence: bool = True       # block convergence if too many oscillating
    osc_gate_max_count: int = 3             # allow convergence if ≤ this many oscillating
    osc_dead_zone: float = 0.001            # |dConf| below this is noise, not a real flip
    osc_conf_floor: float = 0.05            # ignore oscillations in hypotheses with Conf < this

    # -- EM stability uncertainty --
    stability_unc_enabled: bool = True
    stability_unc_lookback: int = 8         # iterations to look back for activity std
    stability_unc_min_iters: int = 3        # minimum valid iterations to compute std

    # -- Weight annealing (shift static→dynamic over iterations) --
    anneal_enabled: bool = True
    anneal_static_boost_early: float = 1.3   # multiply static weights by this at iter 0
    anneal_dynamic_boost_late: float = 1.3   # multiply dynamic weights by this at final iter
    # Static scores: S6, S7, S9, S10
    # Dynamic scores: S1, S2, S3, S4, S5, S8, S11, S12, S_deconv
    # Neutral (no annealing): S_matrix (V20)

    # -- Score internals --
    s4_tanh_scale: float = 10.0          # SNR scale for S4 (secondary term)
    s4_count_midpoint: float = 100.0     # logistic midpoint (counts where S4_poisson=0.5)
    s4_steepness: float = 3.0            # logistic steepness on log10 scale
    s5_default: float = 0.75              # S5 fallback when scipy missing (single-line neutral)
    s5_single_line: float = float('nan') # S5 for single-line (NaN = can't compute)
    s3_single_line: float = 0.3           # S3 for single-line (mediocre — can't validate)
    s1_single_peak: float = 0.10         # S1 for single-line isotopes (minimal — can't assess consistency)
    s2_single_line_cap: float = 0.7      # cap S2 for 1/1 BRMatch
    s2_hard_veto_floor: float = 0.05     # S2 < this => Conf forced to 0
    meta_default: float = 0.5            # S6/S7 default for metastable isotopes (real but can't compute normally)

    # -- S8: cross-spectrum decay consistency --
    s8_min_spectra: int = 2              # need >= N spectra for S8
    s8_fallback: float = 0.5              # S8 when not enough spectra (neutral)
    s8_two_spectrum_floor: float = 0.3   # S8 floor for 2-spectrum case (1 DOF)

    # -- Soft vetoes (always on by default) --
    soft_vetoes: bool = True             # vetoes multiply by penalty instead of zeroing
    soft_veto_penalty: float = 0.05      # Conf *= penalty instead of Conf = 0
    s11_veto_floor: float = 0.10         # S11 < this => eligible for S11 veto tiers
    s11_hard_veto_floor: float = 0.05    # S11 < this => unconditional soft veto (tier 1)

    # -- Low-count soft veto (V20) --
    low_count_veto_thresh: float = 10.0  # total c_assigned < this → soft veto

    # -- Energy-match quality veto (V20) --
    eq_enabled: bool = True              # enable energy-match quality penalty
    eq_single_hard: float = 10.0         # keV: single-line hard veto if |ΔE| > this
    eq_single_soft: float = 5.0          # keV: single-line graduated penalty starts
    eq_multi_hard: float = 8.0           # keV: multi-line hard veto if std(residuals) > this
    eq_multi_soft: float = 3.0           # keV: multi-line graduated penalty starts

    # -- Activity tracing (investigative) --
    trace_isotopes: Optional[List[str]] = None  # list of isotope names to track across iterations

    # -- Intra-loop concentration convergence --
    conc_convergence_enabled: bool = True
    conc_convergence_min_iter: int = 5        # don't check before this
    conc_convergence_check_every: int = 2     # check every N iters
    conc_convergence_rel_tol: float = 0.10    # 10% cross-spectrum tolerance
    conc_convergence_window: int = 3          # stability window
    conc_convergence_penalty_range: Tuple[float, float] = (0.70, 1.0)

    # -- Valley detection --
    valley_method: str = "gmm"           # "gmm", "kde", or "otsu"
    valley_min_samples: int = 30         # need >= N rows for valley detection
    valley_fallback_quantile: float = 0.50  # if no valley found

    # -- KDE valley params --
    kde_bandwidth_method: str = "scott"  # "scott" or "silverman"
    kde_grid_points: int = 200

    # -- Energy matching --
    delta_e: float = 5.0                 # keV tolerance (from NAAConfig)
    sigma_match: float = 2.0             # Gaussian dE quality width (keV)

    # -- Rate proxy weighting --
    rate_proxy_scale: float = 1.0        # tanh(rate/scale) weight

    # -- Timing (used by S6; pulled from NAAConfig at runtime) --
    use_timing: bool = True

    def normalized_weights(self) -> Dict[str, float]:
        """Return weights normalized to sum to 1.0."""
        total = sum(self.weights.values())
        if total <= 0:
            total = 1.0
        return {k: v / total for k, v in self.weights.items()}

    def annealed_weights(self, iteration: int, max_iters: int) -> Dict[str, float]:
        """
        Return weights annealed by iteration progress.

        Early iterations boost static scores (physics priors are reliable
        before EM has converged).  Late iterations boost dynamic scores
        (data-driven evidence is reliable after count assignments stabilize).

        The total always re-normalizes to 1.0.
        """
        if not self.anneal_enabled or max_iters <= 1:
            return self.normalized_weights()

        # Progress fraction: 0.0 at start, 1.0 at last iter
        t = float(iteration) / max(max_iters - 1, 1)

        # V20: S_matrix removed from static keys — it's now neutral (no annealing)
        static_keys = {"S6", "S7", "S9", "S10"}
        dynamic_keys = {"S1", "S2", "S3", "S4", "S5", "S8", "S11", "S12", "S_deconv"}

        # Linear interpolation: static boost fades, dynamic boost grows
        static_mult = self.anneal_static_boost_early * (1.0 - t) + 1.0 * t
        dynamic_mult = 1.0 * (1.0 - t) + self.anneal_dynamic_boost_late * t

        raw = {}
        for k, v in self.weights.items():
            if k in static_keys:
                raw[k] = v * static_mult
            elif k in dynamic_keys:
                raw[k] = v * dynamic_mult
            else:
                raw[k] = v

        total = sum(raw.values())
        if total <= 0:
            total = 1.0
        return {k: v / total for k, v in raw.items()}


# =====================================================================
#  Result container
# =====================================================================

class IterationSnapshot(NamedTuple):
    """Diagnostic snapshot of one iteration."""
    iteration: int
    n_active: int
    n_pruned_this_iter: int
    conf_mean: float
    conf_std: float
    conf_min: float
    conf_max: float
    max_delta_conf: float
    pruned_isotopes: List[str]
    pruned_reasons: List[str]
    confidence_values: Dict[str, float]     # {Hypothesis: Conf}
    activity_traces: Optional[Dict[str, dict]] = None  # {Isotope: {S1, A_row, Conf}}
    n_oscillating: int = 0                  # number of oscillating hypotheses this iter
    n_coupled_oscillating: int = 0          # oscillating RowIDs that are part of coupled pairs
    damping_alpha: float = 1.0              # EMA damping alpha used this iter
    max_conf_var: float = 0.0               # max per-hypothesis conf variance (sliding window)
    max_chi2_red: float = 0.0               # max Chi2Red among multi-line hypotheses
    min_s8: float = 1.0                     # min S8 among multi-spectrum hypotheses
    max_conc_z: float = 0.0                 # max z-score from cross-spectrum conc check
    physics_converged: bool = True           # all physics gates passed


class SolverResult(NamedTuple):
    """Output of iterative_solve()."""
    scored_df: pd.DataFrame         # final scored DataFrame (all rows)
    valley_cutoff: float            # bimodal valley threshold
    confident_df: pd.DataFrame      # rows above valley (present)
    rejected_df: pd.DataFrame       # rows below valley (absent)
    edges_df: pd.DataFrame          # final edge table with c_assigned
    history: List[IterationSnapshot]  # per-iteration diagnostics
    valley_method_used: str         # which method found the valley
    converged: bool                 # True if convergence criterion met
    n_iters: int                    # total iterations run
    activity_history: Optional[Dict[int, List[float]]] = None  # {RowID: [A_row per iter]}
    stability_unc_map: Optional[Dict[int, float]] = None       # {RowID: u_stability}
    oscillation_info: Optional[Dict[int, int]] = None          # {RowID: n_sign_flips}
    conf_history: Optional[Dict[int, List[float]]] = None      # {RowID: [Conf per iter]}
    prov_conc_history: Optional[Dict[int, List[float]]] = None # {RowID: [conc_ppm per check]}
    physics_converged: bool = True                              # all physics gates passed
    final_max_chi2: float = 0.0                                # final max Chi2Red (multi-line)
    final_min_s8: float = 1.0                                  # final min S8 (multi-spectrum)
    final_max_conc_z: float = 0.0                              # final max conc z-score


# =====================================================================
#  Static score computation (computed once before iteration loop)
# =====================================================================

def _compute_static_scores(
    df: pd.DataFrame,
    spectra_dict: Dict[str, Any],
    eff_func: Any,
    config: Any,
    solver_cfg: IterativeSolverConfig,
    edges: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Compute static subscores that do not depend on deconvolved counts.

    S2: BR match score -- initial values (recomputed dynamically in V19).
    S3: Activity robustness -- initial values (recomputed dynamically in V19).
    S6: Timing plausibility (half-life vs irradiation/counting times).
    S7: Parent plausibility (XS data availability, natural abundance).
    S9: Production rate plausibility.
    S10: Metastable feeding evidence.
    S_matrix: Sample-matrix plausibility prior.

    S2 and S3 are also computed here as initial values before any
    deconvolution has occurred. They are then recomputed each iteration
    in _compute_dynamic_scores() using deconvolved counts.
    """
    df = df.copy()

    irr_start = getattr(config, "irr_start", None)
    irr_stop = getattr(config, "irr_stop", None)
    use_timing = solver_cfg.use_timing and bool(getattr(config, "scoring_use_timing", True))

    ideal_ratio_build = getattr(config, "timing_ideal_ratio_build", (0.2, 5.0))
    ideal_ratio_decay = getattr(config, "timing_ideal_ratio_decay", (0.2, 10.0))
    max_half_lives = float(getattr(config, "timing_max_half_lives", 10.0) or 10.0)
    min_decay_factor = float(getattr(config, "timing_min_decay_factor", 1e-3) or 1e-3)
    decay_gamma = float(getattr(config, "timing_decay_gamma", 0.6) or 0.6)

    # -- S_matrix: sample-matrix plausibility prior --
    matrix_prior = get_merged_prior(config) if config is not None else {}
    use_s_matrix = bool(matrix_prior)
    s_matrix_scores = []

    s2s, s3s, s6s, s7s = [], [], [], []
    timing_sens_list = []   # per-row timing sensitivity for M-step weight
    matched_exp_lines, total_exp_lines = [], []
    get_eff = make_eff_cache(eff_func)

    # -- Pre-compute flux-weighted rate proxy for S7 normalization --
    # R = Abun × (Φ_th·σ_th + Φ_fast·σ_fast) / (Φ_th + Φ_fast)
    # Matches notebook ground truth (Cell 60, s7_parent_physical).
    phi_th = float(getattr(config, "flux_thermal", 1.0) or 1.0)
    phi_fast = float(getattr(config, "flux_fast", 0.0) or 0.0)
    phi_sum = max(phi_th + phi_fast, 1e-20)

    # Vectorized S7 raw rate calculation
    _pt_s7 = df["ParentType"].astype(str).str.strip().str.lower() if "ParentType" in df.columns else pd.Series("", index=df.index)
    _iso_s7 = df["Isotope"].astype(str).str.strip() if "Isotope" in df.columns else pd.Series("", index=df.index)
    _is_meta_s7 = _iso_s7.str.endswith("m") | (_pt_s7 == "metastable")

    _abun_s7 = df["ParentAbun"].apply(lambda x: as_float(x, 0.0)).values if "ParentAbun" in df.columns else np.zeros(len(df))
    _xs_th_s7 = df["XSth"].apply(lambda x: as_float(x, 0.0)).values if "XSth" in df.columns else np.zeros(len(df))
    _xs_fast_s7 = df["XSfast"].apply(lambda x: as_float(x, 0.0)).values if "XSfast" in df.columns else np.zeros(len(df))

    _xs_eff_s7 = (phi_th * _xs_th_s7 + phi_fast * _xs_fast_s7) / phi_sum
    _rate_s7 = _abun_s7 * _xs_eff_s7
    _valid_s7 = (_abun_s7 > 0) & ((_xs_th_s7 > 0) | (_xs_fast_s7 > 0)) & np.isfinite(_rate_s7) & (_rate_s7 > 0)
    _s7_raw_rates_arr = np.where(_valid_s7 & ~_is_meta_s7.values, _rate_s7, np.nan)
    _s7_raw_rates = _s7_raw_rates_arr  # alias used in loop + diagnostics

    _s7_rates_arr = _s7_raw_rates_arr
    _s7_valid = _s7_rates_arr[np.isfinite(_s7_rates_arr) & (_s7_rates_arr > 0)]
    if _s7_valid.size >= 5:
        _s7_lo = max(float(np.nanpercentile(_s7_valid, 10)), 1e-20)
        _s7_hi = max(float(np.nanpercentile(_s7_valid, 90)), _s7_lo * 10.0)
    elif _s7_valid.size >= 2:
        _s7_lo = max(float(np.nanmin(_s7_valid)) * 0.1, 1e-20)
        _s7_hi = max(float(np.nanmax(_s7_valid)) * 10.0, _s7_lo * 100.0)
        if np.log10(_s7_hi / _s7_lo) < 2.0:
            center = np.sqrt(_s7_lo * _s7_hi)
            _s7_lo, _s7_hi = center / 10.0, center * 10.0
    elif _s7_valid.size == 1:
        center_rate = float(_s7_valid[0])
        _s7_lo = max(center_rate * 0.01, 1e-20)
        _s7_hi = center_rate * 100.0
    else:
        _s7_lo, _s7_hi = 1e-4, 1e1  # narrowed fallback (was 1e-6, 1e3)

    for _row_enum_idx, (_, row) in enumerate(df.iterrows()):
        iso = str(row.get("Isotope", "")).strip()
        parent_type = str(row.get("ParentType", "")).strip().lower()
        is_meta = iso.endswith("m") or (parent_type == "metastable")
        # V23: read HypothesisClass if present, else infer from is_meta
        _raw_hyp = row.get("HypothesisClass", "")
        hyp_class = getattr(_raw_hyp, "value", str(_raw_hyp)).strip()
        _ts_val = np.nan   # timing sensitivity for this row (computed in S6 block)

        # -- S2: BRMatchScore --
        # Computed from the edge table when available (authoritative source
        # for which lines matched peaks, using delta_e_ext tolerance).
        # Falls back to DetectedEnergies vs ExpectedEnergies when no edges.
        detE = as_list(row.get("DetectedEnergies"))   # also used by S3
        # has_q / q_arr: used by S3 for uncertainty inflation on extended matches
        match_quals_raw = as_list(row.get("MatchQualities"))
        detE_arr = np.array([float(e) for e in detE], dtype=float) if detE else np.array([])
        has_q = bool(match_quals_raw and len(match_quals_raw) >= len(detE_arr)
                     and len(detE_arr) > 0)
        q_arr = (np.array([float(q) for q in match_quals_raw[:len(detE_arr)]], dtype=float)
                 if has_q else np.ones(max(len(detE_arr), 1), dtype=float))

        expE = as_list(row.get("ExpectedEnergies"))
        expBR = as_list(row.get("ExpectedBranchingRatios"))
        expE_arr = np.array([float(e) for e in expE], dtype=float) if expE else np.array([])
        expW_arr = np.array([br_to_frac(float(b)) for b in expBR], dtype=float) if expBR else np.array([])
        total_br = float(np.sum(expW_arr)) if len(expW_arr) > 0 else 0.0

        rid = int(row.get("RowID", -1))
        _row_edges = (edges[edges["RowID"] == rid]
                      if edges is not None and not edges.empty else None)
        _has_edges = _row_edges is not None and len(_row_edges) > 0

        n_matched = 0
        matched_br = 0.0
        _s2_sigma = max(solver_cfg.delta_e, 4.0) / 2.0

        if total_br > 0 and _has_edges:
            # Edge-based S2: each edge links an expected line to a peak.
            # Use MatchQuality (Gaussian dE penalty already applied) and
            # BRfrac from the edge table.
            edge_detE = _row_edges["DetE"].values.astype(float)
            edge_mq = (_row_edges["MatchQuality"].values.astype(float)
                       if "MatchQuality" in _row_edges.columns
                       else np.ones(len(_row_edges)))
            for eE, eW in zip(expE_arr, expW_arr):
                if eW <= 0:
                    continue
                dists = np.abs(edge_detE - eE)
                best_idx = int(np.argmin(dists))
                dist_best = float(dists[best_idx])
                if dist_best <= max(solver_cfg.delta_e, 8.0):
                    q = float(edge_mq[best_idx])
                    dE_quality = math.exp(-0.5 * (dist_best / _s2_sigma) ** 2)
                    matched_br += eW * q * dE_quality
                    n_matched += 1
            S2 = float(np.clip(matched_br / total_br, 0.0, 1.0))
        elif total_br > 0:
            # Fallback: use DetectedEnergies (no edge table)
            # detE, detE_arr, has_q, q_arr already set above
            s2_tol = max(solver_cfg.delta_e, 8.0) if has_q else solver_cfg.delta_e
            if len(detE_arr) > 0:
                for eE, eW in zip(expE_arr, expW_arr):
                    if eW <= 0:
                        continue
                    dists = np.abs(detE_arr - eE)
                    best_idx = int(np.argmin(dists))
                    dist_best = float(dists[best_idx])
                    if dist_best <= s2_tol:
                        q = float(q_arr[best_idx]) if best_idx < len(q_arr) else 1.0
                        dE_quality = math.exp(-0.5 * (dist_best / _s2_sigma) ** 2)
                        matched_br += eW * q * dE_quality
                        n_matched += 1
                S2 = float(np.clip(matched_br / total_br, 0.0, 1.0))
            else:
                S2 = 0.0
        else:
            S2 = 0.0

        n_total_exp = len(expE_arr)
        if n_matched <= 1 and n_total_exp <= 1:
            _max_br_frac = float(np.nanmax(expW_arr)) if len(expW_arr) > 0 else 0.0
            if _max_br_frac >= 0.50:
                pass  # single line IS the isotope's signature
            elif _max_br_frac >= 0.20:
                _s2_cap = 0.85 + (_max_br_frac - 0.20) / 0.30 * 0.15
                S2 = S2 * _s2_cap
            else:
                S2 = S2 * solver_cfg.s2_single_line_cap
        matched_exp_lines.append(n_matched)
        total_exp_lines.append(n_total_exp)

        # -- S3: activity robustness (iterative outlier pruning) --
        # Matches notebook ground truth (Cell 60, s3_robust_activity_convergence).
        # Iteratively drops the worst-deviated activity line until the mean
        # relative deviation stops improving or only 1 line remains.
        # Score = exp(-k * final_mean_rel_dev): tight cluster → high score.
        counts = as_list(row.get("Counts"))
        brs_raw = as_list(row.get("BranchingRatios"))
        uncs_raw = as_list(row.get("Uncertainties"))
        spec_label = str(row.get("Spectrum", "")).strip()
        livetime = get_livetime(spectra_dict, spec_label)

        n_det = min(len(detE), len(counts), len(brs_raw)) if detE else 0
        row_activities = []
        row_act_uncs = []
        row_act_energies = []
        for j in range(n_det):
            E_j = float(detE[j])
            c_j = float(counts[j])
            br_j = br_to_frac(float(brs_raw[j]))
            eff_j, eff_err_j = get_eff(E_j)
            denom = br_j * eff_j * livetime
            if np.isfinite(denom) and denom > 0 and c_j > 0:
                A_j = c_j / denom
                # Propagate counting + efficiency uncertainty
                u_j = float(uncs_raw[j]) if j < len(uncs_raw) else 0.0
                rel2 = (u_j / max(c_j, 1e-12)) ** 2 if u_j > 0 else 0.0
                if eff_j > 0 and eff_err_j > 0:
                    rel2 += (eff_err_j / eff_j) ** 2
                dA_j = abs(A_j) * np.sqrt(max(rel2, 1e-30))
                # Inflate uncertainty for extended-match lines (Q < 1)
                if has_q and j < len(q_arr):
                    q_val = float(q_arr[j])
                    if 0 < q_val < 1.0:
                        dA_j /= max(q_val, 0.05)
                if np.isfinite(A_j) and A_j > 0:
                    row_activities.append(A_j)
                    row_act_uncs.append(dA_j if np.isfinite(dA_j) else abs(A_j) * 0.2)
                    row_act_energies.append(E_j)

        acts_s3 = np.array(row_activities, float)
        if acts_s3.size == 0:
            S3 = 0.0
        elif acts_s3.size == 1:
            S3 = solver_cfg.s3_single_line  # single line: no cross-validation
        else:
            # Adaptive convergence tolerance from typical relative uncertainty
            uncs_s3 = np.array(row_act_uncs, float)
            rel_uncs = uncs_s3 / np.clip(acts_s3, 1e-12, None)
            ru_med = float(np.nanmedian(rel_uncs)) if len(rel_uncs) > 0 else 0.01
            tol_s3 = float(np.clip(0.2 * ru_med, 1e-4, 3e-2))

            # Iterative pruning
            _acts = acts_s3.copy()
            _engs = np.array(row_act_energies, float)
            prev_dev = np.inf
            s3_k = 4.0  # steepness: mean_rel_dev=0.25 → score ~0.37
            for _ in range(min(10, len(_acts) - 1)):
                if _acts.size <= 1:
                    break
                mean_A = np.nanmean(_acts)
                rel_dev = np.abs(_acts - mean_A) / max(mean_A, 1e-30)
                mean_dev = float(np.nanmean(rel_dev))
                if abs(prev_dev - mean_dev) < tol_s3:
                    break
                prev_dev = mean_dev
                worst = int(np.argmax(rel_dev))
                _acts = np.delete(_acts, worst)
                _engs = np.delete(_engs, worst)

            # Final deviation → score
            if _acts.size > 0:
                mean_A_fin = np.nanmean(_acts)
                final_dev = float(np.nanmean(
                    np.abs(_acts - mean_A_fin) / max(mean_A_fin, 1e-30)
                ))
            else:
                final_dev = 1.0
            S3 = float(np.clip(np.exp(-s3_k * final_dev), 0.0, 1.0))

        # -- S6: timing plausibility --
        # Pure plausibility: "could this isotope be detected in this spectrum?"
        # Does NOT penalise for low measurement sensitivity (build_up * meas_fraction).
        # V23: branch on HypothesisClass
        half_life = as_float(row.get("HalfLife"), np.nan)

        if hyp_class == "background":
            # Background isotopes are always present — timing = always plausible
            if np.isfinite(half_life) and half_life > 0:
                hl_years = half_life / (365.25 * 86400)
                if hl_years > 1e6:
                    S6 = 1.0   # primordial (K-40, U-238)
                elif hl_years > 1.0:
                    S6 = 0.90  # long-lived fallout/cosmogenic (Cs-137)
                else:
                    S6 = 0.70  # short-lived "background" — suspicious
            else:
                S6 = 0.80  # no HL data but classified as BG

        elif hyp_class == "metastable":
            # Metastable: timing depends on whether it survived to counting
            if np.isfinite(half_life) and half_life > 0:
                spec_obj = spectra_dict.get(str(row.get("Spectrum", "")).strip(), None)
                t1 = parse_dt(irr_stop)
                s_start = parse_dt(getattr(spec_obj, "start_time", None)) if spec_obj else None
                if t1 is not None and s_start is not None:
                    cooling_time = max((s_start - t1).total_seconds(), 0.0)
                    fraction_remaining = np.exp(-np.log(2) * cooling_time / half_life)
                    S6 = float(np.clip(fraction_remaining, 0.10, 1.0))
                else:
                    S6 = 0.80  # no timing info but peak exists
            else:
                S6 = solver_cfg.meta_default

        elif hyp_class == "decay_chain":
            # Secular equilibrium — daughter tracks parent timing
            S6 = 0.75  # cautious positive (future: check parent detection)

        elif is_meta:
            # Legacy fallback for rows without HypothesisClass
            S6 = solver_cfg.meta_default

        else:
            # ACTIVATED_NG, ACTIVATED_NP, UNKNOWN — existing logic
            spec_obj = spectra_dict.get(str(row.get("Spectrum", "")).strip(), None)
            S6 = np.nan

            if use_timing and spec_obj is not None and np.isfinite(half_life) and half_life > 0:
                t0 = parse_dt(irr_start)
                t1 = parse_dt(irr_stop)
                if t0 is not None and t1 is not None:
                    Ti = max((t1 - t0).total_seconds(), 0.0)
                    s_start = parse_dt(getattr(spec_obj, "start_time", None))
                    Td = max((s_start - t1).total_seconds(), 0.0) if s_start is not None else 0.0

                    # Timing sensitivity: expected count-rate fraction
                    # = saturation × decay_survival × counting_capture
                    Tc = livetime if np.isfinite(livetime) and livetime > 0 else 0.0
                    _lam = np.log(2.0) / half_life
                    _sat = 1.0 - np.exp(-_lam * Ti)       # saturation during irrad
                    _dec = np.exp(-_lam * Td)              # survival during decay
                    _cap = 1.0 - np.exp(-_lam * Tc)        # fraction counted
                    _ts_val = float(_sat * _dec * _cap) if all(
                        np.isfinite(x) for x in (_sat, _dec, _cap)
                    ) else np.nan

                    n_half_decay = Td / half_life

                    if n_half_decay > float(max_half_lives):
                        S6 = 0.0
                    else:
                        rb = Ti / half_life
                        rd = Td / half_life

                        def _window_upper(r, hi):
                            """One-sided: 1.0 when r <= hi, Gaussian rolloff above."""
                            if r <= 0 or not np.isfinite(r):
                                return 0.5
                            if r <= hi:
                                return 1.0
                            logr = np.log10(r)
                            loghi = np.log10(hi)
                            return float(np.exp(-((logr - loghi) ** 2) / 1.5))

                        sb = _window_upper(rb, ideal_ratio_build[1])
                        sd = _window_upper(rd, ideal_ratio_decay[1])

                        # Decay-dominant: spectrum selection is primarily
                        # about the decay window.  sb is a mild modifier
                        # for irradiation match (same across all spectra).
                        S6 = sd * (0.8 + 0.2 * sb)
                        S6 = float(np.clip(S6, 0.0, 1.0))

            if not np.isfinite(S6):
                if np.isfinite(half_life) and half_life > 0:
                    S6 = 0.45   # timing unknown but HL known — slightly below neutral
                else:
                    S6 = 0.3
            S6 = float(np.clip(S6, 0.0, 1.0))

        # -- S7: parent plausibility (rate proxy, matches notebook Cell 60) --
        # V23: branch on HypothesisClass
        if hyp_class == "background":
            # Background: plausibility from natural abundance, not activation parent
            nat_abun = as_float(row.get("NatAbundance"), np.nan)
            if np.isfinite(nat_abun) and nat_abun > 0:
                S7 = float(np.clip(nat_abun, 0.30, 1.0))
            else:
                S7 = 0.50  # neutral — could still be naturally present

        elif hyp_class == "metastable":
            # Metastable: check if ground state or feeder parent is in hypothesis set
            ground_iso = iso.rstrip("m")
            if ground_iso in df["Isotope"].values:
                S7 = 0.90  # ground state is a hypothesis — feeding likely
            else:
                S7 = 0.40  # no ground state detected — less plausible

        elif hyp_class == "decay_chain":
            # Decay chain: parent detection evidence (future: check parent)
            S7 = 0.60  # cautious positive

        elif is_meta:
            # Legacy fallback
            S7 = solver_cfg.meta_default

        else:
            # ACTIVATED_NG, ACTIVATED_NP, UNKNOWN — existing logic
            rate_val = _s7_raw_rates[_row_enum_idx] if _row_enum_idx < len(_s7_raw_rates) else np.nan

            if np.isfinite(rate_val) and rate_val > 0:
                # Log-scale mapping (matches notebook s7_parent_physical)
                x = np.log10(float(np.clip(rate_val, _s7_lo, _s7_hi)))
                lo_log = np.log10(_s7_lo)
                hi_log = np.log10(_s7_hi)
                S7 = float(np.clip((x - lo_log) / (hi_log - lo_log), 0.0, 1.0))
            else:
                # No rate data — check if parent exists at all
                parent_abun_val = as_float(row.get("ParentAbun"), np.nan)
                if np.isfinite(parent_abun_val) and parent_abun_val > 0:
                    S7 = 0.15  # parent exists but no XS → very weak
                else:
                    S7 = 0.0   # no parent data → impossible

        s2s.append(float(np.clip(S2, 0.0, 1.0)))
        s3s.append(float(np.clip(S3, 0.0, 1.0)))
        s6s.append(float(np.clip(S6, 0.0, 1.0)))
        s7s.append(float(np.clip(S7, 0.0, 1.0)))
        timing_sens_list.append(float(_ts_val) if np.isfinite(_ts_val) else np.nan)

    df["S2_BRMatch"] = s2s
    df["S3_ActivityRobustness"] = s3s
    df["S6_TimingPlausibility"] = s6s
    df["S7_ParentPlausibility"] = s7s

    # Store intermediate values for diagnostics
    df["BRMatchScore"] = s2s
    df["MatchedExpLines"] = matched_exp_lines
    df["TotalExpLines"] = total_exp_lines

    # -- S9: Production rate plausibility (pathway discriminator) --
    # Rate = ParentAbun * XSth.  Normalized within each (Spectrum, Isotope).
    # Differentiates (n,g) from (n,p) when one pathway dominates.
    _abun_s9 = df["ParentAbun"].apply(lambda x: as_float(x, 0.0)).values if "ParentAbun" in df.columns else np.zeros(len(df))
    _xs_s9 = df["XSth"].apply(lambda x: as_float(x, 0.0)).values if "XSth" in df.columns else np.zeros(len(df))
    _rate_s9 = _abun_s9 * _xs_s9
    _valid_s9 = np.isfinite(_abun_s9) & np.isfinite(_xs_s9) & (_abun_s9 > 0) & (_xs_s9 > 0)
    df["_raw_rate"] = np.where(_valid_s9, _rate_s9, 0.0)

    # Normalize rates within each (Spectrum, Isotope) group
    df["S9_ProductionRate"] = float('nan')  # default (NaN = no data)
    if "Spectrum" in df.columns and "Isotope" in df.columns:
        for (spec, iso), idx in df.groupby(["Spectrum", "Isotope"]).groups.items():
            rates = df.loc[idx, "_raw_rate"].values.astype(float)
            mx = float(np.nanmax(rates)) if len(rates) > 0 else 0.0
            if mx > 0:
                # Floor of 0.05: "no XS data" = heavily penalized, not annihilated
                df.loc[idx, "S9_ProductionRate"] = np.clip(rates / mx, 0.05, 1.0)
            # else: stays at 0.5 (no data for any pathway)

    df.drop(columns=["_raw_rate"], inplace=True, errors="ignore")

    # V23: Force S9=NaN for non-activation hypothesis classes
    if "HypothesisClass" in df.columns:
        _non_activation = df["HypothesisClass"].isin([
            "background", "metastable", "decay_chain", "escape", "summing",
        ])
        df.loc[_non_activation, "S9_ProductionRate"] = float('nan')

    # -- S10: Metastable feeding evidence --
    # Uses nuclear_data_unified to check if the isotope has a known metastable parent
    # (IT decay) that could be feeding it.  Optionally checks whether that
    # parent was actually detected in the traceable_meta bin.
    meta_bin = solver_cfg._meta_bin_isotopes if hasattr(solver_cfg, "_meta_bin_isotopes") else set()
    # V23: also build meta_bin from HypothesisClass column if available
    if "HypothesisClass" in df.columns:
        _meta_from_col = set(df.loc[df["HypothesisClass"] == "metastable", "Isotope"].astype(str))
        meta_bin = meta_bin | _meta_from_col

    s10s = []
    for _, row in df.iterrows():
        iso = str(row.get("Isotope", "")).strip()
        is_meta_iso = iso.endswith("m")
        _raw_hc = row.get("HypothesisClass", "")
        _hyp_class = getattr(_raw_hc, "value", str(_raw_hc)).strip()

        # -- S_matrix: sample-matrix plausibility (element expected in this sample type?) --
        # V23: branch on HypothesisClass
        if _hyp_class == "background":
            # Background isotopes are always plausible in any matrix
            S_matrix = 0.90
        elif _hyp_class == "decay_chain":
            # Decay chain daughters — cautious positive
            S_matrix = 0.70
        elif use_s_matrix:
            # ACTIVATED, METASTABLE, UNKNOWN — existing logic
            elt, _, _ = parse_isotope(iso)
            S_daughter = score_element(elt or "", matrix_prior) if elt else DEFAULT_PRIOR
            parent_iso = str(row.get("ParentIsotope", "")).strip()
            parent_type = str(row.get("ParentType", "")).strip().lower()
            if parent_iso and parent_type == "n,p":
                p_elt, _, _ = parse_isotope(parent_iso)
                S_parent = score_element(p_elt or "", matrix_prior) if p_elt else DEFAULT_PRIOR
                S_matrix = float(np.sqrt(S_daughter * S_parent))
            else:
                S_matrix = S_daughter
        else:
            S_matrix = 0.50  # neutral when no matrix specified
        s_matrix_scores.append(float(np.clip(S_matrix, 0.0, 1.0)))

        # -- S10: Metastable feeding evidence --
        # V23: branch on HypothesisClass
        if _hyp_class == "background":
            s10s.append(float('nan'))  # not relevant for background
            continue

        if _hyp_class == "metastable":
            # THIS isotope IS the metastable — check if ground state detected
            ground_iso = iso.rstrip("m")
            if ground_iso in df["Isotope"].values:
                S10 = 1.0   # ground state detected → strong mutual corroboration
            else:
                S10 = 0.50  # no ground state — standalone detection
            s10s.append(float(np.clip(S10, 0.0, 1.0)))
            continue

        if _hyp_class == "decay_chain":
            s10s.append(0.70)  # cautious positive
            continue

        if is_meta_iso and not _hyp_class:
            # Legacy fallback for rows without HypothesisClass
            s10s.append(float('nan'))
            continue

        if not _HAS_DECAY_LUT:
            s10s.append(float('nan'))
            continue

        # ACTIVATED ground states — existing logic: check for metastable feeder
        meta_parent = get_decay_parent(iso)

        if meta_parent is not None:
            mode = get_decay_mode(meta_parent)
            if mode == "IT":
                # True isomeric transition parent
                if meta_bin and meta_parent in meta_bin:
                    S10 = 1.0   # detected in spectrum → strong corroboration
                elif meta_bin and len(meta_bin) > 0:
                    S10 = 0.70  # LUT says parent exists but wasn't detected
                else:
                    S10 = 0.75  # no meta bin provided → cautious positive
            else:
                # Beta-decay feeder (not IT), less directly relevant
                S10 = 0.60
        else:
            S10 = float('nan')  # no metastable feeder known → no data

        s10s.append(float(np.clip(S10, 0.0, 1.0)))

    df["S10_MetastableFeeding"] = s10s
    df["S_matrix"] = s_matrix_scores

    # -- TotalBRxEff: denominator for S11 signal coverage score --
    # Sum of BR*eff for ALL expected lines (from NNDC, using pipeline's br_cutoff).
    # This is the theoretical maximum detectable signal for each hypothesis.
    total_brxeff_list = []
    for _, row in df.iterrows():
        _expE = as_list(row.get("ExpectedEnergies"))
        _expBR = as_list(row.get("ExpectedBranchingRatios"))
        n_exp = min(len(_expE), len(_expBR)) if _expE and _expBR else 0
        _sum_breff = 0.0
        for j in range(n_exp):
            E_j = float(_expE[j])
            br_j = br_to_frac(float(_expBR[j]))
            eff_j, _ = get_eff(E_j)
            if np.isfinite(br_j) and br_j > 0 and np.isfinite(eff_j) and eff_j > 0:
                _sum_breff += br_j * eff_j
        total_brxeff_list.append(max(_sum_breff, 1e-30))
    df["_TotalBRxEff"] = total_brxeff_list

    # -- Physics factors for M-step weight (not subscores, just inputs) --
    # _rate_factor: production rate normalized to median = 1.0
    # _timing_sens: saturation × decay_survival × counting_capture
    _rate_p50 = float(np.nanmedian(_s7_valid)) if _s7_valid.size > 0 else 1.0
    _rate_p50 = max(_rate_p50, 1e-20)
    df["_rate_factor"] = [
        float(np.clip(r / _rate_p50, 1e-3, 100.0))
        if (np.isfinite(r) and r > 0) else 1.0
        for r in _s7_raw_rates
    ]
    df["_timing_sens"] = timing_sens_list

    return df


# =====================================================================
#  Energy-match quality metrics (computed once, static)
# =====================================================================

def _compute_eq_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each hypothesis, compute energy-match quality metrics from
    DetectedEnergies vs ExpectedEnergies.

    Adds columns:
        _EQ_BestDeltaE   : float  — min |ΔE| across all matched lines (keV)
        _EQ_NMatched      : int    — number of detected lines
        _EQ_ResidualStd   : float  — std of signed ΔE after removing mean offset
                                     (NaN if NMatched < 2)

    These are used by the EQ soft veto in _compute_confidence().
    """
    best_de = np.full(len(df), np.nan)
    n_matched = np.zeros(len(df), dtype=int)
    res_std = np.full(len(df), np.nan)

    for i, (_, row) in enumerate(df.iterrows()):
        detE = as_list(row.get("DetectedEnergies"))
        expE = as_list(row.get("ExpectedEnergies"))

        detE_arr = np.array([float(e) for e in detE], dtype=float) if detE else np.array([])
        expE_arr = np.array([float(e) for e in expE], dtype=float) if expE else np.array([])

        if len(detE_arr) == 0 or len(expE_arr) == 0:
            n_matched[i] = 0
            continue

        # For each detected peak, find nearest expected energy
        signed_deltas = []
        for d in detE_arr:
            diffs = d - expE_arr          # signed: detected - expected
            best_idx = int(np.argmin(np.abs(diffs)))
            signed_deltas.append(float(diffs[best_idx]))

        signed_deltas = np.array(signed_deltas, dtype=float)
        n_matched[i] = len(signed_deltas)
        best_de[i] = float(np.min(np.abs(signed_deltas)))

        if len(signed_deltas) >= 2:
            # Calibration-resilient: remove mean offset, then std
            residuals = signed_deltas - np.mean(signed_deltas)
            res_std[i] = float(np.std(residuals, ddof=0))

    df = df.copy()
    df["_EQ_BestDeltaE"] = best_de
    df["_EQ_NMatched"] = n_matched
    df["_EQ_ResidualStd"] = res_std
    return df


# =====================================================================
#  Dynamic score computation (recomputed each iteration)
# =====================================================================

def _compute_dynamic_scores(
    df: pd.DataFrame,
    edges_df: pd.DataFrame,
    row_metrics: pd.DataFrame,
    spectra_dict: Dict[str, Any],
    get_eff_cached: Any,
    solver_cfg: IterativeSolverConfig,
    delta_e: float,
    config: Any = None,
) -> pd.DataFrame:
    """
    Compute dynamic subscores using current deconvolved counts.

    S2 and S3 are dynamic (recomputed each iteration).

    S1: Activity consistency across lines (chi2red-based).
    S2: BR match score -- updated to check which lines still have c_assigned > 0.
    S3: Activity robustness -- uses deconvolved per-line activities.
    S4: Signal strength (tanh-saturating SNR from deconvolved counts).
    S5: BR*eff correlation (Spearman between c_assigned and BR*eff).
    S8: Cross-spectrum decay consistency (decay-corrected activities).
    S11: Signal coverage -- fraction of total expected BR*eff with counts.
    S12: Assigned count mass -- total counts assigned (solver-only).

    Parameters
    ----------
    df : pd.DataFrame
        Hypothesis DataFrame with RowID column.
    edges_df : pd.DataFrame
        Current edge table with c_assigned, u_assigned, A_line, dA_line.
    row_metrics : pd.DataFrame
        Per-row aggregated metrics (A_row, dA_row, chi2red, etc.).
        Indexed by RowID.
    spectra_dict : dict
        {label: SpectrumObject}
    get_eff_cached : callable
        Cached efficiency function.
    solver_cfg : IterativeSolverConfig
    delta_e : float
        Energy matching tolerance.

    Returns
    -------
    pd.DataFrame with S1, S2, S3, S4, S5, S8, S11, S12 columns updated.
    """
    df = df.copy()
    s1s, s2s, s3s, s4s, s5s, s8s, s11s, s12s = [], [], [], [], [], [], [], []
    _total_assigned_list = []

    # Pre-build per-RowID edge groups for fast lookup
    edge_groups = {}
    if not edges_df.empty and "RowID" in edges_df.columns:
        for rid, g in edges_df.groupby("RowID", sort=False):
            edge_groups[int(rid)] = g

    # Pre-build per-isotope multi-spectrum activity map for S8
    # {isotope: [(spectrum, A_row, dA_row, decay_time_s, live_time_s), ...]}
    # Fix B: deduplicate — multiple hypotheses (e.g. n,g vs n,p pathways) for
    # the same (isotope, spectrum) pair cause duplicates.  Keep only the
    # highest-confidence pathway per (isotope, spectrum).
    iso_spec_acts = {}
    irr_stop_dt = parse_dt(getattr(config, "irr_stop", None)) if config else None
    if solver_cfg.weights.get("S8", 0) > 0 and irr_stop_dt is not None:
        _iso_spec_raw = {}  # {iso: {spec_label: (spec, A, dA, Td, Tc, conf)}}
        _s8_isos = df["Isotope"].astype(str).str.strip().values
        _s8_specs = df["Spectrum"].astype(str).str.strip().values if "Spectrum" in df.columns else np.full(len(df), "")
        _s8_rids = df["RowID"].astype(int).values
        _s8_confs = df["Confidence"].astype(float).values if "Confidence" in df.columns else np.zeros(len(df))
        for _s8_idx in range(len(df)):
            iso = str(_s8_isos[_s8_idx])
            spec_label = str(_s8_specs[_s8_idx])
            int_rid = int(_s8_rids[_s8_idx])
            conf = float(_s8_confs[_s8_idx])
            if int_rid in row_metrics.index:
                A_r = float(row_metrics.loc[int_rid, "A_row"])
                dA_r = float(row_metrics.loc[int_rid, "dA_row"])
                if np.isfinite(A_r) and A_r > 0:
                    spec_obj = spectra_dict.get(spec_label)
                    s_start = parse_dt(getattr(spec_obj, "start_time", None)) if spec_obj else None
                    Td = max((s_start - irr_stop_dt).total_seconds(), 0.0) if s_start else 0.0
                    Tc = float(getattr(spec_obj, "livetime", 0.0) or 0.0)
                    if iso not in _iso_spec_raw:
                        _iso_spec_raw[iso] = {}
                    # Keep highest-confidence pathway per (isotope, spectrum)
                    if spec_label not in _iso_spec_raw[iso] or conf > _iso_spec_raw[iso][spec_label][5]:
                        _iso_spec_raw[iso][spec_label] = (spec_label, A_r, dA_r, Td, Tc, conf)
        # Flatten to final structure: {iso: [(spec, A, dA, Td, Tc), ...]}
        for iso, spec_map in _iso_spec_raw.items():
            iso_spec_acts[iso] = [(s, a, da, td, tc) for s, a, da, td, tc, _c in spec_map.values()]

    # S4 SNR scale (fixed; adaptive removed in V18 consolidation)
    _s4_eff_scale = solver_cfg.s4_tanh_scale

    for _, row in df.iterrows():
        rid = int(row.get("RowID", -1))
        iso = str(row.get("Isotope", "")).strip()
        parent_type = str(row.get("ParentType", "")).strip().lower()
        is_meta = iso.endswith("m") or (parent_type == "metastable")

        # Get this row's edges
        edges_g = edge_groups.get(rid, pd.DataFrame())

        # -- S1: Activity consistency from deconvolved counts --
        # Uses chi2red from row_metrics. Much gentler than old per-line
        # Gaussian which collapsed to ~0 for moderate scatter.
        if edges_g.empty or "A_line" not in edges_g.columns:
            S1 = 0.0
        else:
            A_vals = edges_g["A_line"].values.astype(float)
            vmask = np.isfinite(A_vals) & (A_vals > 0)
            n_valid = int(vmask.sum())

            if n_valid == 0:
                S1 = 0.0
            elif n_valid == 1:
                # SNR-modulated single-peak fallback: high-SNR single
                # measurements are still informative evidence.
                _s1_snr = 0.0
                if "c_assigned" in edges_g.columns and "u_assigned" in edges_g.columns:
                    _c1 = edges_g["c_assigned"].values.astype(float)
                    _u1 = edges_g["u_assigned"].values.astype(float)
                    _v1 = np.isfinite(_c1) & np.isfinite(_u1) & (_u1 > 0)
                    if _v1.any():
                        _s1_snr = float(np.abs(_c1[_v1][0]) / _u1[_v1][0])
                S1 = float(np.clip(
                    solver_cfg.s1_single_peak
                    + (0.85 - solver_cfg.s1_single_peak) * min(1.0, _s1_snr / 30.0),
                    solver_cfg.s1_single_peak, 0.85
                ))
            else:
                chi2r = np.nan
                if rid in row_metrics.index:
                    chi2r = float(row_metrics.loc[rid, "Chi2Red"])
                if not np.isfinite(chi2r) or chi2r < 0:
                    chi2r = 10.0

                S1 = float(np.exp(-0.5 * max(chi2r - 1.0, 0.0)))

                if "c_assigned" in edges_g.columns:
                    c_arr = edges_g["c_assigned"].values.astype(float)
                    max_c = float(np.nanmax(c_arr)) if len(c_arr) > 0 else 0.0
                else:
                    max_c = float(np.nanmax(A_vals[vmask]))
                if max_c < 20.0:
                    discount = float(np.clip(max_c / 20.0, 0.1, 1.0))
                    S1 = S1 * discount

        # -- S4: Statistical strength (Poisson counting + SNR) --
        # Primary (70%): logistic sigmoid on log10(max deconvolved counts)
        # Secondary (30%): SNR term
        if edges_g.empty or "c_assigned" not in edges_g.columns:
            S4 = 0.0
        else:
            c_arr = edges_g["c_assigned"].values.astype(float)
            u_arr = edges_g["u_assigned"].values.astype(float)
            valid = np.isfinite(c_arr) & np.isfinite(u_arr) & (u_arr > 0)
            if valid.any():
                c_valid = np.abs(c_arr[valid])
                N_best = float(np.max(c_valid))

                # Poisson term: logistic on log10(counts)
                _log_ratio = np.log10(max(N_best, 1.0)) - np.log10(
                    solver_cfg.s4_count_midpoint)
                poisson_term = float(1.0 / (1.0 + np.exp(
                    -solver_cfg.s4_steepness * _log_ratio)))

                # SNR term (secondary)
                snr_arr = c_valid / u_arr[valid]
                avg_snr = float(np.median(snr_arr))
                snr_term = float(np.tanh(avg_snr / _s4_eff_scale))

                S4 = float(np.clip(
                    0.7 * poisson_term + 0.3 * snr_term, 0.0, 1.0))
            else:
                S4 = 0.0

        # -- S5: BR*eff correlation from deconvolved counts --
        if _spearmanr is None:
            S5 = solver_cfg.s5_default  # scipy missing → neutral
        elif edges_g.empty or len(edges_g) < 2:
            S5 = solver_cfg.s5_single_line  # insufficient data for correlation
        else:
            c_vals = edges_g["c_assigned"].values.astype(float)
            br_vals = edges_g["BRfrac"].values.astype(float)
            eff_vals = edges_g["eff"].values.astype(float) if "eff" in edges_g.columns else np.ones(len(edges_g))

            br_eff = br_vals * eff_vals
            valid = (np.isfinite(c_vals) & np.isfinite(br_eff)
                     & (br_eff > 0) & (c_vals > 0))

            if valid.sum() < 2:
                S5 = solver_cfg.s5_default
            else:
                try:
                    rho, _ = _spearmanr(c_vals[valid], br_eff[valid])
                    if not np.isfinite(rho):
                        rho = 0.0
                    S5 = float(np.clip(0.5 * (rho + 1.0), 0.0, 1.0))
                except Exception:
                    S5 = solver_cfg.s5_default

        # -- S8: Cross-spectrum decay consistency --
        # Decay-correct activities to irradiation stop, then check agreement.
        if solver_cfg.weights.get("S8", 0) <= 0:
            S8 = solver_cfg.s8_fallback
        else:
            spec_data = iso_spec_acts.get(iso, [])
            if len(spec_data) < solver_cfg.s8_min_spectra:
                S8 = solver_cfg.s8_fallback
            else:
                half_life = as_float(row.get("HalfLife"), np.nan)
                if not np.isfinite(half_life) or half_life <= 0:
                    S8 = solver_cfg.s8_fallback
                else:
                    lam = np.log(2.0) / half_life
                    A0_vals, dA0_vals = [], []
                    for _, A_m, dA_m, Td, Tc in spec_data:
                        exponent = lam * Td
                        if exponent > 27.6:  # exp(27.6) ~ 1e12
                            continue  # too many half-lives, skip
                        corr = np.exp(exponent)
                        # Fix A: counting-window correction.
                        # A_m is the average activity over [Td, Td+Tc], not
                        # instantaneous at Td.  Correct so A0 = activity at
                        # irradiation stop (t=0).  Only matters when
                        # lambda*Tc is non-negligible (short-lived isotopes
                        # in long counting windows).
                        lam_Tc = lam * Tc
                        if lam_Tc > 0.01 and Tc > 0:
                            counting_corr = lam_Tc / (1.0 - np.exp(-lam_Tc))
                        else:
                            counting_corr = 1.0
                        A0_vals.append(A_m * corr * counting_corr)
                        dA0_vals.append(
                            dA_m * corr * counting_corr
                            if np.isfinite(dA_m) and dA_m > 0
                            else A_m * corr * counting_corr * 0.2
                        )

                    if len(A0_vals) < 2:
                        S8 = solver_cfg.s8_fallback
                    else:
                        A0 = np.array(A0_vals)
                        dA0 = np.clip(np.array(dA0_vals), 1e-30, None)
                        w8 = 1.0 / dA0 ** 2
                        wsum = np.sum(w8)
                        if wsum > 0:
                            A0_bar = np.sum(w8 * A0) / wsum
                            chi2 = np.sum(w8 * (A0 - A0_bar) ** 2)
                            chi2red = chi2 / max(len(A0) - 1, 1)
                            S8 = float(np.exp(-0.5 * max(chi2red - 1.0, 0.0)))
                        else:
                            S8 = solver_cfg.s8_fallback
                        # Fix C: 2-spectrum floor.  With only 2 spectra
                        # chi2 has 1 DOF — overly sensitive to systematic
                        # offsets.  Apply a floor so borderline cases aren't
                        # killed.
                        if len(A0) == 2:
                            S8 = max(S8, solver_cfg.s8_two_spectrum_floor)

        # -- S2 (dynamic): BR match updated with deconvolved counts --
        # Lines starved by EM (c_assigned ~ 0) no longer count as matched.
        # EMA smoothing prevents sudden collapses.
        S2_prev = float(row.get("S2_BRMatch", 0.0))
        if edges_g.empty:
            S2 = S2_prev  # fall back to previous value
        else:
            expE_s2 = as_list(row.get("ExpectedEnergies"))
            expBR_s2 = as_list(row.get("ExpectedBranchingRatios"))
            expE_arr_s2 = np.array([float(e) for e in expE_s2], dtype=float) if expE_s2 else np.array([])
            expW_arr_s2 = np.array([br_to_frac(float(b)) for b in expBR_s2], dtype=float) if expBR_s2 else np.array([])
            total_br_s2 = float(np.sum(expW_arr_s2)) if len(expW_arr_s2) > 0 else 0.0

            if total_br_s2 > 0 and "c_assigned" in edges_g.columns:
                c_vals_s2 = edges_g["c_assigned"].values.astype(float)
                detE_s2 = edges_g["DetE"].values.astype(float)
                alive_s2 = np.isfinite(c_vals_s2) & (c_vals_s2 > 1.0)
                _n_edge_matched = 0
                if alive_s2.any():
                    alive_E = detE_s2[alive_s2]
                    q_edge = edges_g["MatchQuality"].values.astype(float) if "MatchQuality" in edges_g.columns else np.ones(len(edges_g))
                    alive_q = q_edge[alive_s2]
                    s2_tol_d = max(delta_e, 8.0)
                    _s2_sigma_d = max(solver_cfg.delta_e, 4.0) / 2.0
                    matched_br_s2 = 0.0
                    for eE, eW in zip(expE_arr_s2, expW_arr_s2):
                        if eW <= 0:
                            continue
                        dists = np.abs(alive_E - eE)
                        best_idx = int(np.argmin(dists))
                        dist_best_d = float(dists[best_idx])
                        if dist_best_d <= s2_tol_d:
                            q = float(alive_q[best_idx]) if best_idx < len(alive_q) else 1.0
                            # dE-graded credit: closer match → higher score
                            dE_quality_d = math.exp(-0.5 * (dist_best_d / _s2_sigma_d) ** 2)
                            matched_br_s2 += eW * q * dE_quality_d
                    S2 = float(np.clip(matched_br_s2 / total_br_s2, 0.0, 1.0))
                else:
                    # No counts assigned yet, but edges exist → use edge
                    # existence as evidence of line match (preserves static S2).
                    edge_mq_s2 = (edges_g["MatchQuality"].values.astype(float)
                                  if "MatchQuality" in edges_g.columns
                                  else np.ones(len(edges_g)))
                    all_detE_s2 = edges_g["DetE"].values.astype(float)
                    matched_br_s2 = 0.0
                    _n_edge_matched = 0
                    for eE, eW in zip(expE_arr_s2, expW_arr_s2):
                        if eW <= 0:
                            continue
                        dists = np.abs(all_detE_s2 - eE)
                        best_idx = int(np.argmin(dists))
                        dist_best_d = float(dists[best_idx])
                        if dist_best_d <= max(delta_e, 8.0):
                            q = float(edge_mq_s2[best_idx])
                            _s2_sigma_fb = max(solver_cfg.delta_e, 4.0) / 2.0
                            dE_q = math.exp(-0.5 * (dist_best_d / _s2_sigma_fb) ** 2)
                            matched_br_s2 += eW * q * dE_q
                            _n_edge_matched += 1
                    S2 = float(np.clip(matched_br_s2 / total_br_s2, 0.0, 1.0))
                # Single-line cap
                n_alive = int(max(alive_s2.sum(), _n_edge_matched if not alive_s2.any() else 0))
                n_exp_s2 = len(expE_arr_s2)
                if n_alive <= 1 and n_exp_s2 <= 1:
                    _max_br_s2 = float(np.nanmax(expW_arr_s2)) if len(expW_arr_s2) > 0 else 0.0
                    if _max_br_s2 < 0.50:
                        if _max_br_s2 >= 0.20:
                            S2 *= 0.85 + (_max_br_s2 - 0.20) / 0.30 * 0.15
                        else:
                            S2 *= solver_cfg.s2_single_line_cap
            else:
                S2 = 0.0

        # EMA smoothing: blend new S2 with previous to prevent sudden collapses.
        # alpha=0.7 → new value has 70% influence, old 30%.  A genuine decline
        # still shows up within 2-3 iterations, but a single-iteration flicker
        # (from transient EM count redistribution) is dampened.
        if S2_prev > 0:
            S2 = 0.7 * S2 + 0.3 * S2_prev

        # -- S3 (dynamic): activity robustness from deconvolved activities --
        if edges_g.empty or "A_line" not in edges_g.columns:
            S3 = float(row.get("S3_ActivityRobustness", 0.0))
        else:
            acts_s3d = edges_g["A_line"].values.astype(float)
            vmask_s3d = np.isfinite(acts_s3d) & (acts_s3d > 0)
            n_valid_s3 = int(vmask_s3d.sum())
            if n_valid_s3 == 0:
                S3 = 0.0
            elif n_valid_s3 == 1:
                S3 = solver_cfg.s3_single_line
            else:
                _a3 = acts_s3d[vmask_s3d].copy()
                prev_d3 = np.inf
                for _ in range(min(10, len(_a3) - 1)):
                    if _a3.size <= 1:
                        break
                    m3 = np.nanmean(_a3)
                    rd3 = np.abs(_a3 - m3) / max(m3, 1e-30)
                    md3 = float(np.nanmean(rd3))
                    if abs(prev_d3 - md3) < 0.001:
                        break
                    prev_d3 = md3
                    _a3 = np.delete(_a3, int(np.argmax(rd3)))
                fd3 = float(np.nanmean(np.abs(_a3 - np.nanmean(_a3)) / max(np.nanmean(_a3), 1e-30))) if _a3.size > 0 else 1.0
                S3 = float(np.clip(np.exp(-4.0 * fd3), 0.0, 1.0))

        # -- S11: Signal coverage (dynamic) --
        total_brxeff = float(row.get("_TotalBRxEff", 1e-30))
        if edges_g.empty or "c_assigned" not in edges_g.columns:
            S11 = 0.0
        else:
            c_s11 = edges_g["c_assigned"].values.astype(float)
            br_s11 = edges_g["BRfrac"].values.astype(float)
            eff_s11 = edges_g["eff"].values.astype(float) if "eff" in edges_g.columns else np.ones(len(edges_g))
            alive_s11 = np.isfinite(c_s11) & (c_s11 > 1.0)
            if alive_s11.any():
                S11 = float(np.clip(np.sum(br_s11[alive_s11] * eff_s11[alive_s11]) / total_brxeff, 0.0, 1.0))
            else:
                S11 = 0.0

        # -- S12: Assigned count mass (dynamic, solver-only) --
        if edges_g.empty or "c_assigned" not in edges_g.columns:
            S12 = 0.0
            total_assigned = 0.0
        else:
            total_assigned = float(np.sum(np.clip(edges_g["c_assigned"].values.astype(float), 0.0, None)))
            S12 = float(1.0 - np.exp(-total_assigned / 500.0))

        s1s.append(float(np.clip(S1, 0.0, 1.0)))
        s2s.append(float(np.clip(S2, 0.0, 1.0)))
        s3s.append(float(np.clip(S3, 0.0, 1.0)))
        s4s.append(float(np.clip(S4, 0.0, 1.0)))
        s5s.append(float(np.clip(S5, 0.0, 1.0)))
        s8s.append(float(np.clip(S8, 0.0, 1.0)))
        s11s.append(float(np.clip(S11, 0.0, 1.0)))
        s12s.append(float(np.clip(S12, 0.0, 1.0)))
        _total_assigned_list.append(total_assigned)

    df["S1_ActivityConsistency"] = s1s
    df["S2_BRMatch"] = s2s
    df["S3_ActivityRobustness"] = s3s
    df["S4_SignalStrength"] = s4s
    df["S5_BRepsilonCorrelation"] = s5s
    df["S8_DecayConsistency"] = s8s
    df["S11_SignalCoverage"] = s11s
    df["S12_AssignedCountMass"] = s12s
    df["_TotalAssigned"] = _total_assigned_list

    # -- S_deconv: Count competition outcome --
    # Measures how much of the contested-peak pie each hypothesis is winning.
    # Hypotheses that are getting starved of counts (low frac_peak) get low
    # S_deconv, which feeds back into Confidence, amplifying the starvation.
    # This is the key mechanism for creating natural bimodal separation.
    #
    # V20: For duplicate pathways (same isotope, same peak), use the POOLED
    # frac_peak (sum across all pathway edges) so the isotope's total share
    # is evaluated, not each pathway's individual split.
    s_deconv_vals = []
    deconv_k = 5.0  # saturation constant: frac_peak=0.14 → S_deconv=0.5

    # Pre-build isotope-level pooled frac_peak per peak
    _iso_peak_frac = {}  # {(isotope, peakID): total_frac}
    if not edges_df.empty and "frac_peak" in edges_df.columns and "Isotope" in edges_df.columns:
        _ipf_df = edges_df[edges_df["Isotope"].astype(str).str.strip() != "__BG__"].copy()
        _ipf_df = _ipf_df[np.isfinite(_ipf_df["frac_peak"].astype(float))]
        _ipf_df["_iso_stripped"] = _ipf_df["Isotope"].astype(str).str.strip()
        _ipf_valid = _ipf_df[_ipf_df["_iso_stripped"] != ""]
        if not _ipf_valid.empty:
            _ipf_sums = _ipf_valid.groupby(["_iso_stripped", "PeakID"])["frac_peak"].sum()
            _iso_peak_frac = {(iso, pid): frac for (iso, pid), frac in _ipf_sums.items()}

    for _, row in df.iterrows():
        rid = int(row.get("RowID", -1))
        iso = str(row.get("Isotope", "")).strip()
        edges_g = edge_groups.get(rid, pd.DataFrame())

        if edges_g.empty or "frac_peak" not in edges_g.columns:
            s_deconv_vals.append(0.0)
            continue

        # Use pooled frac_peak per (isotope, peak) instead of per-edge values
        pooled_fracs = []
        for _, eg_row in edges_g.iterrows():
            _pid = eg_row.get("PeakID")
            key = (iso, _pid)
            pf = _iso_peak_frac.get(key, float(eg_row.get("frac_peak", 0.0)))
            pooled_fracs.append(pf)

        fracs = np.array(pooled_fracs, dtype=float)
        valid = np.isfinite(fracs) & (fracs >= 0)

        if not valid.any():
            s_deconv_vals.append(0.0)
            continue

        # Average frac_peak across all edges for this hypothesis
        avg_frac = float(np.mean(fracs[valid]))

        # Saturating transform: 0% → 0, ~14% → 0.5, ~50% → 0.92, 100% → 0.99
        S_dc = float(1.0 - np.exp(-deconv_k * avg_frac))
        s_deconv_vals.append(float(np.clip(S_dc, 0.0, 1.0)))

    df["S_deconv_CountCompetition"] = s_deconv_vals

    return df


def _map_score_columns(df: pd.DataFrame, solver_cfg: IterativeSolverConfig,
                       iteration: int, max_iters: int
                       ) -> Tuple[Dict[str, str], Dict[str, float], Dict[str, float]]:
    """Return (score_cols, annealed_weights, nan_defaults) for all S1-S12 + derived scores."""
    w = solver_cfg.annealed_weights(iteration, max_iters)

    score_cols = {
        "S1": "S1_ActivityConsistency",
        "S2": "S2_BRMatch",
        "S3": "S3_ActivityRobustness",
        "S4": "S4_SignalStrength",
        "S5": "S5_BRepsilonCorrelation",
        "S6": "S6_TimingPlausibility",
        "S7": "S7_ParentPlausibility",
        "S8": "S8_DecayConsistency",
        "S9": "S9_ProductionRate",
        "S10": "S10_MetastableFeeding",
        "S11": "S11_SignalCoverage",
        "S12": "S12_AssignedCountMass",
        "S_deconv": "S_deconv_CountCompetition",
        "S_matrix": "S_matrix",
    }

    nan_defaults = {
        "S1": 0.10,       # match s1_single_peak (no consistency evidence)
        "S2": 0.0,        # no BR match = worst case
        "S3": 0.3,        # mediocre robustness assumed
        "S4": 0.0,        # no signal = worst case
        "S5": 0.75,       # can't compute BR-epsilon for single-line
        "S6": 0.5,        # neutral — don't reward unknown timing
        "S7": 0.5,        # neutral (ownership scaling reduces anyway)
        "S8": 0.5,        # neutral — can't compute with <2 spectra
        "S9": 0.2,        # no production evidence is bad
        "S10": 0.5,       # neutral — not all have metastable parents
        "S11": 0.0,       # no coverage = worst case
        "S12": 0.0,       # no counts = worst case
        "S_deconv": 0.0,  # no competition data = worst case
        "S_matrix": 0.5,  # neutral prior
    }

    return score_cols, w, nan_defaults


def _compute_ownership_factor(df: pd.DataFrame) -> np.ndarray:
    """S7 ownership scaling: S7 shouldn't carry weight without spectral evidence."""
    ownership = np.ones(len(df), float)
    if "_TotalAssigned" in df.columns:
        _ta = df["_TotalAssigned"].values.astype(float)
        _ta = np.where(np.isfinite(_ta), _ta, 0.0)
        ownership = np.clip(_ta / 50.0, 0.0, 1.0)
    return ownership


def _compose_weighted_scores(df: pd.DataFrame, score_cols: Dict[str, str],
                             weights: Dict[str, float],
                             nan_defaults: Dict[str, float],
                             ownership: np.ndarray) -> np.ndarray:
    """Weighted sum of all score columns into a composite confidence array, clipped to [0, 1].

    V23: Class-specific active score sets.
    Each hypothesis class defines WHICH scores participate.
    Scores not in the active set are treated as NaN (skipped).
    The weighted sum renormalizes over active, defined scores only.
    """
    n = len(df)
    conf = np.zeros(n, float)
    total_weight = np.zeros(n, float)

    # Build per-row active score sets from HypothesisClass column
    if "HypothesisClass" in df.columns:
        _hc_vals = df["HypothesisClass"].apply(
            lambda x: getattr(x, "value", str(x)).strip().lower()
        ).values
    else:
        _hc_vals = np.array(["activated_ng"] * n)

    # Pre-compute per-row active masks for each score key
    for key, col in score_cols.items():
        weight = weights.get(key, 0.0)
        if weight > 0 and col in df.columns:
            vals = df[col].values.astype(float).copy()

            # V23: mask out scores not active for this hypothesis class
            active_mask = np.array([
                key in CLASS_ACTIVE_SCORES.get(hc, _DEFAULT_ACTIVE)
                for hc in _hc_vals
            ])
            # Force non-active scores to NaN
            vals[~active_mask] = np.nan

            is_defined = np.isfinite(vals)

            # Ownership scaling for S7
            if key == "S7":
                vals[is_defined] = vals[is_defined] * ownership[is_defined]

            conf += np.where(is_defined, weight * vals, 0.0)
            total_weight += np.where(is_defined, weight, 0.0)

    # Renormalize: divide by actual weight sum per row
    safe_total = np.where(total_weight > 0, total_weight, 1.0)
    conf = conf / safe_total
    # Zero confidence if no scores were defined at all
    conf = np.where(total_weight > 0, conf, 0.0)

    return np.clip(conf, 0.0, 1.0)


def _apply_vetoes(df: pd.DataFrame, conf: np.ndarray,
                  solver_cfg: IterativeSolverConfig,
                  iteration: int) -> np.ndarray:
    """Apply worst-of penalty logic across all veto conditions, return penalized confidence."""
    # Each veto computes a per-isotope penalty in [_veto_val, 1.0].
    # We take the WORST (minimum) penalty across all vetoes and apply
    # it once.  This avoids correlated vetoes stacking multiplicatively
    # (x0.05 x 0.05 = x0.0025) which has no physical meaning.
    _veto_val = solver_cfg.soft_veto_penalty if solver_cfg.soft_vetoes else 0.0
    n = len(df)
    worst_penalty = np.ones(n, dtype=float)  # 1.0 = no penalty

    # 1. S6 == 0: timing is physically impossible
    if "S6_TimingPlausibility" in df.columns:
        s6_zero = df["S6_TimingPlausibility"].values == 0.0
        worst_penalty = np.where(s6_zero, np.minimum(worst_penalty, _veto_val), worst_penalty)

    # 2. Physics-impossible elements (noble gases)
    if "Isotope" in df.columns:
        elements = df["Isotope"].apply(lambda iso: parse_isotope(str(iso))[0])
        phys_impossible = elements.apply(is_physics_impossible).values
        worst_penalty = np.where(phys_impossible, np.minimum(worst_penalty, _veto_val), worst_penalty)

    # 3. S2 < threshold: poor branching ratio match
    #    V23: scale threshold for multi-line isotopes (many expected lines
    #    means each line contributes less BR fraction — low S2 is expected)
    if "S2_BRMatch" in df.columns:
        s2_vals = df["S2_BRMatch"].values.astype(float)
        s2_safe = np.where(np.isfinite(s2_vals), s2_vals, 1.0)
        _s2_base_thresh = solver_cfg.s2_hard_veto_floor  # 0.05
        if "TotalExpLines" in df.columns:
            _n_exp = df["TotalExpLines"].values.astype(float)
            _n_exp = np.where(np.isfinite(_n_exp) & (_n_exp >= 1), _n_exp, 1.0)
            _s2_thresh = np.where(_n_exp >= 3,
                                  _s2_base_thresh / np.sqrt(_n_exp),
                                  _s2_base_thresh)
        else:
            _s2_thresh = _s2_base_thresh
        s2_low = s2_safe < _s2_thresh
        worst_penalty = np.where(s2_low, np.minimum(worst_penalty, _veto_val), worst_penalty)

    # 4. S8 < 0.02: cross-spectrum decay inconsistency
    #    V23: DISABLED — S8 weight is zero (dead score), veto contradicts that decision
    # if "S8_DecayConsistency" in df.columns:
    #     s8_vals = df["S8_DecayConsistency"].values.astype(float)
    #     s8_dead = np.where(np.isfinite(s8_vals), s8_vals, 1.0) < 0.02
    #     worst_penalty = np.where(s8_dead, np.minimum(worst_penalty, _veto_val), worst_penalty)

    # 5. S11 signal coverage: graduated ramp
    s11_floor = getattr(solver_cfg, "s11_veto_floor", 0.10)
    s11_hard = getattr(solver_cfg, "s11_hard_veto_floor", 0.05)
    if s11_floor > 0 and "S11_SignalCoverage" in df.columns:
        s11_vals = df["S11_SignalCoverage"].values.astype(float)
        s11_vals = np.where(np.isfinite(s11_vals), s11_vals, 1.0)

        s11_penalty = np.ones(n, dtype=float)
        hard_veto = s11_vals < s11_hard
        in_range = (s11_vals >= s11_hard) & (s11_vals < s11_floor)
        grad = _veto_val + (1.0 - _veto_val) * (s11_vals - s11_hard) / max(s11_floor - s11_hard, 1e-9)
        s11_penalty = np.where(hard_veto, _veto_val, s11_penalty)
        s11_penalty = np.where(in_range, grad, s11_penalty)
        worst_penalty = np.minimum(worst_penalty, s11_penalty)

    # 6. Low total counts (after grace period)
    #    V23: exempt activated_ng/activated_np — their zero counts come from
    #    EM competition with metastables, not bad physics. Only veto classes
    #    where low counts genuinely indicate a false hypothesis.
    _lc_thresh = getattr(solver_cfg, "low_count_veto_thresh", 10.0)
    _lc_grace = solver_cfg.prune_grace_iters
    if _lc_thresh > 0 and iteration >= _lc_grace and "_TotalAssigned" in df.columns:
        _ta = df["_TotalAssigned"].values.astype(float)
        _lc_mask = np.isfinite(_ta) & (_ta < _lc_thresh)
        # Exempt activated isotopes from low-count veto
        if "HypothesisClass" in df.columns:
            _hc = df["HypothesisClass"].apply(
                lambda x: getattr(x, "value", str(x)).strip().lower()
            ).values
            _activated = np.isin(_hc, ["activated_ng", "activated_np"])
            _lc_mask = _lc_mask & ~_activated
        worst_penalty = np.where(_lc_mask, np.minimum(worst_penalty, _veto_val), worst_penalty)

    # 7. Energy-match quality: graduated ramp
    if getattr(solver_cfg, "eq_enabled", True) and "_EQ_BestDeltaE" in df.columns:
        eq_best = df["_EQ_BestDeltaE"].values.astype(float)
        eq_nm = df["_EQ_NMatched"].values.astype(int)
        eq_std = df["_EQ_ResidualStd"].values.astype(float)

        eq_s_soft = getattr(solver_cfg, "eq_single_soft", 5.0)
        eq_s_hard = getattr(solver_cfg, "eq_single_hard", 10.0)
        eq_m_soft = getattr(solver_cfg, "eq_multi_soft", 3.0)
        eq_m_hard = getattr(solver_cfg, "eq_multi_hard", 8.0)

        eq_penalty = np.ones(n, dtype=float)
        for i in range(n):
            if eq_nm[i] >= 2 and np.isfinite(eq_std[i]):
                val = eq_std[i]
                if val >= eq_m_hard:
                    eq_penalty[i] = _veto_val
                elif val > eq_m_soft:
                    eq_penalty[i] = _veto_val + (1.0 - _veto_val) * (eq_m_hard - val) / max(eq_m_hard - eq_m_soft, 1e-9)
            elif eq_nm[i] >= 1 and np.isfinite(eq_best[i]):
                val = eq_best[i]
                if val >= eq_s_hard:
                    eq_penalty[i] = _veto_val
                elif val > eq_s_soft:
                    eq_penalty[i] = _veto_val + (1.0 - _veto_val) * (eq_s_hard - val) / max(eq_s_hard - eq_s_soft, 1e-9)
        worst_penalty = np.minimum(worst_penalty, eq_penalty)

    # Apply the single worst penalty
    if solver_cfg.soft_vetoes:
        conf = conf * worst_penalty
    else:
        conf = np.where(worst_penalty <= _veto_val, 0.0, conf * worst_penalty)

    return conf


def _compute_confidence(
    df: pd.DataFrame,
    solver_cfg: IterativeSolverConfig,
    iteration: int = 0,
    max_iters: int = 15,
) -> pd.DataFrame:
    """
    Compute composite Confidence from S1..S12, S_deconv, S_matrix.

    Orchestrates score mapping, ownership scaling, weighted composition,
    and veto application.  See sub-functions for details.
    """
    df = df.copy()

    # 1. Map score columns and get annealed weights + NaN defaults
    score_cols, weights, nan_defaults = _map_score_columns(
        df, solver_cfg, iteration, max_iters
    )

    # 2. Ownership scaling for S7 (physics prior needs spectral evidence)
    ownership = _compute_ownership_factor(df)

    # 3. Weighted sum of all scores into composite confidence
    conf = _compose_weighted_scores(
        df, score_cols, weights, nan_defaults, ownership
    )

    # 4. Apply veto penalties
    conf = _apply_vetoes(df, conf, solver_cfg, iteration)

    df["Confidence"] = conf
    return df


# =====================================================================
#  Valley detection
# =====================================================================

def _detect_valley_gmm(
    confidences: np.ndarray,
    min_samples: int = 30,
) -> Optional[float]:
    """
    Find bimodal valley using a 2-component Gaussian Mixture Model.

    Returns the intersection point between the two Gaussians,
    or None if detection fails.
    """
    if _GaussianMixture is None:
        logger.debug("sklearn not available; GMM valley detection skipped.")
        return None

    vals = confidences[np.isfinite(confidences)]
    if len(vals) < min_samples:
        return None

    try:
        gmm = _GaussianMixture(n_components=2, random_state=42, max_iter=200)
        gmm.fit(vals.reshape(-1, 1))

        means = gmm.means_.flatten()
        stds = np.sqrt(gmm.covariances_.flatten())
        weights = gmm.weights_.flatten()

        # Order by mean: component 0 = low, component 1 = high
        order = np.argsort(means)
        mu0, mu1 = means[order]
        s0, s1 = stds[order]
        w0, w1 = weights[order]

        # Separation check: means should be apart
        if abs(mu1 - mu0) < 0.05:
            logger.debug("GMM: means too close (%.3f, %.3f); no valley.", mu0, mu1)
            return None

        # Weight check: both components need meaningful membership.
        # A tiny component means one cluster + outliers, not bimodal.
        if min(w0, w1) < 0.15:
            logger.debug(
                "GMM: unbalanced weights (%.3f, %.3f); not truly bimodal.", w0, w1
            )
            return None

        # Find intersection between the two Gaussian PDFs
        # Search in the range [mu0, mu1]
        x_grid = np.linspace(mu0, mu1, 500)
        pdf0 = w0 * np.exp(-0.5 * ((x_grid - mu0) / max(s0, 1e-6)) ** 2) / max(s0, 1e-6)
        pdf1 = w1 * np.exp(-0.5 * ((x_grid - mu1) / max(s1, 1e-6)) ** 2) / max(s1, 1e-6)

        diff = pdf0 - pdf1
        sign_changes = np.where(np.diff(np.sign(diff)))[0]

        if len(sign_changes) == 0:
            # No crossing found -- components don't meaningfully overlap
            logger.debug("GMM: no PDF crossing between means; no valley.")
            return None
        else:
            # Use the first crossing point
            idx = sign_changes[0]
            valley = float(x_grid[idx])

        # Sanity: valley should be between the means
        valley = float(np.clip(valley, mu0 + 0.01, mu1 - 0.01))

        logger.info(
            "GMM valley: %.3f (means=%.3f, %.3f; stds=%.3f, %.3f; wts=%.3f, %.3f)",
            valley, mu0, mu1, s0, s1, w0, w1,
        )
        return valley

    except Exception as exc:
        logger.debug("GMM valley detection failed: %s", exc)
        return None


def _detect_valley_kde(
    confidences: np.ndarray,
    min_samples: int = 30,
    bandwidth: str = "scott",
    n_grid: int = 200,
) -> Optional[float]:
    """
    Find bimodal valley using KDE density estimation + local minimum search.

    Returns the deepest local minimum in the density between modes,
    or None if detection fails.
    """
    if _gaussian_kde is None or _argrelextrema is None:
        logger.debug("scipy not available; KDE valley detection skipped.")
        return None

    vals = confidences[np.isfinite(confidences)]
    if len(vals) < min_samples:
        return None

    try:
        kde = _gaussian_kde(vals, bw_method=bandwidth)
        x_grid = np.linspace(0.0, 1.0, n_grid)
        density = kde(x_grid)

        # Find local minima
        local_min_idx = _argrelextrema(density, np.less, order=5)[0]

        if len(local_min_idx) == 0:
            return None

        # Pick the minimum with the lowest density (deepest valley)
        deepest = local_min_idx[np.argmin(density[local_min_idx])]
        valley = float(x_grid[deepest])

        # Sanity: valley should be in a reasonable range
        if valley < 0.05 or valley > 0.95:
            return None

        # Quality check: the valley must actually separate two modes.
        # The density at the valley must be < 60% of the max density
        # on BOTH sides. Without this, KDE returns fake "valleys"
        # in compressed unimodal distributions.
        d_valley = density[deepest]
        d_left_max = np.max(density[:deepest]) if deepest > 0 else d_valley
        d_right_max = np.max(density[deepest:]) if deepest < len(density) - 1 else d_valley
        contrast = d_valley / max(min(d_left_max, d_right_max), 1e-12)
        if contrast > 0.60:
            logger.debug(
                "KDE valley at %.3f rejected: contrast=%.2f (need < 0.60)",
                valley, contrast,
            )
            return None

        logger.info("KDE valley: %.3f (density=%.4f, contrast=%.2f)",
                     valley, d_valley, contrast)
        return valley

    except Exception as exc:
        logger.debug("KDE valley detection failed: %s", exc)
        return None


def _detect_valley_otsu(
    confidences: np.ndarray,
    min_samples: int = 30,
    n_bins: int = 50,
) -> Optional[float]:
    """
    Find bimodal valley using Otsu's histogram thresholding method.

    Minimizes intra-class variance to find the optimal threshold.
    Returns the threshold, or None if detection fails.
    """
    vals = confidences[np.isfinite(confidences)]
    if len(vals) < min_samples:
        return None

    try:
        hist, bin_edges = np.histogram(vals, bins=n_bins, range=(0.0, 1.0))
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        total = hist.sum()

        if total == 0:
            return None

        best_threshold = None
        best_var = -1.0

        cumsum = np.cumsum(hist)
        cum_mean = np.cumsum(hist * bin_centers)

        for i in range(1, n_bins):
            w0 = cumsum[i]
            w1 = total - w0
            if w0 == 0 or w1 == 0:
                continue

            mu0 = cum_mean[i] / w0
            mu1 = (cum_mean[-1] - cum_mean[i]) / w1

            between_var = w0 * w1 * (mu0 - mu1) ** 2

            if between_var > best_var:
                best_var = between_var
                best_threshold = float(bin_centers[i])

        if best_threshold is not None and 0.05 < best_threshold < 0.95:
            logger.info("Otsu valley: %.3f (between_var=%.2f)", best_threshold, best_var)
            return best_threshold
        return None

    except Exception as exc:
        logger.debug("Otsu valley detection failed: %s", exc)
        return None


def detect_valley(
    confidences: np.ndarray,
    solver_cfg: IterativeSolverConfig,
) -> Tuple[Optional[float], str]:
    """
    Try valley detection methods in priority order.

    Returns (valley_cutoff, method_name).
    Falls back to quantile if nothing works.
    """
    method = solver_cfg.valley_method.lower()
    min_s = solver_cfg.valley_min_samples

    # Try requested method first, then fallbacks
    methods_to_try = []
    if method == "gmm":
        methods_to_try = ["gmm", "kde", "otsu"]
    elif method == "kde":
        methods_to_try = ["kde", "gmm", "otsu"]
    elif method == "otsu":
        methods_to_try = ["otsu", "gmm", "kde"]
    else:
        methods_to_try = ["gmm", "kde", "otsu"]

    for m in methods_to_try:
        valley = None
        if m == "gmm":
            valley = _detect_valley_gmm(confidences, min_s)
        elif m == "kde":
            valley = _detect_valley_kde(
                confidences, min_s,
                bandwidth=solver_cfg.kde_bandwidth_method,
                n_grid=solver_cfg.kde_grid_points,
            )
        elif m == "otsu":
            valley = _detect_valley_otsu(confidences, min_s)

        if valley is not None:
            return valley, m

    # Fallback: natural gap finder
    # Sort confidences and find the largest gap between consecutive values.
    # This is more robust than percentile for compressed distributions.
    vals = confidences[np.isfinite(confidences)]
    if len(vals) > 2:
        sorted_c = np.sort(vals)
        gaps = np.diff(sorted_c)
        if len(gaps) > 0:
            # Only consider gaps in the middle 80% of the range
            n = len(sorted_c)
            lo = max(int(0.1 * n), 1)
            hi = min(int(0.9 * n), n - 1)
            if hi > lo:
                sub_gaps = gaps[lo:hi]
                if len(sub_gaps) > 0:
                    best_gap_local = int(np.argmax(sub_gaps))
                    best_gap_idx = lo + best_gap_local
                    gap_size = gaps[best_gap_idx]
                    median_gap = float(np.median(gaps[gaps > 0]))

                    # Gap must be at least 3x the median gap to be meaningful
                    if gap_size > 3.0 * median_gap:
                        gap_valley = float(
                            0.5 * (sorted_c[best_gap_idx] + sorted_c[best_gap_idx + 1])
                        )
                        logger.info(
                            "Natural gap valley: %.3f (gap=%.4f, %dx median)",
                            gap_valley, gap_size, int(gap_size / median_gap),
                        )
                        return gap_valley, "natural_gap"

        # Final fallback: percentile
        fallback = float(np.percentile(vals, solver_cfg.valley_fallback_quantile * 100))
        logger.warning(
            "No bimodal valley or natural gap detected; "
            "using %.0f%% percentile fallback: %.3f",
            solver_cfg.valley_fallback_quantile * 100, fallback,
        )
        return fallback, "percentile_fallback"

    return 0.5, "default"


# =====================================================================
#  Background sink hypothesis
# =====================================================================

_BG_ROW_ID = -999  # sentinel RowID for the __BG__ pseudo-hypothesis

# Strong natural background gamma lines (keV) — covers U-238 chain,
# Th-232 chain, K-40, Cs-137, and annihilation radiation.
_BG_GAMMA_LINES = np.array([
    46.5,    # Pb-210
    63.3,    # Th-234
    92.6,    # Th-234
    186.2,   # Ra-226
    238.6,   # Pb-212
    242.0,   # Pb-214
    295.2,   # Pb-214
    338.3,   # Ac-228
    351.9,   # Pb-214
    511.0,   # annihilation
    583.2,   # Tl-208
    609.3,   # Bi-214
    661.7,   # Cs-137
    727.3,   # Bi-212
    768.4,   # Bi-214
    860.6,   # Tl-208
    911.2,   # Ac-228
    969.0,   # Ac-228
    1120.3,  # Bi-214
    1238.1,  # Bi-214
    1377.7,  # Bi-214
    1460.8,  # K-40
    1588.2,  # Ac-228
    1620.5,  # Bi-212
    1764.5,  # Bi-214
    2204.1,  # Bi-214
    2614.5,  # Tl-208
], dtype=float)


def _energy_dependent_bg_prior(
    peak_energy_keV: float,
    bg_line_energies: np.ndarray = _BG_GAMMA_LINES,
    base_prior: float = 0.05,
    bg_sigma: float = 1.5,
    skip_proximity: bool = False,
) -> float:
    """Return an energy-aware background prior for a single peak.

    The prior is boosted in two regimes:

    1. **Compton continuum** — Below ~300 keV the scattered-radiation
       continuum dominates, so background contribution is higher.  A
       linear ramp adds up to 0.10 at 0 keV.

    2. **Known background gamma lines** — When *peak_energy_keV* falls
       within ~5 keV of a catalogued natural-background gamma line, the
       prior is boosted via a Gaussian proximity kernel up to +0.25 on
       top of *base_prior*.

    The returned value is clamped to [base_prior, 0.35].

    Parameters
    ----------
    peak_energy_keV : float
        Centroid energy of the detected peak.
    bg_line_energies : array-like
        Energies (keV) of known background gamma lines.
    base_prior : float
        Flat background prior used when no enhancement applies.
    bg_sigma : float
        Gaussian proximity kernel width (keV). Default 1.5; when adaptive
        tolerance is available, uses sigma_match from calibration residuals.
    skip_proximity : bool
        v1.0 [workstream 1d]: when True, skip the proximity boost to known
        BG gamma lines (real BG isotope hypotheses claim those lines instead).
        The Compton continuum boost is always retained.

    Returns
    -------
    float
        Background prior fraction in [base_prior, 0.35].
    """
    prior = base_prior

    # --- Compton continuum enhancement at low energies ---
    if peak_energy_keV < 300.0:
        compton_boost = 0.10 * (1.0 - peak_energy_keV / 300.0)
        prior += compton_boost

    # --- Proximity to known background gamma lines ---
    # v1.0 [workstream 1d]: skip proximity boost when real BG hypotheses
    # are active — they compete for these lines directly.
    if not skip_proximity and len(bg_line_energies) > 0:
        dists = np.abs(bg_line_energies - peak_energy_keV)
        min_dist = float(np.min(dists))
        if min_dist < 5.0:
            proximity_boost = 0.25 * np.exp(-0.5 * (min_dist / bg_sigma) ** 2)
            prior = max(prior, base_prior + proximity_boost)

    return min(float(prior), 0.35)


def _inject_background_edges(
    edges: pd.DataFrame,
    bg_prior_frac: float = 0.05,
    solver_cfg: Optional[IterativeSolverConfig] = None,
) -> pd.DataFrame:
    """
    Add one __BG__ edge per unique PeakID to serve as a count sink.

    The background pseudo-hypothesis competes for counts in the standard
    EM normalization (frac_peak = w_edge / sum(w_edge)), absorbing counts
    that no real isotope hypothesis can explain.  This prevents the EM
    from forcing background, continuum, and coincidence counts into
    whatever isotope is closest in energy.

    Phase 9: Uses energy-dependent background priors instead of a flat
    ``bg_prior_frac`` for every peak.  Peaks near known natural-background
    gamma lines or in the low-energy Compton continuum region receive a
    higher initial background weight.

    Parameters
    ----------
    edges : pd.DataFrame
        Edge table from _build_edge_table().
    bg_prior_frac : float
        Base prior for the background edge; the energy-dependent function
        may boost this up to 0.35 for peaks near known BG lines.
    solver_cfg : IterativeSolverConfig, optional
        If provided, uses auto-populated BG lines and adaptive sigma.

    Returns
    -------
    edges with __BG__ rows appended (one per PeakID).
    """
    _bg_lines_arr = getattr(solver_cfg, "_bg_gamma_lines", _BG_GAMMA_LINES) \
        if solver_cfg is not None else _BG_GAMMA_LINES
    _bg_sigma = getattr(solver_cfg, "_bg_proximity_sigma", 1.5) \
        if solver_cfg is not None else 1.5
    # v1.0 [workstream 1d]: when real BG hypotheses are active, skip the
    # proximity boost — those isotopes claim their own gamma lines directly.
    _skip_prox = getattr(solver_cfg, "bg_hypotheses_active", False) \
        if solver_cfg is not None else False
    if edges.empty:
        return edges

    # Build one representative row per PeakID
    peak_info = (
        edges.groupby("PeakID")
        .first()
        .reset_index()
        [["PeakID", "Spectrum", "PeakEnergy", "PeakCounts", "PeakUnc"]]
    )

    # Also grab Livetime if available
    has_livetime = "Livetime" in edges.columns

    bg_rows = []
    for _, pk in peak_info.iterrows():
        peak_E = float(pk["PeakEnergy"])
        # Phase 9: energy-dependent BG prior per peak
        # v1.0 [workstream 1d]: skip proximity boost when BG hypotheses active
        bg_w = _energy_dependent_bg_prior(peak_E, _bg_lines_arr, bg_prior_frac,
                                          bg_sigma=_bg_sigma,
                                          skip_proximity=_skip_prox)
        row = {
            "RowID": _BG_ROW_ID,
            "Spectrum": pk["Spectrum"],
            "Isotope": "__BG__",
            "Hypothesis": "__BG__",
            "DetE": peak_E,
            "BRfrac": 1.0,
            "EscapeFlag": 0,
            "MatchQuality": 1.0,
            "PeakID": pk["PeakID"],
            "PeakEnergy": pk["PeakEnergy"],
            "PeakCounts": pk["PeakCounts"],
            "PeakUnc": pk["PeakUnc"],
            "eff": 1.0,
            "eff_err": 0.0,
            "denom": 1.0,
            "w_edge": bg_w,
        }
        if has_livetime:
            # Get livetime from the first edge for this peak
            lt = edges.loc[edges["PeakID"] == pk["PeakID"], "Livetime"]
            row["Livetime"] = float(lt.iloc[0]) if len(lt) > 0 else 1.0
        bg_rows.append(row)

    bg_df = pd.DataFrame(bg_rows)
    return pd.concat([edges, bg_df], ignore_index=True)


# =====================================================================
#  Edge table initialization (build once, update weights each iter)
# =====================================================================

def _build_edge_table(
    hypotheses_df: pd.DataFrame,
    peaks_df: pd.DataFrame,
    spectra_dict: Dict[str, Any],
    eff_func: Any,
    delta_e: float,
    delta_e_ext: float = None,
    median_offset: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the master edge table: one row per (hypothesis, detected_line, peak).

    Also attaches efficiency, denom, and initial prior weights.

    Returns
    -------
    (edges_df, peaks_df_with_ids)
    """
    peaks_df2 = assign_peak_ids(peaks_df)

    # Explode hypotheses into edges (one per detected line)
    edges = explode_edges(hypotheses_df, spectra_dict)

    if edges.empty:
        logger.warning("Edge table is empty -- no detected lines to deconvolve.")
        return edges, peaks_df2

    # Map each line to its nearest peak (uses extended gate if available)
    edges = map_lines_to_peaks(edges, peaks_df2, delta_e=delta_e,
                                delta_e_ext=delta_e_ext,
                                median_offset=median_offset)

    if edges.empty:
        logger.warning("No lines matched any peaks within delta_e=%.1f keV.", delta_e)
        return edges, peaks_df2

    # Safety dedup: if two lines from the same hypothesis mapped to the
    # same peak (e.g. two close detected energies → same PeakID), keep
    # only the closest match.  One library line = one peak, not two.
    if "DetE" in edges.columns and "PeakID" in edges.columns:
        _n_before = len(edges)
        _peak_e_lut = peaks_df2.set_index(["Spectrum", "PeakID"])["PeakEnergy"].to_dict()
        _keep = []
        for (_rid, _pid), _grp in edges.groupby(["RowID", "PeakID"]):
            if len(_grp) == 1:
                _keep.append(_grp.index[0])
            else:
                # Multiple edges from same hypothesis to same peak — keep closest
                _spec = str(_grp.iloc[0].get("Spectrum", ""))
                _pE = _peak_e_lut.get((_spec, _pid), np.nan)
                if np.isfinite(_pE):
                    _dists = np.abs(_grp["DetE"].astype(float).values - _pE)
                    _best = _grp.index[np.argmin(_dists)]
                else:
                    _best = _grp.index[0]
                _keep.append(_best)
        if len(_keep) < _n_before:
            edges = edges.loc[_keep].reset_index(drop=True)
            logger.info(f"  Edge dedup: {_n_before} → {len(edges)} "
                        f"({_n_before - len(edges)} intra-hypothesis duplicates removed)")

    # Attach peak data
    edges = edges.merge(
        peaks_df2[["Spectrum", "PeakID", "PeakEnergy", "PeakCounts", "PeakUnc"]],
        on=["Spectrum", "PeakID"],
        how="left",
    ).reset_index(drop=True)

    # Penalize MatchQuality for edges beyond delta_e (extended matches)
    if "MatchDist" in edges.columns and "MatchQuality" in edges.columns:
        _md = edges["MatchDist"].astype(float).values
        _sigma = max(delta_e, 1.0)
        _ext_mask = _md > delta_e
        if _ext_mask.any():
            _q_dist = np.exp(-0.5 * (_md / _sigma) ** 2)
            _mq = edges["MatchQuality"].astype(float).values.copy()
            _mq[_ext_mask] = np.minimum(_mq[_ext_mask], _q_dist[_ext_mask])
            edges["MatchQuality"] = _mq

    # Compute per-edge: efficiency, denom = eff * brf * livetime
    # Extract columns as arrays and use list comprehension for eff_and_err calls
    _det_e_arr = edges["DetE"].astype(float).values
    _brf_arr = edges["BRfrac"].astype(float).values
    _lt_arr = edges["Livetime"].astype(float).values

    _eff_results = [eff_and_err(eff_func, float(e)) for e in _det_e_arr]
    effs = np.array([r[0] for r in _eff_results], dtype=float)
    efferrs = np.array([r[1] for r in _eff_results], dtype=float)

    _valid_denom = np.isfinite(_brf_arr) & (_brf_arr > 0) & np.isfinite(_lt_arr) & (_lt_arr > 0)
    denoms = np.where(_valid_denom, effs * _brf_arr * _lt_arr, np.nan)

    edges["eff"] = effs
    edges["eff_err"] = efferrs
    edges["denom"] = denoms

    return edges, peaks_df2


def _initialize_edge_weights(
    edges: pd.DataFrame,
    solver_cfg: IterativeSolverConfig,
) -> pd.DataFrame:
    """
    Set initial edge weights using pure physics prior: (BR*eff)^beta.

    Also initializes c_assigned and u_assigned via fractional peak sharing.
    """
    edges = edges.copy()

    # Physics prior: (BR * eff) ^ beta
    br_eff = (
        edges["BRfrac"].astype(float).clip(lower=0)
        * edges["eff"].astype(float).clip(lower=0)
    )
    base_w = br_eff ** solver_cfg.br_eff_power
    base_w = base_w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    base_w = base_w.clip(lower=solver_cfg.w_floor)

    # Match-quality weighting: down-weight extended lines (q < 1)
    if "MatchQuality" in edges.columns:
        q_vals = edges["MatchQuality"].astype(float).clip(lower=0.0, upper=1.0)
        q_vals = q_vals.fillna(1.0)
        base_w = base_w * q_vals

    # Escape peak downweighting
    if "EscapeFlag" in edges.columns:
        esc_mask = edges["EscapeFlag"].astype(int) != 0
        base_w = np.where(esc_mask, base_w * solver_cfg.downweight_escape, base_w)

    # __BG__ edges: set weight relative to real edge sum per peak.
    # Phase 9: use energy-dependent bg prior per peak instead of flat bg_prior_frac.
    bg_mask = edges["RowID"].values == _BG_ROW_ID
    edges["w_edge"] = np.where(bg_mask, 0.0, base_w)  # real edges only first

    if bg_mask.any() and solver_cfg.inject_background_sink:
        pid_arr = edges["PeakID"].values
        rid_arr = edges["RowID"].values.astype(int)
        peak_E_arr = edges["PeakEnergy"].values.astype(float)
        w_arr = edges["w_edge"].values.copy()
        base_f = solver_cfg.bg_prior_frac
        # v1.0 [workstream 1d]: skip proximity boost when BG hypotheses active
        _skip_prox_init = getattr(solver_cfg, "bg_hypotheses_active", False)
        for pid in edges["PeakID"].unique():
            pmask = pid_arr == pid
            real_m = pmask & (rid_arr != _BG_ROW_ID)
            bg_m = pmask & (rid_arr == _BG_ROW_ID)
            if not bg_m.any():
                continue
            # Phase 9: energy-dependent BG prior for this peak
            bg_idx = np.where(bg_m)[0][0]
            peak_E = float(peak_E_arr[bg_idx])
            _bg_lines = getattr(solver_cfg, "_bg_gamma_lines", _BG_GAMMA_LINES)
            _bg_sig = getattr(solver_cfg, "_bg_proximity_sigma", 1.5)
            bg_f = _energy_dependent_bg_prior(peak_E, _bg_lines, base_f,
                                              bg_sigma=_bg_sig,
                                              skip_proximity=_skip_prox_init)
            bg_ratio = bg_f / (1.0 - bg_f) if bg_f < 1.0 else 1.0
            sum_real = float(np.sum(w_arr[real_m]))
            if sum_real > 0:
                w_arr[bg_m] = bg_ratio * sum_real
            else:
                w_arr[bg_m] = 1.0  # no real evidence → BG absorbs all
        edges["w_edge"] = w_arr

    # Normalize within each peak to get fractional assignment
    wsum = edges.groupby("PeakID")["w_edge"].transform("sum")
    edges["frac_peak"] = np.where(wsum > 0, edges["w_edge"] / wsum, 0.0)
    edges["c_assigned"] = edges["PeakCounts"] * edges["frac_peak"]
    edges["u_assigned"] = np.where(
        edges["PeakUnc"].astype(float) > 0,
        edges["PeakUnc"] * edges["frac_peak"],
        np.sqrt(np.maximum(edges["c_assigned"], 1.0)),
    )

    return edges


# =====================================================================
#  E-step: compute activities from current assignments
# =====================================================================

def _estep_activities(
    edges: pd.DataFrame,
    eff_func: Any,
    solver_cfg: IterativeSolverConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute per-line activities and aggregate per-row metrics.

    Returns
    -------
    (edges_updated, row_metrics)
        edges: with A_line, dA_line, w_line_evd, EvidenceMass_line
        row_metrics: indexed by RowID with A_row, dA_row, Chi2Red,
                     EvidenceLines, EvidenceMass, NLines
    """
    edges = edges.copy()

    A_line = np.full(len(edges), np.nan, float)
    dA_line = np.full(len(edges), np.nan, float)
    A_line_full = np.full(len(edges), np.nan, float)
    dA_line_full = np.full(len(edges), np.nan, float)
    w_line = np.full(len(edges), solver_cfg.w_min_line, float)
    w_line_full = np.full(len(edges), solver_cfg.w_min_line, float)
    mass_line = np.zeros(len(edges), float)

    # Extract columns as arrays to avoid iloc overhead
    _ca_arr = edges["c_assigned"].astype(float).values
    _ua_arr = edges["u_assigned"].astype(float).values
    _de_arr = edges["DetE"].astype(float).values
    _br_arr = edges["BRfrac"].astype(float).values
    _lt_arr_e = edges["Livetime"].astype(float).values
    _pc_arr = edges["PeakCounts"].astype(float).values
    _pu_arr = edges["PeakUnc"].astype(float).values
    _mq_arr = edges["MatchQuality"].astype(float).values if "MatchQuality" in edges.columns else np.ones(len(edges))
    _ef_arr = edges["EscapeFlag"].astype(int).values if "EscapeFlag" in edges.columns else np.zeros(len(edges), dtype=int)

    _snr_s0 = solver_cfg.snr_s0
    _w_min = solver_cfg.w_min_line
    _dw_esc = solver_cfg.downweight_escape

    for i in range(len(edges)):
        # Activity from ASSIGNED counts (used for scoring, quantification)
        a, da = line_activity(
            _ca_arr[i], _ua_arr[i], _de_arr[i], _br_arr[i], _lt_arr_e[i], eff_func,
        )
        # Activity from FULL peak counts (used for coherence only)
        a_full, da_full = line_activity(
            _pc_arr[i], _pu_arr[i], _de_arr[i], _br_arr[i], _lt_arr_e[i], eff_func,
        )

        # Q-value uncertainty inflation: extended-match lines (Q < 1.0)
        q_val = _mq_arr[i]
        if np.isfinite(q_val) and 0 < q_val < 1.0:
            if np.isfinite(da):
                da = da / max(q_val, 0.05)
            if np.isfinite(da_full):
                da_full = da_full / max(q_val, 0.05)

        A_line[i] = a
        dA_line[i] = da
        A_line_full[i] = a_full
        dA_line_full[i] = da_full

        w0 = snr_saturating_weight(_ca_arr[i], _ua_arr[i], s0=_snr_s0, w_min=_w_min)
        w0_full = snr_saturating_weight(_pc_arr[i], _pu_arr[i], s0=_snr_s0, w_min=_w_min)
        if _ef_arr[i] != 0:
            w0 *= _dw_esc
            w0_full *= _dw_esc
        w_line[i] = max(w0, _w_min)
        w_line_full[i] = max(w0_full, _w_min)
        mass_line[i] = max(_ca_arr[i], 0.0) * w_line[i]

    edges["A_line"] = A_line
    edges["dA_line"] = dA_line
    edges["A_line_full"] = A_line_full
    edges["dA_line_full"] = dA_line_full
    edges["w_line_evd"] = w_line
    edges["w_line_full"] = w_line_full
    edges["EvidenceMass_line"] = mass_line

    # Aggregate per-row (skip __BG__ pseudo-hypothesis — RowID -999
    # has synthetic eff/BR and its row_metrics are meaningless)
    rows_m = []
    for rid, g in edges.groupby("RowID", sort=False):
        if int(rid) == _BG_ROW_ID:
            continue
        # A_row: from assigned counts (for scoring & quantification)
        Abar, dAbar, chi2red, ev_lines, n = weighted_mean_and_coherence(
            g["A_line"].values, g["dA_line"].values,
            g["w_line_evd"].values,
        )
        # A_row_full: from TOTAL peak counts (for M-step coherence)
        # Compares like-with-like: "if this isotope owned all its peaks,
        # would the implied activities be consistent?"
        Abar_full, _, _, _, _ = weighted_mean_and_coherence(
            g["A_line_full"].values, g["dA_line_full"].values,
            g["w_line_full"].values,
        )
        ev_mass = float(np.nansum(g["EvidenceMass_line"].values))
        rows_m.append((int(rid), Abar, dAbar, chi2red,
                        ev_lines, ev_mass, n, Abar_full))

    row_metrics = pd.DataFrame(
        rows_m,
        columns=["RowID", "A_row", "dA_row", "Chi2Red",
                 "EvidenceLines", "EvidenceMass", "NLines",
                 "A_row_full"],
    ).set_index("RowID")

    return edges, row_metrics


# =====================================================================
#  M-step: Confidence-weighted peak redistribution
# =====================================================================

def _mstep_redistribute(
    edges: pd.DataFrame,
    hypotheses_df: pd.DataFrame,
    row_metrics: pd.DataFrame,
    active_mask: np.ndarray,
    solver_cfg: IterativeSolverConfig,
    prev_frac_peak: Optional[np.ndarray] = None,
    damping_alpha: float = 1.0,
) -> pd.DataFrame:
    """
    Redistribute peak counts using Confidence-weighted sharing.

    w_edge = Conf^α × (rate_factor × timing_sens × BR × ε)^β
             × coherence × snr_weight × esc × q

    The physics prior now incorporates the full expected count rate:
      rate_factor  — median-normalized production rate (θ × σ_eff)
                     where σ_eff = (Φ_th × σ_th + Φ_fast × σ_fast) / (Φ_th + Φ_fast)
      timing_sens  — saturation × decay_survival × counting_capture
      BR × ε       — branching ratio × detector efficiency (as before)

    This ensures isotopes with high expected count rates dominate peak
    competition, preventing starvation of real isotopes by ghost hypotheses
    with high BR but no plausible parent.

    Parameters
    ----------
    edges : pd.DataFrame
        Edge table with current assignments.
    hypotheses_df : pd.DataFrame
        Must have Confidence, RowID, _rate_factor, _timing_sens columns.
    row_metrics : pd.DataFrame
        Per-row metrics indexed by RowID.
    active_mask : np.ndarray
        Boolean mask of active (non-pruned) RowIDs.
    solver_cfg : IterativeSolverConfig

    Returns
    -------
    edges with updated w_edge, frac_peak, c_assigned, u_assigned.
    """
    edges = edges.copy()

    # Build RowID -> Confidence, rate_factor, timing_sens lookups
    # V20: matrix_lookup removed — S_matrix no longer injected into M-step
    _rids_ms = hypotheses_df["RowID"].astype(int).values
    _confs_ms = hypotheses_df["Confidence"].astype(float).values if "Confidence" in hypotheses_df.columns else np.zeros(len(hypotheses_df))
    conf_lookup = dict(zip(_rids_ms, _confs_ms))

    _rf_ms = hypotheses_df["_rate_factor"].astype(float).values if "_rate_factor" in hypotheses_df.columns else np.ones(len(hypotheses_df))
    _rf_ms = np.where(np.isfinite(_rf_ms) & (_rf_ms > 0), _rf_ms, 1.0)
    rate_lookup = dict(zip(_rids_ms, _rf_ms))

    _ts_ms = hypotheses_df["_timing_sens"].astype(float).values if "_timing_sens" in hypotheses_df.columns else np.full(len(hypotheses_df), np.nan)
    _ts_ms = np.where(np.isfinite(_ts_ms) & (_ts_ms > 0), _ts_ms, 1.0)
    timing_lookup = dict(zip(_rids_ms, _ts_ms))

    alpha = solver_cfg.conf_weight_power
    beta = solver_cfg.br_eff_power
    temp = max(solver_cfg.coherence_temp, 1e-18)
    w_floor = solver_cfg.w_floor

    w_new = np.full(len(edges), w_floor, float)

    # Phase 9: base bg prior — per-peak energy-dependent values computed below
    bg_prior_base = solver_cfg.bg_prior_frac

    # -- Compton edge proximity penalty --
    # Build list of Compton edges from the strongest peaks (top 20% by counts).
    # Any hypothesis line near a Compton edge is likely a Compton artifact, not
    # a real gamma line, so we penalize its M-step weight.
    _COMPTON_RADIUS_KEV = 5.0
    _COMPTON_PENALTY_FLOOR = 0.3  # penalty at distance=0 keV
    unique_peaks = edges.drop_duplicates("PeakID")[["PeakID", "PeakEnergy", "PeakCounts"]]
    peak_counts_arr = unique_peaks["PeakCounts"].values.astype(float)
    if len(peak_counts_arr) > 0:
        count_threshold = np.percentile(peak_counts_arr, 80)
        strong_mask = peak_counts_arr >= count_threshold
        strong_energies = unique_peaks["PeakEnergy"].values.astype(float)[strong_mask]
        # E_ce = E * 2*alpha / (1 + 2*alpha), alpha = E/511
        _alpha_ce = strong_energies / 511.0
        compton_edges_keV = strong_energies * 2.0 * _alpha_ce / (1.0 + 2.0 * _alpha_ce)
    else:
        compton_edges_keV = np.array([], dtype=float)

    # Pre-extract edge columns as arrays to avoid iloc overhead
    _ms_rid_arr = edges["RowID"].astype(int).values
    _ms_brf_arr = edges["BRfrac"].astype(float).values
    _ms_eff_arr = edges["eff"].astype(float).values
    _ms_alf_arr = edges["A_line_full"].astype(float).values if "A_line_full" in edges.columns else np.full(len(edges), np.nan)
    _ms_dalf_arr = edges["dA_line_full"].astype(float).values if "dA_line_full" in edges.columns else np.full(len(edges), np.nan)
    _ms_pc_arr = edges["PeakCounts"].astype(float).values
    _ms_pu_arr = edges["PeakUnc"].astype(float).values
    _ms_esc_arr = edges["EscapeFlag"].astype(int).values if "EscapeFlag" in edges.columns else np.zeros(len(edges), dtype=int)
    _ms_mq_arr = edges["MatchQuality"].astype(float).values if "MatchQuality" in edges.columns else np.ones(len(edges))
    _ms_de_arr = edges["DetE"].astype(float).values

    # Pre-build row_metrics lookups as dicts for fast access
    _rm_arowfull = row_metrics["A_row_full"].to_dict() if "A_row_full" in row_metrics.columns else {}
    _rm_nlines = row_metrics["NLines"].to_dict() if "NLines" in row_metrics.columns else {}

    _active_len = len(active_mask)
    _use_coh_bonus = solver_cfg.multiline_coherence_bonus
    _dw_esc_ms = solver_cfg.downweight_escape
    _w_min_ms = float(solver_cfg.w_min_line)
    _has_compton = len(compton_edges_keV) > 0

    for i in range(len(edges)):
        rid = _ms_rid_arr[i]

        # __BG__ pseudo-hypothesis: placeholder — actual weight is set
        # per-peak below, scaled relative to real edge weights so that
        # BG gets exactly bg_prior_frac of each peak's counts.
        if rid == _BG_ROW_ID:
            w_new[i] = 0.0  # placeholder, overridden below
            continue

        # Pruned rows get zero weight
        if rid < 0 or rid >= _active_len or not active_mask[rid]:
            w_new[i] = 0.0
            continue

        # Confidence weight
        conf = conf_lookup.get(rid, 0.0)
        if not np.isfinite(conf) or conf <= 0:
            w_new[i] = w_floor
            continue

        # Physics prior: rate x timing x BR x eff
        br_eff_val = _ms_brf_arr[i] * _ms_eff_arr[i]
        rate_f = rate_lookup.get(rid, 1.0)
        timing_f = timing_lookup.get(rid, 1.0)
        physics_val = rate_f * timing_f * br_eff_val
        if not np.isfinite(physics_val) or physics_val <= 0:
            w_prior = w_floor
        else:
            w_prior = physics_val ** beta

        # Coherence: does this line's full-ownership activity match the
        # row's full-ownership mean?  Both use TOTAL peak counts, so the
        # comparison is frac-independent — a contested peak is not
        # penalized for having shared counts.
        A_full_this = _ms_alf_arr[i]
        dA_full_this = _ms_dalf_arr[i]
        A_row_full = _rm_arowfull.get(rid, np.nan)

        if (np.isfinite(A_full_this) and np.isfinite(A_row_full)
                and np.isfinite(dA_full_this) and dA_full_this > 0
                and A_row_full > 0):
            rstd = (A_full_this - A_row_full) / dA_full_this
            coh = float(np.exp(-0.5 * (rstd ** 2) / temp))
        else:
            coh = 1.0

        # Multi-line coherence bonus: reward isotopes with 2+ consistent lines
        if _use_coh_bonus:
            n_lines = int(_rm_nlines.get(rid, 1))
            if n_lines >= 2 and coh > 0.5:
                coh = np.sqrt(float(n_lines)) * coh  # 2 lines -> 1.41x, 3 -> 1.73x

        # Inverse-variance evidence weight (capped SNR^2 <= 1000)
        _pc = _ms_pc_arr[i]
        _pu = _ms_pu_arr[i]
        if np.isfinite(_pc) and np.isfinite(_pu) and _pu > 0:
            _snr2 = min((_pc / _pu) ** 2, 1000.0)  # cap to prevent single-peak domination
            snr_w = _snr2 / 1000.0  # normalize to [0, 1]
        else:
            snr_w = _w_min_ms

        # Escape discount
        esc_mult = _dw_esc_ms if _ms_esc_arr[i] != 0 else 1.0

        # Match-quality factor (from extended line search)
        q_val = _ms_mq_arr[i]
        if not np.isfinite(q_val) or q_val <= 0:
            q_val = w_floor

        # Compton edge proximity penalty: penalize lines that sit near
        # the Compton edge of a strong peak (likely Compton artifact).
        compton_pen = 1.0
        if _has_compton:
            det_e = _ms_de_arr[i]
            dists = np.abs(compton_edges_keV - det_e)
            min_dist = float(np.min(dists))
            if min_dist < _COMPTON_RADIUS_KEV:
                # Linear ramp: 0.3 at dist=0, 1.0 at dist=5 keV
                compton_pen = _COMPTON_PENALTY_FLOOR + (1.0 - _COMPTON_PENALTY_FLOOR) * (min_dist / _COMPTON_RADIUS_KEV)

        # Combined weight: THIS IS THE KEY COUPLING
        # V20: sm_factor removed -- S_matrix no longer injected into M-step
        w_val = (conf ** alpha) * w_prior * coh * snr_w * esc_mult * q_val * compton_pen
        w_new[i] = max(w_val, w_floor) if np.isfinite(w_val) else w_floor

    # -- Set __BG__ weights relative to real edge sums --
    # Phase 9: energy-dependent bg prior per peak.
    # For each peak, BG weight = f/(1-f) × sum(real_weights), where f is the
    # energy-dependent bg prior (higher near known BG lines / low energies).
    # Peaks with no real evidence (sum_real=0) → BG absorbs everything.
    if solver_cfg.inject_background_sink:
        pid_arr = edges["PeakID"].values
        rid_arr = edges["RowID"].values.astype(int)
        peak_E_arr = edges["PeakEnergy"].values.astype(float)
        # v1.0 [workstream 1d]: skip proximity boost when BG hypotheses active
        _skip_prox_m = getattr(solver_cfg, "bg_hypotheses_active", False)
        for pid in edges["PeakID"].unique():
            pmask = pid_arr == pid
            real_mask = pmask & (rid_arr != _BG_ROW_ID)
            bg_mask_local = pmask & (rid_arr == _BG_ROW_ID)
            if not bg_mask_local.any():
                continue
            # Phase 9: energy-dependent BG prior for this peak
            bg_idx = np.where(bg_mask_local)[0][0]
            peak_E = float(peak_E_arr[bg_idx])
            _bg_lines_m = getattr(solver_cfg, "_bg_gamma_lines", _BG_GAMMA_LINES)
            _bg_sig_m = getattr(solver_cfg, "_bg_proximity_sigma", 1.5)
            bg_f = _energy_dependent_bg_prior(peak_E, _bg_lines_m, bg_prior_base,
                                              bg_sigma=_bg_sig_m,
                                              skip_proximity=_skip_prox_m)
            bg_ratio = bg_f / (1.0 - bg_f) if bg_f < 1.0 else 1.0
            sum_real = float(np.sum(w_new[real_mask]))
            if sum_real > 0:
                w_new[bg_mask_local] = bg_ratio * sum_real
            else:
                # No real evidence for this peak — BG absorbs all
                w_new[bg_mask_local] = 1.0

    edges["w_edge"] = w_new

    # -- V20: Pathway pooling — merge edges from same (Isotope, PeakID) --
    # Different reaction pathways (n,gamma vs n,p) for the same isotope
    # produce edges claiming the same peak.  Without merging, the EM splits
    # counts between them (~50/50), starving both.  We pool their weights
    # so the isotope competes as a UNIT against other isotopes, then split
    # c_assigned back to individual pathway edges proportionally.
    edges["_w_edge_orig"] = edges["w_edge"].values.copy()
    if "Isotope" in edges.columns:
        iso_arr = edges["Isotope"].values.astype(str)
        pid_arr = edges["PeakID"].values
        rid_arr = edges["RowID"].values.astype(int)
        w_arr = edges["w_edge"].values.astype(float)

        # Find (Isotope, PeakID) groups with >1 edge from different RowIDs
        # (same RowID can't have duplicate edges for same peak)
        _grp_key = pd.Series(iso_arr, index=edges.index).astype(str) + "|" + pd.Series(pid_arr, index=edges.index).astype(str)
        _grp_counts = _grp_key.groupby(_grp_key).transform("count")
        _dup_mask = (_grp_counts > 1).values & (rid_arr != _BG_ROW_ID)

        if _dup_mask.any():
            # For each duplicate group: sum w_edge, assign sum to all members
            # After normalization, split back proportionally
            _grp_sum = pd.Series(w_arr, index=edges.index).groupby(_grp_key).transform("sum")
            # Replace w_edge for duplicate groups with the group sum
            # This makes the isotope compete with its pooled weight
            edges.loc[_dup_mask, "w_edge"] = _grp_sum.values[_dup_mask]

    # Normalize within each peak
    wsum = edges.groupby("PeakID")["w_edge"].transform("sum")
    edges["frac_peak"] = np.where(wsum > 0, edges["w_edge"] / wsum, 0.0)

    # -- EMA damping: blend current frac_peak with previous iteration --
    if prev_frac_peak is not None and damping_alpha < 1.0:
        new_frac = edges["frac_peak"].values.astype(float)
        blend_mask = (prev_frac_peak > 0) | (new_frac > 0)
        blended = np.where(
            blend_mask,
            damping_alpha * new_frac + (1.0 - damping_alpha) * prev_frac_peak,
            new_frac,
        )
        edges["frac_peak"] = blended
        # Re-normalize so fractions still sum to 1.0 within each peak
        wsum_d = edges.groupby("PeakID")["frac_peak"].transform("sum")
        edges["frac_peak"] = np.where(wsum_d > 0, edges["frac_peak"] / wsum_d, 0.0)

    # -- V20: Split pooled frac_peak back to individual pathway edges --
    # Each pathway edge gets its share proportional to its original w_edge
    if "Isotope" in edges.columns and "_w_edge_orig" in edges.columns:
        w_orig = edges["_w_edge_orig"].values.astype(float)
        frac_arr = edges["frac_peak"].values.astype(float).copy()

        if _dup_mask.any():
            # For each duplicate group: split the merged frac proportionally
            _orig_grp_sum = pd.Series(w_orig, index=edges.index).groupby(_grp_key).transform("sum")
            _orig_grp_sum_vals = _orig_grp_sum.values.astype(float)
            # Proportion of this edge within its isotope group
            _safe_denom = np.where(_orig_grp_sum_vals > 0, _orig_grp_sum_vals, 1.0)
            _prop = np.where(
                _dup_mask & (_orig_grp_sum_vals > 0),
                w_orig / _safe_denom,
                1.0,
            )
            # The merged frac_peak was computed with summed weights.
            # Each pathway gets: frac_peak_merged × (its_w_orig / sum_w_orig)
            frac_arr = np.where(_dup_mask, frac_arr * _prop, frac_arr)
            edges["frac_peak"] = frac_arr

    edges.drop(columns=["_w_edge_orig"], inplace=True, errors="ignore")

    # Reassign counts
    edges["c_assigned"] = edges["PeakCounts"] * edges["frac_peak"]
    edges["u_assigned"] = np.where(
        edges["PeakUnc"].astype(float) > 0,
        edges["PeakUnc"] * edges["frac_peak"],
        np.sqrt(np.maximum(edges["c_assigned"], 1.0)),
    )

    return edges


# =====================================================================
#  Pruning
# =====================================================================

def _prune_hypotheses(
    hypotheses_df: pd.DataFrame,
    active_mask: np.ndarray,
    iteration: int,
    solver_cfg: IterativeSolverConfig,
    pruning_frozen: bool = False,
    last_change_iter: Optional[Dict[int, int]] = None,
    stabilize_iters: int = 3,
    oscillating_rids: Optional[set] = None,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Soft pruning with per-hypothesis adaptive protection.

    A hypothesis can only be pruned if:
    1. Global grace has passed (prune_grace_iters)
    2. AND it hasn't had a significant count change in the last
       stabilize_iters iterations
    3. AND its Confidence < prune_abs_floor
    4. V20: AND it is NOT currently oscillating (low confidence may be a dip)

    Returns (updated_active_mask, pruned_isotopes, pruned_reasons).
    """
    active_mask = active_mask.copy()
    pruned_isotopes = []
    pruned_reasons = []

    # No pruning during grace period or after freeze
    if iteration < solver_cfg.prune_grace_iters or pruning_frozen:
        return active_mask, pruned_isotopes, pruned_reasons

    if last_change_iter is None:
        last_change_iter = {}

    # Get active rows and their confidences
    _pr_rids = hypotheses_df["RowID"].astype(int).values
    _pr_confs = hypotheses_df["Confidence"].astype(float).values if "Confidence" in hypotheses_df.columns else np.zeros(len(hypotheses_df))
    _pr_active = (_pr_rids < len(active_mask)) & np.array([active_mask[r] if r < len(active_mask) else False for r in _pr_rids])
    conf_by_rid = dict(zip(_pr_rids[_pr_active], _pr_confs[_pr_active]))

    if not conf_by_rid:
        return active_mask, pruned_isotopes, pruned_reasons

    confs = np.array(list(conf_by_rid.values()))
    rids = np.array(list(conf_by_rid.keys()))

    # Only prune below absolute floor -- no quantile pruning.
    floor_mask = confs < solver_cfg.prune_abs_floor
    prune_rids = rids[floor_mask]
    prune_confs = confs[floor_mask]

    # Filter out hypotheses that recently had significant count changes
    stable_mask = np.ones(len(prune_rids), dtype=bool)
    for i, rid in enumerate(prune_rids):
        last_change = last_change_iter.get(int(rid), 0)
        if iteration - last_change < stabilize_iters:
            stable_mask[i] = False  # recently changed, protect from pruning
    prune_rids = prune_rids[stable_mask]
    prune_confs = prune_confs[stable_mask]

    # V20: Protect oscillating hypotheses from pruning (their low conf may be a dip)
    if oscillating_rids and len(prune_rids) > 0:
        osc_mask = np.array([int(rid) not in oscillating_rids for rid in prune_rids], dtype=bool)
        prune_rids = prune_rids[osc_mask]
        prune_confs = prune_confs[osc_mask]

    # Cap total pruned per iteration
    if len(prune_rids) > solver_cfg.prune_max_per_iter:
        worst_order = np.argsort(prune_confs)
        prune_rids = prune_rids[worst_order[:solver_cfg.prune_max_per_iter]]

    for rid in prune_rids:
        rid = int(rid)
        if rid < len(active_mask):
            active_mask[rid] = False
            row = hypotheses_df[hypotheses_df["RowID"] == rid]
            if not row.empty:
                iso = str(row.iloc[0].get("Isotope", "?"))
                hyp = str(row.iloc[0].get("Hypothesis", "?"))
                conf = float(row.iloc[0].get("Confidence", 0.0))
                spec = str(row.iloc[0].get("Spectrum", "?"))
                reason = f"Conf={conf:.4f} < floor={solver_cfg.prune_abs_floor:.3f}"
                pruned_isotopes.append(f"{iso} [{spec}] ({hyp})")
                pruned_reasons.append(reason)

    return active_mask, pruned_isotopes, pruned_reasons


# =====================================================================
#  Intra-loop provisional concentration helpers
# =====================================================================

def _provisional_concentrations(
    df: pd.DataFrame,
    row_metrics: pd.DataFrame,
    active_mask: np.ndarray,
    config: Any,
    spectra_dict: Dict[str, Any],
    nuclear_data: Dict[str, Any],
    sample_mass_g: float,
) -> Dict[int, Tuple[float, float]]:
    """
    Lightweight NAA weight-fraction calculation for active hypotheses.

    Uses the same physics as naa_quantification._element_weight_fraction
    with first-order uncertainty propagation from dA_row.

    Returns {RowID: (concentration_ppm, unc_ppm)} for hypotheses where
    calculation succeeds.
    """
    import math as _math
    from naa_utils import parse_time as _pt
    from naa_nuclear_data import get_natural_abundance, get_cross_section

    _N_AVO = 6.022e23
    _LN2 = _math.log(2)

    # Parse irradiation window
    try:
        irr_start = _pt(config.irr_start)
        irr_stop = _pt(config.irr_stop)
    except Exception:
        return {}
    irr_dur = (irr_stop - irr_start).total_seconds()
    irr_mid = irr_start + (irr_stop - irr_start) / 2
    flux = float(getattr(config, "flux_thermal", 0.0) or 0.0)
    if flux <= 0 or irr_dur <= 0:
        return {}

    # Measurement midpoints (import at function scope to avoid circular)
    from naa_quantification import _extract_measurement_midpoints
    meas_mids = _extract_measurement_midpoints(spectra_dict)

    xs_lut = nuclear_data.get("xs_lut", pd.DataFrame())
    abund_dict = nuclear_data.get("natural_abundance", {})

    result: Dict[int, Tuple[float, float]] = {}
    for ridx in range(len(df)):
        if not active_mask[ridx]:
            continue
        row = df.iloc[ridx]
        rid = int(row.get("RowID", -1))
        if rid < 0 or rid not in row_metrics.index:
            continue

        A_row = float(row_metrics.loc[rid, "A_row"])
        dA_row = float(row_metrics.loc[rid, "dA_row"]) if "dA_row" in row_metrics.columns else 0.0
        if not np.isfinite(A_row) or A_row <= 0:
            continue
        if not np.isfinite(dA_row) or dA_row < 0:
            dA_row = 0.0

        isotope = str(row.get("Isotope", "")).strip()
        spec = str(row.get("Spectrum", "")).strip()
        hl = float(row.get("HalfLife", np.nan))
        if not np.isfinite(hl) or hl <= 0:
            continue

        elt, mass, is_meta = parse_isotope(isotope)
        if elt is None or mass is None or is_meta:
            continue

        # Determine parent & pathway
        hypothesis = str(row.get("Hypothesis", "")).strip()
        parent_type = str(row.get("ParentType", "")).strip().lower()
        is_np = hypothesis.endswith("_np") or parent_type == "n,p"

        if is_np:
            parent = row.get("NPParent")
            abun_col, xs_col = "NPParentAbun", "NPParent_XSth"
            reaction = "(n,p)"
        else:
            parent = row.get("NGParent")
            abun_col, xs_col = "NGParentAbun", "NGParent_XSth"
            reaction = "(n,g)"

        if parent is None or (isinstance(parent, float) and np.isnan(parent)):
            continue

        # Abundance
        nat_ab = float(row.get(abun_col, np.nan) or np.nan)
        if not np.isfinite(nat_ab) or nat_ab <= 0:
            nat_ab = get_natural_abundance(str(parent), abund_dict)
        if not np.isfinite(nat_ab) or nat_ab <= 0:
            continue

        # Cross-section
        xs_barns = float(row.get(xs_col, np.nan) or np.nan)
        if not np.isfinite(xs_barns) or xs_barns <= 0:
            xs_barns = get_cross_section(xs_lut, str(parent), reaction, "thermal")
        if not np.isfinite(xs_barns) or xs_barns <= 0:
            continue
        xs_cm2 = xs_barns * 1e-24

        # Decay time
        if spec in meas_mids:
            decay_time = (meas_mids[spec] - irr_mid).total_seconds()
        else:
            decay_time = 0.0

        # Saturation factor
        lam = _LN2 / hl
        sat = 1.0 - _math.exp(-lam * irr_dur)
        if sat <= 0:
            continue

        # NAA weight fraction
        _exp_arg = decay_time * _LN2 / hl
        if _exp_arg > 700:          # overflow guard (exp(709) ≈ float max)
            continue                # isotope decayed beyond measurability
        decay_factor = _math.exp(_exp_arg)
        numer = A_row * mass * decay_factor
        denom = _N_AVO * nat_ab * flux * xs_cm2 * sat * sample_mass_g
        if denom <= 0:
            continue
        conc_ppm = (numer / denom) * 1e6
        # Propagate uncertainty: conc ∝ A_row, so dConc/conc = dA/A
        unc_ppm = conc_ppm * (dA_row / A_row) if A_row > 0 and dA_row > 0 else 0.0
        if np.isfinite(conc_ppm) and conc_ppm > 0:
            result[rid] = (conc_ppm, unc_ppm if np.isfinite(unc_ppm) else 0.0)

    return result


def _check_cross_spectrum_conc(
    df: pd.DataFrame,
    active_mask: np.ndarray,
    prov_concs: Dict[int, Tuple[float, float]],
    rel_tol: float,
    penalty_range: Tuple[float, float],
) -> Tuple[Dict[int, float], float]:
    """
    Check cross-spectrum concentration consistency using z-scores.

    Groups hypotheses by element, picks the highest-confidence pathway per
    (element, spectrum), computes a weighted median, and applies graduated
    penalties based on z-score deviation (uncertainty-aware).

    Returns (penalties, max_z):
        penalties: {row_index: penalty} where penalty ∈ [penalty_floor, 1.0]
        max_z: maximum z-score observed across all elements
    """
    penalty_floor, penalty_ceil = penalty_range
    max_z_global = 0.0

    # Build per-element groups: {element: [(ridx, spectrum, conc, unc, conf)]}
    elem_groups: Dict[str, list] = {}
    for ridx in range(len(df)):
        if not active_mask[ridx]:
            continue
        rid = int(df.iloc[ridx].get("RowID", -1))
        if rid not in prov_concs:
            continue
        iso = str(df.iloc[ridx].get("Isotope", "")).strip()
        elt, _, is_meta = parse_isotope(iso)
        if elt is None or is_meta:
            continue
        spec = str(df.iloc[ridx].get("Spectrum", "")).strip()
        conf = float(df.iloc[ridx].get("Confidence", 0.0))
        conc_val, unc_val = prov_concs[rid]
        elem_groups.setdefault(elt, []).append((ridx, spec, conc_val, unc_val, conf))

    penalties: Dict[int, float] = {}
    for elt, entries in elem_groups.items():
        if len(entries) < 2:
            continue

        # De-duplicate by spectrum: keep highest-confidence pathway per spectrum
        best_by_spec: Dict[str, tuple] = {}
        for ridx, spec, conc, unc, conf in entries:
            if spec not in best_by_spec or conf > best_by_spec[spec][4]:
                best_by_spec[spec] = (ridx, spec, conc, unc, conf)

        unique_entries = list(best_by_spec.values())
        if len(unique_entries) < 2:
            continue

        # Weighted median: use confidence as weight
        concs = np.array([e[2] for e in unique_entries])
        weights = np.array([max(e[4], 0.01) for e in unique_entries])
        sorted_idx = np.argsort(concs)
        cum_w = np.cumsum(weights[sorted_idx])
        median_idx = np.searchsorted(cum_w, cum_w[-1] / 2.0)
        median_idx = min(median_idx, len(concs) - 1)
        median_conc = concs[sorted_idx[median_idx]]

        if median_conc <= 0:
            continue

        # Apply penalties using z-scores (uncertainty-aware)
        for ridx, spec, conc, unc, conf in entries:
            if conc <= 0 or median_conc <= 0:
                continue
            # z-score: |conc - median| / sigma, with fallback to rel_tol-based
            sigma = max(unc, median_conc * rel_tol * 0.5) if unc > 0 else median_conc * rel_tol
            z = abs(conc - median_conc) / sigma if sigma > 0 else 0.0
            max_z_global = max(max_z_global, z)

            if z <= 1.0:
                continue  # within 1σ, no penalty
            # Graduated: 1.0 at z=1 → penalty_floor at z=5
            t = min((z - 1.0) / 4.0, 1.0)
            pen = penalty_ceil - t * (penalty_ceil - penalty_floor)
            penalties[ridx] = pen

    return penalties, max_z_global


# =====================================================================
#  Main solver entry point (refactored into sub-functions)
# =====================================================================

def _initialize_solver_state(
    hypotheses_df: pd.DataFrame,
    peaks_df: pd.DataFrame,
    spectra_dict: Dict[str, Any],
    eff_func: Any,
    config: Any,
    solver_cfg: IterativeSolverConfig,
    meta_bin_isotopes: Optional[set],
    confidence_penalties: Optional[Dict[tuple, float]],
    verbose: bool,
    nuclear_data: Optional[Dict[str, Any]],
    sample_mass_g: Optional[float],
) -> Optional[dict]:
    """
    Pre-iteration setup: build edges, initialise tracking dicts, anchoring.

    Returns a state dict with all mutable variables needed by the iteration
    loop, or *None* if an early-return SolverResult should be produced
    (check ``state["early_return"]``).

    When the edge table is empty or there are zero hypotheses, this function
    stores a ready-made ``SolverResult`` in ``state["early_return"]`` and
    the caller should return it directly.
    """
    # Always use NAAConfig weights as the master source of truth
    cfg_weights = getattr(config, "confidence_weights", None)
    if cfg_weights:
        solver_cfg.weights = dict(cfg_weights)

    # Auto-zero S_matrix weight when no matrix prior is available.
    # With sample_matrix="none", S_matrix=0.50 for all hypotheses (constant,
    # zero discrimination).  Keeping a non-zero weight just adds a constant
    # offset to all confidences, wasting weight budget.
    _sample_matrix = getattr(config, "sample_matrix", "none") or "none"
    if _sample_matrix == "none" and solver_cfg.weights.get("S_matrix", 0) > 0:
        solver_cfg.weights["S_matrix"] = 0.0
        _w_total = sum(solver_cfg.weights.values())
        if _w_total > 0:
            solver_cfg.weights = {k: v / _w_total
                                  for k, v in solver_cfg.weights.items()}
        if verbose:
            print("  S_matrix: disabled (weight=0, sample_matrix='none')")

    # v0.9.7: weight provenance logging
    if verbose:
        _active = {k: v for k, v in solver_cfg.weights.items() if v > 0}
        _disabled = [k for k, v in solver_cfg.weights.items() if v == 0]
        _top3 = sorted(_active.items(), key=lambda x: -x[1])[:3]
        _top3_str = ", ".join(f"{k}={v:.3f}" for k, v in _top3)
        print(f"  Weights: {len(_active)} active, {len(_disabled)} disabled "
              f"(top: {_top3_str})"
              f"{'  source: NAAConfig.confidence_weights' if cfg_weights else ''}")

    # Stash meta_bin on solver_cfg so _compute_static_scores can access it
    solver_cfg._meta_bin_isotopes = meta_bin_isotopes or set()

    delta_e = float(getattr(config, "delta_e", solver_cfg.delta_e) or solver_cfg.delta_e)
    solver_cfg.delta_e = delta_e

    get_eff_cached = make_eff_cache(eff_func)

    # -----------------------------------------------------------------
    # 0. Prepare hypothesis DataFrame with RowIDs
    # -----------------------------------------------------------------
    df = hypotheses_df.copy().reset_index(drop=True)

    # Ensure nuclear data columns exist (ParentAbun, XSth, etc.)
    # even if the filter pipeline was skipped or partially run.
    if nuclear_data is not None:
        from naa_filter import ensure_nuclear_data_columns
        df = ensure_nuclear_data_columns(df, nuclear_data)
    df["RowID"] = df.index.values.astype(int)
    n_rows = len(df)

    if verbose:
        print(f"Iterative solver: {n_rows} hypotheses, "
              f"max_iters={solver_cfg.max_iters}")

    if n_rows == 0:
        logger.warning("No hypotheses to solve. Returning empty result.")
        return {
            "early_return": SolverResult(
                scored_df=df, valley_cutoff=0.5,
                confident_df=df, rejected_df=pd.DataFrame(),
                edges_df=pd.DataFrame(), history=[],
                valley_method_used="none", converged=True, n_iters=0,
            )
        }

    # -----------------------------------------------------------------
    # 1. Build edge table (once)
    # -----------------------------------------------------------------
    delta_e_ext = float(getattr(config, "delta_e_ext", delta_e + 1.0))
    _median_offset = float(getattr(config, "median_offset", 0.0))
    edges, peaks_df2 = _build_edge_table(
        df, peaks_df, spectra_dict, eff_func, delta_e,
        delta_e_ext=delta_e_ext,
        median_offset=_median_offset,
    )

    if edges.empty:
        logger.warning("Edge table is empty. Scoring without deconvolution.")
        df = _compute_static_scores(df, spectra_dict, eff_func, config, solver_cfg, edges=edges)
        if getattr(solver_cfg, "eq_enabled", True):
            df = _compute_eq_metrics(df)
        df["S1_ActivityConsistency"] = solver_cfg.s1_single_peak
        df["S4_SignalStrength"] = 0.0
        df["S5_BRepsilonCorrelation"] = solver_cfg.s5_default
        df["S8_DecayConsistency"] = solver_cfg.s8_fallback
        df["S_deconv_CountCompetition"] = 0.5  # no edges -> neutral
        df = _compute_confidence(df, solver_cfg, iteration=0, max_iters=1)

        valley, method = detect_valley(df["Confidence"].values, solver_cfg)
        conf_mask = df["Confidence"] >= valley
        return {
            "early_return": SolverResult(
                scored_df=df, valley_cutoff=valley,
                confident_df=df[conf_mask].copy(),
                rejected_df=df[~conf_mask].copy(),
                edges_df=edges, history=[],
                valley_method_used=method, converged=True, n_iters=0,
            )
        }

    # -----------------------------------------------------------------
    # 1b. Inject background sink hypothesis
    # -----------------------------------------------------------------
    if solver_cfg.inject_background_sink:
        n_before = len(edges)
        edges = _inject_background_edges(edges, solver_cfg.bg_prior_frac,
                                            solver_cfg=solver_cfg)
        n_bg_edges = len(edges) - n_before
        if verbose:
            # Phase 9: report energy-dependent bg prior range
            bg_edges_temp = edges[edges["RowID"] == _BG_ROW_ID]
            if not bg_edges_temp.empty:
                bg_priors = bg_edges_temp["w_edge"].values
                print(f"  Background sink: {n_bg_edges} __BG__ edges injected "
                      f"(energy-dep prior: base={solver_cfg.bg_prior_frac:.0%}, "
                      f"range=[{bg_priors.min():.3f}, {bg_priors.max():.3f}])")
            else:
                print(f"  Background sink: {n_bg_edges} __BG__ edges injected "
                      f"(base prior={solver_cfg.bg_prior_frac:.0%})")

    if verbose:
        n_edges = len(edges)
        # Count contested peaks (exclude __BG__ from uniqueness check)
        real_edges = edges[edges["RowID"] != _BG_ROW_ID]
        n_peaks_contested = real_edges.groupby("PeakID").filter(
            lambda x: x["RowID"].nunique() > 1
        )["PeakID"].nunique() if not real_edges.empty else 0
        print(f"  Edge table: {n_edges} edges, {n_peaks_contested} contested peaks")

    # -----------------------------------------------------------------
    # 2. Compute static scores (once)
    # -----------------------------------------------------------------
    df = _compute_static_scores(df, spectra_dict, eff_func, config, solver_cfg, edges=edges)
    if getattr(solver_cfg, "eq_enabled", True):
        df = _compute_eq_metrics(df)

    # Initial confidence from static scores only (dynamic cols don't
    # exist yet -- _compute_confidence skips missing columns).  This
    # gives the anti-starvation anchoring real values to work with.
    df = _compute_confidence(df, solver_cfg, iteration=0,
                             max_iters=solver_cfg.max_iters)

    # -----------------------------------------------------------------
    # 3. Initialize edge weights (physics prior only)
    # -----------------------------------------------------------------
    edges = _initialize_edge_weights(edges, solver_cfg)

    # -----------------------------------------------------------------
    # 4. Active mask (all start active)
    # -----------------------------------------------------------------
    active_mask = np.ones(n_rows, dtype=bool)

    # -----------------------------------------------------------------
    # 5. Tracking state
    # -----------------------------------------------------------------
    history: List[IterationSnapshot] = []
    prev_conf = df["Confidence"].values.copy()  # use initial static-score confidence
    converged = False
    convergence_count = 0
    pruning_frozen = False       # freeze flag for soft pruning
    near_converge_count = 0      # tracks consecutive near-convergence

    # -- Activity history tracking (always on) --
    _activity_history: Dict[int, List[float]] = {}
    # Per-hypothesis last significant change iteration (for adaptive pruning)
    _last_change_iter: Dict[int, int] = {}
    _prev_c_assigned: Dict[int, float] = {}  # previous total c_assigned per RowID

    # -- V20: EMA damping state --
    _prev_frac_peak: Optional[np.ndarray] = None
    _damp_alpha: float = 1.0  # current damping alpha (snapshot needs it before M-step)

    # -- V20: Confidence history for sliding-window variance convergence --
    _conf_history: Dict[int, List[float]] = {}

    # -- V20: Oscillation detection state --
    _conf_delta_signs: Dict[int, List[int]] = {}
    _oscillating_rids: set = set()

    # -- Intra-loop concentration convergence state --
    _conc_convergence_active = (
        solver_cfg.conc_convergence_enabled
        and nuclear_data is not None
        and sample_mass_g is not None
        and sample_mass_g > 0
    )
    _conc_history: Dict[int, List[float]] = {}
    _conc_n_checks: int = 0
    _last_max_conc_z: float = 0.0  # most recent max z-score from conc check

    # -- Physics convergence gate thresholds (hardcoded) --
    _PHY_CHI2_GATE = 5.0       # max Chi2Red for multi-line hypotheses
    _PHY_S8_GATE = 0.30        # min S8 for multi-spectrum hypotheses
    _PHY_CONCZ_GATE = 3.0      # max z-score for cross-spectrum concentrations

    if verbose and meta_bin_isotopes:
        print(f"  Meta bin: {len(meta_bin_isotopes)} metastable isotopes available for S10")
    if verbose and _HAS_DECAY_LUT:
        print(f"  nuclear_data_unified loaded: S10 metastable feeding active")

    # -- Pre-build concentration penalty map (once, outside loop) --
    _penalty_row_map = {}
    if confidence_penalties:
        _penalty_lookup = {}
        for (iso, spec), pen_val in confidence_penalties.items():
            _penalty_lookup[(str(iso).strip(), str(spec).strip())] = float(
                np.clip(pen_val, 0.0, 1.0))

        for row_idx in range(len(df)):
            key = (str(df.iloc[row_idx].get("Isotope", "")).strip(),
                   str(df.iloc[row_idx].get("Spectrum", "")).strip())
            if key in _penalty_lookup:
                _penalty_row_map[row_idx] = _penalty_lookup[key]

        if verbose and _penalty_row_map:
            print(f"  Concentration penalties: {len(_penalty_row_map)} hypotheses penalized")
            for ridx, pen in sorted(_penalty_row_map.items(), key=lambda x: x[1]):
                iso = df.iloc[ridx].get("Isotope", "?")
                spec = df.iloc[ridx].get("Spectrum", "?")
                print(f"    {iso:12s} [{spec:8s}] x {pen:.3f}")

    # -- Build "anchored" isotope set for anti-starvation floor --
    _ANTI_STARVE_FLOOR = 0.03  # minimum 3% of peak counts
    _ANTI_STARVE_CONF_THRESH = 0.30  # only anchor if initial Conf > this

    _anchored_rids = set()
    _iso_spectra = (
        df[df["Isotope"].astype(str).str.strip() != ""]
        .groupby(df["Isotope"].astype(str).str.strip())["Spectrum"]
        .apply(lambda s: set(s.astype(str).str.strip()))
        .to_dict()
    )

    multi_spec_isos = {iso for iso, specs in _iso_spectra.items()
                       if len(specs) >= 2}
    if multi_spec_isos:
        for ridx in range(len(df)):
            row = df.iloc[ridx]
            iso = str(row.get("Isotope", "")).strip()
            conf = float(row.get("Confidence", 0.0))
            if iso in multi_spec_isos and conf >= _ANTI_STARVE_CONF_THRESH:
                _anchored_rids.add(ridx)

    if verbose and _anchored_rids:
        print(f"  Anti-starvation: {len(_anchored_rids)} rows anchored "
              f"({len(multi_spec_isos)} multi-spectrum isotopes), "
              f"floor={_ANTI_STARVE_FLOOR:.0%}")

    # -- Detect coupled pathway pairs: same (Isotope, Spectrum) with >1 active row --
    _coupled_groups = {}   # (Isotope, Spectrum) -> set of RowIDs
    _coupled_rids = set()  # all RowIDs that are part of a coupled group
    if "Hypothesis" in df.columns:
        _cp_rids = df["RowID"].astype(int).values
        _cp_active = np.array([active_mask[r] for r in _cp_rids], dtype=bool)
        _cp_df_active = df[_cp_active]
        if not _cp_df_active.empty:
            for (iso, spec), grp in _cp_df_active.groupby(["Isotope", "Spectrum"]):
                rids_in_grp = set(grp["RowID"].astype(int).values)
                if len(rids_in_grp) > 1:
                    _coupled_groups[(str(iso), str(spec))] = rids_in_grp
                    _coupled_rids.update(rids_in_grp)
        if verbose and _coupled_rids:
            print(f"  Coupled pathway pairs: {len(_coupled_groups)} groups, "
                  f"{len(_coupled_rids)} RowIDs")

    return {
        "df": df,
        "edges": edges,
        "n_rows": n_rows,
        "active_mask": active_mask,
        "history": history,
        "prev_conf": prev_conf,
        "converged": converged,
        "convergence_count": convergence_count,
        "pruning_frozen": pruning_frozen,
        "near_converge_count": near_converge_count,
        "get_eff_cached": get_eff_cached,
        "delta_e": delta_e,
        "_activity_history": _activity_history,
        "_last_change_iter": _last_change_iter,
        "_prev_c_assigned": _prev_c_assigned,
        "_prev_frac_peak": _prev_frac_peak,
        "_damp_alpha": _damp_alpha,
        "_conf_history": _conf_history,
        "_conf_delta_signs": _conf_delta_signs,
        "_oscillating_rids": _oscillating_rids,
        "_conc_convergence_active": _conc_convergence_active,
        "_conc_history": _conc_history,
        "_conc_n_checks": _conc_n_checks,
        "_last_max_conc_z": _last_max_conc_z,
        "_PHY_CHI2_GATE": _PHY_CHI2_GATE,
        "_PHY_S8_GATE": _PHY_S8_GATE,
        "_PHY_CONCZ_GATE": _PHY_CONCZ_GATE,
        "_penalty_row_map": _penalty_row_map,
        "_ANTI_STARVE_FLOOR": _ANTI_STARVE_FLOOR,
        "_anchored_rids": _anchored_rids,
        "_coupled_groups": _coupled_groups,
        "_coupled_rids": _coupled_rids,
        "spectra_dict": spectra_dict,
        "eff_func": eff_func,
        "config": config,
        "verbose": verbose,
        "nuclear_data": nuclear_data,
        "sample_mass_g": sample_mass_g,
    }


def _run_single_iteration(
    state: dict,
    iteration: int,
    solver_cfg: IterativeSolverConfig,
) -> None:
    """
    Execute one EM iteration: E-step activities, dynamic scoring,
    confidence update, activity tracking, convergence quality multiplier,
    and concentration-feedback penalties.  Modifies *state* in-place.
    """
    df = state["df"]
    edges = state["edges"]
    n_rows = state["n_rows"]
    active_mask = state["active_mask"]
    get_eff_cached = state["get_eff_cached"]
    delta_e = state["delta_e"]
    spectra_dict = state["spectra_dict"]
    config = state["config"]
    verbose = state["verbose"]
    nuclear_data = state["nuclear_data"]
    sample_mass_g = state["sample_mass_g"]
    eff_func = state["eff_func"]
    _activity_history = state["_activity_history"]
    _last_change_iter = state["_last_change_iter"]
    _prev_c_assigned = state["_prev_c_assigned"]
    _penalty_row_map = state["_penalty_row_map"]
    _conc_convergence_active = state["_conc_convergence_active"]
    _conc_history = state["_conc_history"]

    # -- V20: Compute EMA damping alpha for this iteration --
    _damp_alpha = 1.0
    if solver_cfg.damping_enabled and iteration >= solver_cfg.damping_grace_iters:
        _damp_alpha = (solver_cfg.damping_alpha_final
                       + (1.0 - solver_cfg.damping_alpha_final)
                       * np.exp(-solver_cfg.damping_decay_rate * iteration))
    state["_damp_alpha"] = _damp_alpha

    # -- E-step: compute activities from current assignments --
    edges, row_metrics = _estep_activities(edges, eff_func, solver_cfg)
    state["edges"] = edges
    state["_row_metrics"] = row_metrics

    # -- Score: compute dynamic subscores --
    df = _compute_dynamic_scores(
        df, edges, row_metrics, spectra_dict,
        get_eff_cached, solver_cfg, delta_e, config,
    )
    df = _compute_confidence(df, solver_cfg,
                             iteration=iteration,
                             max_iters=solver_cfg.max_iters)

    # -- Record activity history + track significant changes --
    _ah_rids = df["RowID"].astype(int).values
    _rm_arow_dict = row_metrics["A_row"].to_dict() if "A_row" in row_metrics.columns else {}
    # Pre-compute per-RowID total c_assigned from edges
    _ca_totals = {}
    if "c_assigned" in edges.columns:
        _ca_by_rid = edges.groupby("RowID")["c_assigned"].sum()
        _ca_totals = _ca_by_rid.to_dict()
    for _ridx in range(n_rows):
        if not active_mask[_ridx]:
            continue
        _rid_h = int(_ah_rids[_ridx])
        A_h = _rm_arow_dict.get(_rid_h, np.nan)
        _activity_history.setdefault(_rid_h, []).append(float(A_h))

        # Track c_assigned changes for adaptive pruning
        curr_total_c = float(_ca_totals.get(_rid_h, 0.0))
        prev_total_c = _prev_c_assigned.get(_rid_h, curr_total_c)
        if prev_total_c > 0 and abs(curr_total_c - prev_total_c) / max(prev_total_c, 1.0) > 0.10:
            _last_change_iter[_rid_h] = iteration
        _prev_c_assigned[_rid_h] = curr_total_c

    # -- Convergence quality multiplier (after iteration 3+) --
    if iteration >= 3:
        conf_vals_cq = df["Confidence"].values.copy()
        _cq_rids = df["RowID"].astype(int).values
        for _ridx in range(n_rows):
            if not active_mask[_ridx]:
                continue
            _rid_cq = int(_cq_rids[_ridx])
            ah = _activity_history.get(_rid_cq, [])
            if len(ah) < 3:
                continue
            lookback = min(5, len(ah))
            recent_A = ah[-lookback:]
            valid_A = [a for a in recent_A if np.isfinite(a) and a > 0]
            if len(valid_A) < 2:
                continue
            # Activity stability: exp(-2 * relative std)
            arr_A = np.array(valid_A)
            mean_A = np.mean(arr_A)
            if mean_A > 0:
                rel_std = float(np.std(arr_A) / mean_A)
                act_stability = float(np.exp(-2.0 * rel_std))
            else:
                act_stability = 0.5
            # Combined: +/-30% range
            stability = act_stability
            conf_vals_cq[_ridx] *= 0.70 + 0.30 * stability
        df["Confidence"] = np.clip(conf_vals_cq, 0.0, 1.0)

    # -- Apply concentration-feedback penalties --
    if _penalty_row_map:
        conf_vals = df["Confidence"].values.copy()
        for ridx, pen in _penalty_row_map.items():
            conf_vals[ridx] *= pen
        df["Confidence"] = np.clip(conf_vals, 0.0, 1.0)

    # -- Intra-loop concentration convergence --
    if (_conc_convergence_active
            and iteration >= solver_cfg.conc_convergence_min_iter
            and iteration % solver_cfg.conc_convergence_check_every == 0):
        prov_concs = _provisional_concentrations(
            df, row_metrics, active_mask, config,
            spectra_dict, nuclear_data, sample_mass_g,
        )
        if prov_concs:
            state["_conc_n_checks"] += 1
            # Track history (store concentration values only)
            for rid_c, (conc_c, _unc_c) in prov_concs.items():
                _conc_history.setdefault(rid_c, []).append(conc_c)

            # Apply cross-spectrum consistency penalties (z-score based)
            conc_penalties, _max_conc_z = _check_cross_spectrum_conc(
                df, active_mask, prov_concs,
                solver_cfg.conc_convergence_rel_tol,
                solver_cfg.conc_convergence_penalty_range,
            )
            state["_last_max_conc_z"] = _max_conc_z
            if conc_penalties:
                conf_vals_cc = df["Confidence"].values.copy()
                for ridx_cc, pen_cc in conc_penalties.items():
                    conf_vals_cc[ridx_cc] *= pen_cc
                df["Confidence"] = np.clip(conf_vals_cc, 0.0, 1.0)
                if verbose and state["_conc_n_checks"] <= 3:
                    print(f"    [conc-conv] iter {iteration}: "
                          f"{len(conc_penalties)} penalties applied "
                          f"(floor={solver_cfg.conc_convergence_penalty_range[0]:.2f})")

    state["df"] = df


def _check_convergence_state(
    state: dict,
    solver_cfg: IterativeSolverConfig,
    iteration: int,
) -> Tuple[bool, bool]:
    """
    Convergence checking: delta comparison, stability window, oscillation
    gate, variance-based criterion, early termination.

    Also records the per-iteration snapshot into ``state["history"]``.

    Returns
    -------
    (converged, should_break) : tuple of bool
    """
    df = state["df"]
    edges = state["edges"]
    n_rows = state["n_rows"]
    active_mask = state["active_mask"]
    prev_conf = state["prev_conf"]
    verbose = state["verbose"]
    _conf_history = state["_conf_history"]
    _conf_delta_signs = state["_conf_delta_signs"]
    _oscillating_rids = state["_oscillating_rids"]
    _coupled_rids = state["_coupled_rids"]
    _damp_alpha = state["_damp_alpha"]
    _last_max_conc_z = state["_last_max_conc_z"]
    _PHY_CHI2_GATE = state["_PHY_CHI2_GATE"]
    _PHY_S8_GATE = state["_PHY_S8_GATE"]
    _PHY_CONCZ_GATE = state["_PHY_CONCZ_GATE"]
    row_metrics = state["_row_metrics"]

    # -- Convergence check (both conf AND activity deltas) --
    curr_conf = df["Confidence"].values.copy()
    max_delta = float(np.max(np.abs(curr_conf - prev_conf))) if n_rows > 0 else 0.0
    state["_max_delta"] = max_delta

    # -- V20: Record per-hypothesis confidence history --
    _ch_rids = df["RowID"].astype(int).values
    for _ridx in range(n_rows):
        if not active_mask[_ridx]:
            continue
        _rid_ch = int(_ch_rids[_ridx])
        _conf_ch = float(curr_conf[_ridx])
        _conf_history.setdefault(_rid_ch, []).append(_conf_ch)

    # -- V20: Oscillation detection (sign-flip counting) --
    _oscillating_rids.clear()
    _osc_dz = solver_cfg.osc_dead_zone        # ignore |dConf| below this
    _osc_cf = solver_cfg.osc_conf_floor        # ignore hypotheses below this Conf
    _od_rids = df["RowID"].astype(int).values
    for _ridx in range(n_rows):
        if not active_mask[_ridx]:
            continue
        _rid_od = int(_od_rids[_ridx])
        _delta_od = float(curr_conf[_ridx] - prev_conf[_ridx])
        # Dead zone: treat sub-threshold changes as zero (noise, not real movement)
        if abs(_delta_od) < _osc_dz:
            _sign_od = 0
        else:
            _sign_od = 1 if _delta_od > 0 else -1
        _conf_delta_signs.setdefault(_rid_od, []).append(_sign_od)

        # Skip oscillation check for low-confidence hypotheses
        if float(curr_conf[_ridx]) < _osc_cf:
            continue

        # Count sign flips in the lookback window using np.diff
        _signs_w = _conf_delta_signs[_rid_od][-solver_cfg.osc_lookback:]
        if len(_signs_w) >= 3:
            _sw_arr = np.array(_signs_w, dtype=int)
            # Only consider non-zero consecutive pairs
            _nz_mask = (_sw_arr[:-1] != 0) & (_sw_arr[1:] != 0)
            _n_flips = int(np.sum(_nz_mask & (_sw_arr[:-1] != _sw_arr[1:])))
            if _n_flips >= solver_cfg.osc_min_flips:
                _oscillating_rids.add(_rid_od)

    # Separate coupled vs uncoupled oscillation (for gate logic)
    _uncoupled_oscillating = _oscillating_rids - _coupled_rids
    state["_uncoupled_oscillating"] = _uncoupled_oscillating

    # -- V20: Sliding-window confidence variance --
    _max_conf_var = 0.0
    _ww = solver_cfg.convergence_window_width
    for _rid_cv, _ch_list in _conf_history.items():
        if _rid_cv in _coupled_rids:
            continue  # structural oscillation, skip
        if _rid_cv < len(active_mask) and active_mask[_rid_cv] and len(_ch_list) >= _ww:
            _var_cv = float(np.var(_ch_list[-_ww:]))
            if _var_cv > _max_conf_var:
                _max_conf_var = _var_cv
    state["_max_conf_var"] = _max_conf_var

    # -- Prune (soft: only floor, with freeze) --
    pruning_frozen = state["pruning_frozen"]
    near_converge_count = state["near_converge_count"]
    if not pruning_frozen and iteration >= solver_cfg.prune_grace_iters:
        if max_delta < solver_cfg.prune_freeze_delta:
            near_converge_count += 1
            if near_converge_count >= 2:
                pruning_frozen = True
                if verbose:
                    print(f"    PRUNING FROZEN at iter {iteration} "
                          f"(max|dConf|={max_delta:.4f} < {solver_cfg.prune_freeze_delta} "
                          f"for 2 consecutive iters)")
        else:
            near_converge_count = 0
    state["pruning_frozen"] = pruning_frozen
    state["near_converge_count"] = near_converge_count

    # -- Pruning --
    active_mask, pruned_isos, pruned_reasons = _prune_hypotheses(
        df, active_mask, iteration, solver_cfg,
        pruning_frozen=pruning_frozen,
        last_change_iter=state["_last_change_iter"],
        oscillating_rids=_oscillating_rids,
    )
    n_pruned = len(pruned_isos)
    state["active_mask"] = active_mask
    state["_n_pruned"] = n_pruned

    # Zero out pruned rows in edges
    if n_pruned > 0:
        pruned_rids = set(
            int(rid) for rid in range(len(active_mask)) if not active_mask[int(rid)]
        )
        edges.loc[edges["RowID"].isin(pruned_rids), "w_edge"] = 0.0

    # -- Record snapshot --
    active_confs_now = curr_conf[active_mask]
    _cd_hyp = df["Hypothesis"].astype(str) if "Hypothesis" in df.columns else df["Isotope"].astype(str).fillna("?")
    _cd_spec = df["Spectrum"].astype(str) if "Spectrum" in df.columns else pd.Series("?", index=df.index)
    _cd_conf = df["Confidence"].astype(float) if "Confidence" in df.columns else pd.Series(0.0, index=df.index)
    _cd_keys = _cd_hyp + "|" + _cd_spec
    conf_dict = dict(zip(_cd_keys.values, _cd_conf.values))

    # -- Activity traces for tracked isotopes --
    _act_traces = None
    if solver_cfg.trace_isotopes:
        _act_traces = {}
        for _tiso in solver_cfg.trace_isotopes:
            _tiso_s = str(_tiso).strip()
            _tmask = df["Isotope"].astype(str).str.strip() == _tiso_s
            if _tmask.any():
                for _tidx, _trow in df[_tmask].iterrows():
                    _trid = int(_trow.get("RowID", -1))
                    _tspec = str(_trow.get("Spectrum", "?"))
                    _thyp = str(_trow.get("Hypothesis", _tiso_s))
                    _tkey = f"{_thyp}|{_tspec}"
                    _a_row = float(row_metrics.loc[_trid, "A_row"]) if _trid in row_metrics.index else np.nan
                    _act_traces[_tkey] = {
                        "S1": float(_trow.get("S1_ActivityConsistency", np.nan)),
                        "A_row": _a_row,
                        "Confidence": float(_trow.get("Confidence", 0.0)),
                    }

    # -- Compute physics metrics for this iteration --
    _iter_max_chi2 = 0.0
    _iter_min_s8 = 1.0
    _has_multiline = False
    _has_multispectrum = False
    _pm_rids = df["RowID"].astype(int).values
    _rm_nlines_dict = row_metrics["NLines"].to_dict() if "NLines" in row_metrics.columns else {}
    _rm_chi2_dict = row_metrics["Chi2Red"].to_dict() if "Chi2Red" in row_metrics.columns else {}
    for _pi in range(n_rows):
        if not active_mask[_pi]:
            continue
        _prid = int(_pm_rids[_pi])
        _nlines = int(_rm_nlines_dict.get(_prid, 1))
        if _nlines >= 2:
            _has_multiline = True
            _chi2_val = float(_rm_chi2_dict.get(_prid, 0.0))
            if np.isfinite(_chi2_val):
                _iter_max_chi2 = max(_iter_max_chi2, _chi2_val)
    # S8: min among active multi-spectrum hypotheses
    _iso_specs_active: Dict[str, set] = {}
    _pm_isos = df["Isotope"].astype(str).str.strip().values
    _pm_specs = df["Spectrum"].astype(str).str.strip().values if "Spectrum" in df.columns else np.full(n_rows, "")
    for _pi in range(n_rows):
        if not active_mask[_pi]:
            continue
        _piso = str(_pm_isos[_pi])
        _pspec = str(_pm_specs[_pi])
        if _piso:
            _iso_specs_active.setdefault(_piso, set()).add(_pspec)
    _multi_spec_isos_iter = {iso for iso, specs in _iso_specs_active.items() if len(specs) >= 2}
    _pm_s8 = df["S8_DecayConsistency"].astype(float).values if "S8_DecayConsistency" in df.columns else np.full(n_rows, np.nan)
    for _pi in range(n_rows):
        if not active_mask[_pi]:
            continue
        _piso = str(_pm_isos[_pi])
        if _piso in _multi_spec_isos_iter:
            _has_multispectrum = True
            _s8_val = float(_pm_s8[_pi])
            if np.isfinite(_s8_val):
                _iter_min_s8 = min(_iter_min_s8, _s8_val)
    if not _has_multiline:
        _iter_max_chi2 = 0.0  # exempt
    if not _has_multispectrum:
        _iter_min_s8 = 1.0  # exempt

    _iter_physics_ok = (
        (_iter_max_chi2 < _PHY_CHI2_GATE or not _has_multiline)
        and (_iter_min_s8 > _PHY_S8_GATE or not _has_multispectrum)
        and (_last_max_conc_z < _PHY_CONCZ_GATE)
    )
    state["_iter_max_chi2"] = _iter_max_chi2
    state["_iter_min_s8"] = _iter_min_s8
    state["_has_multiline"] = _has_multiline
    state["_has_multispectrum"] = _has_multispectrum

    snapshot = IterationSnapshot(
        iteration=iteration,
        n_active=int(active_mask.sum()),
        n_pruned_this_iter=n_pruned,
        conf_mean=float(np.mean(active_confs_now)) if len(active_confs_now) > 0 else 0.0,
        conf_std=float(np.std(active_confs_now)) if len(active_confs_now) > 0 else 0.0,
        conf_min=float(np.min(active_confs_now)) if len(active_confs_now) > 0 else 0.0,
        conf_max=float(np.max(active_confs_now)) if len(active_confs_now) > 0 else 0.0,
        max_delta_conf=max_delta,
        pruned_isotopes=pruned_isos,
        pruned_reasons=pruned_reasons,
        confidence_values=conf_dict,
        activity_traces=_act_traces,
        n_oscillating=len(_oscillating_rids),
        n_coupled_oscillating=len(_oscillating_rids & _coupled_rids),
        damping_alpha=_damp_alpha if solver_cfg.damping_enabled else 1.0,
        max_conf_var=_max_conf_var,
        max_chi2_red=_iter_max_chi2,
        min_s8=_iter_min_s8,
        max_conc_z=_last_max_conc_z,
        physics_converged=_iter_physics_ok,
    )
    state["history"].append(snapshot)

    if verbose:
        _n_coupled_osc = len(_oscillating_rids) - len(_uncoupled_oscillating)
        _osc_str = (f", osc={len(_oscillating_rids)}"
                    f"({_n_coupled_osc} coupled)"
                    if _oscillating_rids else "")
        _var_str = f", var={_max_conf_var:.2e}" if _max_conf_var > 0 else ""
        _phy_str = (f", chi2={_iter_max_chi2:.1f}"
                    f", S8={_iter_min_s8:.2f}"
                    f", z={_last_max_conc_z:.1f}")
        status = (
            f"  Iter {iteration:2d}: "
            f"active={snapshot.n_active:3d}, "
            f"pruned={n_pruned:2d}, "
            f"Conf=[{snapshot.conf_min:.3f}, {snapshot.conf_max:.3f}] "
            f"mean={snapshot.conf_mean:.3f}, "
            f"max|dConf|={max_delta:.4f}"
            f"{_osc_str}{_var_str}{_phy_str}"
        )
        print(status)
        if pruned_isos:
            for iso_str, reason in zip(pruned_isos[:5], pruned_reasons[:5]):
                print(f"    PRUNED: {iso_str} -- {reason}")
            if len(pruned_isos) > 5:
                print(f"    ... and {len(pruned_isos) - 5} more")

    # -- Convergence detection (V20: sliding-window variance + oscillation gate) --
    should_break = False
    _min_conv_iter = max(solver_cfg.min_iters, 7)
    if iteration >= _min_conv_iter:
        # Oscillation gate: block convergence if too many *uncoupled* hypotheses oscillating
        _osc_gate_ok = True
        if solver_cfg.osc_gate_convergence and len(_uncoupled_oscillating) > solver_cfg.osc_gate_max_count:
            _osc_gate_ok = False

        # Variance-based convergence (V20) or legacy max|dConf| fallback
        if solver_cfg.convergence_var_tol >= 0:
            # V20: use sliding-window variance
            _conv_ok = (_max_conf_var < solver_cfg.convergence_var_tol
                        and n_pruned == 0 and _osc_gate_ok)
        else:
            # Legacy fallback: max|dConf| criterion
            _conv_ok = (max_delta < solver_cfg.convergence_tol
                        and n_pruned == 0 and _osc_gate_ok)

        # Late-iteration relaxed convergence
        _is_relaxed = False
        if (not _conv_ok and n_pruned == 0
                and iteration >= 2 * _min_conv_iter
                and solver_cfg.convergence_var_tol >= 0
                and _max_conf_var < solver_cfg.convergence_var_tol * 100):
            _conv_ok = True
            _is_relaxed = True

        # Physics checks: advisory only (logged, not blocking)
        _phy_relax = 2.0 if _is_relaxed else 1.0
        _phy_chi2_ok = (_iter_max_chi2 < _PHY_CHI2_GATE * _phy_relax or not _has_multiline)
        _phy_s8_ok = (_iter_min_s8 > _PHY_S8_GATE / _phy_relax or not _has_multispectrum)
        _phy_concz_ok = (_last_max_conc_z < _PHY_CONCZ_GATE * _phy_relax)
        _phy_gate_ok = _phy_chi2_ok and _phy_s8_ok and _phy_concz_ok

        convergence_count = state["convergence_count"]
        if _conv_ok:
            convergence_count += 1
        else:
            convergence_count = 0
        state["convergence_count"] = convergence_count

        if convergence_count >= solver_cfg.convergence_window:
            if verbose:
                _relaxed = (iteration >= 2 * _min_conv_iter
                            and _max_conf_var >= solver_cfg.convergence_var_tol)
                if solver_cfg.convergence_var_tol >= 0:
                    _conv_reason = f"max_var={_max_conf_var:.2e}"
                    if _relaxed:
                        _conv_reason += f" < {solver_cfg.convergence_var_tol*100:.1e} (relaxed)"
                    else:
                        _conv_reason += f" < {solver_cfg.convergence_var_tol:.1e}"
                else:
                    _conv_reason = f"max|dConf|={max_delta:.5f} < {solver_cfg.convergence_tol}"
                _phy_warns = []
                if not _phy_chi2_ok: _phy_warns.append(f"chi2={_iter_max_chi2:.1f}")
                if not _phy_s8_ok: _phy_warns.append(f"S8={_iter_min_s8:.3f}")
                if not _phy_concz_ok: _phy_warns.append(f"z={_last_max_conc_z:.1f}")
                _phy_suffix = f" (physics warnings: {', '.join(_phy_warns)})" if _phy_warns else ""
                print(f"  CONVERGED at iteration {iteration} ({_conv_reason}{_phy_suffix})")
            state["converged"] = True
            state["prev_conf"] = curr_conf.copy()
            return True, True  # converged=True, should_break=True

    state["prev_conf"] = curr_conf.copy()
    return False, False


def _do_mstep_and_antistarvation(
    state: dict,
    iteration: int,
    solver_cfg: IterativeSolverConfig,
) -> None:
    """
    M-step: redistribute counts using Confidence, then apply
    anti-starvation floor for multi-spectrum isotopes.
    Modifies *state* in-place.
    """
    df = state["df"]
    edges = state["edges"]
    active_mask = state["active_mask"]
    _anchored_rids = state["_anchored_rids"]
    _ANTI_STARVE_FLOOR = state["_ANTI_STARVE_FLOOR"]
    row_metrics = state["_row_metrics"]
    _damp_alpha = state["_damp_alpha"]

    # -- M-step: redistribute counts using Confidence --
    edges = _mstep_redistribute(
        edges, df, row_metrics, active_mask, solver_cfg,
        prev_frac_peak=state["_prev_frac_peak"],
        damping_alpha=_damp_alpha,
    )

    # -- Anti-starvation floor for multi-spectrum isotopes --
    if _anchored_rids and iteration < solver_cfg.max_iters - 1:
        frac_vals = edges["frac_peak"].values.copy()
        rid_vals = edges["RowID"].values.astype(int)
        pid_vals = edges["PeakID"].values
        changed = False

        _anchor_mask = np.array([r in _anchored_rids for r in rid_vals], dtype=bool)
        _needs_floor = _anchor_mask & (frac_vals < _ANTI_STARVE_FLOOR)
        if _needs_floor.any():
            frac_vals[_needs_floor] = _ANTI_STARVE_FLOOR
            changed = True

        if changed:
            # Re-normalize within each peak so fractions sum to 1.0
            edges["frac_peak"] = frac_vals
            wsum = edges.groupby("PeakID")["frac_peak"].transform("sum")
            edges["frac_peak"] = np.where(
                wsum > 0, edges["frac_peak"] / wsum, 0.0
            )
            # Reassign counts with corrected fractions
            edges["c_assigned"] = edges["PeakCounts"] * edges["frac_peak"]
            edges["u_assigned"] = np.where(
                edges["PeakUnc"].astype(float) > 0,
                edges["PeakUnc"] * edges["frac_peak"],
                np.sqrt(np.maximum(edges["c_assigned"], 1.0)),
            )

    # -- Capture frac_peak AFTER anti-starvation for next iteration's damping --
    state["_prev_frac_peak"] = edges["frac_peak"].values.copy()
    state["edges"] = edges


def _finalize_results(
    state: dict,
    solver_cfg: IterativeSolverConfig,
) -> SolverResult:
    """
    Post-loop cleanup: final scoring pass, partition uncertainty,
    stability uncertainty, pathway merging, valley detection,
    building SolverResult with confident/rejected DataFrames.
    """
    df = state["df"]
    edges = state["edges"]
    active_mask = state["active_mask"]
    history = state["history"]
    converged = state["converged"]
    verbose = state["verbose"]
    eff_func = state["eff_func"]
    get_eff_cached = state["get_eff_cached"]
    delta_e = state["delta_e"]
    spectra_dict = state["spectra_dict"]
    config = state["config"]
    _penalty_row_map = state["_penalty_row_map"]
    _activity_history = state["_activity_history"]
    _conf_delta_signs = state["_conf_delta_signs"]
    _conf_history = state["_conf_history"]
    _conc_history = state["_conc_history"]
    _oscillating_rids = state["_oscillating_rids"]
    _coupled_rids = state["_coupled_rids"]
    _max_conf_var = state.get("_max_conf_var", 0.0)
    _last_max_conc_z = state["_last_max_conc_z"]
    _PHY_CHI2_GATE = state["_PHY_CHI2_GATE"]
    _PHY_S8_GATE = state["_PHY_S8_GATE"]
    _PHY_CONCZ_GATE = state["_PHY_CONCZ_GATE"]
    n_rows = state["n_rows"]
    _iter_max_chi2 = state.get("_iter_max_chi2", 0.0)
    _iter_min_s8 = state.get("_iter_min_s8", 1.0)
    _has_multiline = state.get("_has_multiline", False)
    _has_multispectrum = state.get("_has_multispectrum", False)
    _uncoupled_oscillating = state.get("_uncoupled_oscillating", set())
    n_pruned = state.get("_n_pruned", 0)
    iteration = len(history) - 1 if history else 0

    n_iters = len(history)

    # -----------------------------------------------------------------
    # 6. Final scoring pass (to get clean final values)
    # -----------------------------------------------------------------
    edges, row_metrics = _estep_activities(edges, eff_func, solver_cfg)
    df = _compute_dynamic_scores(
        df, edges, row_metrics, spectra_dict,
        get_eff_cached, solver_cfg, delta_e, config,
    )
    # Use final-iteration weights (max dynamic boost)
    df = _compute_confidence(df, solver_cfg,
                             iteration=solver_cfg.max_iters - 1,
                             max_iters=solver_cfg.max_iters)

    # Apply penalties to final Confidence
    if _penalty_row_map:
        conf_vals = df["Confidence"].values.copy()
        for ridx, pen in _penalty_row_map.items():
            conf_vals[ridx] *= pen
        df["Confidence"] = np.clip(conf_vals, 0.0, 1.0)

    # -----------------------------------------------------------------
    # 6b. EM partition uncertainty
    # -----------------------------------------------------------------
    if not edges.empty:
        frac = edges["frac_peak"].values.astype(float)
        peak_c = edges["PeakCounts"].values.astype(float)
        u_partition = np.abs(peak_c) * np.sqrt(
            np.clip(frac * (1.0 - frac), 0.0, 0.25)
        )
        u_stat = edges["u_assigned"].values.astype(float)
        edges["u_assigned"] = np.sqrt(u_stat ** 2 + u_partition ** 2)
        # Re-run E-step with inflated uncertainties
        edges, row_metrics = _estep_activities(edges, eff_func, solver_cfg)

    # -----------------------------------------------------------------
    # 6c. EM stability uncertainty (V20)
    # -----------------------------------------------------------------
    _stability_unc_map: Dict[int, float] = {}
    if solver_cfg.stability_unc_enabled and _activity_history and not row_metrics.empty:
        _s_lookback = solver_cfg.stability_unc_lookback
        _s_min = solver_cfg.stability_unc_min_iters
        for _rid_su, _ah_list in _activity_history.items():
            _recent = _ah_list[-_s_lookback:]
            _valid = [a for a in _recent if np.isfinite(a) and a > 0]
            if len(_valid) >= _s_min:
                _stability_unc_map[_rid_su] = float(np.std(_valid))
        # Inject into row_metrics: dA_row = sqrt(dA_row^2 + u_stability^2)
        if _stability_unc_map:
            _da_vals = row_metrics["dA_row"].values.copy().astype(float)
            for _idx_su in range(len(row_metrics)):
                _rid_su2 = int(row_metrics.index[_idx_su])
                _u_stab = _stability_unc_map.get(_rid_su2, 0.0)
                if _u_stab > 0 and np.isfinite(_da_vals[_idx_su]):
                    _da_vals[_idx_su] = np.sqrt(_da_vals[_idx_su] ** 2 + _u_stab ** 2)
            row_metrics["dA_row"] = _da_vals

    # Attach refined activity to hypothesis DataFrame
    if not row_metrics.empty:
        rm = row_metrics.reset_index()
        rm = rm.rename(columns={
            "A_row": "AvgActivity_iterative",
            "dA_row": "AvgActivityUnc_iterative",
            "Chi2Red": "Chi2Red_iterative",
            "EvidenceLines": "EvidenceLines_iterative",
            "EvidenceMass": "EvidenceMass_iterative",
            "NLines": "NLines_iterative",
        })
        df = df.merge(rm, on="RowID", how="left")

    # Mark active/pruned
    df["Active"] = df["RowID"].apply(lambda x: bool(active_mask[int(x)]) if int(x) < len(active_mask) else False)
    df["PruneIteration"] = -1  # -1 = never pruned

    # Reconstruct prune iteration from history
    pruned_at = {}
    for snap in history:
        for iso_str in snap.pruned_isotopes:
            pruned_at[iso_str] = snap.iteration

    # -----------------------------------------------------------------
    # 6d. Post-solver pathway merge (V20)
    # -----------------------------------------------------------------
    _score_cols = [c for c in df.columns if c.startswith("S") and "_" in c
                   and c not in ("Spectrum",)]
    _merge_count = 0
    _merged_rids = set()  # RowIDs that were folded into a primary

    if "ParentType" in df.columns and "Isotope" in df.columns:
        active_df = df[df["Active"]]
        for (iso, spec), grp in active_df.groupby(["Isotope", "Spectrum"]):
            if len(grp) <= 1:
                continue  # no duplicates

            # Choose primary pathway:
            # Prefer (n,γ) over (n,p) when the (n,γ) parent has nonzero
            # natural abundance, because (n,γ) is the dominant NAA reaction
            # and (n,p) parents (often noble gases) are typically absent from
            # the sample.  Fall back to highest confidence if no (n,γ) exists.
            grp = grp.sort_values("Confidence", ascending=False)
            _ng_mask = grp["ParentType"].astype(str).str.strip().str.lower() == "n,gamma"
            _ng_rows = grp[_ng_mask]
            if not _ng_rows.empty:
                # Check (n,γ) parent has real abundance
                _ng_abun = _ng_rows.iloc[0].get("ParentAbun", 0)
                if _ng_abun is not None and float(_ng_abun) > 0:
                    primary_idx = _ng_rows.index[0]
                else:
                    primary_idx = grp.index[0]  # fallback to highest conf
            else:
                primary_idx = grp.index[0]  # no (n,γ) pathway exists
            secondary_idxs = grp.index.difference([primary_idx])

            # Build pathway breakdown string
            _pw_parts = []
            _total_c = 0.0
            for _midx in grp.index:
                _mrow = df.loc[_midx]
                _pt = str(_mrow.get("ParentType", "?"))
                _pi = str(_mrow.get("ParentIsotope", "?"))
                # Sum c_assigned from edges for this RowID
                _mrid = int(_mrow.get("RowID", -1))
                _mc = 0.0
                if not edges.empty:
                    _me = edges[edges["RowID"] == _mrid]
                    if not _me.empty and "c_assigned" in _me.columns:
                        _mc = float(np.nansum(_me["c_assigned"].values.astype(float)))
                _pw_parts.append((_pt, _pi, _mc, _midx))
                _total_c += _mc

            # Pathway breakdown label
            if _total_c > 0:
                pw_str = " + ".join(
                    f"{pt}({pi}, {c/_total_c:.0%})"
                    for pt, pi, c, _ in sorted(_pw_parts, key=lambda x: -x[2])
                )
            else:
                pw_str = " + ".join(f"{pt}({pi})" for pt, pi, _, _ in _pw_parts)

            # Merge into primary: take max of each score, sum activity
            for sc in _score_cols:
                if sc in df.columns:
                    vals = grp[sc].values
                    finite_vals = vals[np.isfinite(vals.astype(float))]
                    if len(finite_vals) > 0:
                        df.loc[primary_idx, sc] = float(np.max(finite_vals))

            # Confidence = max (the isotope is present if ANY pathway says so)
            df.loc[primary_idx, "Confidence"] = float(grp["Confidence"].max())

            # Activity: weighted mean by c_assigned (both pathways contribute)
            _activities = []
            _weights_a = []
            for _midx in grp.index:
                _a = df.loc[_midx].get("AvgActivity_iterative", np.nan)
                _mrid = int(df.loc[_midx].get("RowID", -1))
                _mc = 0.0
                if not edges.empty:
                    _me = edges[edges["RowID"] == _mrid]
                    if not _me.empty and "c_assigned" in _me.columns:
                        _mc = float(np.nansum(_me["c_assigned"].values.astype(float)))
                if np.isfinite(_a) and _a > 0 and _mc > 0:
                    _activities.append(float(_a))
                    _weights_a.append(_mc)
            if _activities:
                _wa = np.array(_weights_a)
                _wa /= _wa.sum()
                df.loc[primary_idx, "AvgActivity_iterative"] = float(
                    np.average(_activities, weights=_wa))

            # Parent corroboration
            _detected_elts = set()
            _spec_active = active_df[active_df["Spectrum"] == spec]
            for _diso in _spec_active["Isotope"].unique():
                _de, _, _ = parse_isotope(str(_diso))
                if _de:
                    _detected_elts.add(_de)
            _parent_corr_parts = []
            for _pt, _pi, _mc, _midx in _pw_parts:
                _pe, _, _ = parse_isotope(str(_pi)) if _pi and _pi != "?" else (None, None, None)
                _corr = _pe in _detected_elts if _pe else False
                _parent_corr_parts.append((_pt, _pi, _corr))
            _corr_str = "; ".join(
                f"{pt}({pi})={'Y' if c else 'N'}"
                for pt, pi, c in _parent_corr_parts
            )

            # Tag primary
            df.loc[primary_idx, "PathwayMerged"] = True
            df.loc[primary_idx, "PathwayBreakdown"] = pw_str
            df.loc[primary_idx, "PathwayCount"] = len(grp)
            df.loc[primary_idx, "ParentCorroboration"] = _corr_str

            # Deactivate secondaries (they're folded into primary)
            for _sidx in secondary_idxs:
                _srid = int(df.loc[_sidx].get("RowID", -1))
                df.loc[_sidx, "Active"] = False
                _merged_rids.add(_srid)
                if _srid < len(active_mask):
                    active_mask[_srid] = False

            _merge_count += 1

        if verbose and _merge_count > 0:
            print(f"\n  Pathway merge: {_merge_count} isotope x spectrum groups merged "
                  f"({len(_merged_rids)} secondary rows folded)")

    # Ensure PathwayMerged column exists even if no merges happened
    if "PathwayMerged" not in df.columns:
        df["PathwayMerged"] = False
    if "PathwayBreakdown" not in df.columns:
        df["PathwayBreakdown"] = ""
    if "PathwayCount" not in df.columns:
        df["PathwayCount"] = 1
    if "ParentCorroboration" not in df.columns:
        df["ParentCorroboration"] = ""
    df["PathwayMerged"] = df["PathwayMerged"].fillna(False)
    df["PathwayBreakdown"] = df["PathwayBreakdown"].fillna("")
    df["PathwayCount"] = df["PathwayCount"].fillna(1).astype(int)

    # -----------------------------------------------------------------
    # 7. Valley detection
    # -----------------------------------------------------------------
    _veto_floor = solver_cfg.soft_veto_penalty + 0.01  # 0.06 by default
    _valley_mask = df["Active"] & (df["Confidence"] >= _veto_floor)
    active_confs = df.loc[_valley_mask, "Confidence"].values
    valley, valley_method = detect_valley(active_confs, solver_cfg)

    if verbose:
        print(f"\n  Valley cutoff: {valley:.3f} (method: {valley_method})")
        n_above = int((active_confs >= valley).sum())
        n_below = int((active_confs < valley).sum())
        print(f"  Above valley (confident): {n_above}")
        print(f"  Below valley (rejected):  {n_below}")
        print(f"  Already pruned:           {int((~active_mask).sum())}")

    # -----------------------------------------------------------------
    # 8. Split into confident vs rejected
    # -----------------------------------------------------------------
    confident_mask = df["Active"] & (df["Confidence"] >= valley)
    rejected_mask = ~confident_mask

    confident_df = df[confident_mask].copy()
    rejected_df = df[rejected_mask].copy()

    # Tag rejection reason
    rejected_df["RejectionReason"] = "below_valley"
    rejected_df.loc[~rejected_df["Active"], "RejectionReason"] = "pruned"

    if verbose:
        print(f"\n  === CONFIDENT ISOTOPES ({len(confident_df)}) ===")
        if not confident_df.empty:
            show_cols = [c for c in [
                "Spectrum", "Isotope", "Hypothesis", "Confidence",
                "S1_ActivityConsistency", "S2_BRMatch",
                "S6_TimingPlausibility", "S7_ParentPlausibility",
                "S8_DecayConsistency", "S9_ProductionRate",
                "S10_MetastableFeeding", "S11_SignalCoverage",
                "S12_AssignedCountMass",
                "S_deconv_CountCompetition",
                "S_matrix",
                "AvgActivity_iterative",
            ] if c in confident_df.columns]
            print(confident_df.sort_values("Confidence", ascending=False)[show_cols].to_string(index=False))

    # -----------------------------------------------------------------
    # 9. Tag __BG__ edges and report absorption
    # -----------------------------------------------------------------
    bg_mask = edges["RowID"].values == _BG_ROW_ID
    edges["IsBG"] = bg_mask

    if verbose and bg_mask.any():
        bg_edges = edges[bg_mask]
        total_bg_counts = float(bg_edges["c_assigned"].sum())
        total_all_counts = float(edges["PeakCounts"].drop_duplicates().sum()) if not edges.empty else 1.0
        mean_bg_frac = float(bg_edges["frac_peak"].mean())
        max_bg_frac = float(bg_edges["frac_peak"].max())
        print(f"\n  === BACKGROUND SINK SUMMARY ===")
        print(f"  Total counts absorbed by __BG__: {total_bg_counts:,.0f}")
        print(f"  Mean BG fraction per peak:       {mean_bg_frac:.3f}")
        print(f"  Max  BG fraction (single peak):  {max_bg_frac:.3f}")
        # Show peaks where BG dominates (>30% of counts)
        high_bg = bg_edges[bg_edges["frac_peak"] > 0.30]
        if not high_bg.empty:
            print(f"  Peaks with >30% BG absorption:   {len(high_bg)}")
            for _, bgr in high_bg.sort_values("frac_peak", ascending=False).head(10).iterrows():
                print(f"    {bgr['PeakEnergy']:.1f} keV [{bgr['Spectrum']}]: "
                      f"BG={bgr['frac_peak']:.1%} of {bgr['PeakCounts']:.0f} counts")

    # === CONVERGENCE GATE DIAGNOSTICS (final state) ===
    if verbose and not converged:
        _diag_min_iter = max(solver_cfg.min_iters, 7)
        _diag_osc_ok = True
        _diag_uncoupled = _oscillating_rids - _coupled_rids
        if solver_cfg.osc_gate_convergence and len(_diag_uncoupled) > solver_cfg.osc_gate_max_count:
            _diag_osc_ok = False
        _diag_var_ok = (_max_conf_var < solver_cfg.convergence_var_tol) if solver_cfg.convergence_var_tol >= 0 else True
        _diag_prune_ok = (n_pruned == 0)
        _diag_phy_chi2 = (_iter_max_chi2 < _PHY_CHI2_GATE)
        _diag_phy_s8 = (_iter_min_s8 > _PHY_S8_GATE)
        _diag_phy_z = (_last_max_conc_z < _PHY_CONCZ_GATE)
        print(f"  === CONVERGENCE GATES (final iter {iteration}) ===")
        print(f"  Variance:  {_max_conf_var:.2e} < {solver_cfg.convergence_var_tol:.2e} = {_diag_var_ok}")
        print(f"  Osc gate:  uncoupled_osc={len(_diag_uncoupled)} <= {solver_cfg.osc_gate_max_count} = {_diag_osc_ok}")
        print(f"  Pruning:   n_pruned={n_pruned} == 0 = {_diag_prune_ok}")
        print(f"  Physics:   chi2={_iter_max_chi2:.1f}<{_PHY_CHI2_GATE}={_diag_phy_chi2}, "
              f"S8={_iter_min_s8:.3f}>{_PHY_S8_GATE}={_diag_phy_s8}, "
              f"z={_last_max_conc_z:.1f}<{_PHY_CONCZ_GATE}={_diag_phy_z}")
        print(f"  Relaxed eligible: iter={iteration} >= {2 * _diag_min_iter} = {iteration >= 2 * _diag_min_iter}")
        if solver_cfg.convergence_var_tol >= 0:
            _diag_relax_var = _max_conf_var < solver_cfg.convergence_var_tol * 100
            print(f"  Relaxed var: {_max_conf_var:.2e} < {solver_cfg.convergence_var_tol * 100:.2e} = {_diag_relax_var}")
        print(f"  Oscillating RIDs ({len(_oscillating_rids)}): {sorted(_oscillating_rids)[:20]}")
        print(f"  Coupled RIDs ({len(_coupled_rids)}): {sorted(_coupled_rids)[:20]}")
        # Identify the blocking gate(s)
        _blockers = []
        if not _diag_var_ok: _blockers.append("VARIANCE")
        if not _diag_osc_ok: _blockers.append("OSCILLATION")
        if not _diag_prune_ok: _blockers.append("PRUNING")
        if not (_diag_phy_chi2 and _diag_phy_s8 and _diag_phy_z):
            _phy_blockers = []
            if not _diag_phy_chi2: _phy_blockers.append(f"chi2={_iter_max_chi2:.1f}")
            if not _diag_phy_s8: _phy_blockers.append(f"S8={_iter_min_s8:.3f}")
            if not _diag_phy_z: _phy_blockers.append(f"z={_last_max_conc_z:.1f}")
            _blockers.append(f"PHYSICS({','.join(_phy_blockers)})")
        print(f"  BLOCKING: {' + '.join(_blockers) if _blockers else 'NONE (should have converged?)'}")

    # Final renormalization
    _final_active_rids = set(df.loc[df["Active"], "RowID"].astype(int).values)
    _pruned_mask = ~edges["RowID"].isin(_final_active_rids) & ~edges["IsBG"]
    edges.loc[_pruned_mask, "w_edge"] = 0.0
    edges.loc[_pruned_mask, "frac_peak"] = 0.0
    _wsum_final = edges.groupby("PeakID")["w_edge"].transform("sum")
    edges["frac_peak"] = np.where(_wsum_final > 0, edges["w_edge"] / _wsum_final, 0.0)
    edges["c_assigned"] = edges["PeakCounts"] * edges["frac_peak"]
    edges["u_assigned"] = np.where(
        edges["PeakUnc"].astype(float) > 0,
        edges["PeakUnc"] * edges["frac_peak"],
        np.sqrt(np.maximum(edges["c_assigned"], 1.0)),
    )

    # Keep all edges (including BG) -- tagged with IsBG and Active
    active_rids = set(df.loc[df["Active"], "RowID"].astype(int).values)
    edges["Active"] = edges["RowID"].isin(active_rids) | edges["IsBG"]

    # -----------------------------------------------------------------
    # 10. Package result
    # -----------------------------------------------------------------
    # Build oscillation_info: {RowID: n_sign_flips}
    _oscillation_info: Dict[int, int] = {}
    for _rid_oi, _signs_oi in _conf_delta_signs.items():
        _n_f = 0
        for _si_oi in range(1, len(_signs_oi)):
            if (_signs_oi[_si_oi] != 0 and _signs_oi[_si_oi - 1] != 0
                    and _signs_oi[_si_oi] != _signs_oi[_si_oi - 1]):
                _n_f += 1
        _oscillation_info[_rid_oi] = _n_f

    # Compute final physics metrics from last snapshot
    _final_max_chi2 = history[-1].max_chi2_red if history else 0.0
    _final_min_s8 = history[-1].min_s8 if history else 1.0
    _final_max_conc_z = history[-1].max_conc_z if history else 0.0
    _final_phy_ok = history[-1].physics_converged if history else True

    if verbose:
        print(f"\n  === PHYSICS CONSISTENCY ===")
        _chi2_sym = "\u2713" if _final_max_chi2 < _PHY_CHI2_GATE else "\u2717"
        _s8_sym = "\u2713" if _final_min_s8 > _PHY_S8_GATE else "\u2717"
        _z_sym = "\u2713" if _final_max_conc_z < _PHY_CONCZ_GATE else "\u2717"
        print(f"  {_chi2_sym} Chi2Red gate:  max={_final_max_chi2:.2f}  (limit {_PHY_CHI2_GATE:.1f})")
        print(f"  {_s8_sym} S8 decay gate: min={_final_min_s8:.3f} (limit {_PHY_S8_GATE:.2f})")
        print(f"  {_z_sym} Conc z-score:  max={_final_max_conc_z:.2f}  (limit {_PHY_CONCZ_GATE:.1f})")
        _overall = "\u2713 ALL OK" if _final_phy_ok else "\u26a0 ADVISORY WARNINGS"
        print(f"  Overall: {_overall} (advisory, does not block convergence)")

    return SolverResult(
        scored_df=df,
        valley_cutoff=valley,
        confident_df=confident_df,
        rejected_df=rejected_df,
        edges_df=edges,
        history=history,
        valley_method_used=valley_method,
        converged=converged,
        n_iters=n_iters,
        activity_history=_activity_history,
        stability_unc_map=_stability_unc_map if _stability_unc_map else None,
        oscillation_info=_oscillation_info if _oscillation_info else None,
        conf_history=_conf_history if _conf_history else None,
        prov_conc_history=_conc_history if _conc_history else None,
        physics_converged=_final_phy_ok,
        final_max_chi2=_final_max_chi2,
        final_min_s8=_final_min_s8,
        final_max_conc_z=_final_max_conc_z,
    )


def iterative_solve(
    hypotheses_df: pd.DataFrame,
    peaks_df: pd.DataFrame,
    spectra_dict: Dict[str, Any],
    eff_func: Any,
    config: Any,
    solver_cfg: Optional[IterativeSolverConfig] = None,
    meta_bin_isotopes: Optional[set] = None,
    confidence_penalties: Optional[Dict[tuple, float]] = None,
    verbose: bool = True,
    nuclear_data: Optional[Dict[str, Any]] = None,
    sample_mass_g: Optional[float] = None,
) -> SolverResult:
    """
    Run the iterative confidence-deconvolution EM solver.

    Parameters
    ----------
    hypotheses_df : pd.DataFrame
        Output of expand_parent_hypotheses().
    peaks_df : pd.DataFrame
        From build_peaks_df_from_peak_tables().
    spectra_dict : dict
        {spectrum_label: becquerel.Spectrum}
    eff_func : Any
        Efficiency object with get_eff(E) method.
    config : NAAConfig
        Pipeline config.
    solver_cfg : IterativeSolverConfig, optional
    meta_bin_isotopes : set, optional
        Metastable isotopes detected in traceable_meta bin.
    confidence_penalties : dict, optional
        {(Isotope, Spectrum): penalty_factor} where penalty_factor in [0, 1].
        Applied as a persistent multiplicative modifier on Confidence every
        iteration. Used by the concentration feedback loop to penalize
        hypotheses whose concentrations are physically implausible.
    verbose : bool

    Returns
    -------
    SolverResult
        Contains scored_df, valley_cutoff, confident_df, rejected_df,
        edges_df, history, valley_method_used, converged, n_iters.
    """
    if solver_cfg is None:
        solver_cfg = IterativeSolverConfig()

    # -- Initialize all solver state --
    state = _initialize_solver_state(
        hypotheses_df, peaks_df, spectra_dict, eff_func, config,
        solver_cfg, meta_bin_isotopes, confidence_penalties,
        verbose, nuclear_data, sample_mass_g,
    )

    # Handle early-return cases (empty hypotheses or empty edge table)
    if state is None or "early_return" in state:
        return state["early_return"]

    # -- Main iteration loop --
    for iteration in range(solver_cfg.max_iters):
        # E-step + scoring + penalties
        _run_single_iteration(state, iteration, solver_cfg)

        # Convergence check + pruning + snapshot
        converged, should_break = _check_convergence_state(
            state, solver_cfg, iteration,
        )
        if should_break:
            break

        # M-step + anti-starvation
        _do_mstep_and_antistarvation(state, iteration, solver_cfg)

    # -- Post-loop finalization --
    return _finalize_results(state, solver_cfg)



# =====================================================================
#  Contested Peaks Summary
# =====================================================================

def print_contested_peaks_summary(
    edges_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    min_claimants: int = 2,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Print a summary of peaks shared by 2+ isotopes (excluding __BG__).

    For each contested peak, shows:
      - Energy (keV), total counts, spectrum
      - Claimants with their share (%), confidence, and signal mass (counts × frac)

    Parameters
    ----------
    edges_df : pd.DataFrame
        Final edge table from SolverResult.edges_df.
    scored_df : pd.DataFrame
        Final scored DataFrame from SolverResult.scored_df.
    min_claimants : int
        Minimum number of non-BG claimants to consider "contested".
    top_n : int
        Show top N most contested peaks (by number of claimants).

    Returns
    -------
    pd.DataFrame
        Summary table with columns: PeakEnergy, Spectrum, TotalCounts,
        NumClaimants, Claimants (list of dicts with Isotope, Share%, Conf, Mass).
    """
    if edges_df is None or edges_df.empty:
        print("No edges to analyze.")
        return pd.DataFrame()

    # Filter out __BG__ edges
    real_edges = edges_df[edges_df["RowID"] != _BG_ROW_ID]
    if real_edges.empty:
        print("No real (non-BG) edges found.")
        return pd.DataFrame()

    # Build confidence lookup from scored_df
    conf_lookup = {}
    iso_lookup = {}
    if scored_df is not None and not scored_df.empty:
        _cl_rids = scored_df["RowID"].astype(int).values
        _cl_confs = scored_df["Confidence"].astype(float).values if "Confidence" in scored_df.columns else np.zeros(len(scored_df))
        _cl_isos = scored_df["Isotope"].astype(str).values if "Isotope" in scored_df.columns else np.full(len(scored_df), "?")
        conf_lookup = dict(zip(_cl_rids, _cl_confs))
        iso_lookup = dict(zip(_cl_rids, _cl_isos))

    # Group by PeakID and find contested peaks
    contested_rows = []
    for pid, grp in real_edges.groupby("PeakID", sort=False):
        unique_rids = grp["RowID"].unique()
        if len(unique_rids) < min_claimants:
            continue

        energy = float(grp["PeakEnergy"].iloc[0])
        spectrum = str(grp["Spectrum"].iloc[0])
        total_counts = float(grp["PeakCounts"].iloc[0])

        claimants = []
        for _, edge in grp.sort_values("frac_peak", ascending=False).iterrows():
            rid = int(edge["RowID"])
            iso = iso_lookup.get(rid, str(edge.get("Isotope", "?")))
            frac = float(edge.get("frac_peak", 0.0))
            conf = conf_lookup.get(rid, 0.0)
            signal_mass = frac * total_counts
            claimants.append({
                "Isotope": iso,
                "Share_pct": round(frac * 100, 1),
                "Confidence": round(conf, 3),
                "SignalMass": round(signal_mass, 0),
            })

        contested_rows.append({
            "PeakEnergy_keV": round(energy, 1),
            "Spectrum": spectrum,
            "TotalCounts": round(total_counts, 0),
            "NumClaimants": len(claimants),
            "Claimants": claimants,
        })

    if not contested_rows:
        print("No contested peaks found.")
        return pd.DataFrame()

    # Sort by number of claimants, then by total counts
    contested_rows.sort(key=lambda x: (-x["NumClaimants"], -x["TotalCounts"]))

    # Print summary
    print(f"\n{'='*72}")
    print(f"  CONTESTED PEAKS SUMMARY ({len(contested_rows)} peaks shared by {min_claimants}+ isotopes)")
    print(f"{'='*72}")

    for i, row in enumerate(contested_rows[:top_n]):
        print(f"\n  {row['PeakEnergy_keV']:>7.1f} keV  [{row['Spectrum']}]  "
              f"Total: {row['TotalCounts']:,.0f} counts  "
              f"({row['NumClaimants']} claimants)")
        print(f"  {'─'*60}")
        for cl in row["Claimants"]:
            bar_len = int(cl["Share_pct"] / 2.5)  # 40 chars = 100%
            bar = "█" * bar_len
            print(f"    {cl['Isotope']:14s}  {cl['Share_pct']:5.1f}%  "
                  f"Conf={cl['Confidence']:.3f}  "
                  f"Mass={cl['SignalMass']:>8,.0f}  {bar}")

    if len(contested_rows) > top_n:
        print(f"\n  ... and {len(contested_rows) - top_n} more contested peaks")

    print(f"\n{'='*72}")

    return pd.DataFrame(contested_rows)


# =====================================================================
#  Visualization helpers
# =====================================================================

def plot_convergence(
    result: SolverResult,
    figsize: Tuple[float, float] = (16, 12),
    show_pruned: bool = True,
    highlight_isotopes: Optional[List[str]] = None,
) -> Any:
    """
    Plot convergence diagnostics: confidence evolution, valley formation,
    and pruning history.

    Parameters
    ----------
    result : SolverResult
        Output of iterative_solve().
    figsize : tuple
        Figure size.
    show_pruned : bool
        Show pruned isotopes in the trajectory plot.
    highlight_isotopes : list of str, optional
        Isotope names to highlight in bold traces.

    Returns
    -------
    matplotlib Figure
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
    except ImportError:
        logger.warning("matplotlib not available; cannot plot convergence.")
        return None

    history = result.history
    if not history:
        logger.warning("No iteration history; nothing to plot.")
        return None

    n_iters = len(history)

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(
        "Iterative Confidence-Deconvolution Convergence",
        fontsize=14, fontweight="bold",
    )

    # -----------------------------------------------------------------
    # Panel 1: Confidence trajectories (top-left)
    # -----------------------------------------------------------------
    ax1 = axes[0, 0]

    # Collect all hypothesis keys across all iterations
    all_keys = set()
    for snap in history:
        all_keys.update(snap.confidence_values.keys())

    # Build trajectories: {key: [conf_iter0, conf_iter1, ...]}
    trajectories = {}
    for key in all_keys:
        traj = []
        for snap in history:
            traj.append(snap.confidence_values.get(key, np.nan))
        trajectories[key] = traj

    # Determine which isotopes to highlight
    highlight_set = set()
    if highlight_isotopes:
        for h_iso in highlight_isotopes:
            for key in all_keys:
                if h_iso.lower() in key.lower():
                    highlight_set.add(key)

    # Plot all trajectories (faint)
    iters_x = list(range(n_iters))
    for key, traj in trajectories.items():
        is_highlight = key in highlight_set
        is_confident = key in [
            f"{row.get('Hypothesis', row.get('Isotope', '?'))}|{row.get('Spectrum', '?')}"
            for _, row in result.confident_df.iterrows()
        ] if not result.confident_df.empty else False

        color = "tab:blue" if is_confident else "tab:red"
        alpha = 0.8 if is_highlight else 0.15
        lw = 2.5 if is_highlight else 0.5
        zorder = 10 if is_highlight else 1

        ax1.plot(iters_x, traj, color=color, alpha=alpha, lw=lw, zorder=zorder)

        # Label highlighted traces
        if is_highlight:
            label_text = key.split("|")[0]  # Hypothesis part
            last_val = next((t for t in reversed(traj) if np.isfinite(t)), np.nan)
            if np.isfinite(last_val):
                ax1.annotate(
                    label_text, (n_iters - 1, last_val),
                    fontsize=7, fontweight="bold",
                    xytext=(5, 0), textcoords="offset points",
                )

    # Valley line
    ax1.axhline(result.valley_cutoff, color="green", ls="--", lw=1.5,
                label=f"Valley = {result.valley_cutoff:.3f}")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Confidence")
    ax1.set_title("Confidence Trajectories")
    ax1.legend(fontsize=8)
    ax1.set_ylim(-0.02, 1.02)

    # -----------------------------------------------------------------
    # Panel 2: Confidence distribution at final iteration (top-right)
    # -----------------------------------------------------------------
    ax2 = axes[0, 1]
    final_confs = result.scored_df.loc[result.scored_df["Active"], "Confidence"].values
    all_confs = result.scored_df["Confidence"].values

    if len(final_confs) > 0:
        ax2.hist(final_confs, bins=30, range=(0, 1), alpha=0.7,
                 color="steelblue", edgecolor="white", label="Active")
    if len(all_confs) > len(final_confs):
        pruned_confs = result.scored_df.loc[~result.scored_df["Active"], "Confidence"].values
        if len(pruned_confs) > 0:
            ax2.hist(pruned_confs, bins=30, range=(0, 1), alpha=0.4,
                     color="salmon", edgecolor="white", label="Pruned")

    ax2.axvline(result.valley_cutoff, color="green", ls="--", lw=2,
                label=f"Valley = {result.valley_cutoff:.3f}")
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Count")
    ax2.set_title(f"Final Distribution (method: {result.valley_method_used})")
    ax2.legend(fontsize=8)

    # -----------------------------------------------------------------
    # Panel 3: Convergence metrics (bottom-left)
    # -----------------------------------------------------------------
    ax3 = axes[1, 0]
    means = [s.conf_mean for s in history]
    stds = [s.conf_std for s in history]
    maxdeltas = [s.max_delta_conf for s in history]
    n_actives = [s.n_active for s in history]

    ax3.plot(iters_x, maxdeltas, "o-", color="tab:orange", label="max|dConf|", markersize=4)
    ax3.axhline(result.scored_df.attrs.get("convergence_tol", 0.01),
                color="gray", ls=":", alpha=0.5)
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("max |delta Confidence|", color="tab:orange")
    ax3.tick_params(axis="y", labelcolor="tab:orange")

    ax3b = ax3.twinx()
    ax3b.plot(iters_x, n_actives, "s-", color="tab:purple", label="Active rows", markersize=4)
    ax3b.set_ylabel("Active hypotheses", color="tab:purple")
    ax3b.tick_params(axis="y", labelcolor="tab:purple")

    ax3.set_title("Convergence Metrics")
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

    # -----------------------------------------------------------------
    # Panel 4: Pruning timeline (bottom-right)
    # -----------------------------------------------------------------
    ax4 = axes[1, 1]
    prune_counts = [s.n_pruned_this_iter for s in history]
    cumulative = np.cumsum(prune_counts)

    ax4.bar(iters_x, prune_counts, color="coral", alpha=0.7, label="Pruned this iter")
    ax4.plot(iters_x, cumulative, "o-", color="darkred", markersize=4, label="Cumulative pruned")
    ax4.set_xlabel("Iteration")
    ax4.set_ylabel("Hypotheses pruned")
    ax4.set_title("Pruning Timeline")
    ax4.legend(fontsize=8)

    plt.tight_layout()
    return fig


def plot_isotope_detail(
    result: SolverResult,
    isotope: str,
    figsize: Tuple[float, float] = (14, 6),
) -> Any:
    """
    Plot detailed convergence for a single isotope across all spectra.

    Shows confidence evolution and subscore breakdown.

    Parameters
    ----------
    result : SolverResult
    isotope : str
        Isotope name (e.g., "Na24", "Br82").
    figsize : tuple

    Returns
    -------
    matplotlib Figure
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    history = result.history
    if not history:
        return None

    # Find all keys matching this isotope
    matching_keys = []
    for key in history[0].confidence_values.keys():
        if isotope.lower() in key.lower().split("|")[0]:
            matching_keys.append(key)

    if not matching_keys:
        print(f"No trajectories found for isotope '{isotope}'")
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(f"Isotope Detail: {isotope}", fontsize=13, fontweight="bold")

    n_iters = len(history)
    iters_x = list(range(n_iters))
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(matching_keys), 1)))

    # Left panel: confidence trajectories for this isotope
    for i, key in enumerate(matching_keys):
        traj = [snap.confidence_values.get(key, np.nan) for snap in history]
        ax1.plot(iters_x, traj, "o-", color=colors[i % len(colors)],
                 label=key, markersize=4, lw=2)

    ax1.axhline(result.valley_cutoff, color="green", ls="--", lw=1.5,
                label=f"Valley={result.valley_cutoff:.3f}")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Confidence")
    ax1.set_title("Confidence Evolution")
    ax1.legend(fontsize=7, loc="best")
    ax1.set_ylim(-0.02, 1.02)

    # Right panel: final subscore breakdown
    iso_rows = result.scored_df[
        result.scored_df["Isotope"].astype(str).str.lower() == isotope.lower()
    ]
    if iso_rows.empty:
        ax2.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax2.transAxes)
    else:
        score_cols = [c for c in [
            "S1_ActivityConsistency", "S2_BRMatch", "S3_ActivityRobustness",
            "S4_SignalStrength", "S5_BRepsilonCorrelation",
            "S6_TimingPlausibility", "S7_ParentPlausibility",
            "S8_DecayConsistency", "S9_ProductionRate",
            "S10_MetastableFeeding", "S_deconv_CountCompetition",
            "S_matrix",
        ] if c in iso_rows.columns]

        x_pos = np.arange(len(score_cols))
        bar_width = 0.8 / max(len(iso_rows), 1)

        for j, (_, row) in enumerate(iso_rows.iterrows()):
            vals = [float(row.get(c, 0.0)) for c in score_cols]
            spec = str(row.get("Spectrum", "?"))
            hyp = str(row.get("Hypothesis", ""))
            label = f"{spec} ({hyp})" if hyp else spec
            ax2.bar(x_pos + j * bar_width, vals, bar_width,
                    color=colors[j % len(colors)], alpha=0.8, label=label)

        ax2.set_xticks(x_pos + bar_width * max(len(iso_rows) - 1, 0) / 2)
        ax2.set_xticklabels([c.replace("_", "\n") for c in score_cols],
                            fontsize=7, rotation=45, ha="right")
        ax2.set_ylabel("Score")
        ax2.set_title("Subscore Breakdown (Final)")
        ax2.legend(fontsize=7, loc="upper right")
        ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    return fig
