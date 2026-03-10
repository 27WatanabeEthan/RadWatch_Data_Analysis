"""
Unified NAA Pipeline Orchestrator
===================================

Single ``run_full_pipeline()`` call that executes the full
EM → optimize → classify → quantify → audit → feedback loop.

Design principles:
  - ``iterative_solve()`` is the unit of computation — never modified here.
  - Weight optimization runs BEFORE the feedback loop (learns from clean
    S-scores, not penalty-distorted ones).
  - Tiered classification replaces unreliable bimodal valley detection.
  - Every intermediate artefact is stored in ``PipelineResult`` for
    diagnostics.

Typical notebook usage (4 cells):
  1. Configure  → build PipelineConfig
  2. Run        → result = run_full_pipeline(...)
  3. Diagnostics→ inspect result.solver_results, feedback_history
  4. Plots      → publication-quality output from naa_plotting

Dependencies (all project-internal):
  naa_iterative_solver, naa_weight_optimizer, tiered_acceptance,
  naa_quantification, naa_concentration_audit, naa_matrix_priors
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from naa_iterative_solver import (
    IterativeSolverConfig,
    SolverResult,
    iterative_solve,
)
from tiered_acceptance import classify_tiers, arbitrate_pathways
from naa_quantification import (
    calculate_concentrations,
    aggregate_concentrations,
    prepare_quantification_input,
)
from naa_concentration_audit import (
    AuditConfig,
    audit_concentrations,
    build_penalty_dict,
)
from naa_weight_optimizer import (
    OptimizationConfig,
    extract_score_matrix,
    reweight_confidence,
    optimize_weights,
    build_crm_labels,
)
from naa_matrix_priors import get_matrix_prior, build_dynamic_priors
from nuclear_data_unified import classify_bg_category, get_bg_gamma_lines
from naa_utils import parse_isotope, adaptive_tolerance
from naa_data_integrity import check_data_integrity

logger = logging.getLogger(__name__)


# =====================================================================
#  Configuration
# =====================================================================

@dataclass
class PipelineConfig:
    """All tunables for the unified pipeline run."""

    # -- Weight optimization --
    run_weight_opt: bool = True
    weight_opt_rounds: int = 2          # max optimization rounds
    weight_opt_min_improvement: float = 0.01  # min fitness delta to re-run EM
    weight_opt_cfg: Optional[OptimizationConfig] = None
    expected_isotopes: Optional[List[str]] = None  # supervised targets (None for unknown)

    # -- Tiered classification --
    tier_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "confirmed": 0.65,
        "probable": 0.50,
        "possible": 0.30,
    })
    multi_spectrum_boost: bool = True
    pathway_dominance_ratio: float = 5.0
    matrix_relaxation: float = 0.20
    pathway_ambiguity_bonus: float = 0.08
    effective_threshold_range: Tuple[float, float] = (0.20, 0.85)

    # -- Concentration feedback --
    run_feedback: bool = True
    max_feedback_rounds: int = 3
    min_flags_to_rerun: int = 2         # stop if fewer concentration flags
    audit_cfg: Optional[AuditConfig] = field(default_factory=AuditConfig)

    # -- Quantification --
    sample_mass_g: float = 1.0
    nuclear_data: Optional[Dict[str, Any]] = None
    max_halflives_quant: float = 20.0
    conc_outlier_log_ratio: float = 2.0

    # -- Misc --
    verbose: bool = True

    # -- Calibration diagnostics (for adaptive tolerance) --
    cal_diagnostics: Optional[Dict[str, Any]] = None  # from peak_tables['cal_diagnostics']

    # -- Prior logging --
    log_to_registry: bool = False       # if True, log results after pipeline
    log_min_confidence: float = 0.30    # quality gate for prior logging


# =====================================================================
#  Result container
# =====================================================================

@dataclass
class PipelineResult:
    """All outputs from a full pipeline run."""

    # Core outputs
    scored_df: pd.DataFrame             # final scored hypotheses (all)
    confident_df: pd.DataFrame          # Tier 1 + Tier 2
    edges_final: pd.DataFrame           # final EM edge table
    concentration_df: Optional[pd.DataFrame]  # per-spectrum concentrations
    agg_df: Optional[pd.DataFrame]      # aggregated concentrations

    # Diagnostics
    solver_results: Dict[str, SolverResult]  # keyed by phase name
    feedback_history: List[Dict[str, Any]]   # per-round audit summaries
    weight_opt_info: Optional[Dict[str, Any]]  # optimizer diagnostics
    final_weights: Dict[str, float]     # weights used in final solve

    # Metadata
    n_em_runs: int = 0                  # total EM invocations
    converged: bool = False             # final EM convergence flag


# =====================================================================
#  Depth & Verbosity Presets
# =====================================================================

# Depth presets keyed by analysis_depth (1-4).
_DEPTH_PRESETS = {
    # depth: (min_half_life, br_cutoff, peak_snr_min,
    #         energy_lo, energy_hi,
    #         solver_min_iters, solver_max_iters, solver_prune_grace)
    1: (120.0,  3.0,  5.0, 165.0, 2575.0,  6,  20,  4),   # Screening: major elements
    2: (45.0,   0.8,  3.5, 110.0, 2750.0,  8,  35,  5),   # Standard: publication-ready
    3: (5.0,    0.1,  2.0,  50.0, 3000.0, 15,  70,  8),   # Exhaustive: trace hunting
    4: (1e-24, 0.001, 1.5,  50.0, 3000.0, 35, 150, 14),   # Research: maximum recall
}

_DEPTH_NAMES = {1: "Screening", 2: "Standard", 3: "Exhaustive", 4: "Research"}


def _apply_depth_presets(
    config,                         # NAAConfig
    solver_cfg: IterativeSolverConfig,
    pipeline_cfg: "PipelineConfig",
) -> None:
    """
    Apply analysis_depth presets (1-4) to *config* and *solver_cfg*.

    Presets are applied **before** the first EM run.  Because the user
    constructs ``NAAConfig`` with default values and then may override
    individual fields, the preset only writes a field when the current
    value **still equals its NAAConfig default**.  This lets explicit
    overrides survive.

    Parameters
    ----------
    config : NAAConfig
        The global experiment configuration (modified in-place).
    solver_cfg : IterativeSolverConfig
        The EM solver configuration (modified in-place).
    pipeline_cfg : PipelineConfig
        Pipeline-level options (read-only here).
    """
    depth = getattr(config, "analysis_depth", 2)
    if depth < 1 or depth > 4:
        raise ValueError(f"analysis_depth must be 1-4, got {depth}")

    preset = _DEPTH_PRESETS[depth]
    (hl_lower, br_cutoff, snr, e_lo, e_hi,
     s_min_it, s_max_it, s_prune_grace) = preset

    # --- NAAConfig fields (only override defaults) ---
    # Import defaults from the class to check against
    from naa_config import NAAConfig as _Defaults
    _d = _Defaults()

    if config.hl_lower == _d.hl_lower:
        config.hl_lower = hl_lower
    if config.br_cutoff == _d.br_cutoff:
        config.br_cutoff = br_cutoff
    if config.peakfinder_snr == _d.peakfinder_snr:
        config.peakfinder_snr = snr
    if config.lower_energy == _d.lower_energy:
        config.lower_energy = e_lo
    if config.upper_energy == _d.upper_energy:
        config.upper_energy = e_hi

    # --- Solver fields (only override defaults) ---
    _sd = IterativeSolverConfig()

    if solver_cfg.min_iters == _sd.min_iters:
        solver_cfg.min_iters = s_min_it
    if solver_cfg.max_iters == _sd.max_iters:
        solver_cfg.max_iters = s_max_it
    if solver_cfg.prune_grace_iters == _sd.prune_grace_iters:
        solver_cfg.prune_grace_iters = s_prune_grace

    # --- Depth 3 "Deep" extra overrides ---
    if depth >= 3:
        if solver_cfg.convergence_tol == _sd.convergence_tol:
            solver_cfg.convergence_tol = 0.008
        if config.brmatch_min_score == _d.brmatch_min_score:
            config.brmatch_min_score = 0.12
        if config.brmatch_min_matched_lines == _d.brmatch_min_matched_lines:
            config.brmatch_min_matched_lines = 1
        if config.min_snr == _d.min_snr:
            config.min_snr = 2.5
        if config.min_snr_post == _d.min_snr_post:
            config.min_snr_post = 2.5

    # --- Depth 4 "Exhaustive" extra overrides ---
    if depth == 4:
        # Solver: tighter convergence (overrides the 0.008 from depth>=3),
        # gentler pruning, sharper M-step
        if solver_cfg.convergence_tol in (_sd.convergence_tol, 0.008):
            solver_cfg.convergence_tol = 0.005
        if solver_cfg.convergence_window == _sd.convergence_window:
            solver_cfg.convergence_window = 3
        if solver_cfg.prune_abs_floor == _sd.prune_abs_floor:
            solver_cfg.prune_abs_floor = 0.03
        if solver_cfg.prune_max_per_iter == _sd.prune_max_per_iter:
            solver_cfg.prune_max_per_iter = 5
        if solver_cfg.prune_freeze_delta == _sd.prune_freeze_delta:
            solver_cfg.prune_freeze_delta = 0.02
        if solver_cfg.conf_weight_power == _sd.conf_weight_power:
            solver_cfg.conf_weight_power = 1.8
        if solver_cfg.br_eff_power == _sd.br_eff_power:
            solver_cfg.br_eff_power = 1.5
        if solver_cfg.anneal_static_boost_early == _sd.anneal_static_boost_early:
            solver_cfg.anneal_static_boost_early = 1.5
        if solver_cfg.anneal_dynamic_boost_late == _sd.anneal_dynamic_boost_late:
            solver_cfg.anneal_dynamic_boost_late = 1.5

        # NAAConfig: relax filters for maximum recall
        if config.brmatch_min_score in (_d.brmatch_min_score, 0.12):
            config.brmatch_min_score = 0.10
        if config.min_snr in (_d.min_snr, 2.5):
            config.min_snr = 2.0
        if config.min_snr_post in (_d.min_snr_post, 2.5):
            config.min_snr_post = 2.0

        # PipelineConfig: more optimization / feedback headroom
        if pipeline_cfg.weight_opt_rounds == PipelineConfig.weight_opt_rounds:
            pipeline_cfg.weight_opt_rounds = 3
        if pipeline_cfg.max_feedback_rounds == PipelineConfig.max_feedback_rounds:
            pipeline_cfg.max_feedback_rounds = 5
        if pipeline_cfg.min_flags_to_rerun == PipelineConfig.min_flags_to_rerun:
            pipeline_cfg.min_flags_to_rerun = 1

        # Aggressive tier relaxation for maximum recall
        if pipeline_cfg.effective_threshold_range == PipelineConfig.effective_threshold_range:
            pipeline_cfg.effective_threshold_range = (0.10, 0.85)
        if pipeline_cfg.tier_thresholds.get('possible', 0.30) == 0.30:
            pipeline_cfg.tier_thresholds['possible'] = 0.15


def _apply_verbose_presets(
    config,                         # NAAConfig
    solver_cfg: IterativeSolverConfig,
    pipeline_cfg: "PipelineConfig",
    scored_df: Optional[pd.DataFrame] = None,
) -> None:
    """
    Apply verbose_level presets (0-2) to *pipeline_cfg* and *solver_cfg*.

    Parameters
    ----------
    config : NAAConfig
        The global experiment configuration (read-only here).
    solver_cfg : IterativeSolverConfig
        The EM solver configuration (modified in-place for level 2).
    pipeline_cfg : PipelineConfig
        Pipeline-level options (modified in-place).
    scored_df : pd.DataFrame, optional
        If provided and verbose_level == 2, unique isotope names are
        extracted and set as ``solver_cfg.trace_isotopes``.
    """
    level = getattr(config, "verbose_level", 1)
    if level < 0 or level > 2:
        raise ValueError(f"verbose_level must be 0-2, got {level}")

    if level == 0:
        # Quiet mode
        pipeline_cfg.verbose = False
    elif level == 1:
        # Normal mode
        pipeline_cfg.verbose = True
    elif level == 2:
        # Full diagnostics
        pipeline_cfg.verbose = True
        # Auto-fill trace_isotopes from hypotheses if not already set
        if solver_cfg.trace_isotopes is None:
            if scored_df is not None and "Isotope" in scored_df.columns:
                all_isotopes = sorted(
                    scored_df["Isotope"].astype(str).str.strip().unique().tolist()
                )
                solver_cfg.trace_isotopes = all_isotopes


# =====================================================================
#  Pipeline
# =====================================================================

def run_full_pipeline(
    hypotheses_df: pd.DataFrame,
    peaks_df: pd.DataFrame,
    spectra_dict: Dict[str, Any],
    eff_func: Any,
    config: Any,                        # NAAConfig
    solver_cfg: IterativeSolverConfig,
    pipeline_cfg: Optional[PipelineConfig] = None,
    meta_bin_isotopes: Optional[set] = None,
    matrix_prior: Optional[Dict[str, float]] = None,
) -> PipelineResult:
    """
    Run the complete NAA identification → quantification pipeline.

    Parameters
    ----------
    hypotheses_df : pd.DataFrame
        Filtered candidate hypotheses from phase-1 filter.
    peaks_df : pd.DataFrame
        Peak table for EM deconvolution.
    spectra_dict : dict
        {label: SpectrumObject} with .start_time, .livetime, etc.
    eff_func : callable
        Efficiency function E → (eff, d_eff).
    config : NAAConfig
        Global experiment configuration.
    solver_cfg : IterativeSolverConfig
        EM solver tuning.  Weights may be updated by optimization.
    pipeline_cfg : PipelineConfig, optional
        Pipeline-level options (defaults are sane).
    meta_bin_isotopes : set, optional
        Metastable isotopes for special handling.
    matrix_prior : dict, optional
        {element: prior_score}.  If None and config.sample_matrix is set,
        it will be loaded automatically.

    Returns
    -------
    PipelineResult
    """
    if pipeline_cfg is None:
        pipeline_cfg = PipelineConfig()
    pcfg = pipeline_cfg

    # Sync matrix type from user config into audit_cfg (prevents
    # hardcoded "fish_tissue" default from overriding user's 'none')
    _mat = getattr(config, "sample_matrix", "none") or "none"
    if pcfg.audit_cfg is not None:
        pcfg.audit_cfg.matrix_type = _mat
        # Use display_matrix as fallback for audit range lookups when
        # sample_matrix="none" (unknown sample with expected matrix type)
        _disp = getattr(config, "display_matrix", None)
        if _disp and _disp not in ("none", "unknown"):
            pcfg.audit_cfg.fallback_matrix = _disp

    solver_results: Dict[str, SolverResult] = {}
    feedback_history: List[Dict[str, Any]] = []
    weight_opt_info: Optional[Dict[str, Any]] = None
    n_em_runs = 0

    def _log(msg: str) -> None:
        if pcfg.verbose:
            logger.info(msg)
            print(msg)

    # ── Data integrity check ──────────────────────────────────────
    data_dir = (config.resolve_data_dir()
                if hasattr(config, "resolve_data_dir") else None)
    _integrity = check_data_integrity(
        data_dir=data_dir,
        auto_generate=True,
        verbose=pcfg.verbose,
    )
    if not _integrity.ok:
        missing = _integrity.missing_generated + _integrity.missing_shipped
        raise FileNotFoundError(
            f"Critical data files still missing after auto-generation: "
            f"{missing}\nRun: python naa_data_integrity.py --data-dir <path>"
        )

    # Auto-load matrix prior if not provided
    # V20: Try dynamic computation from live nuclear data first, fall back to JSON LUT
    if matrix_prior is None:
        mat = getattr(config, "sample_matrix", "none")
        if mat and mat != "none":
            # Try dynamic priors from live nuclear data
            ndata = pcfg.nuclear_data
            if ndata is not None:
                try:
                    _dyn_priors, _fom_table = build_dynamic_priors(
                        config,
                        xs_lut=ndata.get("xs_lut"),
                        abund_dict=ndata.get("abund_dict", {}),
                        gamma_db=ndata.get("gamma_db"),
                        chain_lut=ndata.get("chain_lut", {}),
                    )
                    if _dyn_priors:
                        matrix_prior = _dyn_priors
                        _log(f"  Dynamic matrix priors: {len(_dyn_priors)} elements, "
                             f"{len(_fom_table)} with FOM")
                except Exception as exc:
                    _log(f"  Dynamic priors failed ({exc}), trying JSON LUT")

            # Fall back to JSON LUT if dynamic failed
            if matrix_prior is None:
                try:
                    matrix_prior = get_matrix_prior(mat)
                except Exception:
                    matrix_prior = None

    # ── Apply depth & verbosity presets ─────────────────────────────
    _apply_depth_presets(config, solver_cfg, pcfg)
    _apply_verbose_presets(config, solver_cfg, pcfg, scored_df=hypotheses_df)

    # ── Adaptive energy tolerance from calibration ───────────────────
    _adaptive_tol = None

    # Try 1: extract matched_anchors from cal_diagnostics (polynomial cal)
    cal_matches = []
    if pcfg.cal_diagnostics:
        for label, diag in pcfg.cal_diagnostics.items():
            if not label.startswith("_"):
                for ma in diag.get("matched_anchors", []):
                    # matched_anchors are dicts with residual_keV
                    if isinstance(ma, dict):
                        cal_matches.append((
                            ma.get("ref_energy", 0),
                            ma.get("cal_energy", 0),
                            ma.get("residual_keV", 0),
                            label,
                        ))

    # Try 2: if no matched_anchors (e.g. bg_embedded cal), build residuals
    # from known anchor energies vs nearest detected peaks
    if not cal_matches and peaks_df is not None and not peaks_df.empty:
        anchor_energies = getattr(config, "cal_fit_energies", [])
        opt_energies = getattr(config, "cal_optional_energies", [])
        all_anchors = list(anchor_energies) + list(opt_energies)
        if all_anchors:
            _pe_col = "PeakEnergy" if "PeakEnergy" in peaks_df.columns else None
            if _pe_col:
                _peak_E = peaks_df[_pe_col].dropna().values.astype(float)
                for ref_E in all_anchors:
                    if len(_peak_E) == 0:
                        continue
                    dists = np.abs(_peak_E - ref_E)
                    best_idx = int(np.argmin(dists))
                    best_dist = float(dists[best_idx])
                    if best_dist <= 6.0:  # loose match for anchor identification
                        det_E = float(_peak_E[best_idx])
                        cal_matches.append((ref_E, det_E, det_E - ref_E, "peaks"))

    if cal_matches:
        _adaptive_tol = adaptive_tolerance(
            cal_matches,
            verbose=(getattr(config, "verbose_level", 0) >= 2),
        )
        config.delta_e = _adaptive_tol["delta_e"]
        config.delta_e_ext = _adaptive_tol["delta_e_ext"]
        config.median_offset = _adaptive_tol["median_offset"]
        config._adaptive_tol = _adaptive_tol
        solver_cfg.delta_e = _adaptive_tol["delta_e"]
        # Wire eq thresholds from adaptive data
        solver_cfg.sigma_match = _adaptive_tol["sigma_match"]
        solver_cfg.eq_single_soft = _adaptive_tol["delta_e"]
        solver_cfg.eq_single_hard = _adaptive_tol["delta_e_ext"]
        solver_cfg.eq_multi_soft = _adaptive_tol["sigma_match"]
        solver_cfg.eq_multi_hard = _adaptive_tol["sigma_match"] * 2.5
        _log(f"  Adaptive tolerance: delta_e={_adaptive_tol['delta_e']:.2f} keV, "
             f"sigma={_adaptive_tol['sigma_match']:.2f} keV, "
             f"median_offset={_adaptive_tol['median_offset']:+.2f} keV "
             f"({_adaptive_tol['n_anchors']} anchors, "
             f"method={_adaptive_tol['method']})")
        # Show individual anchor matches
        if cal_matches and pcfg.verbose:
            _log(f"  Anchor-to-peak matches ({len(cal_matches)}):")
            _log(f"    {'Reference':>10s}  {'Detected':>10s}  {'Residual':>10s}  {'Source':>8s}")
            for ref_E, det_E, resid, src in cal_matches:
                _log(f"    {ref_E:10.2f}  {det_E:10.2f}  {resid:+10.3f}  {src:>8s}")

    # ── Calibration diagnostic plot ──────────────────────────────────
    if getattr(config, "cal_plot", False) and cal_matches:
        try:
            from naa_plotting import plot_calibration_diagnostics
            import matplotlib.pyplot as _plt
            _cal_fig = plot_calibration_diagnostics(
                cal_matches,
                cal_diagnostics=pcfg.cal_diagnostics,
                title=f"Calibration — {getattr(config, 'sample_id', '')}",
                adaptive_tol=_adaptive_tol,
            )
            _plt.show()
        except Exception as _cal_err:
            _log(f"  [!] Calibration plot failed: {_cal_err}")

    # ── Auto-populate BG gamma lines ─────────────────────────────────
    ndata = pcfg.nuclear_data
    if ndata is not None and "gamma_db" in ndata:
        bg_lines = get_bg_gamma_lines(ndata["gamma_db"], intensity_cutoff=1.0)
        if len(bg_lines) > 0:
            solver_cfg._bg_gamma_lines = bg_lines
            _log(f"  BG gamma lines: {len(bg_lines)} auto-populated "
                 f"(was 27 hardcoded)")

    # ── Adaptive BG proximity sigma ──────────────────────────────────
    if _adaptive_tol is not None:
        solver_cfg._bg_proximity_sigma = _adaptive_tol["sigma_match"]

    # ── PHASE 1: Initial EM ──────────────────────────────────────────
    _log("▶ Phase 1: Initial EM solve")
    result = iterative_solve(
        hypotheses_df=hypotheses_df,
        peaks_df=peaks_df,
        spectra_dict=spectra_dict,
        eff_func=eff_func,
        config=config,
        solver_cfg=solver_cfg,
        meta_bin_isotopes=meta_bin_isotopes,
        verbose=pcfg.verbose,
        nuclear_data=pcfg.nuclear_data,
        sample_mass_g=pcfg.sample_mass_g,
    )
    solver_results["phase1_initial"] = result
    n_em_runs += 1
    scored_df = result.scored_df.copy()
    edges_final = result.edges_df.copy()
    _log(f"  → {len(scored_df)} hypotheses, "
         f"converged={result.converged} in {result.n_iters} iters")

    # ── PHASE 2: Weight Optimization ─────────────────────────────────
    _optimizer_best_weights = None
    if pcfg.run_weight_opt:
        opt_cfg = pcfg.weight_opt_cfg or OptimizationConfig()
        baseline_weights = dict(solver_cfg.weights)

        # Auto-build CRM labels if matrix type is known
        crm_w, crm_exp = None, None
        mat = getattr(config, "sample_matrix", "none") or "none"
        if mat != "none":
            opt_cfg.crm_matrix_type = mat
            crm_w, crm_exp = build_crm_labels(scored_df, mat)
            if crm_w is not None:
                _log(f"  CRM labels: {int(crm_exp.sum())} expected / "
                     f"{int((~crm_exp).sum())} unexpected  "
                     f"(matrix={mat})")
            else:
                _log(f"  CRM labels: not available for matrix={mat}")

        for opt_round in range(pcfg.weight_opt_rounds):
            _log(f"▶ Phase 2: Weight optimization round {opt_round + 1}")
            try:
                best_weights, info = optimize_weights(
                    scored_df=scored_df,
                    current_weights=solver_cfg.weights,
                    cfg=opt_cfg,
                    expected_isotopes=pcfg.expected_isotopes,
                    matrix_prior=matrix_prior,
                    method="auto",
                    crm_weights=crm_w,
                    is_crm_expected=crm_exp,
                )
                weight_opt_info = info
                # Always capture optimizer's best weights for reporting
                _optimizer_best_weights = best_weights

                improvement = (info.get("final_fitness", 0.0)
                               - info.get("baseline_fitness", 0.0))
                _log(f"  → fitness improvement: {improvement:+.4f}")

                if improvement > pcfg.weight_opt_min_improvement:
                    solver_cfg.weights = best_weights
                    _log("  → re-running EM with optimized weights")
                    result = iterative_solve(
                        hypotheses_df=hypotheses_df,
                        peaks_df=peaks_df,
                        spectra_dict=spectra_dict,
                        eff_func=eff_func,
                        config=config,
                        solver_cfg=solver_cfg,
                        meta_bin_isotopes=meta_bin_isotopes,
                        verbose=pcfg.verbose,
                        nuclear_data=pcfg.nuclear_data,
                        sample_mass_g=pcfg.sample_mass_g,
                    )
                    solver_results[f"phase2_opt_round{opt_round + 1}"] = result
                    n_em_runs += 1
                    scored_df = result.scored_df.copy()
                    edges_final = result.edges_df.copy()
                    _log(f"  → {len(scored_df)} hypotheses, "
                         f"converged={result.converged}")
                else:
                    _log("  → improvement below threshold, skipping re-run")
                    break
            except Exception as exc:
                _log(f"  ⚠ Weight optimization failed: {exc}")
                break

    # ── PHASE 3: Tiered Classification ───────────────────────────────
    _log("▶ Phase 3: Tiered classification")
    # Arbitrate pathways FIRST so PathwayAmbiguous is available for adaptive tiers
    scored_df = arbitrate_pathways(
        scored_df,
        s9_dominance_ratio=pcfg.pathway_dominance_ratio,
    )
    scored_df = classify_tiers(
        scored_df,
        tier_thresholds=pcfg.tier_thresholds,
        multi_spectrum_boost=pcfg.multi_spectrum_boost,
        matrix_relaxation=pcfg.matrix_relaxation,
        pathway_ambiguity_bonus=pcfg.pathway_ambiguity_bonus,
        effective_threshold_range=pcfg.effective_threshold_range,
    )

    # Build confident set from Tier 1 + Tier 2
    if "TierNumeric" in scored_df.columns:
        confident_df = scored_df[scored_df["TierNumeric"] <= 2].copy()
    elif "Tier" in scored_df.columns:
        confident_df = scored_df[
            scored_df["Tier"].isin(["CONFIRMED", "PROBABLE"])
        ].copy()
    else:
        # Fallback to valley cutoff from last solver result
        cutoff = result.valley_cutoff if result.valley_cutoff > 0 else 0.50
        confident_df = scored_df[scored_df["Confidence"] >= cutoff].copy()

    n_t1 = int((scored_df.get("TierNumeric", pd.Series(dtype=int)) == 1).sum())
    n_t2 = int((scored_df.get("TierNumeric", pd.Series(dtype=int)) == 2).sum())
    _log(f"  → Tier 1 (Confirmed): {n_t1}, Tier 2 (Probable): {n_t2}")

    # ── PHASE 4: First-look Quantification ───────────────────────────
    concentration_df = None
    agg_df = None
    if pcfg.nuclear_data is not None and len(confident_df) > 0:
        _log("▶ Phase 4: First-look quantification")
        try:
            quant_input = prepare_quantification_input(
                confident_df,
                config=config,
                spectra_dict=spectra_dict,
                max_halflives=pcfg.max_halflives_quant,
                verbose=False,
            )
            concentration_df = calculate_concentrations(
                scored_df=quant_input,
                nuclear_data=pcfg.nuclear_data,
                sample_mass_g=pcfg.sample_mass_g,
                config=config,
                spectra_dict=spectra_dict,
            )
            agg_df = aggregate_concentrations(
                concentration_df,
                outlier_log_ratio=pcfg.conc_outlier_log_ratio,
            )
            _log(f"  → {len(concentration_df)} concentration estimates, "
                 f"{len(agg_df)} elements")
        except Exception as exc:
            _log(f"  ⚠ Quantification failed: {exc}")

    # ── PHASE 5: Concentration Feedback Loop ─────────────────────────
    if (pcfg.run_feedback
            and pcfg.audit_cfg is not None
            and concentration_df is not None
            and len(concentration_df) > 0):

        cumulative_penalties: Dict[tuple, float] = {}

        for fb_round in range(pcfg.max_feedback_rounds):
            _log(f"▶ Phase 5: Feedback round {fb_round + 1}/{pcfg.max_feedback_rounds}")

            # Audit
            try:
                audit_df = audit_concentrations(
                    concentration_df, scored_df, pcfg.audit_cfg,
                    prior_penalties=cumulative_penalties,
                )
            except Exception as exc:
                _log(f"  ⚠ Audit failed: {exc}")
                break

            n_flagged = int(
                (audit_df["Flag"] != "OK").sum()
                if "Flag" in audit_df.columns else 0
            )
            _log(f"  → {n_flagged} flagged concentrations")

            round_info = {
                "round": fb_round + 1,
                "n_flagged": n_flagged,
                "audit_df": audit_df.copy(),
            }

            if n_flagged < pcfg.min_flags_to_rerun:
                _log("  → below flag threshold, feedback complete")
                feedback_history.append(round_info)
                break

            # Build penalties
            round_penalties = build_penalty_dict(
                audit_df, penalty_floor=pcfg.audit_cfg.penalty_floor,
            )
            for key, pen in round_penalties.items():
                if key not in cumulative_penalties or pen < cumulative_penalties[key]:
                    cumulative_penalties[key] = pen

            round_info["n_penalties"] = len(round_penalties)
            feedback_history.append(round_info)

            # Re-run EM with penalties
            result = iterative_solve(
                hypotheses_df=hypotheses_df,
                peaks_df=peaks_df,
                spectra_dict=spectra_dict,
                eff_func=eff_func,
                config=config,
                solver_cfg=solver_cfg,
                meta_bin_isotopes=meta_bin_isotopes,
                confidence_penalties=cumulative_penalties,
                verbose=pcfg.verbose,
                nuclear_data=pcfg.nuclear_data,
                sample_mass_g=pcfg.sample_mass_g,
            )
            solver_results[f"phase5_feedback_round{fb_round + 1}"] = result
            n_em_runs += 1
            scored_df = result.scored_df.copy()
            edges_final = result.edges_df.copy()

            # Re-classify tiers (arbitrate first so PathwayAmbiguous is set)
            scored_df = arbitrate_pathways(
                scored_df,
                s9_dominance_ratio=pcfg.pathway_dominance_ratio,
            )
            scored_df = classify_tiers(
                scored_df,
                tier_thresholds=pcfg.tier_thresholds,
                multi_spectrum_boost=pcfg.multi_spectrum_boost,
                matrix_relaxation=pcfg.matrix_relaxation,
                pathway_ambiguity_bonus=pcfg.pathway_ambiguity_bonus,
                effective_threshold_range=pcfg.effective_threshold_range,
            )

            # Rebuild confident set
            if "TierNumeric" in scored_df.columns:
                confident_df = scored_df[scored_df["TierNumeric"] <= 2].copy()
            else:
                confident_df = scored_df[
                    scored_df["Confidence"] >= 0.50
                ].copy()

            # Re-quantify
            try:
                quant_input = prepare_quantification_input(
                    confident_df,
                    config=config,
                    spectra_dict=spectra_dict,
                    max_halflives=pcfg.max_halflives_quant,
                    verbose=False,
                )
                concentration_df = calculate_concentrations(
                    scored_df=quant_input,
                    nuclear_data=pcfg.nuclear_data,
                    sample_mass_g=pcfg.sample_mass_g,
                    config=config,
                    spectra_dict=spectra_dict,
                )
                agg_df = aggregate_concentrations(
                    concentration_df,
                    outlier_log_ratio=pcfg.conc_outlier_log_ratio,
                )
            except Exception as exc:
                _log(f"  ⚠ Re-quantification failed: {exc}")
                break

            n_t1 = int((scored_df.get("TierNumeric", pd.Series(dtype=int)) == 1).sum())
            n_t2 = int((scored_df.get("TierNumeric", pd.Series(dtype=int)) == 2).sum())
            _log(f"  → Tier 1: {n_t1}, Tier 2: {n_t2}, "
                 f"{len(concentration_df)} conc estimates")

    # ── PHASE 6: Final Aggregation ───────────────────────────────────
    _log("▶ Phase 6: Final aggregation")

    # Ensure final agg if not yet computed
    if agg_df is None and concentration_df is not None and len(concentration_df) > 0:
        try:
            agg_df = aggregate_concentrations(
                concentration_df,
                outlier_log_ratio=pcfg.conc_outlier_log_ratio,
            )
        except Exception:
            pass

    # Attach Tier info to agg_df from scored_df (best tier per element)
    if agg_df is not None and not agg_df.empty and "Element" in agg_df.columns:
        if "TierNumeric" in scored_df.columns:
            _tier_map = {}
            _elt_keys = scored_df["Isotope"].apply(
                lambda x: parse_isotope(str(x))[0] or str(x)).tolist()
            for _elt, _grp in scored_df.groupby(_elt_keys):
                _tier_map[_elt] = int(_grp["TierNumeric"].min())
            agg_df["TierNumeric"] = agg_df["Element"].map(_tier_map)
            _tier_labels = {1: "CONFIRMED", 2: "PROBABLE", 3: "POSSIBLE", 4: "REJECTED"}
            agg_df["Tier"] = agg_df["TierNumeric"].map(_tier_labels).fillna("?")

    _log(f"✓ Pipeline complete: {n_em_runs} EM runs, "
         f"{len(feedback_history)} feedback rounds")

    # -- Rename iterative activity columns for downstream consumers --
    for old, new in [("AvgActivity_iterative", "AvgActivity"),
                      ("AvgActivityUnc_iterative", "AvgActivityUncertainty")]:
        if old in scored_df.columns and new not in scored_df.columns:
            scored_df[new] = scored_df[old]

    # -- Background isotope classification (applied after all EM reruns) --
    if "Isotope" in scored_df.columns:
        scored_df["BG_Category"] = scored_df["Isotope"].apply(
            lambda iso: classify_bg_category(str(iso).strip())
        )

    # -- Rebuild confident_df from final scored_df (post-processing added columns) --
    if "TierNumeric" in scored_df.columns:
        confident_df = scored_df[scored_df["TierNumeric"] <= 2].copy()
    elif "Tier" in scored_df.columns:
        confident_df = scored_df[scored_df["Tier"].isin(["CONFIRMED", "PROBABLE"])].copy()
    else:
        cutoff = result.valley_cutoff if result.valley_cutoff > 0 else 0.50
        confident_df = scored_df[scored_df["Confidence"] >= cutoff].copy()

    # -- Log run to adaptive prior registry (if enabled) --
    if pcfg.log_to_registry:
        try:
            from naa_adaptive_priors import log_run
            # Build metadata from config for the log record
            _meta = {}
            if config:
                _idx = getattr(config, "sample_index", 0) or 0
                _info = getattr(config, "sample_info", []) or []
                if _idx < len(_info):
                    _meta["species"] = str(_info[_idx])
                _meta["matrix_type"] = getattr(config, "sample_matrix", "unknown")
                _masses = getattr(config, "sample_masses", []) or []
                if _idx < len(_masses):
                    _meta["sample_mass_g"] = float(_masses[_idx])
            log_run(
                scored_df=scored_df,
                agg_df=agg_df,
                config=config,
                sample_metadata=_meta,
                min_confidence=pcfg.log_min_confidence,
                converged=result.converged,
                verbose=pcfg.verbose,
            )
        except Exception as exc:
            _log(f"Warning: log_run failed: {exc}")

    # Stash valley cutoff on scored_df for downstream plotting
    scored_df["ValleyCutoff"] = result.valley_cutoff

    return PipelineResult(
        scored_df=scored_df,
        confident_df=confident_df,
        edges_final=edges_final,
        concentration_df=concentration_df,
        agg_df=agg_df,
        solver_results=solver_results,
        feedback_history=feedback_history,
        weight_opt_info=weight_opt_info,
        final_weights=dict(_optimizer_best_weights or solver_cfg.weights),
        n_em_runs=n_em_runs,
        converged=result.converged,
    )
