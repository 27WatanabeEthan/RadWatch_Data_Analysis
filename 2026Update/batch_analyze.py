#!/usr/bin/env python3
"""
NAA Batch Analysis — run the full V19 pipeline for multiple samples.

Auto-discovers samples from spectrum files, runs the pipeline for each,
exports results + plots, and progressively builds adaptive priors.

Usage:
    # Run all samples:
    python batch_analyze.py

    # Run specific samples:
    python batch_analyze.py ucb1902 ucb1903 ucb1910

    # Skip weight optimization (faster, less accurate):
    python batch_analyze.py --fast

    # Dry run (discover samples, don't run pipeline):
    python batch_analyze.py --dry-run
"""

import sys
import json
import logging
import argparse
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress noisy warnings during batch run
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)
except AttributeError:
    pass  # pandas 3.0+ uses CoW, no SettingWithCopyWarning

# ── Path setup ──────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
MODULES_DIR = SCRIPT_DIR / "modules"
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "analysis_results"

sys.path.insert(0, str(MODULES_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))  # repo root

# ── Imports (after path setup) ──────────────────────────────────
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for batch
import matplotlib.pyplot as plt

from naa_config import NAAConfig
import naa_nuclear_data
import naa_peak_layer
from naa_peak_cache import cached_peak_extraction
from naa_isotope_layer import build_isotope_candidates, extended_line_search
from naa_filter import phase1_bucket_filter
from naa_parent_hypotheses import expand_parent_hypotheses
from naa_deconvolution import build_peaks_df_from_peak_tables
from naa_pipeline import PipelineConfig, run_full_pipeline
from naa_iterative_solver import IterativeSolverConfig
from naa_weight_optimizer import OptimizationConfig
from naa_concentration_audit import AuditConfig
from naa_matrix_priors import get_matrix_prior, get_merged_prior
from tiered_acceptance import classify_tiers, print_tier_summary
from naa_plotting import (
    plot_pipeline_dashboard,
    plot_concentrations_publication,
    plot_decay_curves,
    plot_peak_assignments,
    plot_tiered_convergence,
)
from naa_metadata_discovery import discover_samples, SampleMeta

logger = logging.getLogger("batch_analyze")


# =====================================================================
#  One-sample pipeline runner
# =====================================================================

def run_one_sample(
    meta: SampleMeta,
    nuclear_data: dict,
    eff_func,
    output_dir: Path,
    fast: bool = False,
    use_adaptive_prior: bool = True,
) -> dict:
    """
    Run the full V19 pipeline for one sample.

    Returns dict with result summary.
    """
    sample_id = meta.sample_id
    print(f"\n{'='*70}")
    print(f"  ANALYZING: {sample_id} — {meta.species} ({meta.matrix_type})")
    print(f"{'='*70}")

    # ── Config (V19: analysis_depth controls most defaults) ──
    config = NAAConfig(data_dir=str(DATA_DIR))
    config.analysis_depth = 3        # 1=quick, 3=standard, 5=exhaustive
    config.verbose_level = 1         # 0=quiet, 1=normal, 2=full
    config.sample_matrix = meta.matrix_type
    config.container_type = meta.container_type
    config.sample_masses = [meta.mass_g]
    config.sample_info = [meta.species]
    config.sample_index = 0
    config.irr_start = meta.irr_start
    config.irr_stop = meta.irr_stop
    config.flux_thermal = meta.flux_thermal
    config.flux_fast = meta.flux_fast
    config.require_irradiation()

    # Calibration
    config.cal_source = "bg_embedded"
    config.cal_verbose = False
    config.cal_plot = False
    config.cal_enable = True
    config.cal_reset_existing = True
    config.cal_fit_energies = [238.63, 351.93, 609.32, 1460.82, 1764.49, 2614.51]
    config.cal_optional_energies = [511.0, 661.66, 1120.29, 911.20]
    config.cal_anchor_tol_keV = -1
    config.cal_poly_order = "auto"
    config.cal_max_poly_order = 3
    config.cal_min_snr = 4.0
    config.cal_xmin_kev = 100.0
    config.cal_gain_range = (0.2, 0.5)
    config.cal_de_max = 25.0
    config.cal_rebin_factor = 1
    config.cal_fail_policy = "raise"
    config.cal_gain_consistency_max_spread = 0.15
    config.grid_align = "bg_to_sample"
    config.methods = ["PF"]

    # ── Matrix prior (use adaptive if available) ──
    if use_adaptive_prior and meta.adaptive_prior:
        print(f"  Using adaptive prior ({meta.n_similar_runs} similar runs)")
        config.sample_matrix = "custom"
        config.custom_matrix_prior = meta.adaptive_prior
        matrix_prior = meta.adaptive_prior
    else:
        matrix_prior = get_matrix_prior(config.sample_matrix)
        if matrix_prior:
            print(f"  Matrix prior: {config.sample_matrix} ({len(matrix_prior)} elements)")

    # ── Peak extraction ──
    background_file = str(DATA_DIR / "Background_Spectrum_12_20_19.Spe")
    if not Path(background_file).exists():
        background_file = str(DATA_DIR / "Background_Spectrum_12_17_19.Spe")

    print(f"  Extracting peaks...")
    peak_tables = cached_peak_extraction(
        spectra_files=meta.spectra_files,
        background_file=background_file,
        config=config,
        cache_dir=str(DATA_DIR / "cache"),
        force=False,
    )
    spectra_dict = peak_tables["spectra_raw"]

    # ── Escape peaks ──
    combined_peaks = peak_tables["combined_peaks"]
    escape_dict = naa_peak_layer.find_escape_peaks(
        combined_peaks, delta_e=config.delta_e,
    )
    n_esc = sum(len(v) for v in escape_dict.values())
    print(f"  Escape peaks: {n_esc} tagged")

    # ── Isotope candidates ──
    candidates = build_isotope_candidates(
        peak_tables, nuclear_data, config, escape_dict=escape_dict,
    )
    print(f"  Candidates: {len(candidates)} ({candidates['Isotope'].nunique()} isotopes)")

    # ── Extended line search ──
    candidates, _ext_log = extended_line_search(
        candidates, peak_tables, config,
        delta_e_ext=5.0,
        sigma_match=2.0,
        min_anchors=1,
    )
    print(f"  After extended search: {len(candidates)} candidates")

    # ── Phase 1 filtering ──
    p1 = phase1_bucket_filter(
        candidates, nuclear_data,
        config=config,
        spectra_dict=spectra_dict,
        max_n_hl=20.0,
    )
    survivors = p1.traceable_ground
    metas_df = p1.buckets["traceable_meta"]
    print(f"  Bucket filter: {len(survivors)} survivors")

    # ── Hypothesis expansion ──
    hyp = expand_parent_hypotheses(survivors, nuclear_data, config, verbose=False)
    hypotheses_df = hyp.expanded_df
    chain_cache = hyp.chain_cache
    print(f"  Hypotheses: {len(hypotheses_df)}")

    # ── Build peaks_df ──
    peaks_df = build_peaks_df_from_peak_tables(
        peak_tables, method="PF", escape_dict=escape_dict,
    )

    # ── Metastable isotopes for S10 ──
    meta_bin_isotopes = set()
    if not metas_df.empty and "Isotope" in metas_df.columns:
        meta_bin_isotopes = set(metas_df["Isotope"].astype(str).unique())

    # ── Solver config (V19: defaults handle 14 scores, soft vetoes, etc.) ──
    solver_cfg = IterativeSolverConfig()

    # ── Pipeline config ──
    pipeline_cfg = PipelineConfig(
        run_weight_opt=not fast,
        weight_opt_rounds=20 if not fast else 0,
        weight_opt_min_improvement=0.01,
        weight_opt_cfg=OptimizationConfig(
            pop_size=60, n_generations=200,
            prior_weight=0.4, supervised_weight=0.0,
            verbose=False,
        ),
        expected_isotopes=None,
        tier_thresholds={"confident": 0.65, "probable": 0.50, "possible": 0.30},
        multi_spectrum_boost=True,
        pathway_dominance_ratio=5.0,
        run_feedback=True,
        max_feedback_rounds=3,
        min_flags_to_rerun=2,
        audit_cfg=AuditConfig(
            matrix_type=meta.matrix_type,
            tolerance_factor=10.0,
            penalty_floor=0.05,
            undershoot_flag=True,
            undershoot_min_expected_ppm=1.0,
            cross_spectrum_max_ratio=10.0,
            verbose=False,
        ),
        sample_mass_g=meta.mass_g,
        nuclear_data=nuclear_data,
        max_halflives_quant=20.0,
        conc_outlier_log_ratio=2.0,
        verbose=True,
    )

    # ── Run pipeline ──
    print(f"  Running EM pipeline{'  (fast mode)' if fast else ''}...")
    result = run_full_pipeline(
        hypotheses_df=hypotheses_df,
        peaks_df=peaks_df,
        spectra_dict=spectra_dict,
        eff_func=eff_func,
        config=config,
        solver_cfg=solver_cfg,
        pipeline_cfg=pipeline_cfg,
        meta_bin_isotopes=meta_bin_isotopes,
        matrix_prior=matrix_prior,
        chain_cache=chain_cache,
    )

    scored_df = result.scored_df
    confident_df = result.confident_df
    edges_final = result.edges_final
    concentration_df = result.concentration_df
    agg_df = result.agg_df

    print(f"  Pipeline complete: {len(scored_df)} hypotheses, "
          f"{len(confident_df)} confident")

    # ── Export results ──
    sample_dir = output_dir / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    export_results(
        sample_id, meta, scored_df, concentration_df, agg_df,
        edges_final, result, config, spectra_dict, sample_dir,
    )

    # ── Export plots ──
    export_plots(
        sample_id, meta, scored_df, concentration_df, agg_df,
        edges_final, result, config, spectra_dict, sample_dir,
    )

    # ── Log to adaptive prior registry ──
    try:
        from naa_adaptive_priors import log_run
        record = log_run(
            scored_df=scored_df,
            agg_df=agg_df,
            config=config,
            sample_id=sample_id,
            sample_metadata={
                "species": meta.species,
                "matrix_type": meta.matrix_type,
                "sample_mass_g": meta.mass_g,
                "container_type": meta.container_type,
            },
            min_confidence=0.30,
            converged=result.converged,
            verbose=False,
        )
        print(f"  Logged to registry (quality={record['run_quality']:.3f}, "
              f"{record['n_elements_detected']} elements detected)")
    except Exception as e:
        logger.warning(f"  Failed to log run: {e}")

    return {
        "sample_id": sample_id,
        "species": meta.species,
        "n_hypotheses": len(scored_df),
        "n_confident": len(confident_df),
        "n_elements": len(agg_df) if agg_df is not None else 0,
        "converged": result.converged,
        "output_dir": str(sample_dir),
    }


# =====================================================================
#  Export functions
# =====================================================================

def export_results(
    sample_id, meta, scored_df, concentration_df, agg_df,
    edges_final, result, config, spectra_dict, output_dir,
):
    """Export CSVs and metadata JSON for one sample."""
    tag = f"{sample_id}_{meta.species.replace(' ', '_')}"

    # Scored hypotheses
    scored_df.to_csv(output_dir / f"scored_hypotheses_{tag}.csv", index=False)

    # Concentrations
    if concentration_df is not None and not concentration_df.empty:
        concentration_df.to_csv(
            output_dir / f"concentrations_per_spectrum_{tag}.csv", index=False,
        )
    if agg_df is not None and not agg_df.empty:
        agg_df.to_csv(output_dir / f"concentrations_aggregated_{tag}.csv", index=False)

    # Edge assignments
    if edges_final is not None and not edges_final.empty:
        edges_final.to_csv(output_dir / f"edge_assignments_{tag}.csv", index=False)

    # Tier summary
    tier_counts = {}
    if "TierNumeric" in scored_df.columns:
        for t in [1, 2, 3, 4]:
            tier_counts[f"tier_{t}"] = int((scored_df["TierNumeric"] == t).sum())

    # Metadata JSON
    meta_out = {
        "sample_id": sample_id,
        "species": meta.species,
        "matrix_type": meta.matrix_type,
        "mass_g": meta.mass_g,
        "container_type": meta.container_type,
        "n_hypotheses": len(scored_df),
        "n_confident": int((scored_df.get("TierNumeric", pd.Series()) <= 2).sum()),
        "tier_counts": tier_counts,
        "converged": result.converged,
        "n_em_runs": result.n_em_runs,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    if agg_df is not None and not agg_df.empty:
        meta_out["elements_detected"] = sorted(agg_df["Element"].unique().tolist())
    with open(output_dir / f"metadata_{tag}.json", "w") as f:
        json.dump(meta_out, f, indent=2, default=str)

    print(f"  Exported: CSVs + metadata → {output_dir.name}/")


def export_plots(
    sample_id, meta, scored_df, concentration_df, agg_df,
    edges_final, result, config, spectra_dict, output_dir,
):
    """Export publication-quality plots as PNG for one sample."""
    tag = f"{sample_id}_{meta.species.replace(' ', '_')}"
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    # 1. Pipeline dashboard
    try:
        fig = plot_pipeline_dashboard(
            scored_df, concentration_df, agg_df,
            feedback_history=result.feedback_history,
            config=config, matrix=meta.matrix_type,
        )
        if fig is not None:
            fig.savefig(plots_dir / f"dashboard_{tag}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Plot: dashboard")
    except Exception as e:
        logger.warning(f"  Dashboard plot failed: {e}")

    # 2. Concentration publication chart
    try:
        fig = plot_concentrations_publication(
            concentration_df, agg_df, scored_df,
            config=config, spectra_dict=spectra_dict,
            matrix=meta.matrix_type,
        )
        if fig is not None:
            fig.savefig(plots_dir / f"concentrations_{tag}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Plot: concentrations")
    except Exception as e:
        logger.warning(f"  Concentration plot failed: {e}")

    # 3. Decay curves
    try:
        fig = plot_decay_curves(
            scored_df, edges_final, spectra_dict, config,
            max_panels=12,
        )
        if fig is not None:
            fig.savefig(plots_dir / f"decay_curves_{tag}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Plot: decay_curves")
    except Exception as e:
        logger.warning(f"  Decay curve plot failed: {e}")

    # 4. Peak assignments
    try:
        fig = plot_peak_assignments(edges_final, scored_df, top_n=15)
        if fig is not None:
            fig.savefig(plots_dir / f"peak_assignments_{tag}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Plot: peak_assignments")
    except Exception as e:
        logger.warning(f"  Peak assignment plot failed: {e}")

    # 5. Tiered convergence
    try:
        last_key = list(result.solver_results.keys())[-1]
        last_result = result.solver_results[last_key]
        fig = plot_tiered_convergence(
            last_result, scored_df,
            tier_thresholds={"confirmed": 0.65, "probable": 0.50, "possible": 0.30},
        )
        if fig is not None:
            fig.savefig(plots_dir / f"convergence_{tag}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Plot: convergence")
    except Exception as e:
        logger.warning(f"  Convergence plot failed: {e}")

    plt.close("all")  # clean up


# =====================================================================
#  Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="NAA Batch Analysis")
    parser.add_argument("samples", nargs="*", help="Sample IDs (e.g., ucb1902 ucb1903)")
    parser.add_argument("--fast", action="store_true", help="Skip weight optimization")
    parser.add_argument("--dry-run", action="store_true", help="Discover samples only")
    parser.add_argument("--no-priors", action="store_true", help="Don't use adaptive priors")
    parser.add_argument("--output", default=str(RESULTS_DIR), help="Output directory")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Discover samples ──
    sample_ids = args.samples if args.samples else None
    samples = discover_samples(
        str(DATA_DIR),
        sample_ids=sample_ids,
        check_priors=not args.no_priors,
        verbose=True,
    )

    if not samples:
        print("No samples found!")
        return

    if args.dry_run:
        print("\nDry run — no pipeline execution.")
        return

    # ── Load shared resources (once) ──
    print("\nLoading nuclear data and efficiency calibration...")
    config_init = NAAConfig(data_dir=str(DATA_DIR))
    nuclear_data = naa_nuclear_data.load_nuclear_data(config_init)
    eff_json = DATA_DIR / "2019_NAA_eff_calibration_parameters.json"
    eff_func = naa_nuclear_data.load_efficiency(eff_json)
    print("  Ready.")

    # ── Run each sample ──
    results = []
    for i, (sid, meta) in enumerate(sorted(samples.items())):
        print(f"\n[{i+1}/{len(samples)}] ", end="")
        try:
            r = run_one_sample(
                meta=meta,
                nuclear_data=nuclear_data,
                eff_func=eff_func,
                output_dir=output_dir,
                fast=args.fast,
                use_adaptive_prior=not args.no_priors,
            )
            results.append(r)
        except Exception as e:
            logger.error(f"FAILED: {sid} — {e}")
            import traceback
            traceback.print_exc()
            results.append({"sample_id": sid, "error": str(e)})

        # Re-discover with updated priors for next sample
        if not args.no_priors and i < len(samples) - 1:
            samples = discover_samples(
                str(DATA_DIR),
                sample_ids=sample_ids,
                check_priors=True,
                verbose=False,
            )

    # ── Summary ──
    print(f"\n{'='*70}")
    print(f"  BATCH ANALYSIS COMPLETE")
    print(f"{'='*70}")
    print(f"  {'Sample':10s}  {'Species':22s}  {'Hyp':>5s}  {'Conf':>5s}  {'Elem':>5s}  {'Status'}")
    print(f"  {'-'*65}")
    for r in results:
        if "error" in r:
            print(f"  {r['sample_id']:10s}  {'':22s}  {'':>5s}  {'':>5s}  {'':>5s}  FAILED: {r['error'][:30]}")
        else:
            print(f"  {r['sample_id']:10s}  {r['species']:22s}  "
                  f"{r['n_hypotheses']:>5d}  {r['n_confident']:>5d}  "
                  f"{r['n_elements']:>5d}  {'OK' if r['converged'] else 'WARN'}")

    # Save batch summary
    summary_path = output_dir / "batch_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Summary → {summary_path}")
    print(f"  Results → {output_dir}/")


if __name__ == "__main__":
    main()
