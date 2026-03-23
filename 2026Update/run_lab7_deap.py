#!/usr/bin/env python3
"""
Lab 7 — DEAP Supervised Weight Optimization
============================================
Runs the pipeline on BOTH Lab 7 samples, then optimizes S-score weights
using ground-truth isotope labels from the assay reports.

Expected isotopes (from assay):
  Sample 1: Cr51, Mn54, Fe59, Co60, Mo99, W187  (Mn56 decayed, Tc99m meta-filtered)
  Sample 2: Cr51, Mn54, Co58, Fe59, Co60, Mo99, W187  (same caveats)

Co58 is 0 Bq in Sample 1 but 210 Bq in Sample 2, so it IS expected for Sample 2.
"""
import os, sys, time, logging, warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')
warnings.filterwarnings('ignore', category=FutureWarning)

import numpy as np
import pandas as pd

pd.set_option('display.max_columns', 40)
pd.set_option('display.max_colwidth', 60)
pd.set_option('display.width', 200)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULES_DIR = os.path.join(BASE_DIR, 'modules')
DATA_DIR = os.path.join(BASE_DIR, 'data')

sys.path.insert(0, MODULES_DIR)
sys.path.insert(0, BASE_DIR)

logging.basicConfig(level=logging.WARNING, format='%(name)s | %(levelname)s | %(message)s')
logger = logging.getLogger("lab7_deap")
logger.setLevel(logging.INFO)

# =====================================================================
#  Ground truth isotope sets
# =====================================================================
# All isotopes with nonzero activity that we expect the pipeline to find
# (excluding Mn56 which has decayed and Tc99m which is meta-filtered)
EXPECTED_S1 = {'Cr51', 'Mn54', 'Fe59', 'Co60', 'Mo99', 'W187'}
EXPECTED_S2 = {'Cr51', 'Mn54', 'Co58', 'Fe59', 'Co60', 'Mo99', 'W187'}
# Combined for multi-sample optimization
EXPECTED_ALL = EXPECTED_S1 | EXPECTED_S2

GROUND_TRUTH_S1 = {
    "Cr-51": 4.26e4, "Mn-54": 1.48e2, "Mn-56": 4.81e1, "Co-58": 0.0,
    "Fe-59": 5.48e2, "Co-60": 3.07e2, "Mo-99": 2.00e2, "Tc-99m": 6.85e3, "W-187": 9.89e4,
}
GROUND_TRUTH_S2 = {
    "Cr-51": 1.90e4, "Mn-54": 4.29e2, "Mn-56": 1.39e4, "Co-58": 2.10e2,
    "Fe-59": 2.41e2, "Co-60": 2.42e2, "Mo-99": 6.70e2, "Tc-99m": 8.03e3, "W-187": 4.34e4,
}


# =====================================================================
#  Helper: run pipeline for one sample
# =====================================================================
def run_sample(sample, eff, nuclear_data, run_weight_opt=False, custom_weights=None):
    """Run full pipeline on a UniversalSample, return scored_df."""
    from naa_universal_ingest import to_pipeline_inputs
    from naa_config import NAAConfig
    from naa_pipeline import run_full_pipeline, PipelineConfig, apply_depth_presets
    from naa_iterative_solver import IterativeSolverConfig
    from naa_isotope_layer import build_isotope_candidates, extended_line_search
    from naa_filter import filter_gamma_evidence, filter_nuclear_data, bucket_filter
    from tiered_acceptance import classify_tiers, arbitrate_pathways

    bridge = to_pipeline_inputs(sample, eff, verbose=0)
    spectra_dict = bridge["spectra_dict"]
    peaks_df = bridge["peaks_df"]
    config = bridge["config"]
    eff_func = bridge["eff_func"]

    config.data_dir = DATA_DIR
    config.analysis_depth = 3
    config.verbose_level = 0
    config.sample_matrix = "none"
    config.irr_start = "2020-11-10 12:00:00"
    config.irr_stop = "2020-11-10 12:00:30"
    config.flux_thermal = 4.6e12
    config.flux_fast = 0.0

    # Synthesize peak_tables
    combined_peaks, counts_dict, uncs_dict = {}, {}, {}
    for spec_label, grp in peaks_df.groupby("Spectrum"):
        energies = grp["PeakEnergy"].values.astype(float)
        counts = grp["PeakCounts"].values.astype(float)
        uncs = grp["PeakUnc"].values.astype(float)
        order = np.argsort(energies)
        energies, counts, uncs = energies[order], counts[order], uncs[order]
        combined_peaks[spec_label] = {"sub_peaks": energies.tolist(), "raw_only": [], "all_peaks": energies.tolist()}
        counts_dict[spec_label] = {"sub_peaks": counts.tolist(), "all_peaks": counts.tolist()}
        uncs_dict[spec_label] = {"sub_peaks": uncs.tolist(), "all_peaks": uncs.tolist()}

    peak_tables = {"combined_peaks": combined_peaks, "counts": {"PF": (counts_dict, uncs_dict)},
                   "spectra_dict": spectra_dict, "sub_spectra_dict": spectra_dict}

    # Build candidates
    candidates_df = build_isotope_candidates(peak_tables, nuclear_data, config)
    candidates_df, _ = extended_line_search(candidates_df, peak_tables, config,
                                            delta_e_ext=5.0, sigma_match=2.0, min_anchors=1)

    # Filter
    try:
        gamma_result = filter_gamma_evidence(candidates_df, nuclear_data, spectra_dict, eff_func, config)
        filtered_df = gamma_result.filtered_df
    except Exception:
        bf_result = bucket_filter(candidates_df, nuclear_data, config, spectra_dict)
        filtered_df = bf_result.traceable_ground

    try:
        nuc_result = filter_nuclear_data(filtered_df, nuclear_data, config)
        hypotheses_df = nuc_result.filtered_df
    except Exception:
        hypotheses_df = filtered_df.copy()

    # Solver
    solver_cfg = IterativeSolverConfig()
    pipeline_cfg = PipelineConfig(
        run_weight_opt=run_weight_opt,
        run_feedback=True,
        sample_mass_g=sample.mass_g or 0.3,
        nuclear_data=nuclear_data,
        verbose=False,
    )
    apply_depth_presets(config, solver_cfg, pipeline_cfg)

    # Apply custom weights if provided
    if custom_weights is not None:
        config.weights = custom_weights.copy()

    try:
        result = run_full_pipeline(
            hypotheses_df=hypotheses_df, peaks_df=peaks_df.copy(),
            spectra_dict=spectra_dict, eff_func=eff_func,
            config=config, solver_cfg=solver_cfg, pipeline_cfg=pipeline_cfg,
        )
        return result.scored_df, result
    except Exception:
        from naa_iterative_solver import iterative_solve
        solver_result = iterative_solve(
            hypotheses_df=hypotheses_df, peaks_df=peaks_df.copy(),
            spectra_dict=spectra_dict, eff_func=eff_func,
            config=config, solver_cfg=solver_cfg, verbose=False,
            nuclear_data=nuclear_data, sample_mass_g=sample.mass_g or 0.3,
        )
        scored_df = solver_result.scored_df
        scored_df = arbitrate_pathways(scored_df)
        scored_df = classify_tiers(scored_df)
        return scored_df, solver_result


# =====================================================================
#  Helper: evaluate ground truth
# =====================================================================
def evaluate_gt(scored_df, ground_truth, label):
    """Print ground truth comparison, return (n_found, n_expected)."""
    all_found = set(scored_df["Isotope"].astype(str).str.strip().unique())
    n_found = 0
    n_expected = 0

    print(f"\n  {label}:")
    print(f"  {'Isotope':12s}  {'Bq':>12s}  {'Found':6s}  {'Conf':>8s}  {'Tier':8s}")
    print("  " + "-" * 55)

    for gt_name, bq in ground_truth.items():
        iso_search = gt_name.replace("-", "").upper()
        matches = scored_df[scored_df["Isotope"].astype(str).str.strip().str.upper() == iso_search]
        found = len(matches) > 0

        if bq > 0:
            n_expected += 1
            if found:
                n_found += 1

        if found:
            row = matches.iloc[0]
            conf = f"{row.get('Confidence', 0):.3f}"
            tier = str(row.get("Tier", row.get("TierNumeric", "?")))
        else:
            conf = ""
            tier = ""

        status = "YES" if found else "NO"
        if bq == 0 and not found: status = "OK(0Bq)"
        elif bq == 0 and found: status = "FALSE+"

        print(f"  {gt_name:12s}  {bq:>12.1f}  {status:6s}  {conf:>8s}  {tier:8s}")

    print(f"  Score: {n_found}/{n_expected} expected isotopes found")
    return n_found, n_expected


# =====================================================================
#  MAIN
# =====================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  LAB 7 — DEAP SUPERVISED WEIGHT OPTIMIZATION")
    print("=" * 70)

    # ── Step 1: Ingest ──
    print("\n[1/5] Ingesting Lab 7 data...")
    from naa_universal_ingest import ingest_lab7_excel, print_ingestion_report
    from naa_efficiency import from_lab7_coefficients
    from naa_nuclear_data import load_nuclear_data

    EXCEL_PATH = os.path.join(BASE_DIR, 'UCB NAA TEST DATA', 'lab7', 'EXP7_DATA.xlsx')
    META_CSV = os.path.join(DATA_DIR, 'ucb_test_data', 'lab7_metadata.csv')
    samples = ingest_lab7_excel(EXCEL_PATH, META_CSV, verbose=0)

    eff = from_lab7_coefficients(
        C0=-3.93, C1=0.849, C2=0.00549, C3=-0.216, C4=0.181, C5=-0.0482, S=962
    )

    from naa_config import NAAConfig
    dummy_cfg = NAAConfig()
    dummy_cfg.data_dir = DATA_DIR
    dummy_cfg.analysis_depth = 3
    dummy_cfg.irr_start = "2020-11-10 12:00:00"
    dummy_cfg.irr_stop = "2020-11-10 12:00:30"
    dummy_cfg.flux_thermal = 4.6e12
    dummy_cfg.flux_fast = 0.0
    nuclear_data = load_nuclear_data(dummy_cfg)
    print(f"  Loaded {len(samples)} samples, {len(nuclear_data['gamma_db'])} gamma lines")

    # ── Step 2: Baseline runs (both samples, current weights) ──
    print("\n[2/5] Running baseline pipeline (both samples, current weights)...")

    t0 = time.time()
    scored_s1, result_s1 = run_sample(samples[0], eff, nuclear_data)
    t1 = time.time()
    print(f"  Sample 1: {len(scored_s1)} hypotheses in {t1-t0:.1f}s")

    scored_s2, result_s2 = run_sample(samples[1], eff, nuclear_data)
    t2 = time.time()
    print(f"  Sample 2: {len(scored_s2)} hypotheses in {t2-t1:.1f}s")

    # ── Step 3: Baseline ground truth ──
    print("\n[3/5] Baseline ground truth comparison...")
    n1_before, e1 = evaluate_gt(scored_s1, GROUND_TRUTH_S1, "SAMPLE 1 (baseline)")
    n2_before, e2 = evaluate_gt(scored_s2, GROUND_TRUTH_S2, "SAMPLE 2 (baseline)")
    total_before = n1_before + n2_before
    total_expected = e1 + e2
    print(f"\n  BASELINE TOTAL: {total_before}/{total_expected} expected isotopes found")

    # ── Step 4: DEAP optimization ──
    print("\n[4/5] Running DEAP supervised weight optimization...")
    print(f"  Expected isotopes (combined): {sorted(EXPECTED_ALL)}")
    print(f"  This uses ground-truth labels to guide weight evolution.")
    print(f"  DEAP will maximize separation: mean(true) - mean(false) confidence.")

    from naa_weight_optimizer import optimize_weights, OptimizationConfig, SCORE_COLUMNS

    # Get current weights from config
    from naa_config import NAAConfig
    base_cfg = NAAConfig()
    current_weights = {}
    for key in SCORE_COLUMNS:
        attr = f"w_{key.lower()}" if not key.startswith("S_") else f"w_{key.lower()}"
        current_weights[key] = getattr(base_cfg, attr, 0.05)

    # Fallback: use V20 weights directly
    current_weights = {
        "S1": 0.080, "S2": 0.250, "S3": 0.005, "S4": 0.100, "S5": 0.025,
        "S6": 0.015, "S7": 0.180, "S8": 0.060, "S9": 0.020, "S10": 0.005,
        "S11": 0.050, "S12": 0.020, "S_deconv": 0.050, "S_matrix": 0.060,
    }
    print(f"\n  Current weights:")
    for k, v in current_weights.items():
        print(f"    {k:10s}: {v:.3f}")

    # Combine scored DataFrames from both samples for joint optimization
    # Tag with sample ID so we can separate later
    scored_s1_tagged = scored_s1.copy()
    scored_s1_tagged["_sample"] = "S1"
    scored_s2_tagged = scored_s2.copy()
    scored_s2_tagged["_sample"] = "S2"
    combined_scored = pd.concat([scored_s1_tagged, scored_s2_tagged], ignore_index=True)

    # For combined optimization: expected isotopes from both samples
    # Note: Co58 is expected for S2 (210 Bq) but NOT for S1 (0 Bq)
    # The supervised fitness just checks if isotope name is in expected set,
    # so we include Co58 since it's genuinely present in Sample 2
    print(f"\n  Combined hypotheses: {len(combined_scored)} rows")
    print(f"  Unique isotopes: {combined_scored['Isotope'].nunique()}")

    opt_cfg = OptimizationConfig(
        pop_size=60,
        n_generations=80,
        supervised_weight=0.6,
        supervised_penalty_scale=2.0,
        tier_weight=0.3,
        valley_weight=1.0,
        verbose=True,
        random_seed=42,
    )

    t_start = time.time()
    best_weights, info = optimize_weights(
        combined_scored,
        current_weights,
        cfg=opt_cfg,
        expected_isotopes=EXPECTED_ALL,
        method="deap",
    )
    t_deap = time.time() - t_start
    print(f"\n  DEAP completed in {t_deap:.1f}s ({t_deap/60:.1f} min)")

    print(f"\n  Optimized weights:")
    for k in sorted(best_weights.keys()):
        old = current_weights.get(k, 0)
        new = best_weights[k]
        delta = new - old
        arrow = "+" if delta > 0 else ""
        print(f"    {k:10s}: {old:.3f} -> {new:.3f}  ({arrow}{delta:.3f})")

    print(f"\n  Optimization info:")
    print(f"    Baseline fitness: {info.get('baseline_fitness', 'N/A')}")
    print(f"    Final fitness:    {info.get('best_fitness', 'N/A')}")
    if "final_details" in info:
        for mode, val in info["final_details"].items():
            if isinstance(val, dict):
                for subk, subv in val.items():
                    if isinstance(subv, float):
                        print(f"    {mode}.{subk}: {subv:.4f}")
            elif isinstance(val, float):
                print(f"    {mode}: {val:.4f}")

    # ── Step 5: Re-run with optimized weights ──
    print("\n[5/5] Re-running pipeline with optimized weights...")

    t0 = time.time()
    scored_s1_opt, _ = run_sample(samples[0], eff, nuclear_data, custom_weights=best_weights)
    t1 = time.time()
    print(f"  Sample 1 (optimized): {len(scored_s1_opt)} hypotheses in {t1-t0:.1f}s")

    scored_s2_opt, _ = run_sample(samples[1], eff, nuclear_data, custom_weights=best_weights)
    t2 = time.time()
    print(f"  Sample 2 (optimized): {len(scored_s2_opt)} hypotheses in {t2-t1:.1f}s")

    # Ground truth comparison
    print("\n" + "=" * 70)
    print("  OPTIMIZED RESULTS vs GROUND TRUTH")
    print("=" * 70)
    n1_after, _ = evaluate_gt(scored_s1_opt, GROUND_TRUTH_S1, "SAMPLE 1 (optimized)")
    n2_after, _ = evaluate_gt(scored_s2_opt, GROUND_TRUTH_S2, "SAMPLE 2 (optimized)")
    total_after = n1_after + n2_after

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  BEFORE:  {total_before}/{total_expected} expected isotopes found     │")
    print(f"  │  AFTER:   {total_after}/{total_expected} expected isotopes found     │")
    delta = total_after - total_before
    arrow = "+" if delta > 0 else ""
    print(f"  │  CHANGE:  {arrow}{delta} isotopes                      │")
    print(f"  └─────────────────────────────────────────┘")

    # Save optimized weights to JSON
    import json
    out_path = os.path.join(DATA_DIR, "lab7_optimized_weights.json")
    with open(out_path, "w") as f:
        json.dump({
            "weights": best_weights,
            "fitness": info.get("best_fitness"),
            "source": "DEAP supervised optimization on Lab 7 (both samples)",
            "expected_isotopes": sorted(EXPECTED_ALL),
            "baseline_score": f"{total_before}/{total_expected}",
            "optimized_score": f"{total_after}/{total_expected}",
        }, f, indent=2, default=str)
    print(f"\n  Weights saved to: {out_path}")

    # Print weight comparison table
    print(f"\n  {'Score':10s}  {'Before':>8s}  {'After':>8s}  {'Change':>8s}")
    print(f"  {'-'*40}")
    for k in sorted(best_weights.keys()):
        old = current_weights.get(k, 0)
        new = best_weights[k]
        d = new - old
        sign = "+" if d > 0 else ""
        print(f"  {k:10s}  {old:>8.3f}  {new:>8.3f}  {sign}{d:>7.3f}")

    print("\n" + "=" * 70)
    print("  DEAP OPTIMIZATION COMPLETE")
    print("=" * 70)
