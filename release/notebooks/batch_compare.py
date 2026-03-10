#!/usr/bin/env python3
"""
batch_compare.py — Run all 10 fish samples through NAA pipeline
================================================================

Four prior modes (2x2 grid: matrix prior × CRM fitness):

              CRM OFF          CRM ON
  Matrix OFF  physics_only     crm_only
  Matrix ON   matrix_only      full

  1. physics_only  — no matrix prior, no CRM fitness  (raw physics)
  2. matrix_only   — matrix prior ON,  CRM OFF        (pre-CRM baseline)
  3. crm_only      — matrix prior OFF, CRM ON         (isolates CRM effect)
  4. full          — matrix prior ON,  CRM ON         (recommended)

Outputs:
  - Per-sample evidence summary (human-readable: which lines matched, how close,
    who's sharing peaks, activity consistency)
  - Cross-sample comparison CSV
  - Console summary

Usage:
    cd notebooks/
    python batch_compare.py                     # depth=3, all modes
    python batch_compare.py --depth 1           # quick screening
    python batch_compare.py --mode crm_only     # single mode
    python batch_compare.py --samples ucb1901 ucb1902  # subset
"""

from pathlib import Path
import sys, time, argparse, json, warnings, re
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
try:
    warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)
except AttributeError:
    pass

# ── Paths ──
SCRIPT_DIR  = Path(__file__).resolve().parent
BASE_DIR    = SCRIPT_DIR.parent
MODULES_DIR = BASE_DIR / "modules"
DATA_DIR    = BASE_DIR / "data"
REPO_ROOT   = BASE_DIR.parent  # "Spectral Analysis Agentic Folder/"

for p in [REPO_ROOT, MODULES_DIR, BASE_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# ── Imports ──
from naa_config import NAAConfig
from naa_metadata_discovery import discover_samples
from naa_nuclear_data import load_nuclear_data, load_efficiency
from nuclear_data_unified import load_unified_nuclear_data
from naa_peak_cache import cached_peak_extraction, compute_fingerprint, load_cache
from naa_isotope_layer import build_isotope_candidates, extended_line_search
from naa_filter import phase1_bucket_filter
from naa_parent_hypotheses import expand_parent_hypotheses
from naa_deconvolution import build_peaks_df_from_peak_tables
from naa_iterative_solver import IterativeSolverConfig
from naa_pipeline import run_full_pipeline, PipelineConfig
from naa_matrix_priors import get_matrix_prior, get_merged_prior
from naa_adaptive_priors import reset_registry
from naa_weight_optimizer import OptimizationConfig
from naa_plotting import build_evidence_table
from naa_utils import parse_isotope
import naa_nuclear_data
import naa_peak_layer


ALL_SAMPLE_IDS = [f"ucb{i}" for i in range(1901, 1911)]

# ── Shared resources (loaded once) ──
_config_init = NAAConfig(data_dir=str(DATA_DIR))
_nuclear_data = load_nuclear_data(_config_init)
_eff_json = DATA_DIR / "2019_NAA_eff_calibration_parameters.json"
_eff_func = load_efficiency(_eff_json)
_background = str(DATA_DIR / "Background_Spectrum_12_20_19.Spe")
_nuc = load_unified_nuclear_data(str(DATA_DIR / "decay_chain_lut.json"))


def run_sample(sample_id: str, depth: int = 3, prior_mode: str = "matrix_only",
               verbose: bool = False) -> dict:
    """
    Run one sample through the full pipeline.

    Returns dict with keys: sample_id, mode, depth, result, meta, elapsed,
                            evidence_table, error
    """
    t0 = time.time()
    out = {"sample_id": sample_id, "mode": prior_mode, "depth": depth,
           "result": None, "meta": None, "elapsed": 0.0, "error": None}

    try:
        # ── Discover metadata ──
        all_meta = discover_samples(str(DATA_DIR), sample_ids=[sample_id], verbose=False)
        meta = all_meta[sample_id]
        out["meta"] = meta

        # ── Config ──
        config = NAAConfig(data_dir=str(DATA_DIR))
        config.analysis_depth = depth
        config.verbose_level = 0
        config.sample_matrix = meta.matrix_type
        config.container_type = meta.container_type
        config.sample_masses = [meta.mass_g]
        config.sample_info = [meta.species]
        config.sample_index = 0
        config.irr_start = meta.irr_start
        config.irr_stop = meta.irr_stop
        config.flux_thermal = meta.flux_thermal
        config.flux_fast = meta.flux_fast

        # ── Mode toggles ──
        #   physics_only:  No CRM lookup, no DEAP.  S_matrix = 0.50 (neutral)
        #   matrix_only:   CRM concentration lookup active → S_matrix informed.
        #                  No DEAP re-optimisation (weights from NAAConfig).
        #   crm_only:      (Disabled) — re-runs DEAP per sample. Slow.
        #   full:          (Disabled) — matrix + DEAP. Slow.
        use_matrix_prior = prior_mode in ("matrix_only", "full")
        use_crm = prior_mode in ("crm_only", "full")

        if use_matrix_prior:
            matrix_prior = get_merged_prior(config)
        else:
            matrix_prior = {}  # empty → S_matrix = 0.5 for everything

        crm_matrix_type = meta.matrix_type if use_crm else ""

        # ── Peak extraction (cached) ──
        fp, _ = compute_fingerprint(meta.spectra_files, _background, config)
        peak_tables = load_cache(str(DATA_DIR / "cache"), fp)
        if peak_tables is None:
            peak_tables = cached_peak_extraction(
                spectra_files=meta.spectra_files,
                background_file=_background,
                config=config,
                cache_dir=str(DATA_DIR / "cache"),
            )

        spectra_dict = peak_tables.get("spectra_raw", peak_tables.get("spectra_sub", {}))

        # ── Build candidates ──
        escape_dict = peak_tables.get("escape_analysis", {})
        candidates_df = build_isotope_candidates(peak_tables, _nuclear_data, config,
                                                  escape_dict=escape_dict)
        candidates_df, _ = extended_line_search(candidates_df, peak_tables, config)

        # ── Filter ──
        phase1 = phase1_bucket_filter(
            candidates_df, _nuclear_data, config,
            spectra_dict=spectra_dict,
        )

        # ── Hypotheses ──
        hyp_result = expand_parent_hypotheses(phase1, _nuclear_data, config, verbose=False)
        hypotheses_df = hyp_result.expanded_df
        peaks_df = build_peaks_df_from_peak_tables(peak_tables, method="PF",
                                                    escape_dict=escape_dict)

        # ── Meta bin ──
        meta_bin_isotopes = set()
        metas_df = phase1.buckets.get("traceable_meta", pd.DataFrame())
        if not metas_df.empty and "Isotope" in metas_df.columns:
            meta_bin_isotopes = set(metas_df["Isotope"].astype(str).unique())

        # ── Solver config ──
        solver_cfg = IterativeSolverConfig()
        pipeline_cfg = PipelineConfig(
            run_weight_opt=use_crm,  # enable DEAP only when CRM fitness needed
            weight_opt_cfg=OptimizationConfig(
                crm_weight=0.8 if use_crm else 0.0,
                crm_matrix_type=crm_matrix_type,
                prior_weight=0.4 if use_matrix_prior else 0.0,
                supervised_weight=0.0,
                pop_size=40,         # smaller pop for batch speed
                n_generations=80,    # fewer gens for batch speed
                verbose=False,
            ) if use_crm else None,
            nuclear_data=_nuclear_data,   # enables Phase 4 quantification → agg_df
            verbose=verbose,
        )

        # ── Run pipeline ──
        result = run_full_pipeline(
            hypotheses_df=hypotheses_df,
            peaks_df=peaks_df,
            spectra_dict=spectra_dict,
            eff_func=_eff_func,
            config=config,
            solver_cfg=solver_cfg,
            pipeline_cfg=pipeline_cfg,
            meta_bin_isotopes=meta_bin_isotopes,
            matrix_prior=matrix_prior,
        )
        out["result"] = result
        out["final_weights"] = dict(result.final_weights) if result.final_weights else None

    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        import traceback
        traceback.print_exc()

    out["elapsed"] = time.time() - t0
    return out


def run_batch(sample_ids, depth=3, modes=None, verbose=False):
    """Run all samples × modes. Returns list of result dicts."""
    if modes is None:
        modes = ["physics_only", "matrix_only", "crm_only", "full"]

    _MODE_DESC = {
        "physics_only":  "matrix OFF, CRM OFF  (raw physics)",
        "matrix_only":   "matrix ON,  CRM OFF  (pre-CRM baseline)",
        "crm_only":      "matrix OFF, CRM ON   (isolates CRM effect)",
        "full":          "matrix ON,  CRM ON   (recommended)",
    }

    all_results = []
    total = len(sample_ids) * len(modes)
    n = 0

    for mode in modes:
        # ── Prepare prior registry ──
        reset_registry(verbose=False)
        desc = _MODE_DESC.get(mode, mode)
        print(f"\n{'='*70}")
        print(f"MODE: {mode} — {desc}")
        print(f"{'='*70}")

        for sid in sample_ids:
            n += 1
            print(f"\n  [{n}/{total}] {sid} @ depth={depth}, mode={mode} ...", end="", flush=True)
            out = run_sample(sid, depth=depth, prior_mode=mode, verbose=verbose)
            elapsed = out["elapsed"]

            if out["error"]:
                print(f" ERROR ({elapsed:.1f}s): {out['error'][:80]}")
            else:
                r = out["result"]
                scored = r.scored_df
                n_conf = len(r.confident_df)
                tier_col = "TierNumeric" if "TierNumeric" in scored.columns else None

                # Count unique elements per tier
                elements = set()
                for iso in r.confident_df["Isotope"].unique():
                    elem, _, _ = parse_isotope(str(iso))
                    if elem:
                        elements.add(elem)

                t1 = t2 = t3 = 0
                if tier_col:
                    uniq = scored.drop_duplicates("Isotope")
                    t1 = int((uniq[tier_col] == 1).sum())
                    t2 = int((uniq[tier_col] == 2).sum())
                    t3 = int((uniq[tier_col] == 3).sum())

                print(f" OK ({elapsed:.1f}s) — {len(elements)} elements, "
                      f"T1={t1} T2={t2} T3={t3}, converged={r.converged}")

                # Build evidence table
                ev = build_evidence_table(r)
                out["evidence_table"] = ev

            all_results.append(out)

    return all_results


def build_comparison_table(all_results) -> pd.DataFrame:
    """
    Cross-sample comparison: for each element, which samples detected it
    and at what tier/confidence.  Also includes element-level concentration
    (from agg_df) so cached CSVs can drive the concentration heatmap.
    """
    rows = []
    for out in all_results:
        if out["error"] or out["result"] is None:
            continue
        r = out["result"]
        scored = r.scored_df
        tier_col = "TierNumeric" if "TierNumeric" in scored.columns else None

        # Build element -> concentration lookup from agg_df (if available)
        _agg_lut = {}
        agg = getattr(r, "agg_df", None)
        if agg is not None and not agg.empty and "Element" in agg.columns:
            c_col = "AvgConcentration_ppm" if "AvgConcentration_ppm" in agg.columns else "Concentration_ppm"
            u_col = "AvgConcentrationUnc_ppm" if "AvgConcentrationUnc_ppm" in agg.columns else None
            for _, arow in agg.iterrows():
                _agg_lut[str(arow["Element"])] = {
                    "conc": float(arow[c_col]) if pd.notna(arow[c_col]) else None,
                    "unc":  float(arow[u_col]) if u_col and pd.notna(arow.get(u_col)) else None,
                }

        for iso in scored["Isotope"].unique():
            iso_rows = scored[scored["Isotope"] == iso]
            tier = int(iso_rows[tier_col].min()) if tier_col else 99
            if tier > 3:
                continue
            conf = float(iso_rows["Confidence"].max())
            elem, _, _ = parse_isotope(str(iso))
            elem_key = elem or iso

            conc_info = _agg_lut.get(elem_key, {})
            rows.append({
                "Element": elem_key,
                "Isotope": iso,
                "Sample": out["sample_id"],
                "Mode": out["mode"],
                "Tier": tier,
                "Conf": round(conf, 3),
                "NSpectra": int(iso_rows["Spectrum"].nunique()),
                "AvgConcentration_ppm": conc_info.get("conc"),
                "AvgConcentrationUnc_ppm": conc_info.get("unc"),
            })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df


def print_cross_sample_summary(comparison_df):
    """Print which elements show up across how many samples."""
    if comparison_df.empty:
        print("No results to summarize.")
        return

    for mode in comparison_df["Mode"].unique():
        mdf = comparison_df[comparison_df["Mode"] == mode]
        print(f"\n{'='*70}")
        print(f"CROSS-SAMPLE SUMMARY — mode: {mode}")
        print(f"{'='*70}")

        # Element × sample pivot
        pivot = mdf.groupby(["Element", "Sample"]).agg(
            BestTier=("Tier", "min"),
            MaxConf=("Conf", "max"),
        ).reset_index()

        # Count how many samples each element appears in
        elem_counts = pivot.groupby("Element").agg(
            NSamples=("Sample", "nunique"),
            AvgConf=("MaxConf", "mean"),
            BestTier=("BestTier", "min"),
        ).sort_values(["BestTier", "NSamples"], ascending=[True, False])

        tier_label = {1: "CONF", 2: "PROB", 3: "POSS"}
        print(f"\n  {'Element':<8s} {'Samples':>7s}  {'BestTier':>8s}  {'AvgConf':>7s}  Detected In")
        print(f"  {'-'*8} {'-'*7}  {'-'*8}  {'-'*7}  {'-'*30}")
        for elem, row in elem_counts.iterrows():
            n = int(row["NSamples"])
            bt = tier_label.get(int(row["BestTier"]), "?")
            ac = float(row["AvgConf"])
            samples = sorted(pivot[pivot["Element"] == elem]["Sample"].unique())
            sample_str = ", ".join(s.replace("ucb", "") for s in samples)
            print(f"  {elem:<8s} {n:>4d}/10  {bt:>8s}  {ac:>7.3f}  {sample_str}")


def print_evidence_summary(all_results):
    """Print the human-readable evidence for each sample."""
    for out in all_results:
        if out.get("error") or out.get("evidence_table") is None:
            continue
        ev = out["evidence_table"]
        if ev.empty:
            continue

        print(f"\n{'='*70}")
        print(f"EVIDENCE: {out['sample_id']} — mode: {out['mode']} — depth: {out['depth']}")
        print(f"{'='*70}")
        print(f"  What a human would check: gamma line matches, peak ownership, consistency\n")

        for _, row in ev.iterrows():
            contested = row["Contested"]
            print(f"  {row['Isotope']:<10s} [{row['Tier']}]  Conf={row['Conf']}  "
                  f"Spectra={row['Spectra']}  Lines={row['Lines']}  "
                  f"AvgDeltaE={row['AvgDeltaE']}keV  Ownership={row['AvgOwnership']}  "
                  f"Contested={contested}  S1={row['S1_Consistency']}")
            print(f"    Lines: {row['LineDetails']}")
            print()


def main():
    parser = argparse.ArgumentParser(description="Batch NAA comparison")
    parser.add_argument("--depth", type=int, default=2, help="Analysis depth (1-4)")
    parser.add_argument("--mode", type=str, default=None,
                        help="Single mode: physics_only, matrix_only, crm_only, full")
    parser.add_argument("--samples", nargs="+", default=None,
                        help="Sample IDs (default: all 10)")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", type=str, default=None,
                        help="Output CSV path for comparison table")
    args = parser.parse_args()

    sample_ids = args.samples or ALL_SAMPLE_IDS
    modes = [args.mode] if args.mode else ["physics_only", "matrix_only", "crm_only", "full"]

    print(f"NAA Batch Comparison")
    print(f"  Samples: {len(sample_ids)} — {sample_ids}")
    print(f"  Depth:   {args.depth}")
    print(f"  Modes:   {modes}")
    print(f"  Total runs: {len(sample_ids) * len(modes)}")

    t0 = time.time()
    all_results = run_batch(sample_ids, depth=args.depth, modes=modes,
                            verbose=args.verbose)
    total_time = time.time() - t0

    # ── Evidence summaries ──
    print_evidence_summary(all_results)

    # ── Cross-sample comparison ──
    comparison = build_comparison_table(all_results)
    if not comparison.empty:
        print_cross_sample_summary(comparison)

        # Save CSV
        csv_path = args.output or str(BASE_DIR / "notebooks" / "batch_comparison.csv")
        comparison.to_csv(csv_path, index=False)
        print(f"\n  Comparison table saved to: {csv_path}")

    # ── Timing ──
    print(f"\n{'='*70}")
    print(f"Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    n_ok = sum(1 for r in all_results if r["error"] is None)
    n_err = sum(1 for r in all_results if r["error"] is not None)
    print(f"  Successful: {n_ok}, Errors: {n_err}")


if __name__ == "__main__":
    main()
