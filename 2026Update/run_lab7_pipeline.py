#!/usr/bin/env python3
"""
Lab 7 Metal Alloy — First Pipeline Run
=======================================
Ingest Lab 7 pre-extracted peak data, bridge to pipeline format,
run isotope matching + filtering + EM solver, compare to ground truth.
"""
import os, sys, time, logging, warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')
warnings.filterwarnings('ignore', category=FutureWarning)

import numpy as np
import pandas as pd

pd.set_option('display.max_columns', 40)
pd.set_option('display.max_colwidth', 60)
pd.set_option('display.width', 200)

# ── Paths ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULES_DIR = os.path.join(BASE_DIR, 'modules')
DATA_DIR = os.path.join(BASE_DIR, 'data')

sys.path.insert(0, MODULES_DIR)
sys.path.insert(0, BASE_DIR)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(name)s | %(levelname)s | %(message)s',
)
logger = logging.getLogger("lab7_runner")

# =====================================================================
#  STEP 1: Ingest Lab 7 data
# =====================================================================
print("=" * 70)
print("  STEP 1: INGESTING LAB 7 DATA")
print("=" * 70)

from naa_universal_ingest import ingest_lab7_excel, to_pipeline_inputs, print_ingestion_report
from naa_efficiency import from_lab7_coefficients

EXCEL_PATH = os.path.join(BASE_DIR, 'UCB NAA TEST DATA', 'lab7', 'EXP7_DATA.xlsx')
META_CSV = os.path.join(DATA_DIR, 'ucb_test_data', 'lab7_metadata.csv')

print(f"Excel: {EXCEL_PATH}")
print(f"Meta:  {META_CSV}")

samples = ingest_lab7_excel(EXCEL_PATH, META_CSV, verbose=2)
print_ingestion_report(samples)

# Build efficiency model
eff = from_lab7_coefficients(
    C0=-3.93, C1=0.849, C2=0.00549, C3=-0.216, C4=0.181, C5=-0.0482, S=962
)
print(f"\nEfficiency model: {eff}")
print(f"  eff(300 keV) = {eff.get_eff(300):.4e}")
print(f"  eff(1000 keV) = {eff.get_eff(1000):.4e}")
print(f"  eff(1332 keV) = {eff.get_eff(1332):.4e}")

# =====================================================================
#  STEP 2: Bridge to pipeline inputs (Sample 1)
# =====================================================================
print("\n" + "=" * 70)
print("  STEP 2: BRIDGE TO PIPELINE INPUTS (Sample 1)")
print("=" * 70)

sample1 = samples[0]
print(f"Sample: {sample1.sample_id}")
print(f"  mass_g:        {sample1.mass_g}")
print(f"  matrix_type:   {sample1.matrix_type}")
print(f"  source_format: {sample1.source_format}")
print(f"  spectra keys:  {list(sample1.spectra.keys())}")
print(f"  external_peaks keys: {list(sample1.external_peaks.keys()) if sample1.external_peaks else 'None'}")
if sample1.timing:
    t = sample1.timing
    print(f"  timing.mode:         {t.mode}")
    print(f"  timing.irr_duration: {t.irr_duration_s} s")
    print(f"  timing.decay_time:   {t.decay_time_s} s")
    print(f"  timing.count_time:   {t.count_time_s} s")
    print(f"  timing.flux_thermal: {t.flux_thermal}")
    print(f"  timing.flux_fast:    {t.flux_fast}")

bridge = to_pipeline_inputs(sample1, eff, verbose=2)

spectra_dict = bridge["spectra_dict"]
peaks_df = bridge["peaks_df"]
config = bridge["config"]
eff_func = bridge["eff_func"]
needs_peak_extraction = bridge["needs_peak_extraction"]

print(f"\nBridge output:")
print(f"  spectra_dict keys: {list(spectra_dict.keys())}")
print(f"  peaks_df shape:    {peaks_df.shape if peaks_df is not None else 'None'}")
print(f"  needs_peak_extraction: {needs_peak_extraction}")

if peaks_df is not None and len(peaks_df) > 0:
    print(f"\n  peaks_df columns: {list(peaks_df.columns)}")
    print(f"  peaks_df head:\n{peaks_df.head(10).to_string()}")
    print(f"\n  Energy range: {peaks_df['PeakEnergy'].min():.1f} - {peaks_df['PeakEnergy'].max():.1f} keV")
    print(f"  Spectra: {peaks_df['Spectrum'].unique().tolist()}")

# =====================================================================
#  STEP 3: Load nuclear data
# =====================================================================
print("\n" + "=" * 70)
print("  STEP 3: LOAD NUCLEAR DATA")
print("=" * 70)

from naa_config import NAAConfig
from naa_nuclear_data import load_nuclear_data

# Set data_dir on config
config.data_dir = DATA_DIR
# Set analysis depth for metal alloy (deep search)
config.analysis_depth = 3
config.verbose_level = 2

# Set sample_matrix to "none" since we don't have a metal_alloy prior
# (pipeline was designed for fish/sediment/etc.)
config.sample_matrix = "none"

# Set irradiation times from metadata if not already set
# Lab 7 uses relative timing — we need irr_start/stop for require_irradiation()
# Since these are relative mode, let's set reasonable values
# From metadata: irr_date=2020-11-10, irr_duration=30s, acq=2020-11-12 12:36:58
if not config.irr_start:
    config.irr_start = "2020-11-10 12:00:00"
if not config.irr_stop:
    config.irr_stop = "2020-11-10 12:00:30"  # 30s irradiation

# Set flux from metadata: 4.6e12
if config.flux_thermal is None:
    config.flux_thermal = 4.6e12
if config.flux_fast is None:
    config.flux_fast = 0.0  # Unknown fast flux, set to 0

print(f"Config:")
print(f"  data_dir:       {config.data_dir}")
print(f"  analysis_depth: {config.analysis_depth}")
print(f"  sample_matrix:  {config.sample_matrix}")
print(f"  irr_start:      {config.irr_start}")
print(f"  irr_stop:       {config.irr_stop}")
print(f"  flux_thermal:   {config.flux_thermal}")
print(f"  flux_fast:      {config.flux_fast}")
print(f"  delta_e:        {config.delta_e}")
print(f"  br_cutoff:      {config.br_cutoff}")
print(f"  hl_lower:       {config.hl_lower}")

nuclear_data = load_nuclear_data(config)
print(f"\nNuclear data loaded:")
print(f"  gamma_db:            {len(nuclear_data['gamma_db'])} lines")
print(f"  xs_lut:              {len(nuclear_data['xs_lut'])} entries")
print(f"  background_isotopes: {len(nuclear_data['background_isotopes'])} isotopes")
print(f"  natural_abundance:   {len(nuclear_data['natural_abundance'])} entries")

# =====================================================================
#  STEP 4: Build peak_tables structure from pre-extracted peaks
# =====================================================================
print("\n" + "=" * 70)
print("  STEP 4: SYNTHESIZE peak_tables FROM PRE-EXTRACTED PEAKS")
print("=" * 70)

# build_isotope_candidates expects:
#   peak_tables["combined_peaks"] = {spec_label: {"sub_peaks": [], "raw_only": [], "all_peaks": []}}
#   peak_tables["counts"] = {method: ({spec: {domain: counts}}, {spec: {domain: uncs}})}
#
# We have peaks_df with columns: Spectrum, PeakEnergy, PeakCounts, PeakUnc
# Since Lab 7 has no BG-subtracted spectrum (single measurement), all peaks are "sub"

def synthesize_peak_tables(peaks_df, method="PF", spec_dict=None):
    """Build peak_tables dict from a flat peaks DataFrame."""
    if spec_dict is None:
        spec_dict = spectra_dict  # fallback to global
    combined_peaks = {}
    counts_dict = {}
    uncs_dict = {}

    for spec_label, grp in peaks_df.groupby("Spectrum"):
        energies = grp["PeakEnergy"].values.astype(float)
        counts = grp["PeakCounts"].values.astype(float)
        uncs = grp["PeakUnc"].values.astype(float)

        # Sort by energy
        order = np.argsort(energies)
        energies = energies[order]
        counts = counts[order]
        uncs = uncs[order]

        # All peaks go to sub_peaks (no BG subtraction for Lab 7)
        combined_peaks[spec_label] = {
            "sub_peaks": energies.tolist(),
            "raw_only": [],
            "all_peaks": energies.tolist(),
        }

        counts_dict[spec_label] = {
            "sub_peaks": counts.tolist(),
            "all_peaks": counts.tolist(),
        }
        uncs_dict[spec_label] = {
            "sub_peaks": uncs.tolist(),
            "all_peaks": uncs.tolist(),
        }

    peak_tables = {
        "combined_peaks": combined_peaks,
        "counts": {method: (counts_dict, uncs_dict)},
        "spectra_dict": spec_dict,
        "sub_spectra_dict": spec_dict,  # same for Lab 7
    }
    return peak_tables

peak_tables = synthesize_peak_tables(peaks_df, method="PF")

for spec, data in peak_tables["combined_peaks"].items():
    n_peaks = len(data["all_peaks"])
    print(f"  {spec}: {n_peaks} peaks")
    if n_peaks > 0:
        print(f"    Energy range: {min(data['all_peaks']):.1f} - {max(data['all_peaks']):.1f} keV")

# =====================================================================
#  STEP 5: Build isotope candidates
# =====================================================================
print("\n" + "=" * 70)
print("  STEP 5: BUILD ISOTOPE CANDIDATES")
print("=" * 70)

from naa_isotope_layer import build_isotope_candidates, extended_line_search

t0 = time.time()
candidates_df = build_isotope_candidates(peak_tables, nuclear_data, config)
t_iso = time.time() - t0

print(f"  Time: {t_iso:.2f} s")
print(f"  Candidates: {len(candidates_df)} rows")
if not candidates_df.empty:
    print(f"  Unique isotopes: {candidates_df['Isotope'].nunique()}")
    print(f"  Spectra: {candidates_df['Spectrum'].unique().tolist()}")
    print(f"  Columns: {list(candidates_df.columns)}")

    # Show top 20 candidates by number of detected lines
    if 'DetectedEnergies' in candidates_df.columns:
        candidates_df['_n_det'] = candidates_df['DetectedEnergies'].apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
        top = candidates_df.nlargest(20, '_n_det')[['Spectrum','Isotope','_n_det','HalfLife','IsBackground']]
        print(f"\n  Top 20 candidates by detected lines:")
        print(top.to_string())
        candidates_df.drop(columns=['_n_det'], inplace=True)

# Extended line search
print("\n  Running extended line search...")
t0 = time.time()
candidates_df, ext_log = extended_line_search(
    candidates_df, peak_tables, config,
    delta_e_ext=5.0, sigma_match=2.0, min_anchors=1,
)
t_ext = time.time() - t0
print(f"  Extended search: {len(ext_log)} lines recovered in {t_ext:.2f} s")

# =====================================================================
#  STEP 6: Filter candidates
# =====================================================================
print("\n" + "=" * 70)
print("  STEP 6: FILTER CANDIDATES")
print("=" * 70)

from naa_filter import filter_gamma_evidence, filter_nuclear_data, bucket_filter

# Stage 1: Gamma evidence (cheap)
t0 = time.time()
try:
    gamma_result = filter_gamma_evidence(
        candidates_df, nuclear_data, spectra_dict, eff_func, config
    )
    filtered_df = gamma_result.filtered_df
    t_filt1 = time.time() - t0
    print(f"  Stage 1 (gamma evidence): {len(candidates_df)} -> {len(filtered_df)} in {t_filt1:.2f} s")
    if hasattr(gamma_result, 'bucket_summary') and gamma_result.bucket_summary:
        for name, bdf in gamma_result.bucket_summary.items():
            if isinstance(bdf, pd.DataFrame):
                print(f"    {name:24s}: {len(bdf)} rows")
except Exception as e:
    print(f"  Stage 1 FAILED: {e}")
    import traceback
    traceback.print_exc()
    # Fallback: use bucket_filter
    print("\n  Trying bucket_filter fallback...")
    try:
        bf_result = bucket_filter(candidates_df, nuclear_data, config, spectra_dict)
        filtered_df = bf_result.traceable_ground
        print(f"  Bucket filter: {len(candidates_df)} -> {len(filtered_df)} survivors")
        for name, bdf in bf_result.buckets.items():
            if isinstance(bdf, pd.DataFrame) and len(bdf) > 0:
                print(f"    {name:24s}: {len(bdf)} rows")
    except Exception as e2:
        print(f"  Bucket filter ALSO FAILED: {e2}")
        traceback.print_exc()
        # Ultimate fallback: skip filtering
        filtered_df = candidates_df.copy()
        print(f"  Using unfiltered candidates: {len(filtered_df)} rows")

# Stage 2: Nuclear data gate
print(f"\n  Stage 2 (nuclear data gate)...")
t0 = time.time()
try:
    nuc_result = filter_nuclear_data(filtered_df, nuclear_data, config)
    hypotheses_df = nuc_result.filtered_df
    t_filt2 = time.time() - t0
    print(f"  Stage 2: {len(filtered_df)} -> {len(hypotheses_df)} in {t_filt2:.2f} s")
except Exception as e:
    print(f"  Stage 2 FAILED: {e}")
    import traceback
    traceback.print_exc()
    hypotheses_df = filtered_df.copy()
    print(f"  Using stage-1 output as hypotheses: {len(hypotheses_df)} rows")

print(f"\n  Final hypotheses: {len(hypotheses_df)} rows")
if not hypotheses_df.empty:
    print(f"  Unique isotopes: {hypotheses_df['Isotope'].nunique()}")
    print(f"  Isotope list: {sorted(hypotheses_df['Isotope'].unique().tolist())}")

# =====================================================================
#  STEP 7: Build solver peaks_df (flat format for EM solver)
# =====================================================================
print("\n" + "=" * 70)
print("  STEP 7: BUILD SOLVER PEAKS_DF")
print("=" * 70)

# The EM solver needs peaks_df with: Spectrum, PeakEnergy, PeakCounts, PeakUnc
# We already have this from the bridge
solver_peaks_df = peaks_df.copy()
print(f"  Solver peaks_df: {len(solver_peaks_df)} peaks")
print(f"  Columns: {list(solver_peaks_df.columns)}")

# =====================================================================
#  STEP 8: Run full pipeline
# =====================================================================
print("\n" + "=" * 70)
print("  STEP 8: RUN FULL PIPELINE (EM Solver + Classification)")
print("=" * 70)

from naa_pipeline import run_full_pipeline, PipelineConfig, apply_depth_presets
from naa_iterative_solver import IterativeSolverConfig

solver_cfg = IterativeSolverConfig()

pipeline_cfg = PipelineConfig(
    run_weight_opt=False,       # Skip optimization for first run
    run_feedback=True,          # Enable concentration feedback
    sample_mass_g=sample1.mass_g or 0.219,  # from metadata
    nuclear_data=nuclear_data,
    verbose=True,
)

# Apply depth presets
apply_depth_presets(config, solver_cfg, pipeline_cfg)

print(f"  Solver config:")
print(f"    min_iters: {solver_cfg.min_iters}")
print(f"    max_iters: {solver_cfg.max_iters}")
print(f"    convergence_tol: {solver_cfg.convergence_tol}")
print(f"  Pipeline config:")
print(f"    sample_mass_g: {pipeline_cfg.sample_mass_g}")
print(f"    run_feedback: {pipeline_cfg.run_feedback}")
print(f"  Config:")
print(f"    lower_energy: {config.lower_energy}")
print(f"    upper_energy: {config.upper_energy}")
print(f"    hl_lower: {config.hl_lower}")
print(f"    br_cutoff: {config.br_cutoff}")

print(f"\n  Running EM solver with {len(hypotheses_df)} hypotheses...")
t0 = time.time()
try:
    result = run_full_pipeline(
        hypotheses_df=hypotheses_df,
        peaks_df=solver_peaks_df,
        spectra_dict=spectra_dict,
        eff_func=eff_func,
        config=config,
        solver_cfg=solver_cfg,
        pipeline_cfg=pipeline_cfg,
    )
    t_pipeline = time.time() - t0
    print(f"\n  Pipeline completed in {t_pipeline:.1f} s")
    print(f"  EM runs: {result.n_em_runs}")
    print(f"  Converged: {result.converged}")
    print(f"  Feedback rounds: {len(result.feedback_history)}")

    scored_df = result.scored_df
    confident_df = result.confident_df

except Exception as e:
    print(f"\n  PIPELINE FAILED: {e}")
    import traceback
    traceback.print_exc()

    # Try direct EM solver as fallback
    print("\n  Trying direct EM solver...")
    try:
        from naa_iterative_solver import iterative_solve

        solver_result = iterative_solve(
            hypotheses_df=hypotheses_df,
            peaks_df=solver_peaks_df,
            spectra_dict=spectra_dict,
            eff_func=eff_func,
            config=config,
            solver_cfg=solver_cfg,
            verbose=True,
            nuclear_data=nuclear_data,
            sample_mass_g=sample1.mass_g or 0.219,
        )
        scored_df = solver_result.scored_df
        confident_df = None
        print(f"  Direct solver: {len(scored_df)} hypotheses scored")
        print(f"  Converged: {solver_result.converged} in {solver_result.n_iters} iterations")

        # Classify tiers manually
        from tiered_acceptance import classify_tiers, arbitrate_pathways
        scored_df = arbitrate_pathways(scored_df)
        scored_df = classify_tiers(scored_df)

        if "TierNumeric" in scored_df.columns:
            confident_df = scored_df[scored_df["TierNumeric"] <= 2].copy()
        else:
            confident_df = scored_df[scored_df["Confidence"] >= 0.5].copy()

        result = None
        t_pipeline = time.time() - t0
        print(f"  Fallback completed in {t_pipeline:.1f} s")

    except Exception as e2:
        print(f"  DIRECT SOLVER ALSO FAILED: {e2}")
        traceback.print_exc()
        scored_df = hypotheses_df.copy()
        confident_df = pd.DataFrame()
        result = None

# =====================================================================
#  STEP 9: Results Analysis
# =====================================================================
print("\n" + "=" * 70)
print("  STEP 9: RESULTS ANALYSIS")
print("=" * 70)

if scored_df is not None and len(scored_df) > 0:
    # Tier distribution
    if "TierNumeric" in scored_df.columns:
        tier_names = {1: "CONFIRMED", 2: "PROBABLE", 3: "POSSIBLE", 4: "REJECTED"}
        print("\n  TIER DISTRIBUTION:")
        for tn, name in tier_names.items():
            count = int((scored_df["TierNumeric"] == tn).sum())
            print(f"    Tier {tn} ({name:10s}): {count}")

    # All identified isotopes with confidence
    print("\n  ALL SCORED ISOTOPES:")
    cols_to_show = ["Isotope", "Confidence"]
    if "TierNumeric" in scored_df.columns:
        cols_to_show.append("TierNumeric")
    if "Tier" in scored_df.columns:
        cols_to_show.append("Tier")
    if "Spectrum" in scored_df.columns:
        cols_to_show.append("Spectrum")

    # Add activity if available
    for acol in ["AvgActivity", "AvgActivity_iterative"]:
        if acol in scored_df.columns:
            cols_to_show.append(acol)
            break

    avail_cols = [c for c in cols_to_show if c in scored_df.columns]
    display = scored_df[avail_cols].sort_values("Confidence", ascending=False)
    print(display.to_string())

    # Confident isotopes
    if confident_df is not None and len(confident_df) > 0:
        print(f"\n  CONFIDENT ISOTOPES (Tier 1 + Tier 2): {len(confident_df)}")
        avail = [c for c in avail_cols if c in confident_df.columns]
        print(confident_df[avail].sort_values("Confidence", ascending=False).to_string())

# =====================================================================
#  STEP 10: Ground truth comparison
# =====================================================================
print("\n" + "=" * 70)
print("  STEP 10: GROUND TRUTH COMPARISON")
print("=" * 70)

ground_truth = {
    "Cr-51":   {"Bq": 4.26e4, "isotope_names": ["Cr51"]},
    "Mn-54":   {"Bq": 1.48e2, "isotope_names": ["Mn54"]},
    "Mn-56":   {"Bq": 4.81e1, "isotope_names": ["Mn56"]},
    "Co-58":   {"Bq": 0.0,    "isotope_names": ["Co58"]},   # should NOT be found
    "Fe-59":   {"Bq": 5.48e2, "isotope_names": ["Fe59"]},
    "Co-60":   {"Bq": 3.07e2, "isotope_names": ["Co60"]},
    "Mo-99":   {"Bq": 2.00e2, "isotope_names": ["Mo99"]},
    "Tc-99m":  {"Bq": 6.85e3, "isotope_names": ["Tc99m"]},
    "W-187":   {"Bq": 9.89e4, "isotope_names": ["W187"]},
}

if scored_df is not None and len(scored_df) > 0:
    all_found = set(scored_df["Isotope"].astype(str).str.strip().unique())

    print(f"\n  {'Ground Truth':12s}  {'Activity (Bq)':>14s}  {'Found?':6s}  {'Pipeline Name':16s}  {'Confidence':>10s}  {'Tier':8s}")
    print("  " + "-" * 80)

    for gt_name, gt_info in ground_truth.items():
        found = False
        pipeline_name = ""
        conf = ""
        tier = ""

        for iso_name in gt_info["isotope_names"]:
            matches = scored_df[scored_df["Isotope"].astype(str).str.strip().str.upper() == iso_name.upper()]
            if len(matches) > 0:
                found = True
                row = matches.iloc[0]
                pipeline_name = str(row["Isotope"])
                conf = f"{row.get('Confidence', 0):.3f}"
                tier = str(row.get("Tier", row.get("TierNumeric", "?")))
                break

        status = "YES" if found else "NO"
        if gt_info["Bq"] == 0 and not found:
            status = "OK (0 Bq)"
        elif gt_info["Bq"] == 0 and found:
            status = "FALSE+"

        print(f"  {gt_name:12s}  {gt_info['Bq']:>14.1f}  {status:6s}  {pipeline_name:16s}  {conf:>10s}  {tier:8s}")

    # Also show unexpected isotopes found
    expected_isos = set()
    for gt_info in ground_truth.values():
        for name in gt_info["isotope_names"]:
            expected_isos.add(name.upper())

    unexpected = [iso for iso in all_found if iso.upper() not in expected_isos and iso != "NoMatchFound"]
    if unexpected:
        print(f"\n  UNEXPECTED ISOTOPES FOUND ({len(unexpected)}):")
        for iso in sorted(unexpected):
            row = scored_df[scored_df["Isotope"] == iso].iloc[0]
            conf = row.get("Confidence", 0)
            tier = row.get("Tier", row.get("TierNumeric", "?"))
            print(f"    {iso:16s}  conf={conf:.3f}  tier={tier}")

print("\n" + "=" * 70)
print("  SAMPLE 1 DONE")
print("=" * 70)

# =====================================================================
#  SAMPLE 2: Repeat the full pipeline for Lab 7, Sample 2
# =====================================================================
print("\n" + "#" * 70)
print("#" * 70)
print("  LAB 7 — SAMPLE 2")
print("#" * 70)
print("#" * 70)

sample2 = samples[1]
print(f"\nSample: {sample2.sample_id}")
print(f"  mass_g:        {sample2.mass_g}")
print(f"  matrix_type:   {sample2.matrix_type}")
if sample2.timing:
    t2 = sample2.timing
    print(f"  timing.irr_duration: {t2.irr_duration_s} s")
    print(f"  timing.decay_time:   {t2.decay_time_s} s")
    print(f"  timing.count_time:   {t2.count_time_s} s")

bridge2 = to_pipeline_inputs(sample2, eff, verbose=2)
spectra_dict2 = bridge2["spectra_dict"]
peaks_df2 = bridge2["peaks_df"]
config2 = bridge2["config"]
eff_func2 = bridge2["eff_func"]

config2.data_dir = DATA_DIR
config2.analysis_depth = 3
config2.verbose_level = 2
config2.sample_matrix = "none"
config2.irr_start = "2020-11-10 12:00:00"
config2.irr_stop = "2020-11-10 12:00:30"
config2.flux_thermal = 4.6e12
config2.flux_fast = 0.0

if peaks_df2 is not None and len(peaks_df2) > 0:
    print(f"\n  peaks_df2 shape: {peaks_df2.shape}")
    print(f"  Energy range: {peaks_df2['PeakEnergy'].min():.1f} - {peaks_df2['PeakEnergy'].max():.1f} keV")

# Reload nuclear data for sample 2
nuclear_data2 = load_nuclear_data(config2)

# Synthesize peak_tables
peak_tables2 = synthesize_peak_tables(peaks_df2, method="PF", spec_dict=spectra_dict2)

# Build isotope candidates
print("\n  Building isotope candidates...")
candidates_df2 = build_isotope_candidates(peak_tables2, nuclear_data2, config2)
candidates_df2, ext_log2 = extended_line_search(
    candidates_df2, peak_tables2, config2,
    delta_e_ext=5.0, sigma_match=2.0, min_anchors=1,
)
print(f"  Candidates: {len(candidates_df2)} rows, {candidates_df2['Isotope'].nunique()} unique isotopes")

# Filter
print("\n  Filtering candidates...")
try:
    gamma_result2 = filter_gamma_evidence(candidates_df2, nuclear_data2, spectra_dict2, eff_func2, config2)
    filtered_df2 = gamma_result2.filtered_df
    print(f"  Stage 1 (gamma evidence): {len(candidates_df2)} -> {len(filtered_df2)}")
except Exception as e:
    print(f"  Stage 1 FAILED: {e}")
    bf_result2 = bucket_filter(candidates_df2, nuclear_data2, config2, spectra_dict2)
    filtered_df2 = bf_result2.traceable_ground
    print(f"  Bucket filter fallback: {len(candidates_df2)} -> {len(filtered_df2)}")

try:
    nuc_result2 = filter_nuclear_data(filtered_df2, nuclear_data2, config2)
    hypotheses_df2 = nuc_result2.filtered_df
    print(f"  Stage 2: {len(filtered_df2)} -> {len(hypotheses_df2)}")
except Exception as e:
    print(f"  Stage 2 FAILED: {e}")
    hypotheses_df2 = filtered_df2.copy()

print(f"  Final hypotheses: {len(hypotheses_df2)} rows, {hypotheses_df2['Isotope'].nunique()} unique")

# Run EM solver
print("\n  Running EM solver...")
solver_cfg2 = IterativeSolverConfig()
pipeline_cfg2 = PipelineConfig(
    run_weight_opt=False,
    run_feedback=True,
    sample_mass_g=sample2.mass_g or 0.475,
    nuclear_data=nuclear_data2,
    verbose=True,
)
apply_depth_presets(config2, solver_cfg2, pipeline_cfg2)

scored_df2 = None
confident_df2 = None

try:
    result2 = run_full_pipeline(
        hypotheses_df=hypotheses_df2,
        peaks_df=peaks_df2.copy(),
        spectra_dict=spectra_dict2,
        eff_func=eff_func2,
        config=config2,
        solver_cfg=solver_cfg2,
        pipeline_cfg=pipeline_cfg2,
    )
    print(f"  Pipeline completed: EM runs={result2.n_em_runs}, converged={result2.converged}")
    scored_df2 = result2.scored_df
    confident_df2 = result2.confident_df
except Exception as e:
    print(f"  Pipeline FAILED: {e}")
    try:
        from naa_iterative_solver import iterative_solve
        solver_result2 = iterative_solve(
            hypotheses_df=hypotheses_df2,
            peaks_df=peaks_df2.copy(),
            spectra_dict=spectra_dict2,
            eff_func=eff_func2,
            config=config2,
            solver_cfg=solver_cfg2,
            verbose=True,
            nuclear_data=nuclear_data2,
            sample_mass_g=sample2.mass_g or 0.475,
        )
        scored_df2 = solver_result2.scored_df
        print(f"  Direct solver: {len(scored_df2)} hypotheses, converged={solver_result2.converged}")
        from tiered_acceptance import classify_tiers, arbitrate_pathways
        scored_df2 = arbitrate_pathways(scored_df2)
        scored_df2 = classify_tiers(scored_df2)
        if "TierNumeric" in scored_df2.columns:
            confident_df2 = scored_df2[scored_df2["TierNumeric"] <= 2].copy()
        else:
            confident_df2 = scored_df2[scored_df2["Confidence"] >= 0.5].copy()
    except Exception as e2:
        print(f"  Direct solver ALSO FAILED: {e2}")
        import traceback
        traceback.print_exc()
        scored_df2 = hypotheses_df2.copy()
        confident_df2 = pd.DataFrame()

# ── Sample 2 Results ──
print("\n" + "=" * 70)
print("  SAMPLE 2 RESULTS")
print("=" * 70)

if scored_df2 is not None and len(scored_df2) > 0:
    if "TierNumeric" in scored_df2.columns:
        tier_names = {1: "CONFIRMED", 2: "PROBABLE", 3: "POSSIBLE", 4: "REJECTED"}
        print("\n  TIER DISTRIBUTION:")
        for tn, name in tier_names.items():
            count = int((scored_df2["TierNumeric"] == tn).sum())
            print(f"    Tier {tn} ({name:10s}): {count}")

    cols_show2 = ["Isotope", "Confidence"]
    if "TierNumeric" in scored_df2.columns:
        cols_show2.append("TierNumeric")
    if "Tier" in scored_df2.columns:
        cols_show2.append("Tier")
    if "Spectrum" in scored_df2.columns:
        cols_show2.append("Spectrum")
    for acol in ["AvgActivity", "AvgActivity_iterative"]:
        if acol in scored_df2.columns:
            cols_show2.append(acol)
            break
    avail2 = [c for c in cols_show2 if c in scored_df2.columns]

    # Show top 30 by confidence
    print("\n  TOP 30 BY CONFIDENCE:")
    display2 = scored_df2[avail2].sort_values("Confidence", ascending=False).head(30)
    print(display2.to_string())

    if confident_df2 is not None and len(confident_df2) > 0:
        print(f"\n  CONFIDENT ISOTOPES (Tier 1 + Tier 2): {len(confident_df2)}")

# ── Sample 2 Ground Truth ──
print("\n" + "=" * 70)
print("  SAMPLE 2 GROUND TRUTH COMPARISON")
print("=" * 70)

ground_truth_s2 = {
    "Cr-51":   {"Bq": 1.90e4},
    "Mn-54":   {"Bq": 4.29e2},
    "Mn-56":   {"Bq": 1.39e4},
    "Co-58":   {"Bq": 2.10e2},
    "Fe-59":   {"Bq": 2.41e2},
    "Co-60":   {"Bq": 2.42e2},
    "Mo-99":   {"Bq": 6.70e2},
    "Tc-99m":  {"Bq": 8.03e3},
    "W-187":   {"Bq": 4.34e4},
}

if scored_df2 is not None and len(scored_df2) > 0:
    all_found2 = set(scored_df2["Isotope"].astype(str).str.strip().unique())

    print(f"\n  {'Ground Truth':12s}  {'Activity (Bq)':>14s}  {'Found?':6s}  {'Pipeline Name':16s}  {'Confidence':>10s}  {'Tier':8s}")
    print("  " + "-" * 80)

    for gt_name, gt_info in ground_truth_s2.items():
        found = False
        pipeline_name = ""
        conf = ""
        tier = ""

        # Try matching: strip hyphens
        iso_search = gt_name.replace("-", "")
        matches = scored_df2[scored_df2["Isotope"].astype(str).str.strip().str.upper() == iso_search.upper()]
        if len(matches) > 0:
            found = True
            row = matches.iloc[0]
            pipeline_name = str(row["Isotope"])
            conf = f"{row.get('Confidence', 0):.3f}"
            tier = str(row.get("Tier", row.get("TierNumeric", "?")))

        status = "YES" if found else "NO"
        print(f"  {gt_name:12s}  {gt_info['Bq']:>14.1f}  {status:6s}  {pipeline_name:16s}  {conf:>10s}  {tier:8s}")

    # Unexpected
    expected2 = {gt.replace("-", "").upper() for gt in ground_truth_s2.keys()}
    unexpected2 = [iso for iso in all_found2 if iso.upper() not in expected2 and iso != "NoMatchFound"]
    if unexpected2:
        print(f"\n  UNEXPECTED ISOTOPES (top 20 by confidence):")
        unexp_rows = scored_df2[scored_df2["Isotope"].isin(unexpected2)].sort_values("Confidence", ascending=False).head(20)
        for _, r in unexp_rows.iterrows():
            c = r.get("Confidence", 0)
            t = r.get("Tier", r.get("TierNumeric", "?"))
            print(f"    {str(r['Isotope']):16s}  conf={c:.3f}  tier={t}")

print("\n" + "=" * 70)
print("  ALL DONE (Sample 1 + Sample 2)")
print("=" * 70)
