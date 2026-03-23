#!/usr/bin/env python3
"""
Lab 11 Plant Tissue — NAA Pipeline Run
=======================================
Ingest Lab 11 raw spectra (no pre-extracted peaks),
run simple peak extraction, isotope matching, filtering, EM solver.
"""
import os, sys, time, logging, warnings, math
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

logging.basicConfig(
    level=logging.INFO,
    format='%(name)s | %(levelname)s | %(message)s',
)
logger = logging.getLogger("lab11_runner")


# =====================================================================
#  Simple SNR-based peak finder for raw spectra
# =====================================================================
def simple_peak_finder(
    sample_counts: np.ndarray,
    bg_counts: np.ndarray,
    bin_edges_kev: np.ndarray,
    livetime_sample: float,
    livetime_bg: float,
    snr_threshold: float = 3.0,
    min_energy_kev: float = 50.0,
    max_energy_kev: float = 2500.0,
    min_peak_width: int = 2,
    smooth_window: int = 5,
):
    """
    Find peaks in a background-subtracted spectrum using SNR threshold.

    Returns DataFrame with columns: PeakEnergy, PeakCounts, PeakUnc, Channel
    """
    n_channels = len(sample_counts)
    # Scale BG to sample livetime
    if livetime_bg > 0 and livetime_sample > 0:
        bg_scale = livetime_sample / livetime_bg
    else:
        bg_scale = 1.0

    bg_scaled = bg_counts * bg_scale
    bg_unc_scaled = np.sqrt(bg_counts) * bg_scale  # Poisson uncertainty on BG

    # Net counts
    net = sample_counts - bg_scaled
    # Uncertainty: sqrt(sample + bg_scaled)
    unc = np.sqrt(sample_counts + bg_scaled)
    unc = np.where(unc > 0, unc, 1.0)

    # SNR
    snr = net / unc

    # Energy midpoints
    if len(bin_edges_kev) == n_channels + 1:
        energies = 0.5 * (bin_edges_kev[:-1] + bin_edges_kev[1:])
    elif len(bin_edges_kev) == n_channels:
        energies = bin_edges_kev.copy()
    else:
        # Fallback: assume linear
        energies = np.arange(n_channels, dtype=float)

    # Energy mask
    emask = (energies >= min_energy_kev) & (energies <= max_energy_kev)

    # Smooth SNR for peak detection
    if smooth_window > 1:
        kernel = np.ones(smooth_window) / smooth_window
        snr_smooth = np.convolve(snr, kernel, mode='same')
    else:
        snr_smooth = snr.copy()

    # Find local maxima above threshold
    peaks = []
    for i in range(2, n_channels - 2):
        if not emask[i]:
            continue
        if snr_smooth[i] < snr_threshold:
            continue
        # Local maximum check (must be higher than neighbors)
        if (snr_smooth[i] >= snr_smooth[i-1] and
            snr_smooth[i] >= snr_smooth[i+1] and
            snr_smooth[i] >= snr_smooth[i-2] and
            snr_smooth[i] >= snr_smooth[i+2]):
            # Must have positive net counts
            if net[i] > 0:
                peaks.append({
                    'Channel': i,
                    'PeakEnergy': float(energies[i]),
                    'PeakCounts': float(net[i]),
                    'PeakUnc': float(unc[i]),
                    'SNR': float(snr[i]),
                    'GrossCounts': float(sample_counts[i]),
                    'BGScaled': float(bg_scaled[i]),
                })

    # Merge close peaks (within 3 channels)
    merged = []
    skip = set()
    for i, p in enumerate(peaks):
        if i in skip:
            continue
        cluster = [p]
        for j in range(i+1, len(peaks)):
            if j in skip:
                continue
            if abs(peaks[j]['Channel'] - p['Channel']) <= 3:
                cluster.append(peaks[j])
                skip.add(j)
        # Keep the one with highest SNR
        best = max(cluster, key=lambda x: x['SNR'])
        merged.append(best)

    if not merged:
        return pd.DataFrame(columns=['PeakEnergy', 'PeakCounts', 'PeakUnc', 'Channel', 'SNR'])

    df = pd.DataFrame(merged)
    df = df.sort_values('PeakEnergy').reset_index(drop=True)
    return df


# =====================================================================
#  STEP 1: Ingest Lab 11 data
# =====================================================================
print("=" * 70)
print("  STEP 1: INGESTING LAB 11 DATA")
print("=" * 70)

from naa_universal_ingest import ingest_lab11_excel, to_pipeline_inputs, print_ingestion_report
from naa_efficiency import from_lab11_power_law

EXCEL_PATH = os.path.join(BASE_DIR, 'UCB NAA TEST DATA',
                          'Lab_11__Neutron_Activation_export', 'NAA data.xlsx')
META_CSV = os.path.join(DATA_DIR, 'ucb_test_data', 'lab11_metadata.csv')

print(f"Excel: {EXCEL_PATH}")
print(f"Meta:  {META_CSV}")

samples = ingest_lab11_excel(EXCEL_PATH, META_CSV, verbose=2)
print_ingestion_report(samples)

# Build efficiency model
eff = from_lab11_power_law(a=4.8964, b=-0.931)
print(f"\nEfficiency model: {eff}")
print(f"  eff(300 keV) = {eff.get_eff(300):.4e}")
print(f"  eff(1000 keV) = {eff.get_eff(1000):.4e}")
print(f"  eff(1332 keV) = {eff.get_eff(1332):.4e}")


# =====================================================================
#  Process each sample
# =====================================================================

from naa_config import NAAConfig
from naa_nuclear_data import load_nuclear_data
from naa_isotope_layer import build_isotope_candidates, extended_line_search
from naa_filter import filter_gamma_evidence, filter_nuclear_data, bucket_filter
from naa_pipeline import run_full_pipeline, PipelineConfig, apply_depth_presets
from naa_iterative_solver import IterativeSolverConfig, iterative_solve
from tiered_acceptance import classify_tiers, arbitrate_pathways

# Expected isotopes in plant tissue (for reference)
expected_plant_tissue = [
    "Na-24 (1368.6, 2754.0 keV)",
    "K-42 (1524.6 keV)",
    "Mn-56 (846.8, 1810.7 keV)",
    "Br-82 (554.3, 619.1, 776.5, 1044.0 keV)",
    "La-140 (487.0, 1596.5 keV)",
    "Sm-153 (103.2 keV)",
    "Sc-46 (889.3, 1120.5 keV)",
    "Cr-51 (320.1 keV)",
    "Fe-59 (1099.2, 1291.6 keV)",
    "Co-60 (1173.2, 1332.5 keV)",
    "Zn-65 (1115.5 keV)",
    "As-76 (559.1 keV)",
    "Rb-86 (1076.6 keV)",
    "Sb-122 (564.2 keV)",
    "Cs-134 (604.7, 795.9 keV)",
    "Ba-131 (496.3 keV)",
    "Ce-141 (145.4 keV)",
    "Eu-152 (121.8, 344.3, 1408.0 keV)",
    "Au-198 (411.8 keV)",
    "Hg-197 (77.4 keV)",
]

for sample_idx, sample in enumerate(samples):
    print("\n" + "#" * 70)
    print(f"  LAB 11 — SAMPLE {sample_idx+1}: {sample.sample_id} ({sample.sample_label})")
    print("#" * 70)

    # ── Bridge to pipeline inputs ──
    print("\n  Bridging to pipeline inputs...")
    bridge = to_pipeline_inputs(sample, eff, verbose=2)
    spectra_dict = bridge["spectra_dict"]
    config = bridge["config"]
    eff_func = bridge["eff_func"]
    needs_peak_extraction = bridge["needs_peak_extraction"]

    print(f"  spectra_dict keys: {list(spectra_dict.keys())}")
    print(f"  needs_peak_extraction: {needs_peak_extraction}")
    print(f"  mass_g: {sample.mass_g}")
    if sample.timing:
        t = sample.timing
        print(f"  timing.irr_duration: {t.irr_duration_s} s")
        print(f"  timing.decay_time:   {t.decay_time_s} s")
        print(f"  timing.count_time:   {t.count_time_s} s")
        print(f"  timing.flux_thermal: {t.flux_thermal}")

    # ── Config ──
    config.data_dir = DATA_DIR
    config.analysis_depth = 3
    config.verbose_level = 2
    config.sample_matrix = "plant_tissue"

    # Set irradiation times (relative mode → synthesize absolute times)
    if sample.timing:
        t = sample.timing
        # Use a reference date; exact date doesn't matter for physics
        config.irr_start = "2020-01-01 00:00:00"
        irr_dur = t.irr_duration_s or 7200
        config.irr_stop = f"2020-01-01 {int(irr_dur//3600):02d}:{int((irr_dur%3600)//60):02d}:{int(irr_dur%60):02d}"
        config.flux_thermal = t.flux_thermal or 3.85e12
        config.flux_fast = t.flux_fast or 0.0
    else:
        config.irr_start = "2020-01-01 00:00:00"
        config.irr_stop = "2020-01-01 02:00:00"
        config.flux_thermal = 3.85e12
        config.flux_fast = 0.0

    print(f"\n  Config: depth={config.analysis_depth}, matrix={config.sample_matrix}")
    print(f"  irr_start={config.irr_start}, irr_stop={config.irr_stop}")
    print(f"  flux_thermal={config.flux_thermal}, flux_fast={config.flux_fast}")

    # ── Load nuclear data ──
    nuclear_data = load_nuclear_data(config)

    # ── Peak Extraction ──
    print("\n" + "=" * 70)
    print(f"  PEAK EXTRACTION — {sample.sample_id}")
    print("=" * 70)

    # Get raw spectrum data
    spec_data = list(sample.spectra.values())[0]
    sample_counts = spec_data.counts.copy()
    bg_data = sample.background
    bg_counts = bg_data.counts.copy() if bg_data is not None else np.zeros_like(sample_counts)

    # Get livetimes
    lt_sample = spec_data.livetime or 1.0
    lt_bg = bg_data.livetime if bg_data and bg_data.livetime > 0 else lt_sample

    # If bg livetime is 0 (not provided), estimate from metadata
    if lt_bg <= 0:
        lt_bg = lt_sample  # assume same counting time for BG

    print(f"  Sample channels: {len(sample_counts)}")
    print(f"  BG channels:     {len(bg_counts)}")
    print(f"  Sample livetime: {lt_sample} s")
    print(f"  BG livetime:     {lt_bg} s")
    print(f"  Max sample count: {np.max(sample_counts):.0f}")
    print(f"  Total sample counts: {np.sum(sample_counts):.0f}")
    print(f"  Total BG counts: {np.sum(bg_counts):.0f}")

    bin_edges = spec_data.bin_edges_kev
    if bin_edges is None:
        # Build from energy calibration
        cal = sample.energy_cal_coeffs or [0.2632, 0.205775]
        n_ch = len(sample_counts)
        channels = np.arange(n_ch + 1)
        bin_edges = cal[0] + cal[1] * channels
        if len(cal) > 2:
            bin_edges += cal[2] * channels**2

    # Run simple peak finder — use SNR=5.0 first to keep peak count manageable.
    # With 8192-channel spectra, lower thresholds can produce hundreds of peaks
    # which makes isotope matching very slow.
    peaks_df = simple_peak_finder(
        sample_counts=sample_counts,
        bg_counts=bg_counts,
        bin_edges_kev=bin_edges,
        livetime_sample=lt_sample,
        livetime_bg=lt_bg,
        snr_threshold=5.0,
        min_energy_kev=50.0,
        max_energy_kev=1700.0,
    )

    # Add Spectrum column
    spec_label = list(spectra_dict.keys())[0]
    peaks_df["Spectrum"] = spec_label

    print(f"\n  Found {len(peaks_df)} peaks above SNR=5.0 threshold")
    if len(peaks_df) > 0:
        print(f"  Energy range: {peaks_df['PeakEnergy'].min():.1f} - {peaks_df['PeakEnergy'].max():.1f} keV")
        print(f"  SNR range: {peaks_df['SNR'].min():.1f} - {peaks_df['SNR'].max():.1f}")
        print(f"\n  Top 30 peaks by SNR:")
        top_peaks = peaks_df.nlargest(30, 'SNR')[['PeakEnergy', 'PeakCounts', 'SNR']].copy()
        top_peaks['PeakEnergy'] = top_peaks['PeakEnergy'].round(1)
        top_peaks['PeakCounts'] = top_peaks['PeakCounts'].round(0)
        top_peaks['SNR'] = top_peaks['SNR'].round(1)
        print(top_peaks.to_string())

    # If too many peaks, keep only top 80 by SNR to keep processing fast
    MAX_PEAKS = 80
    if len(peaks_df) > MAX_PEAKS:
        print(f"\n  Trimming to top {MAX_PEAKS} peaks by SNR (was {len(peaks_df)})")
        peaks_df = peaks_df.nlargest(MAX_PEAKS, 'SNR').sort_values('PeakEnergy').reset_index(drop=True)

    if len(peaks_df) < 5:
        print(f"\n  WARNING: Only {len(peaks_df)} peaks found. Trying lower SNR threshold...")
        peaks_df = simple_peak_finder(
            sample_counts=sample_counts,
            bg_counts=bg_counts,
            bin_edges_kev=bin_edges,
            livetime_sample=lt_sample,
            livetime_bg=lt_bg,
            snr_threshold=3.0,
            min_energy_kev=50.0,
            max_energy_kev=1700.0,
        )
        peaks_df["Spectrum"] = spec_label
        print(f"  Found {len(peaks_df)} peaks with SNR >= 3.0")
        if len(peaks_df) > MAX_PEAKS:
            peaks_df = peaks_df.nlargest(MAX_PEAKS, 'SNR').sort_values('PeakEnergy').reset_index(drop=True)

    if len(peaks_df) == 0:
        print("  NO PEAKS FOUND — skipping this sample")
        continue

    # ── Synthesize peak_tables ──
    print("\n  Synthesizing peak_tables...")
    combined_peaks = {}
    counts_dict = {}
    uncs_dict = {}

    energies = peaks_df["PeakEnergy"].values.astype(float)
    counts = peaks_df["PeakCounts"].values.astype(float)
    uncs = peaks_df["PeakUnc"].values.astype(float)
    order = np.argsort(energies)
    energies = energies[order]
    counts = counts[order]
    uncs = uncs[order]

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
        "counts": {"PF": (counts_dict, uncs_dict)},
        "spectra_dict": spectra_dict,
        "sub_spectra_dict": spectra_dict,
    }

    # ── Build isotope candidates ──
    print("\n" + "=" * 70)
    print(f"  ISOTOPE MATCHING — {sample.sample_id}")
    print("=" * 70)

    t0 = time.time()
    candidates_df = build_isotope_candidates(peak_tables, nuclear_data, config)
    t_iso = time.time() - t0
    print(f"  Candidates: {len(candidates_df)} rows in {t_iso:.2f} s")
    if not candidates_df.empty:
        print(f"  Unique isotopes: {candidates_df['Isotope'].nunique()}")

    # Extended line search
    candidates_df, ext_log = extended_line_search(
        candidates_df, peak_tables, config,
        delta_e_ext=5.0, sigma_match=2.0, min_anchors=1,
    )
    print(f"  After extended search: {len(candidates_df)} candidates")

    # ── Filter candidates ──
    print("\n" + "=" * 70)
    print(f"  FILTERING — {sample.sample_id}")
    print("=" * 70)

    try:
        gamma_result = filter_gamma_evidence(
            candidates_df, nuclear_data, spectra_dict, eff_func, config
        )
        filtered_df = gamma_result.filtered_df
        print(f"  Stage 1 (gamma evidence): {len(candidates_df)} -> {len(filtered_df)}")
    except Exception as e:
        print(f"  Stage 1 FAILED: {e}")
        try:
            bf_result = bucket_filter(candidates_df, nuclear_data, config, spectra_dict)
            filtered_df = bf_result.traceable_ground
            print(f"  Bucket filter fallback: {len(candidates_df)} -> {len(filtered_df)}")
        except Exception as e2:
            print(f"  Bucket filter ALSO FAILED: {e2}")
            filtered_df = candidates_df.copy()

    try:
        nuc_result = filter_nuclear_data(filtered_df, nuclear_data, config)
        hypotheses_df = nuc_result.filtered_df
        print(f"  Stage 2: {len(filtered_df)} -> {len(hypotheses_df)}")
    except Exception as e:
        print(f"  Stage 2 FAILED: {e}")
        hypotheses_df = filtered_df.copy()

    print(f"  Final hypotheses: {len(hypotheses_df)} rows")
    if not hypotheses_df.empty:
        print(f"  Unique isotopes: {hypotheses_df['Isotope'].nunique()}")
        print(f"  Isotope list: {sorted(hypotheses_df['Isotope'].unique().tolist())[:50]}")

    if hypotheses_df.empty:
        print("  NO HYPOTHESES — skipping solver")
        continue

    # ── Run EM Solver ──
    print("\n" + "=" * 70)
    print(f"  EM SOLVER — {sample.sample_id}")
    print("=" * 70)

    solver_cfg = IterativeSolverConfig()
    pipeline_cfg = PipelineConfig(
        run_weight_opt=False,
        run_feedback=True,
        sample_mass_g=sample.mass_g or 0.4,
        nuclear_data=nuclear_data,
        verbose=True,
    )
    apply_depth_presets(config, solver_cfg, pipeline_cfg)

    # Build solver peaks_df (flat format)
    solver_peaks_df = peaks_df[["Spectrum", "PeakEnergy", "PeakCounts", "PeakUnc"]].copy()

    scored_df = None
    confident_df = None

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
        print(f"  EM runs: {result.n_em_runs}, converged: {result.converged}")
        scored_df = result.scored_df
        confident_df = result.confident_df

    except Exception as e:
        print(f"\n  Pipeline FAILED: {e}")
        import traceback
        traceback.print_exc()

        # Fallback: direct solver
        print("\n  Trying direct EM solver...")
        try:
            solver_result = iterative_solve(
                hypotheses_df=hypotheses_df,
                peaks_df=solver_peaks_df,
                spectra_dict=spectra_dict,
                eff_func=eff_func,
                config=config,
                solver_cfg=solver_cfg,
                verbose=True,
                nuclear_data=nuclear_data,
                sample_mass_g=sample.mass_g or 0.4,
            )
            scored_df = solver_result.scored_df
            print(f"  Direct solver: {len(scored_df)} hypotheses, converged={solver_result.converged}")
            scored_df = arbitrate_pathways(scored_df)
            scored_df = classify_tiers(scored_df)
            if "TierNumeric" in scored_df.columns:
                confident_df = scored_df[scored_df["TierNumeric"] <= 2].copy()
            else:
                confident_df = scored_df[scored_df["Confidence"] >= 0.5].copy()
        except Exception as e2:
            print(f"  Direct solver ALSO FAILED: {e2}")
            traceback.print_exc()
            scored_df = hypotheses_df.copy()
            confident_df = pd.DataFrame()

    # ── Results ──
    print("\n" + "=" * 70)
    print(f"  RESULTS — {sample.sample_id}")
    print("=" * 70)

    if scored_df is not None and len(scored_df) > 0:
        if "TierNumeric" in scored_df.columns:
            tier_names = {1: "CONFIRMED", 2: "PROBABLE", 3: "POSSIBLE", 4: "REJECTED"}
            print("\n  TIER DISTRIBUTION:")
            for tn, name in tier_names.items():
                count = int((scored_df["TierNumeric"] == tn).sum())
                print(f"    Tier {tn} ({name:10s}): {count}")

        cols = ["Isotope", "Confidence"]
        if "TierNumeric" in scored_df.columns:
            cols.append("TierNumeric")
        if "Tier" in scored_df.columns:
            cols.append("Tier")
        if "Spectrum" in scored_df.columns:
            cols.append("Spectrum")
        for acol in ["AvgActivity", "AvgActivity_iterative"]:
            if acol in scored_df.columns:
                cols.append(acol)
                break

        avail = [c for c in cols if c in scored_df.columns]

        print("\n  TOP 40 BY CONFIDENCE:")
        display = scored_df[avail].sort_values("Confidence", ascending=False).head(40)
        print(display.to_string())

        if confident_df is not None and len(confident_df) > 0:
            print(f"\n  CONFIDENT ISOTOPES (Tier 1 + Tier 2): {len(confident_df)}")
            avail_c = [c for c in avail if c in confident_df.columns]
            print(confident_df[avail_c].sort_values("Confidence", ascending=False).to_string())

        # Check expected plant tissue isotopes
        print("\n  EXPECTED PLANT TISSUE ISOTOPES CHECK:")
        check_isotopes = [
            ("Na24", "Na-24", "1368.6 keV"),
            ("K42", "K-42", "1524.6 keV"),
            ("Mn56", "Mn-56", "846.8 keV"),
            ("Br82", "Br-82", "776.5 keV"),
            ("La140", "La-140", "1596.5 keV"),
            ("Cr51", "Cr-51", "320.1 keV"),
            ("Fe59", "Fe-59", "1099.2 keV"),
            ("Co60", "Co-60", "1173.2 keV"),
            ("Zn65", "Zn-65", "1115.5 keV"),
            ("As76", "As-76", "559.1 keV"),
            ("Sc46", "Sc-46", "889.3 keV"),
            ("Au198", "Au-198", "411.8 keV"),
            ("Sb122", "Sb-122", "564.2 keV"),
            ("Ce141", "Ce-141", "145.4 keV"),
            ("Eu152", "Eu-152", "121.8 keV"),
            ("Sm153", "Sm-153", "103.2 keV"),
            ("Rb86", "Rb-86", "1076.6 keV"),
            ("Cs134", "Cs-134", "604.7 keV"),
        ]
        all_isos = set(scored_df["Isotope"].astype(str).str.strip().unique())
        print(f"\n  {'Expected':12s}  {'Found?':6s}  {'Confidence':>10s}  {'Tier':12s}  {'Key Line':12s}")
        print("  " + "-" * 60)
        for iso_name, display_name, key_line in check_isotopes:
            matches = scored_df[scored_df["Isotope"].astype(str).str.strip().str.upper() == iso_name.upper()]
            if len(matches) > 0:
                row = matches.iloc[0]
                conf = f"{row.get('Confidence', 0):.3f}"
                tier = str(row.get("Tier", row.get("TierNumeric", "?")))
                print(f"  {display_name:12s}  {'YES':6s}  {conf:>10s}  {tier:12s}  {key_line}")
            else:
                print(f"  {display_name:12s}  {'NO':6s}  {'':>10s}  {'':12s}  {key_line}")
    else:
        print("  No scored results available.")

print("\n" + "=" * 70)
print("  LAB 11 COMPLETE")
print("=" * 70)
