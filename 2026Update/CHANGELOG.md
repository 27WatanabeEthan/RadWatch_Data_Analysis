# NAA Pipeline Changelog

## v0.9.7.0 — 2026-03-16 (in progress)

Comprehensive audit, consolidated master plan, and foundation fixes.

### Phase 0: Foundation Cleanup
- Cleared stale peak cache (5.5 MB), `__pycache__/`, debug logs (67 MB), notebook checkpoints
- Archived 6 superseded plan docs to `docs/archive/`
- Fixed stale weight documentation in MEMORY.md

### Phase 1: SNR Thresholds
- Raised depth preset SNR floors: 5.0/3.5/2.0/1.5 → **10.0/5.0/2.5/2.0**
- Depth 3 settled at 2.5 (3.0 lost Hg203/Se75 due to peak sharing)
- Added `tests/test_depth_presets.py` (12 tests)
- Updated smoke test baselines for new candidate counts

### Phase 2: Energy Correction
- Added `cal_reference_lines` to NAAConfig: 13 unified anchor lines
  (merges former `cal_fit_energies` + `cal_optional_energies` + NAA refs)
- Implemented same-gain correction inheritance in `apply_energy_correction()`:
  spectra with <2 anchor matches inherit slope/intercept from best same-gain donor
- Pipeline anchor matching now uses unified `cal_reference_lines`
- Added `energy_correction_result` field to PipelineConfig
- Added `tests/test_energy_correction.py` (14 tests)

### Phase 3: Config & Display Fixes
- S_matrix display: shows "disabled (weight=0, sample_matrix='none')" instead of old message
- Weight provenance logging: solver prints active/disabled counts, top-3 weights, source

### Phase 4: Tc99m Secular Equilibrium
- New `_detect_secular_equilibrium()` in naa_quantification.py: detects parent-daughter
  pairs in secular equilibrium based on decay time vs daughter half-life
- New `flag_secular_equilibrium()`: flags daughter rows, links activity to parent,
  preserves original in OriginalActivity column
- Integrated into `prepare_quantification_input()` step 0b (after pathway consolidation)
- Extensible: `_SECULAR_EQ_PAIRS` list for future parent-daughter pairs
- Co58 diagnosis: all nuclear data present (810.8 keV, Ni-58(n,p), XS), confidence=0.000
  suggests scoring collapse — needs notebook-level trace (deferred to notebook wiring)

### Phase 5: Concentration Safeguards C5-C7
- C5: `_cap_activity_uncertainty()` — caps activity rel_unc at 200% before propagation
  (prevents runaway uncertainty from weak detections dominating the budget)
- C6: `_assess_quantification_reliability()` — flags concentrations where unc > 10× value
  as unreliable; new `Reliable` column in concentration DataFrame
- C7: Audit no longer penalizes high-uncertainty results (rel_unc >= 1.0 → INCONCLUSIVE_HIGHUNC,
  plausibility=1.0). Inconclusive ≠ wrong — the measurement lacks precision to judge.
  Removed the old 20% highunc haircut that was still penalizing uninformative data.

### Phase 6: Fish Validation
- Na-24 now **CONFIRMED** after energy correction (was completely missing)
- `extract_gain_map()` utility — reads gain per spectrum from loaded Spectrum objects
  (handles mixed calibration groups: Group A=0.3173, Group B=0.3288)
- Fish integration test: `test_fish_energy_correction.py` (7 tests) validates
  correction applied to all spectra, Na-24 confirmed, pipeline converges
- Smoke test updated: `cal_source='all_embedded'`, removed stale cache fallback loop,
  relaxed confirmed gate (specific isotope validation now in energy correction test)
- Known remaining false positives (Tm172, Ir194, Ce143): need matrix prior to resolve

### Phase 7: DEAP Fitness Improvement
- New `DirectSeparationFitness` strategy: `mean(expected) - mean(unexpected) + 0.5*(min_expected - q90_unexpected)`
- Simpler alternative to GMM valley when confidence landscape is too flat for bimodal detection
- Registered in `_FITNESS_STRATEGIES` list with `direct_separation_weight=0.5` in OptimizationConfig
- Works with existing DEAP/scipy optimization — no changes to optimizer loop

### Phase 8: Specific Activity Integration
- Already integrated (compute_pipeline_specific_activity + synthesize_hypotheses wired in pipeline)

### Phase 9: Notebook Updates
- Tutorial_OneSample.ipynb:
  - Energy correction now uses `gain_map` from `extract_gain_map()` + `config.cal_reference_lines`
  - Removed stale cache fallback loop (was loading wrong-config caches)
  - Removed old `cal_fit_energies`/`cal_optional_energies` config (unified in v0.9.7)
  - Updated depth preset comments with new SNR values
- Comparison.ipynb: fixed Styler.empty bug
- Efficiency_Diagnostic.ipynb: legacy analysis_methods import handled
- cal_source references updated to 'all_embedded' across notebooks

### Tests
- Total: **161 tests** (was 120), all passing
- New: `test_depth_presets.py` (12), `test_energy_correction.py` (14),
  `test_secular_equilibrium.py` (7), `test_concentration_safeguards.py` (7)
- Updated: `test_pipeline_smoke.py` baselines for new SNR thresholds

### v1.0 Workstream 1d: Real Background Isotope Hypotheses
- New config: `bg_hypothesis_mode = "individual"` (default) lets BG isotopes (Bi-214,
  K-40, Tl-208, etc.) through to the EM solver as real hypotheses with
  HypothesisClass.BACKGROUND, instead of being pre-filtered
- Monolithic `__BG__` sink reduced: bg_prior_frac 0.05 → 0.02, proximity boost
  disabled when real BG hypotheses active (Compton continuum boost retained)
- `bg_hypotheses_active` flag on IterativeSolverConfig for solver-level awareness
- 15 new tests in test_bg_hypothesis_mode.py
- Lab 7 irradiation batch added to irradiation_batches.json
  (2020-10-11, 30s, flux_thermal=4.6e12)

### v1.0 Lab 7 Validation
- Discrimination analysis validated on Lab 7 ground truth (7 isotopes, 2 samples)
- Sample 1: 4/7 SUPPORTED (Tc99m, Cr51, Fe59, Co60), Mn54 correctly AMBIGUOUS (n,p)
- Sample 2: 3/7 SUPPORTED (Cr51, Fe59, Co60), Mn54 correctly AMBIGUOUS (n,p)
- Fixed `build_ambiguous_sets()`: uses direct peak competition edges (>15% shared
  ownership at same peak) instead of transitive union-find through ANY competitor.
  Prevents one giant 100+ isotope ambiguous set from forming.
- Fixed competitor threshold in `compute_hypothesis_evidence()`: only count isotopes
  with >10% peak ownership as competitors (was any >0%)

### v1.0 Workstream 0: Output Canonization
- New `format_discrimination_table()` in naa_discrimination.py — three-section HTML output:
  SUPPORTED (exclusive peaks, validated pathway) / AMBIGUOUS (shared peaks, grouped by
  competition set, (n,p) flagged) / UNSUPPORTED (collapsed list)
- 10 helper functions for HTML generation, concentration formatting, evidence summaries
- `format_results_table()` in naa_plotting.py marked LEGACY
- Tutorial notebook cell 14 replaced with discrimination table

### v1.0 Workstream 1a: Timing Exclusion
- Half-life gates unified at 10.0 across all files (was 10/15/20)
- `compute_timing_exclusion()` in naa_discrimination.py — annotates timing-excluded rows
- Pipeline passes config/spectra_dict/max_halflives to discrimination analysis
- Na-24 in spec24h (16.2 HL) now excluded from filter, scoring, AND quantification

### v1.0 Workstream 4a: (n,p) Policy
- `flux_fast_confidence: "estimated"` in irradiation_batches.json
- (n,p) isotopes forced AMBIGUOUS with reason: "fast flux uncertain — detection only"
- Discrimination summary prints dedicated "(n,p) ISOTOPES" section
- Cu67, Rh105, Tm172 no longer reported as "Confirmed" — classified AMBIGUOUS

### v0.9.8: Evidence Discrimination (Phase A-C implemented)
- New module `naa_discrimination.py`: post-solver evidence quality analysis
- `compute_peak_ownership()`: per-peak ownership fractions from edge table
- `compute_hypothesis_evidence()`: exclusivity, competitors, pathway certainty per hypothesis
- `build_ambiguous_sets()`: union-find grouping of isotopes sharing peaks
- `classify_evidence()`: SUPPORTED / AMBIGUOUS / UNSUPPORTED classification
- `run_discrimination_analysis()`: full pipeline, integrated into `run_full_pipeline()`
- Fish result: 1 SUPPORTED (Na-24), 13 AMBIGUOUS, 26 UNSUPPORTED
- Tm-172 correctly classified AMBIGUOUS (was "Probable" in tier system)

### v1.0 Architecture Plan
- `docs/v100_architecture_plan.md` — comprehensive 7-workstream upgrade
- Workstream 1: BG sink reform (fixes Na-24 at 90 ppm)
- Workstream 2: Multi-method count extraction (fixes missing Au-198/As-76)
- Workstream 3: Calibration transparency (per-spectrum quality metrics)
- Workstream 4: Unified classification (discrimination replaces tiers)
- Workstream 5: Ambiguous set reporting (group output with conditional concentrations)
- Workstream 6: Specific activity integration
- Workstream 7: Notebook rewrite

### v0.9.8 Plan: Evidence Discrimination Architecture
- `docs/v0980_discrimination_plan.md` — replaces tier-based classification with
  SUPPORTED/AMBIGUOUS/UNSUPPORTED evidence classes based on peak exclusivity,
  competition grouping, pathway certainty, and BG/activation disambiguation.
  See document for full 6-phase implementation plan.

### Audit
- Full codebase audit: 32 modules (~1.2 MB), 21 notebooks, 15 plan documents
- Traced 5 data flows end-to-end with function signatures and line numbers
- Identified 6 critical contradictions across plans (calibration strategy, SNR thresholds,
  scoring weights, phase status, reference line sets, Tc99m handling)
- Identified 5 critical bugs (energy correction broken, pipeline duplicate anchor matching,
  analysis_methods.Efficiency fitting() bug, Comparison.ipynb Styler bug, stale peak caches)
- Identified 8 gaps no plan addresses (no test suite for energy correction, no fish regression
  gate, container correction, print cleanup, schema migration, specific activity integration,
  calibration flow docs, weight provenance logging)

### Plan Consolidation
- Created `docs/v0970_consolidated_audit.md` — complete findings
- Created `docs/v0970_master_plan.md` — 10-phase TDD implementation plan
- Supersedes: v0965_comprehensive_issues, v0965_action_plan, v0965_calibration_addendum,
  v096_action_plan (remaining phases), calibration_concentration_plan (C5-C7),
  notebook_plan (remaining phases)

### Key Findings
- Energy correction is the critical path — root cause of Na-24 missing and fish false positives
- Three separate reference line sets exist and are not unified
- Pipeline runs anchor matching twice (notebook + pipeline own logic)
- SNR thresholds in code (5.0/3.5/2.0/1.5) are much lower than plans propose (15/8/5/3)
- MEMORY.md weight documentation is stale (V20 defaults, code has DEAP-optimized)
- S_matrix weight = 0.338 (largest!) when matrix data available
- Tc99m detection works (V23 fix) but secular equilibrium not linked
- Concentration safeguards C5-C7 still unimplemented

---

## v1.0.0-alpha — 2026-03-12 (in progress)

Universal data ingestion and self-calibrating efficiency engine. Pipeline now handles
multiple data formats (ORTEC .Spe, Excel raw spectra, Excel pre-extracted peaks) and
three different efficiency calibration models.

### New Modules
- `naa_efficiency.py` — unified efficiency engine with 3 model types:
  - `PolynomialEfficiency` (log-log polynomial, adaptive BIC degree selection)
  - `PowerLawEfficiency` (a*E^b, for simple calibrations)
  - `LogLogPolynomialEfficiency` (Lab 7 convention: ln(eff) = sum(Ci*ln(S/E)^i))
  - Deterministic uncertainty propagation (replaces non-reproducible MC sampling)
  - Fixes double-fit bug in legacy analysis_methods.Efficiency
  - Legacy JSON backward compatible
- `naa_universal_ingest.py` — format-agnostic data ingestion:
  - `ingest_lab7_excel()` — reads EXP7_DATA.xlsx (raw spectra + pre-extracted peaks)
  - `ingest_lab11_excel()` — reads NAA data.xlsx (raw channel counts + metadata)
  - `ingest_spe_directory()` — wraps existing .Spe pipeline path
  - `ingest_auto()` — auto-detect format and dispatch
  - `resolve_timing()` — handles absolute timestamps OR relative durations
  - `print_ingestion_report()` — diagnostic box output per sample

### New Data
- `data/ucb_test_data/` — structured CSV metadata for Lab 7 and Lab 11 datasets:
  - lab7_metadata.csv, lab7_ground_truth.csv, lab7_efficiency_cal.csv
  - lab11_metadata.csv, calibration_sources.csv, source_file_map.csv

### Datasets Supported
| Dataset | Matrix | Format | Efficiency | Status |
|---------|--------|--------|------------|--------|
| Fish 2019 | Biological | .Spe | Polynomial (deg 4) | Regression baseline |
| Lab 7 (NE 104) | Metal alloy | Excel | LogLog poly (deg 5) | Ingestion working |
| Lab 11 (Chem 146) | Plant tissue | Excel | Power law | Ingestion working |

### Modules: 32 files (was 30)
New: `naa_efficiency.py`, `naa_universal_ingest.py`

---

## v0.9.0-beta — 2026-03-12

Major refactoring release. Performance, maintainability, and API improvements across the board. All changes verified against 13-test smoke suite — identical physics results to v0.8.0-beta baseline.

### Performance
- Removed 48 unnecessary `.copy()` calls (~30% memory reduction)
- Vectorized 27 row-iteration loops (numpy/pandas bulk ops instead of Python for-loops)
- Noticeable speedup on full pipeline runs

### Code Structure
- Split `_compute_composite_confidence()` (400 lines) → 4 sub-functions + orchestrator
- Split `iterative_solve()` (600 lines) → 5 sub-functions + orchestrator
- Renamed 21 private cross-module functions to public API
- All notebook imports updated to match

### New API
- `load_or_extract_peaks()` — single-call peak extraction with cache fallback (naa_peak_cache)
- `create_analysis_configs()` — config factory replacing ~20 lines of boilerplate (naa_pipeline)
- `PeakExtractionResult` dataclass — typed peak_tables with dict-like backward compat (naa_peak_layer)
- `naa_schema.py` — 179 column name constants organized by pipeline stage

### Diagnostics & Tooling
- `naa_solver_diagnostics.py` (NEW) — 5 extracted diagnostic functions: `plot_convergence_history`, `identify_oscillating_hypotheses`, `score_dimension_breakdown`, `veto_summary`, `convergence_quality_report`
- Externalized matrix priors → `data/matrix_priors_embedded.json` (8 profiles) with fallback chain (JSON → hardcoded)
- Externalized CRM reference values → `data/crm_reference_values.json` (9 datasets + sensitivity params)

### Architecture
- Singleton cache pattern for `NuclearDataStore` and `NuclearDataCacheStore` (replaces bare globals, adds `.reset()` for testing)
- Strategy pattern for weight optimizer — `FitnessStrategy` ABC + 5 concrete strategies replace if/elif fitness mode branching
- Decay chain cache — `expand_parent_hypotheses()` returns XS cache, reused by `compute_element_fom()` to avoid duplicate lookups

### Testing
- `tests/test_pipeline_smoke.py` — 13 pytest tests (convergence, tiers, isotopes, concentrations, timing)

### Modules: 30 files (was 26)
New: `naa_schema.py`, `naa_np_reactions.py` (preserved from release/), `naa_solver_diagnostics.py`, `generate_matrix_luts.py` (JSON export)

---

## v0.8.0-beta — 2026-03-11

Baseline release after consolidating V19–V21 development.

### Baseline State
- 14-score EM iterative solver (S1–S12 + S_deconv + S_matrix)
- Compton penalty, energy-dependent BG prior, per-hypothesis adaptive pruning
- EMA damping, sliding-window variance convergence, oscillation detection
- Post-solver pathway merge, parent-aware S_matrix, energy-match quality veto
- Intra-loop provisional concentration convergence
- Tiered acceptance with pathway arbitration
- Concentration auditing with literature-range validation
- Adaptive priors with matrix-type classification
- DEAP evolutionary weight optimization (4 fitness modes)
- Analysis depth (1–5) and verbose level (0–2) presets via NAAConfig
- 26 modules, 16 notebooks

### Cleanup
- Removed ~1.3 GB of accumulated cruft: module backups V2–V22, notebook backups V2–V19, `release/`, `trash/`, old audit PDFs, debug logs, stale registries
- Preserved `naa_np_reactions.py` from `release/` into `modules/`
