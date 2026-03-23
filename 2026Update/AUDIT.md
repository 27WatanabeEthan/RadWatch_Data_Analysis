# NAA Pipeline Audit — Specific Activity Refactor Foundation

**Date:** 2026-03-13
**Purpose:** Phase 0 deliverable for the Specific Activity Refactor Plan.
Documents how the pipeline currently works so that the new specific activity
module can be correctly integrated.

---

## 1. Module Map

| Module | Purpose |
|--------|---------|
| `naa_config.py` | `NAAConfig` dataclass — all tunable parameters (energy windows, calibration policy, scoring weights, irradiation metadata) |
| `naa_peak_layer.py` | Load `.Spe` files via becquerel, calibrate, subtract background, find peaks, extract counts (PF/SideBand/Interpolation). Returns `PeakExtractionResult`. |
| `naa_peak_cache.py` | SHA-256 fingerprinted pickle cache for `PeakExtractionResult`. Invalidates on any input/config change. |
| `naa_filter.py` | Phase 1 bucket filter: energy matching, BR match scoring, domain aggregation, background/untraceable rejection. |
| `naa_isotope_layer.py` | Isotope library layer: matches peaks to known gamma lines from NNDC/ENSDF via `nuclear_data_unified`. |
| `naa_parent_hypotheses.py` | Expands isotope matches into parent hypotheses (n,g and n,p pathways) with abundance, cross-section, rate proxy. |
| `naa_iterative_solver.py` | EM confidence-deconvolution solver. Couples 14-score confidence with peak-count sharing. Produces `SolverResult` with `confident_df`. |
| ~~`naa_scoring.py`~~ | **Does not exist as a standalone file.** Scoring logic (S1-S12 + S_matrix) is embedded inline in `naa_iterative_solver.py` (`_compute_dynamic_scores`). |
| `naa_deconvolution.py` | Low-level peak-count deconvolution primitives: line-activity, weighted mean, coherence, M-step edge weights. |
| `naa_weight_optimizer.py` | DEAP evolutionary + scipy optimization of S-score weights. V23-compatible (NaN-aware). |
| `tiered_acceptance.py` | `classify_tiers()` (Confirmed/Probable/Possible/Rejected), `arbitrate_pathways()` (n,g vs n,p winner). |
| `naa_quantification.py` | `calculate_concentrations()` — NAA weight fraction formula; `aggregate_concentrations()` — inverse-variance weighted average across spectra. |
| `naa_concentration_audit.py` | Post-quantification audit: literature range comparison, penalty building for feedback loop. |
| `naa_pipeline.py` | `run_full_pipeline()` orchestrator: EM → weight opt → tier classify → quantify → audit → feedback loop. |
| `naa_plotting.py` | All visualization: matplotlib static + plotly interactive (concentration audit, publication figures). |
| `naa_efficiency.py` | Three efficiency models: `PolynomialEfficiency`, `LogLogPolynomialEfficiency` (Lab 7), `PowerLawEfficiency` (Lab 11). All return `(eff, eff_error)`. |
| `nuclear_data_unified.py` | Unified nuclear data: decay chain LUT (3386 nuclides), 120 metastable entries, background classification, natural abundance. |
| `naa_nuclear_data.py` | Helper functions: `get_natural_abundance()`, `get_cross_section()` — wraps unified data for quantification. |
| `naa_adaptive_priors.py` | `classify_matrix_type()`, adaptive priors based on sample matrix. |
| `naa_matrix_priors.py` | `get_matrix_prior()`, `build_dynamic_priors()` — element-level biological plausibility scores for S_matrix. |
| `naa_schema.py` | `Col` class — centralized column name constants for all DataFrames. Not yet migrated into modules. |
| `naa_universal_ingest.py` | `UniversalSample` dataclass and format-specific ingestors (`.Spe` directory, Lab 7 Excel, Lab 11 Excel). |
| `naa_solver_diagnostics.py` | Solver diagnostic utilities (iteration traces, convergence visualization). |
| `naa_utils.py` | Shared utilities: `parse_isotope()`, `as_float()`, `parse_dt()`, `make_eff_cache()`, `adaptive_tolerance()`, etc. |
| `naa_data_integrity.py` | Pre-pipeline data integrity checks (column presence, type validation). |
| `naa_metadata_discovery.py` | Metadata discovery utilities for sample characterization. |
| `naa_np_reactions.py` | (n,p) reaction nuclear data and threshold calculations. |
| `naa_metrics.py` | Pipeline performance metrics. |
| `generate_decay_chain_lut.py` | Script to regenerate `decay_chain_lut.json` from IAEA LiveChart API. |
| `generate_matrix_luts.py` | Script to regenerate matrix prior LUTs. |

---

## 2. Module Dependency Graph

```
Notebook
  └── naa_pipeline.py (orchestrator)
        ├── naa_peak_layer.py → naa_peak_cache.py → becquerel
        ├── naa_filter.py → naa_isotope_layer.py → nuclear_data_unified.py
        ├── naa_parent_hypotheses.py → naa_nuclear_data.py → nuclear_data_unified.py
        ├── naa_iterative_solver.py
        │     ├── naa_deconvolution.py → naa_utils.py
        │     └── naa_scoring.py (S6 now inline)
        ├── naa_weight_optimizer.py
        ├── tiered_acceptance.py
        ├── naa_quantification.py → naa_nuclear_data.py
        ├── naa_concentration_audit.py
        ├── naa_matrix_priors.py / naa_adaptive_priors.py
        └── naa_efficiency.py (passed as eff_func)
```

---

## 3. How Efficiency Works

### 3.1 Classes and Location

File: `modules/naa_efficiency.py`

Three model types, all subclasses of `EfficiencyModel`:

| Model | Functional Form | Use Case |
|-------|----------------|----------|
| `PolynomialEfficiency` | `ln(eff) = Σ z[i] * (ln(E/E_norm))^(d-i)` | Fish 2019 calibration |
| `LogLogPolynomialEfficiency` | `ln(eff) = C0 + C1*ln(S/E) + C2*ln(S/E)^2 + ...` | Lab 7 (S=962 keV) |
| `PowerLawEfficiency` | `eff = a * E^b` | Lab 11 (a=4.8964, b=-0.931) |

### 3.2 Interface

All models implement:
- `get_eff(energy_keV) -> float` — detector efficiency (clamped to [1e-12, 1.0])
- `get_eff_error(energy_keV) -> float` — 1-sigma uncertainty
- `__call__(energy_keV) -> (eff, eff_error)` — convenience tuple
- `is_extrapolating(energy_keV) -> bool` — True if outside anchor range ±10%

### 3.3 Uncertainty Propagation

- Polynomial and LogLogPolynomial: **delta method** via covariance matrix
  ```
  var(ln_eff) = J @ cov @ J^T
  sigma(eff) = eff * sqrt(var(ln_eff))
  ```
- PowerLaw: **analytical** via partial derivatives of `a * E^b`

### 3.4 Over-constraining Bug

**Status: FIXED** in `naa_efficiency.py`. The legacy `analysis_methods.Efficiency` class had a bug where a weighted fit was overwritten by an unweighted fit ("double-fit bug"). The current module does a single weighted fit correctly.

### 3.5 Lab 7 Coefficients

```
C0 = -3.93, C1 = 0.849, C2 = 0.00549, C3 = -0.216, C4 = 0.181, C5 = -0.0482
S = 962 keV
```
Factory: `from_lab7_coefficients(C0, C1, C2, C3, C4, C5, S=962)`

### 3.6 Valid Energy Domain

Lab 7: determined by calibration anchor energies. `is_extrapolating()` returns True outside anchor range ×0.9 to ×1.1.

### 3.7 Caching

Efficiency models serialize to/from JSON via `save_efficiency()` / `load_efficiency()`. Path stored in `config.eff_json_path`. The model object is passed as `eff_func` to the solver and deconvolution layer.

### 3.8 How Efficiency Enters the Pipeline

1. Notebook loads/fits efficiency model → `eff_func`
2. `naa_deconvolution.eff_and_err(energy, eff_func)` calls `eff_func(energy)` → `(eff, eff_error)`
3. Solver uses efficiency in M-step edge weights: `w_edge = Conf^α * (rate*timing*BR*eff)^β * coherence * snr`
4. **Efficiency uncertainty is propagated into edge weights but NOT explicitly into the activity calculation in the solver.**
5. In quantification, efficiency is **not used again** — the pipeline goes from activity (Bq, already efficiency-corrected in the solver) to concentration.

**GAP FOR SPECIFIC ACTIVITY:** The specific activity formula `A_sp = C·D / (ε·γ·m·t_live·S)` needs raw counts and explicit efficiency. Currently, the solver produces activity (already efficiency-corrected), so the specific activity module must either:
- (a) Use pre-solver raw counts + explicit efficiency, or
- (b) Back out efficiency from the solver's activity values

Option (a) is cleaner and recommended by the plan.

---

## 4. Where Quantification Currently Happens

### 4.1 Module

File: `modules/naa_quantification.py`

### 4.2 Current Flow

```
scored_df (from solver/tiers)
  → prepare_quantification_input()    # pathway consolidation, HL gate
    → calculate_concentrations()      # NAA weight fraction formula
      → aggregate_concentrations()    # inverse-variance weighted avg across spectra
```

### 4.3 Current Units

The pipeline produces **concentration in ppm** (parts per million by weight):

```
weight_fraction = (activity × A × D) / (N₀ × I.A. × flux × σ × S × m_sample)
concentration_ppm = weight_fraction × 1e6
```

Where:
- `activity` = AvgActivity (Bq) — already efficiency-corrected by the solver
- `A` = atomic mass number
- `D` = exp(Δt × ln2 / t½) — decay correction from irradiation midpoint to measurement midpoint
- `S` = 1 - exp(-λ × T_irr) — saturation factor
- `I.A.` = isotopic abundance (fraction)
- `σ` = cross-section (cm²)
- `φ` = neutron flux (n/cm²/s)
- `m_sample` = sample mass (g)

### 4.4 What Is Missing for Specific Activity

**There is no explicit "specific activity" (Bq/g) anywhere in the current pipeline.**

The pipeline goes:
```
raw counts → (solver) → activity (Bq) → (quantification) → concentration (ppm)
```

The specific activity refactor inserts a new step:
```
raw counts → specific activity (Bq/g) → concentration (ppm)
```

### 4.5 Uncertainty Propagation

`_propagate_uncertainty()` implements 7-term quadrature:
1. Activity measurement (counting + efficiency + EM partition)
2. Neutron flux (relative, ~10%)
3. Cross-section (relative, ~5%)
4. Isotopic abundance (relative, ~1%)
5. Half-life (absolute, affects D and S)
6. Decay time (absolute, only when D ≠ 1)
7. Irradiation time (absolute, via S)

**This is comprehensive.** The specific activity module needs equivalent propagation.

---

## 5. Where Sample Metadata Lives

### 5.1 Metadata Sources

| Source | Format | Fields |
|--------|--------|--------|
| `NAAConfig` dataclass | Python | `sample_masses`, `irr_start`, `irr_stop`, `flux_thermal`, `flux_fast`, `sample_matrix`, `container_type` |
| `.Spe` file headers | Binary | `start_time`, `livetime`, `realtime`, embedded calibration |
| `naa_universal_ingest.UniversalSample` | Dataclass | `sample_id`, `spectrum_label`, `energies`, `counts`, `uncertainties`, `livetime_s`, `realtime_s`, `start_time`, `mass_g`, `t_irr_s`, `cooling_time_s` |
| `SampleMeta` (in pipeline) | Dict/Dataclass | `sample_id`, `mass_g`, timing fields |
| Lab 7 metadata CSV | CSV | Ground truth activities, certified concentrations |
| Fish sample metadata | Notebook cell | Mass values hardcoded per sample |

### 5.2 How t_d Is Currently Determined

**Decay time (t_d)** is computed from timestamps:
```python
decay_time = (measurement_midpoint - irradiation_midpoint).total_seconds()
```

Where:
- `measurement_midpoint` = `spectrum.start_time + livetime/2` (auto-extracted from `.Spe` file)
- `irradiation_midpoint` = `(irr_start + irr_stop) / 2` (from `NAAConfig`)

**If no measurement time is available, decay_time defaults to 0.0** (no decay correction) — this is logged but not flagged as an error.

### 5.3 Sample Mass

- Fish tissue samples: mass values set in notebook cells, stored in `config.sample_masses[config.sample_index]`
- Lab 7: mass in metadata CSV
- **No fish samples are missing mass values** (all have explicit masses from lab records)

### 5.4 Metadata Gaps

- Mass uncertainty is not tracked anywhere (needed for specific activity uncertainty)
- `t_d` uses irradiation midpoint rather than EOI — this is an approximation
- No explicit `SampleMetadata` dataclass with `_inferred_fields` tracking exists yet

---

## 6. Where Peak Extraction / Count Extraction Happens

### 6.1 Module

File: `modules/naa_peak_layer.py`

### 6.2 Flow

```
.Spe files + background .Spe
  → load_spectra()        # becquerel Spectrum objects
  → calibrate()           # polynomial fit from anchor peaks
  → subtract_background() # grid-aligned BG subtraction
  → find_peaks()          # becquerel PeakFinder (Gaussian kernel correlation)
  → combine_peaks()       # classify: sub_peaks / raw_only / all_peaks
  → get_counts()          # PF / SideBand / Interpolation methods
  → PeakExtractionResult  # typed container
```

### 6.3 Count Units

**All counts are in total counts (not counts per second).** Live time normalization happens downstream in the activity calculation within the solver.

### 6.4 Count Methods

| Method | How It Works |
|--------|-------------|
| **PF** (PeakFilter) | becquerel `PeakFilter.get_counts()` — Gaussian peak model fit |
| **SideBand** | Background estimated from channels flanking the peak region |
| **Interpolation** | Polynomial interpolation of background under the peak |

Each returns `(counts_dict, uncs_dict)` where `counts_dict = {spec_label: {"sub_peaks": arr, "raw_only": arr, "all_peaks": arr}}`.

### 6.5 Peak Cache

File: `modules/naa_peak_cache.py`

- Fingerprint: SHA-256 of spectrum file contents + config fields affecting extraction
- Storage: `data/cache/peaks_<hash[:16]>.pkl` + `.json` metadata
- **WARNING:** 10 cache files currently exist that were written while a rebin-to-4096 bug was active. These contain peaks at 4096-channel resolution (~0.63 keV/bin) instead of native 8192 (~0.32 keV/bin). **These should be cleared before any production run.**

---

## 7. Where the Gamma Database Lives

### 7.1 Module

File: `modules/nuclear_data_unified.py`

### 7.2 Data Sources

| File | Contents | Records |
|------|----------|---------|
| `data/decay_chain_lut.json` | IAEA ENSDF ground-state decay data | 3386 nuclides |
| Embedded in `nuclear_data_unified.py` | 120 hand-curated metastable entries (NNDC/NuDat 3.0) | 120 entries |
| `data/xs_lut_combined.csv` (or similar) | Cross-section LUT (thermal + fast) | varies |
| `data/concentration_ranges_lut.json` | CRM/literature concentration ranges for audit | ~30 matrices |

### 7.3 Schema of Decay Chain LUT

Per nuclide entry (actual keys, lowercase):
- `z`, `n`, `a`, `symbol` — atomic/mass number, neutron count, element symbol
- `half_life_s`, `half_life_str` — half-life in seconds and human-readable string
- `jp` — spin-parity
- `abundance` — natural isotopic abundance (fraction)
- `stable` — boolean
- `background` — boolean (natural background isotope)
- `daughters` — array of `{daughter, mode, mode_raw, branching_pct}`
- `parents` — array of parent nuclide references

**Note:** Gamma line data (energies, intensities) is NOT in the chain LUT itself.
Gamma data is loaded separately by the isotope layer from ENSDF/NNDC sources.

### 7.4 Is b_IT Present for Metastables?

**Partially.** The 120 hand-curated metastable entries in `nuclear_data_unified.py` (`_NAA_METASTABLE_LUT`) have these fields:
- `daughter` — ground-state daughter isotope
- `mode` — decay mode (e.g., `"IT"` for isomeric transition)
- `hl_parent` — metastable half-life
- `hl_daughter` — ground-state half-life

**b_IT is NOT explicitly stored** as a numeric branching fraction. IT branching is only implied by `mode == "IT"` (assumed ~100% IT or dominant IT). **Gamma energies/intensities for metastable states are also not in this overlay.**

**GAP:** The specific activity plan requires explicit `b_IT` values and metastable gamma lines. These must be sourced from NNDC/NuDat and added to the LUT before implementing metastable-class specific activity.

### 7.5 Background Classification

`classify_bg_category(isotope)` in `nuclear_data_unified.py` returns one of:
- `"fallout"` — Cs-137, I-131, etc.
- `"cosmogenic"` — Be-7, Na-22, etc.
- `"natural"` — K-40, U/Th chain members
- `"activation"` — neutron activation products
- Defaults to `"activation"` for anything not in the above categories (no `"unknown"` return)

---

## 8. Lab 7 Efficiency Data Location

The Lab 7 efficiency calibration data lives in:
```
NAA/               # (the NAA folder, NOT 2026Update)
```

Specifically, the Lab 7 efficiency coefficients are:
- Built using `from_lab7_coefficients()` factory in `naa_efficiency.py`
- UCB test data with ground truth: `data/ucb_test_data/` (Lab 7 metal alloys + Lab 11 plants)

---

## 9. CRM Data

### 9.1 Location

File: `data/concentration_ranges_lut.json`

### 9.2 Contents

Literature concentration ranges organized by matrix type:
- `fish_tissue`, `shellfish`, `soil_sediment`, `plant_tissue`, etc.
- Per element: `{low_ppm, high_ppm, typical_ppm}`
- Used by `naa_concentration_audit.py` for plausibility checking

### 9.3 Lab 7 Ground Truth

File: `data/ucb_test_data/` contains:
- Lab 7 certified activity values for metal alloy standards
- Lab 11 metadata CSVs

---

## 10. Caching Infrastructure

### 10.1 Peak Cache

- **What:** Full `PeakExtractionResult` (spectra + peaks + counts + calibration diagnostics)
- **Where:** `data/cache/peaks_<hash[:16]>.pkl`
- **Key:** SHA-256 of all spectrum file contents + config fields listed in `_FINGERPRINT_CONFIG_FIELDS`
- **Format:** Python pickle (includes becquerel Spectrum objects)
- **Invalidation:** Automatic on any input change; manual via `force=True` or deleting `.pkl`

### 10.2 Efficiency Cache

- **What:** Efficiency model parameters + covariance
- **Where:** JSON file at `config.eff_json_path`
- **Format:** JSON with `format_version: "2.0"`
- **Not automatically invalidated** — manual management

### 10.3 Nuclear Data Cache

- **What:** `UnifiedNuclearData` singleton (in-memory)
- **Where:** Module-level `NuclearDataStore` singleton in `nuclear_data_unified.py`
- **Loaded once** per Python session from `decay_chain_lut.json`

---

## 11. Open Questions — Answered

### What is the current efficiency class called and where does it live?
Three classes in `modules/naa_efficiency.py`: `PolynomialEfficiency`, `LogLogPolynomialEfficiency`, `PowerLawEfficiency`. All subclass `EfficiencyModel`.

### Is the over-constraining bug fix present in the current version?
**Yes.** The docstring explicitly states "Fixed double-fit bug (weighted fit was overwritten by unweighted)". The `PolynomialEfficiency.fit()` method does a single `np.polyfit(x, y, degree, w=w, cov=True)` call.

### How does current caching work?
See Section 10 above. Peak extraction is cached via SHA-256 fingerprinted pickles. Efficiency models are cached as JSON.

### What fields does the gamma database currently store? Is b_IT present for metastables?
See Section 7.3-7.4. Yes, b_IT is present for all 120 metastable entries.

### How is t_d currently determined?
From timestamps: `(measurement_midpoint - irradiation_midpoint).total_seconds()`. See Section 5.2.

### Are any fish tissue samples missing mass values?
**No.** All fish samples have explicit masses from lab records.

### What CRM data exists and where?
`data/concentration_ranges_lut.json` — literature ranges by matrix type. Lab 7 ground truth in `data/ucb_test_data/`.

### What does the current hypothesis module do — is it worth keeping as a base?
There is no standalone "hypothesis module" — hypothesis generation is split across `naa_parent_hypotheses.py` (pathway expansion), `naa_iterative_solver.py` (EM deconvolution + scoring), and `tiered_acceptance.py` (classification). This is well-structured and should be kept as-is. The specific activity module integrates downstream of tiered classification, not inside the hypothesis layer.

### What was the pandas version mismatch issue — is the gamma DB pickle still affected?
Pandas 3.0.1 introduced Copy-on-Write, making `.values` return read-only arrays. Fixed with `.copy()` throughout in V22. The gamma DB is loaded from JSON (not pickle), so no pickle compatibility issue.

### What is the current version of pandas in the environment?
Pandas 3.0.1 (with CoW behavior).

---

## 12. Issues and Gaps for Specific Activity Refactor

### 12.1 Critical Gaps

| # | Gap | Impact | Resolution |
|---|-----|--------|------------|
| G1 | No explicit specific activity (Bq/g) anywhere | Must be added as new canonical unit | Create `specific_activity.py` |
| G2 | Solver produces activity (Bq), not raw counts | Specific activity formula needs raw counts + explicit ε | Use pre-solver raw counts from `PeakExtractionResult` |
| G3 | Mass uncertainty not tracked | Cannot propagate into specific activity uncertainty | Add `mass_uncertainty_g` to metadata |
| G4 | Decay time uses irradiation midpoint, not EOI | Specific activity plan calls for D = exp(λ·t_d) where t_d = EOI to count start | Compute from `irr_stop` instead of midpoint |
| G5 | No `IsotopeClass` enum exists | Needed for class-gated corrections | Create per plan Section 3.1 |
| G6 | No `ActivityTrace` provenance object | All intermediate values must be traceable | Create per plan Section 3.2 |
| G7 | No explicit `b_IT` values in metastable LUT | Metastable specific activity formula needs numeric branching fractions | Source from NNDC/NuDat, add to `_NAA_METASTABLE_LUT` |
| G8 | No metastable gamma energies/intensities in LUT | Metastable-class specific activity needs gamma data | Source from NNDC/NuDat |

### 12.2 Documentation Bugs in Existing Code

| # | Bug | Location | Fix |
|---|-----|----------|-----|
| D1 | `_propagate_uncertainty()` docstring says decay_time is "from irradiation end" but code uses irradiation midpoint | `naa_quantification.py:665` | Fix docstring to say "irradiation midpoint to measurement midpoint" |

### 12.3 Consistency Issues

| # | Issue | Location | Severity |
|---|-------|----------|----------|
| C1 | Metastable isotopes are **skipped** in `calculate_concentrations()` (line 198-199) | `naa_quantification.py:198` | Medium — specific activity module must handle metastables explicitly |
| C2 | Decay time definition differs between quantification (irr_midpoint→meas_midpoint) and specific activity plan (EOI→count_start) | `naa_quantification.py:321-329` vs plan | Medium — must decide on one convention |
| C3 | Activity from solver is already efficiency-corrected but the specific activity formula needs counts/ε explicitly | Throughout solver | Architecture decision needed |
| C4 | `SampleMetadata` dataclass in the plan differs from `UniversalSample` in `naa_universal_ingest.py` | Plan vs `naa_universal_ingest.py` | Low — can extend `UniversalSample` |
| C5 | Peak cache may contain stale 4096-rebinned data (12 .pkl files: 10 from Mar 13, 2 from Mar 4) | `data/cache/` | Low — clear cache before production |

### 12.3 Deprecated / Dead Code

| Item | Location | Action |
|------|----------|--------|
| `decay_lut.py` | Deleted in V19 | Already removed |
| `v1_naa_peak_layer.py` | Referenced as deprecated in `naa_peak_layer.py` docstring | Verify deletion |
| Legacy `cal_mode` / `rebin_mode` | `naa_config.py` | Auto-migrated with deprecation warning; can remove in V24 |
| `s4_adaptive` references | Old notebooks | Already removed from code |

---

## 13. Recommended Integration Points

### Where specific activity should be computed:
**After** `prepare_quantification_input()` and **before** `calculate_concentrations()`.

The specific activity module should:
1. Receive `confident_df` (Tier 1+2 hypotheses with pathway-consolidated activity)
2. Look up raw counts from `PeakExtractionResult.counts`
3. Get efficiency from the passed `eff_func`
4. Compute specific activity per hypothesis using `IsotopeClass`-gated corrections
5. Return `ActivityTrace` objects
6. Feed into a modified `calculate_concentrations()` that converts Bq/g → ppm

### Data flow after refactor:
```
PeakExtractionResult.counts (raw counts)
  + eff_func (efficiency model)
  + confident_df (scored hypotheses)
  + SampleMetadata (mass, timing)
  → compute_specific_activity()
    → ActivityTrace objects
      → concentration (ppm) via known flux, σ, abundance
```
