# NAA Spectral Analysis Pipeline

Instrumental Neutron Activation Analysis (INAA) pipeline for HPGe gamma-ray
spectra. Identifies isotopes, deconvolves overlapping peaks, and quantifies
elemental concentrations from irradiated samples.

## Quick Start

```bash
pip install -r requirements.txt
```

Open `notebooks/Tutorial_OneSample.ipynb` and run all cells.

## Directory Structure

```
release/
  modules/        27 Python modules (the pipeline)
  notebooks/      6 Jupyter notebooks + batch_compare.py
  data/           Spectrum files, calibration, reference LUTs
  batch_analyze.py
  README.md
  requirements.txt
```

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `Tutorial_OneSample.ipynb` | Single-sample analysis walkthrough (start here) |
| `DevTools_FishSamples.ipynb` | Full diagnostic analysis with EM traces, score heatmaps |
| `Comparison.ipynb` | Side-by-side comparison of analysis runs |
| `WeightOptimizer.ipynb` | DEAP evolutionary optimization of scoring weights |
| `Nuclear_Data_Tutorial.ipynb` | Nuclear data lookup and cross-section tools |
| `generate_xsec_lut.ipynb` | Rebuild `xsec_lut.csv` from JAEA online database |

## Batch Scripts

| Script | Purpose |
|--------|---------|
| `batch_analyze.py` | Run all samples through the pipeline with export (plots, CSVs) |
| `notebooks/batch_compare.py` | 2×2 prior-mode comparison across all samples |

```bash
# Run all 10 samples, standard depth
python batch_analyze.py

# Quick screening, specific samples
python batch_analyze.py ucb1901 ucb1902 --fast

# 4-mode comparison (physics_only / matrix_only / crm_only / full)
cd notebooks/
python batch_compare.py --depth 2
python batch_compare.py --mode matrix_only --samples ucb1901 ucb1902
```

## Pipeline Architecture

1. **Peak extraction** -- Gaussian fitting on HPGe spectra (`naa_peak_layer`)
2. **Isotope matching** -- Match peaks to NNDC gamma lines (`naa_isotope_layer`)
3. **Bucket filtering** -- Physics-based candidate selection (`naa_filter`)
4. **Hypothesis expansion** -- Parent isotope pathways: (n,g), (n,p), metastable (`naa_parent_hypotheses`)
5. **EM solver** -- Iterative count deconvolution with 14-score system (`naa_iterative_solver`)
6. **Tiered acceptance** -- Confidence-based tier assignment (`tiered_acceptance`)
7. **Quantification** -- Concentrations from activities via NAA equation (`naa_quantification`)
8. **Concentration audit** -- Literature range comparison with feedback (`naa_concentration_audit`)

## Data Files

### Source data (included)
- `*.Spe` -- HPGe gamma-ray spectra (Ortec format)
- `*.Clb`, `*.Ent` -- Energy calibration files
- `2019_NAA_eff_calibration_parameters.json` -- Efficiency calibration
- `sample_metadata.json` -- Sample descriptions and measurement times
- `irradiation_batches.json` -- Irradiation parameters (flux, timing)
- `sample_metadata/` -- CSV metadata sheets

### Reference LUTs (included)
- `concentration_ranges_lut.json` -- CRM-derived literature ranges (hand-curated)
- `xsec_lut.csv` -- Neutron cross-sections scraped from JAEA
- `ame2020_mass_excess.csv` -- AME2020 atomic mass evaluation

### Generated on first run (not included)
- `gamma_db_nndc.csv.gz` -- NNDC gamma-ray database (~3.7 MB, portable gzipped CSV; pickle cache auto-generated on first load)
- `decay_chain_lut.json` -- Decay chain lookup (built by `generate_decay_chain_lut.py`)
- `matrix_priors_lut.json` -- Matrix-specific priors (built by `generate_matrix_luts.py`)
- `matrix_lut_metadata.json` -- Metadata for matrix LUT

To regenerate manually:
```bash
cd modules
python generate_decay_chain_lut.py --output-dir ../data/
python generate_matrix_luts.py --output-dir ../data/
```

The gamma database is rebuilt automatically on first pipeline run
if `gamma_db_nndc.csv.gz` is missing. Requires either `carsus` or
`becquerel` to be installed.

## Key Configuration

```python
config = NAAConfig()
config.sample_matrix = "none"           # or "fish_tissue", "soil", etc.
config.display_matrix = "fish_tissue"   # for literature range comparison
config.analysis_depth = 3               # 1-5 (higher = more thorough)
config.verbose_level = 1                # 0=quiet, 1=normal, 2=diagnostic
config.max_neutron_energy = 4.0         # MeV, blocks high-threshold (n,p)
```

## Requirements

- Python 3.10+
- See `requirements.txt` for package dependencies
- Optional: `carsus` (for NNDC gamma database from source)
