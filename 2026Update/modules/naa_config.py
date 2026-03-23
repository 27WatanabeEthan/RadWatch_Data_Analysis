"""
Configuration for the NAA pipeline.

NAAConfig centralizes tunable parameters for peak finding, isotope matching,
activity/confidence scoring, filtering, calibration, and irradiation metadata.

Calibration policy:
    Two orthogonal config fields control calibration:

    cal_source — where calibration comes from:
        "bg_embedded"  (default) — trust BG embedded cal, transfer to samples
        "bg_autocal"  — AutoCal BG, transfer fitted cal to samples
        "all_embedded" — trust each file's own embedded cal
        "all_autocal"  — AutoCal every spectrum independently

    grid_align — which spectrum is rebinned for subtraction:
        "bg_to_sample" (default) — rebin BG onto sample grid
        "sample_to_bg" — rebin sample onto BG grid

    Legacy cal_mode / rebin_mode are still accepted but deprecated;
    __post_init__ migrates them automatically with a warning.

Counting policy:
    All three methods (PF, SideBand, Interpolation) operate on spec_raw
    with the per-spectrum aligned background.  Each method performs its
    own background subtraction internally.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
from pathlib import Path
import warnings


@dataclass
class NAAConfig:
    """Single source of truth for NAA pipeline parameters."""

    # ===========================================================
    # Energy matching / window
    # ===========================================================
    delta_e: float = 5.0           # keV tolerance for peak-to-line matching
    delta_e_ext: float = 6.0      # extended tolerance (wider gate, penalized)
    lower_energy: float = 130.0    # low edge of analysis window (keV)
    upper_energy: float = 2650.0   # high edge of analysis window (keV)
    annihilation_keV: float = 511.0

    # ===========================================================
    # Peak finding
    # ===========================================================
    peakfinder_snr: float = 4.0    # min SNR for becquerel PeakFinder
    peakfinder_verbose: bool = True
    peakfinder_plot: bool = True
    peakfinder_plot_raw: bool = False
    peakfinder_plot_sub: bool = True
    peakfinder_find_raw: bool = True

    # ===========================================================
    # Half-life window (seconds)
    # ===========================================================
    hl_lower: float = 60.0
    hl_upper: float = 5e8
    hl_tolerance: float = 0.1

    # ===========================================================
    # Branching ratio (percent)
    # ===========================================================
    br_cutoff: float = 1.0

    # ===========================================================
    # Irradiation metadata (set in notebook)
    # ===========================================================
    flux_thermal: Optional[float] = None
    flux_fast: Optional[float] = None
    max_neutron_energy: float = 4.0          # MeV; block (n,p) if E_thr > this
    irr_start: Optional[str] = None
    irr_stop: Optional[str] = None

    # ===========================================================
    # Sample metadata (set in notebook)
    # ===========================================================
    sample_masses: Sequence[float] = field(default_factory=list)
    sample_info: Sequence[str] = field(default_factory=list)
    sample_index: int = 0
    sample_id: str = ""            # V20: e.g. "ucb1901"
    sample_ids: Sequence[str] = field(default_factory=list)  # V20: per-sample IDs
    spectrum_labels: Sequence[str] = field(default_factory=list)

    # ===========================================================
    # Sample metadata — matrix & container priors (optional)
    # ===========================================================
    # By default, sample_matrix="none" gives neutral S_matrix=0.50
    # for all elements. This is recommended for unknown samples.
    # For matrix-aware priors, set sample_matrix to a specific type
    # in the Dev notebook. See naa_matrix_priors.py for details.
    sample_matrix: str = "none"   # Options: fish_tissue, shellfish,
                                  # soil_sediment, plant_tissue,
                                  # water_filtered, air_filter,
                                  # reactor_material, custom, none
    custom_matrix_prior: Optional[Dict[str, float]] = None
                                  # Required when sample_matrix == "custom".
                                  # Dict of {element: prior_score} where
                                  # 1.0 = certain, 0.0 = impossible.
    display_matrix: Optional[str] = None
                                  # Fallback matrix for concentration audit ranges
                                  # when sample_matrix="none". Set to the expected
                                  # matrix type (e.g. "fish_tissue") so the audit
                                  # uses realistic literature ranges instead of the
                                  # ultra-wide default.

    # Container metadata — elements from the irradiation container
    # are merged into the matrix prior so the pipeline expects them.
    # Container mass is captured for future concentration attribution.
    container_type: str = "none"  # Options: aluminum_foil, polyethylene_vial,
                                  # quartz_ampoule, custom, none
    container_mass_g: Optional[float] = None   # grams (for future conc. attribution)
    custom_container_prior: Optional[Dict[str, float]] = None
                                  # Required when container_type == "custom".
                                  # Dict of {element: prior_score}.

    # ===========================================================
    # Data / caching paths
    # ===========================================================
    data_dir: Optional[str] = None
    eff_json_path: Optional[str] = None

    # ===========================================================
    # Calibration
    # ===========================================================
    #
    # cal_source — where calibration comes from:
    #   "bg_embedded"   (RECOMMENDED) — trust BG's embedded .Spe cal,
    #                    transfer it to all sample spectra.
    #   "bg_autocal"    — run AutoCalibrator on BG, transfer fitted
    #                    cal to all sample spectra.
    #   "all_embedded"  — trust each file's own embedded .Spe cal.
    #   "all_autocal"   — run AutoCalibrator on every spectrum
    #                    independently.
    #
    # grid_align — which spectrum is rebinned for subtraction:
    #   "bg_to_sample"  (DEFAULT) — rebin BG onto sample grid.
    #                    Preserves sample's native bin structure.
    #   "sample_to_bg"  — rebin sample onto BG grid.
    #                    Use when BG has a carefully constructed grid.
    #
    cal_source: str = "all_embedded"  # trust each file's own MCA calibration
    grid_align: str = "bg_to_sample"

    # ── DEPRECATED — use cal_source / grid_align instead ──
    # Kept for backward compat: if set to a non-default value,
    # __post_init__ migrates to the new fields with a warning.
    cal_mode: str = "transfer_from_bg"    # DEPRECATED
    rebin_mode: str = "like_background"   # DEPRECATED

    cal_enable: bool = True
    cal_reset_existing: bool = True
    cal_verbose: bool = True
    cal_plot: bool = True

    # Unified calibration/correction reference lines (keV).
    # Used by both apply_energy_correction() and pipeline anchor matching.
    # v0.9.7: merged cal_fit_energies + cal_optional_energies + NAA refs.
    cal_reference_lines: Dict[str, float] = field(
        default_factory=lambda: {
            'Pb-214 (242)':  241.98,
            'Pb-214 (295)':  295.22,
            'Pb-214 (352)':  351.93,
            'Annihilation':  511.00,
            'Bi-214 (609)':  609.32,
            'Cs-137':        661.66,
            'Ac-228 (911)':  911.20,
            'Bi-214 (1120)': 1120.29,
            'Na-24':         1368.63,
            'K-40':          1460.82,
            'Bi-214 (1764)': 1764.49,
            'Tl-208':        2614.51,
            'Na-24 (2nd)':   2754.03,
        }
    )

    # Legacy fields — kept for backward compat, derived from cal_reference_lines
    cal_fit_energies: List[float] = field(
        default_factory=lambda: [511.0, 1460.82, 2614.51]
    )
    cal_optional_energies: List[float] = field(
        default_factory=lambda: [661.7, 1368.6, 2754.0]
    )

    # Match tolerance for anchor detection (keV).
    # An anchor is "found" if a detected peak is within this of the reference.
    cal_anchor_tol_keV: float = -1.0  # -1 → use 2 * delta_e at runtime

    # Polynomial order control:
    #   "auto" → order = min(n_matched_anchors - 1, cal_max_poly_order)
    #   int    → forced order (1=linear, 2=quadratic, etc.)
    cal_poly_order: str = "auto"
    cal_max_poly_order: int = 3  # cap at cubic even with many anchors

    # PeakFinder parameters for calibration
    cal_min_snr: float = 6.0
    cal_xmin_kev: float = 400.0

    # Gain fit range (keV/channel)
    cal_gain_range: Tuple[float, float] = (0.3, 10.0)
    cal_de_max: float = 25.0

    # GaussianPeakFilter kernel parameters for calibration
    cal_kernel_center: float = 3700.0
    cal_kernel_width: float = 10.0
    cal_kernel_fwhm: float = 5.0

    # Optional coarse rebin for calibration peakfinding (1=disabled)
    cal_rebin_factor: int = 1

    # Failure policy: "raise" or "warn" (return uncalibrated)
    cal_fail_policy: str = "raise"

    # Gain consistency validation:
    #   max fractional spread = (max_gain - min_gain) / mean_gain
    #   If exceeded, warning is raised.
    cal_gain_consistency_max_spread: float = 0.15  # 15%

    # Background zero-pad warnings
    bg_zero_pad_warnings: bool = False

    # ===========================================================
    # Count methods
    # ===========================================================
    methods: Sequence[str] = field(default_factory=lambda: ["PF"])
    sideband_sub_type: int = 1
    sideband_verbose: bool = False
    interp_sub_type: int = 1
    interp_poly_degree: int = 2
    interp_verbose: bool = False

    # ===========================================================
    # Shared post-processing (applied to all methods)
    # ===========================================================
    count_round_counts: bool = True
    count_repair_uncs_with_sqrtN: bool = True
    count_drop_nonpositive: bool = True


    # ===========================================================
    # Pre-scoring filter (naa_filter)
    # ===========================================================

    # --- Coincidence-driven gate (replaces bimodal valley + SNR) ---
    brmatch_min_score: float = 0.15          # min expected-side BR coverage
    brmatch_min_matched_lines: int = 2       # min matched expected lines
    brmatch_bright_line_floor: float = 50.0  # BR% floor for single-line rescue
    brmatch_bright_line_min_score: float = 0.10  # min BRMatch for rescue

    # --- Domain aggregation ---
    filter_aggregate_domains: bool = True     # pick best domain per Spectrum×Isotope

    # --- Hypothesis handling ---
    filter_expand_hypotheses: bool = False    # False = annotate (no duplication)
                                               # True  = legacy row expansion

    # --- Bucketing ---
    filter_drop_background: bool = True
    filter_drop_untraceable: bool = True

    # v1.0 [workstream 1d]: Background hypothesis mode
    # "drop"       = pre-filter BG isotopes (legacy behavior, same as filter_drop_background=True)
    # "individual" = let major BG isotopes through as real hypotheses with HypothesisClass.BACKGROUND
    bg_hypothesis_mode: str = "individual"

    # --- Parent rate proxy ---
    rate_proxy_abs_floor: float = 1e-8
    rate_proxy_quantile_floor: float = 0.10
    rate_proxy_keep_top_k: int = 1

    # ===========================================================
    # Scoring
    # ===========================================================
    min_snr: float = 3.0
    min_snr_post: float = 3.0
    min_confidence_post: float = 1e-12
    br_heavy_exp: float = 1.0

    scoring_s2_single_line_cap: float = 0.7
    scoring_s4_tanh_scale: float = 10.0
    scoring_s5_default: float = 0.75
    scoring_s1_single_peak: float = 0.5
    scoring_meta_default: float = 0.5
    scoring_use_timing: bool = True

    timing_ideal_ratio_build: tuple = (0.2, 5.0)
    timing_ideal_ratio_decay: tuple = (0.2, 10.0)
    timing_max_half_lives: float = 10.0
    timing_min_decay_factor: float = 1e-3
    timing_decay_gamma: float = 0.6

    confidence_weights: Dict[str, float] = field(default_factory=lambda: {
        # MASTER weight vector — iterative_solve() copies these onto
        # IterativeSolverConfig.weights at runtime, so edits here take effect.
        # To calibrate: run WeightOptimizer.ipynb with AUTO_WRITE = True.
        # ── DEAP-optimized (CRM-augmented, 10 fish samples, median) ──
        # Source: Weight_Calibration.ipynb Stage 2 → crm_augmented_weights.json
        "S1": 0.152,       # activity consistency
        "S2": 0.173,       # BR match
        "S3": 0.000,       # activity robustness — DISABLED (AUC≈0.50)
        "S4": 0.053,       # statistical strength
        "S5": 0.124,       # BR×ε correlation
        "S6": 0.019,       # timing plausibility
        "S7": 0.034,       # parent plausibility
        "S8": 0.000,       # cross-spectrum decay consistency — DISABLED (AUC≈0.50)
        "S9": 0.021,       # production rate pathway discriminator
        "S10": 0.018,      # metastable feeding evidence
        "S11": 0.017,      # signal coverage
        "S12": 0.000,      # assigned count mass — DISABLED (r=0.953 with S4)
        "S_deconv": 0.050, # count competition outcome
        "S_matrix": 0.338, # sample-matrix plausibility prior
    })

    # ===========================================================
    # Iterative Solver (coupled confidence-deconvolution)
    # ===========================================================
    iterative_solver_enabled: bool = True
    iterative_max_iters: int = 20
    iterative_min_iters: int = 3
    iterative_convergence_tol: float = 0.01
    iterative_prune_grace_iters: int = 5       # let EM starve before pruning
    iterative_prune_abs_floor: float = 0.05    # raised: only prune truly dead
    iterative_conf_weight_power: float = 1.5
    iterative_br_eff_power: float = 1.5
    iterative_coherence_temp: float = 0.8
    iterative_valley_method: str = "gmm"
    iterative_s8_weight: float = 0.05
    iterative_anneal_enabled: bool = True      # weight annealing: static→dynamic

    # ===========================================================
    # Quantification uncertainty model
    # ===========================================================
    flux_rel_unc: float = 0.10          # relative neutron flux uncertainty (10%)
    decay_time_unc: float = 1000.0      # absolute decay-time unc (seconds)
    irrad_time_unc: float = 1.0         # absolute irradiation-time unc (seconds)
    xs_rel_unc: float = 0.05            # relative cross-section unc (5%)
    abundance_rel_unc: float = 0.01     # relative isotopic abundance unc (1%)
    halflife_rel_unc_fallback: float = 0.001  # 0.1% fallback when HL unc unknown
    br_rel_unc_fallback: float = 0.05   # 5% fallback for BR uncertainty

    # ===========================================================
    # Concentration sanity bounds (ppm)
    # ===========================================================
    conc_min_ppm: float = 0.0
    conc_max_ppm: float = 1e6

    # ===========================================================
    # Analysis depth & verbosity presets
    # ===========================================================
    # analysis_depth (1-4): controls breadth/depth of isotope search.
    #   1 = "Screening"   — major elements only, fast EM (~20 iters)
    #   2 = "Standard"    — routine analysis, publication-ready (~35 iters)
    #   3 = "Exhaustive"  — trace element hunting, deep search (~70 iters)
    #   4 = "Research"    — maximum recall, comparative analysis (~150 iters)
    # Presets are applied at the start of run_full_pipeline(); any
    # field that the user explicitly overrides takes precedence.
    analysis_depth: int = 2

    # verbose_level (0-2): controls output verbosity across pipeline.
    #   0 = quiet (no progress messages)
    #   1 = normal (phase-level progress)
    #   2 = full diagnostics (solver trace_isotopes auto-filled)
    verbose_level: int = 1

    # ===========================================================
    # Helpers
    # ===========================================================

    # ── Migration map: old cal_mode → new (cal_source, grid_align) ──
    _CAL_MODE_MIGRATION = {
        "transfer_from_bg": ("bg_embedded",  "bg_to_sample"),
        "embedded":         ("all_embedded", "bg_to_sample"),
        "autocal":          ("all_autocal",  "bg_to_sample"),
        "autocal_fallback": ("all_autocal",  "bg_to_sample"),
    }
    _REBIN_MODE_MIGRATION = {
        "like_background": "bg_to_sample",
    }

    def __post_init__(self):
        """Migrate deprecated cal_mode / rebin_mode to new fields."""
        cal_mode_changed = self.cal_mode != "transfer_from_bg"
        rebin_mode_changed = self.rebin_mode != "like_background"
        cal_source_changed = self.cal_source != "bg_embedded"
        grid_align_changed = self.grid_align != "bg_to_sample"

        # ── cal_mode migration ──
        if cal_mode_changed:
            if cal_source_changed:
                raise ValueError(
                    f"Both cal_mode={self.cal_mode!r} (deprecated) and "
                    f"cal_source={self.cal_source!r} are set to non-default values. "
                    f"Use only cal_source (new) — remove cal_mode."
                )
            mapped = self._CAL_MODE_MIGRATION.get(self.cal_mode)
            if mapped is None:
                raise ValueError(
                    f"Unknown cal_mode={self.cal_mode!r}. "
                    f"Valid values were: {list(self._CAL_MODE_MIGRATION.keys())}. "
                    f"Prefer using cal_source directly."
                )
            new_source, new_align = mapped
            self.cal_source = new_source
            if not grid_align_changed:
                self.grid_align = new_align
            warnings.warn(
                f"cal_mode={self.cal_mode!r} is deprecated. "
                f"Migrated to cal_source={self.cal_source!r}, "
                f"grid_align={self.grid_align!r}. "
                f"Update your config to use cal_source/grid_align directly.",
                DeprecationWarning,
                stacklevel=2,
            )

        # ── rebin_mode migration ──
        if rebin_mode_changed:
            if grid_align_changed:
                raise ValueError(
                    f"Both rebin_mode={self.rebin_mode!r} (deprecated) and "
                    f"grid_align={self.grid_align!r} are set to non-default values. "
                    f"Use only grid_align (new) — remove rebin_mode."
                )
            new_align = self._REBIN_MODE_MIGRATION.get(self.rebin_mode)
            if new_align is None:
                raise ValueError(
                    f"Unknown rebin_mode={self.rebin_mode!r}. "
                    f"Use grid_align='bg_to_sample' or 'sample_to_bg' directly."
                )
            self.grid_align = new_align
            warnings.warn(
                f"rebin_mode={self.rebin_mode!r} is deprecated. "
                f"Migrated to grid_align={self.grid_align!r}. "
                f"Update your config to use grid_align directly.",
                DeprecationWarning,
                stacklevel=2,
            )

        # Validate new field values
        valid_sources = ("bg_embedded", "bg_autocal", "all_embedded", "all_autocal")
        if self.cal_source not in valid_sources:
            raise ValueError(
                f"cal_source={self.cal_source!r} invalid. "
                f"Must be one of: {valid_sources}"
            )
        valid_aligns = ("bg_to_sample", "sample_to_bg")
        if self.grid_align not in valid_aligns:
            raise ValueError(
                f"grid_align={self.grid_align!r} invalid. "
                f"Must be one of: {valid_aligns}"
            )

        if not (1 <= self.analysis_depth <= 4):
            raise ValueError(
                f"analysis_depth must be 1-4, got {self.analysis_depth}. "
                f"1=Screening, 2=Standard, 3=Exhaustive, 4=Research."
            )

        # v1.0 [workstream 1d]: validate bg_hypothesis_mode
        valid_bg_modes = ("drop", "individual")
        if self.bg_hypothesis_mode not in valid_bg_modes:
            raise ValueError(
                f"bg_hypothesis_mode={self.bg_hypothesis_mode!r} invalid. "
                f"Must be one of: {valid_bg_modes}"
            )

    @property
    def cal_anchor_tol(self) -> float:
        """Effective anchor tolerance: explicit or 2*delta_e."""
        if self.cal_anchor_tol_keV > 0:
            return self.cal_anchor_tol_keV
        return 2.0 * self.delta_e

    def require_irradiation(self) -> None:
        """Raise if irradiation metadata hasn't been set."""
        missing = []
        if not self.irr_start:
            missing.append("irr_start")
        if not self.irr_stop:
            missing.append("irr_stop")
        if not self.flux_thermal or self.flux_thermal <= 0:
            missing.append("flux_thermal")
        if self.flux_fast is None:
            missing.append("flux_fast")
        if missing:
            raise ValueError(
                "Missing irradiation metadata in config: "
                + ", ".join(missing)
                + ". Set these in the notebook before calling the pipeline."
            )

    def resolve_data_dir(self) -> Path:
        """Return the data directory as a Path."""
        if self.data_dir is not None:
            return Path(self.data_dir).resolve()
        return Path(__file__).resolve().parent.parent / "data"

    @property
    def energy_range(self) -> tuple:
        return (self.lower_energy, self.upper_energy)

    @property
    def hl_range(self) -> tuple:
        return (self.hl_lower, self.hl_upper)
