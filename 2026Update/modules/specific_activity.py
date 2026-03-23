"""
Specific activity (Bq/g) computation with isotope-class-gated corrections.

This is the new canonical quantification unit for the NAA pipeline.
Everything upstream produces inputs to specific activity; everything
downstream consumes it.

Three isotope classes with distinct physics:

  NAA_CANDIDATE:
      Neutron-activated product.  Requires saturation factor S and
      decay correction D.
      A_sp = (C * D) / (ε * γ * m * t_live * S)

  BACKGROUND:
      Naturally occurring or pre-existing activity (K-40, U/Th chain,
      Cs-137 fallout, Be-7 cosmogenic).  S = 1 always (not activated).
      D = 1 for long-lived; D = exp(λ·t_d) if half-life < 1e10 s.
      A_sp = (C * D) / (ε * γ * m * t_live)

  METASTABLE:
      Isomeric state with IT (isomeric transition) branching.
      Uses λ_m (metastable half-life) for both S and D.
      A_sp = (C * D_m) / (ε * γ * b_IT * m * t_live * S_m)

Uncertainty propagation:
  Quadrature sum of relative uncertainties from counts, efficiency,
  branching ratio, and mass.  Additional terms for S and D are
  available but typically dominated by counting statistics.

Integration point:
  After prepare_quantification_input(), before calculate_concentrations().
  Consumes raw counts from PeakExtractionResult + efficiency model +
  TimingInfo from UniversalSample.

Dependencies:
  numpy, dataclasses, enum, logging
  nuclear_data_unified (DECAY_LUT for metastable lookups)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

LN2 = math.log(2)


# =====================================================================
#  IsotopeClass enum
# =====================================================================

class IsotopeClass(Enum):
    """Classification of isotope hypothesis for physics gating."""
    NAA_CANDIDATE = "naa"         # neutron-activated product
    BACKGROUND = "background"     # naturally occurring / pre-existing
    METASTABLE = "metastable"     # isomeric state with IT branching
    UNKNOWN = "unknown"


# =====================================================================
#  ActivityTrace — full provenance record
# =====================================================================

@dataclass
class ActivityTrace:
    """Full provenance record for a single specific activity computation.

    Tracks every intermediate value so edge cases are visible and
    debuggable.  One ActivityTrace per (isotope, energy, spectrum).

    Attributes
    ----------
    isotope : str
        Isotope name (e.g. "Na24", "Tc99m").
    energy_keV : float
        Gamma line energy used for this measurement.
    spectrum_label : str
        Which spectrum this measurement came from.
    isotope_class : IsotopeClass
        Physics class determining which corrections apply.

    counts, counts_unc : float
        Raw peak counts and uncertainty (total counts, not CPS).
    efficiency, efficiency_unc : float
        Detector efficiency and 1-sigma uncertainty at this energy.
    branching_ratio, br_unc : float
        Gamma emission probability (fraction, not %) and uncertainty.
    mass_g, mass_unc_g : float
        Sample mass and uncertainty in grams.
    t_live_s : float
        Detector live time in seconds.

    lambda_s : float
        Decay constant used (1/s).  For metastables, this is lambda_m.
    S : float
        Saturation factor: 1 - exp(-lambda * t_irr).
        1.0 for BACKGROUND (not activated).
    D : float
        Decay correction factor: exp(lambda * t_d).
        1.0 when not applicable.
    b_IT : float
        Isomeric transition branching fraction.
        1.0 for non-metastable classes.

    A_sp_bq_g : float
        Computed specific activity in Bq/g.
    A_sp_unc_bq_g : float
        1-sigma uncertainty on specific activity.
    rel_unc : float
        Relative uncertainty (A_sp_unc / A_sp).

    is_extrapolated_efficiency : bool
        True if energy is outside efficiency calibration domain.
    is_short_lived_background : bool
        True if background isotope has non-trivial decay correction.
    has_metastable_ingrowth_risk : bool
        True if t_d > 0.1 * t_half_metastable (ground state may
        have significant ingrowth from IT decay).
    b_IT_is_default : bool
        True if b_IT = 1.0 was used as a default rather than an
        explicit value from NNDC.  See module docstring for details.
    """

    # Identifiers
    isotope: str
    energy_keV: float
    spectrum_label: str
    isotope_class: IsotopeClass

    # Inputs
    counts: float
    counts_unc: float
    efficiency: float
    efficiency_unc: float
    branching_ratio: float
    br_unc: float
    mass_g: float
    mass_unc_g: float
    t_live_s: float

    # Correction factors
    lambda_s: float
    S: float
    D: float
    b_IT: float

    # Outputs
    A_sp_bq_g: float
    A_sp_unc_bq_g: float
    rel_unc: float

    # Edge case flags
    is_extrapolated_efficiency: bool = False
    is_short_lived_background: bool = False
    has_metastable_ingrowth_risk: bool = False
    b_IT_is_default: bool = False

    def summary(self) -> str:
        """Human-readable one-liner for logging."""
        return (
            f"{self.isotope} @ {self.energy_keV:.1f} keV [{self.spectrum_label}] | "
            f"class={self.isotope_class.value} | "
            f"A_sp={self.A_sp_bq_g:.3e} +/- {self.A_sp_unc_bq_g:.3e} Bq/g | "
            f"S={self.S:.4f} D={self.D:.4f} b_IT={self.b_IT:.4f}"
        )

    def eoi_activity_bq_g(self) -> float:
        """Recover specific activity at end of irradiation (Bq/g).

        A_sp stores the saturation-corrected quantity A_EOI / (m * S),
        so A_sp_EOI = A_sp * S = A_EOI / m.
        """
        return self.A_sp_bq_g * self.S

    def meas_activity_bq_g(self) -> float:
        """Specific activity at measurement time (Bq/g).

        A_meas/m = A_EOI * exp(-λ·t_d) / m = A_sp * S / D.
        """
        if self.D == 0:
            return np.nan
        return self.A_sp_bq_g * self.S / self.D


# =====================================================================
#  Known b_IT exceptions
# =====================================================================
#
# Most mode="IT" metastables have b_IT ~ 1.0.  These are the
# NAA-relevant exceptions where IT competes with beta decay.
# Source: NNDC / NuDat 3.0
#
# To add more: insert here and they'll be picked up automatically.
# If an isotope isn't listed, b_IT defaults to 1.0.

_B_IT_OVERRIDES: Dict[str, float] = {
    "In114m": 0.9675,   # 96.75% IT, 3.25% beta-
    "Ag108m": 0.9130,   # 91.3% IT, 8.7% EC (to Pd-108)
    "Eu152m": 0.720,    # 72% IT, 28% beta-
    "Lu177m": 0.220,    # 22.0% IT, 78.0% beta-
    "Am242m": 0.995,    # 99.5% IT
    "Ir192m": 1.0,      # ~100% IT (confirming default)
}


# =====================================================================
#  Core computation
# =====================================================================

def compute_specific_activity(
    counts: float,
    counts_unc: float,
    efficiency: float,
    efficiency_unc: float,
    branching_ratio: float,
    br_unc: float,
    mass_g: float,
    mass_unc_g: float,
    t_live_s: float,
    isotope_class: IsotopeClass,
    half_life_s: float,
    energy_keV: float,
    isotope: str,
    spectrum_label: str = "",
    # NAA / metastable timing
    t_irr_s: Optional[float] = None,
    t_d_s: Optional[float] = None,
    # Metastable
    half_life_metastable_s: Optional[float] = None,
    b_IT: Optional[float] = None,
    # Efficiency domain check
    eff_model: Optional[object] = None,
) -> ActivityTrace:
    """Compute specific activity (Bq/g) with class-gated corrections.

    Parameters
    ----------
    counts, counts_unc : float
        Raw net peak counts (total, not CPS) and uncertainty.
    efficiency, efficiency_unc : float
        Detector efficiency and 1-sigma uncertainty at energy_keV.
    branching_ratio, br_unc : float
        Gamma emission probability (fraction 0-1) and uncertainty.
    mass_g, mass_unc_g : float
        Sample mass and uncertainty in grams.
    t_live_s : float
        Detector live time in seconds.
    isotope_class : IsotopeClass
        Physics class for correction gating.
    half_life_s : float
        Half-life of the product isotope in seconds.
    energy_keV : float
        Gamma line energy in keV.
    isotope : str
        Isotope name string.
    spectrum_label : str
        Label of the spectrum this measurement is from.
    t_irr_s : float, optional
        Irradiation duration in seconds.  Required for NAA_CANDIDATE
        and METASTABLE.
    t_d_s : float, optional
        Decay time in seconds (EOI to count start).  Required for
        NAA_CANDIDATE; used for BACKGROUND if half-life is short.
    half_life_metastable_s : float, optional
        Metastable half-life.  Required for METASTABLE class.
        If not provided but isotope_class is METASTABLE, falls back
        to half_life_s (assumes caller already provided the metastable
        half-life as the primary).
    b_IT : float, optional
        Isomeric transition branching fraction.  If None, looked up
        in _B_IT_OVERRIDES or defaulted to 1.0.
    eff_model : object, optional
        Efficiency model with is_extrapolating(energy_keV) method.

    Returns
    -------
    ActivityTrace
        Full provenance record with all intermediate values.

    Raises
    ------
    ValueError
        If required timing parameters are missing for the given class.
    """
    lam = LN2 / half_life_s if half_life_s > 0 else 0.0
    S = 1.0
    D = 1.0
    b_IT_used = 1.0
    lam_used = lam
    br_effective = branching_ratio

    flags = {
        "is_extrapolated_efficiency": False,
        "is_short_lived_background": False,
        "has_metastable_ingrowth_risk": False,
        "b_IT_is_default": False,
    }

    # ── Efficiency extrapolation check ──
    if eff_model is not None and hasattr(eff_model, "is_extrapolating"):
        flags["is_extrapolated_efficiency"] = eff_model.is_extrapolating(energy_keV)

    # ── NAA_CANDIDATE ──
    if isotope_class == IsotopeClass.NAA_CANDIDATE:
        if t_irr_s is None or t_d_s is None:
            raise ValueError(
                f"{isotope}: NAA_CANDIDATE requires t_irr_s and t_d_s"
            )
        S = 1.0 - math.exp(-lam * t_irr_s)
        D = math.exp(lam * t_d_s)
        lam_used = lam

    # ── BACKGROUND ──
    elif isotope_class == IsotopeClass.BACKGROUND:
        S = 1.0  # not activated
        if t_d_s is not None and half_life_s < 1e10:
            D = math.exp(lam * t_d_s)
            flags["is_short_lived_background"] = True
        else:
            D = 1.0
        lam_used = lam

    # ── METASTABLE ──
    elif isotope_class == IsotopeClass.METASTABLE:
        hl_m = half_life_metastable_s or half_life_s
        lam_m = LN2 / hl_m if hl_m > 0 else 0.0

        if t_irr_s is None:
            raise ValueError(
                f"{isotope}: METASTABLE requires t_irr_s"
            )
        S = 1.0 - math.exp(-lam_m * t_irr_s)
        D = math.exp(lam_m * t_d_s) if t_d_s is not None else 1.0
        lam_used = lam_m

        # b_IT resolution: explicit > override table > default 1.0
        if b_IT is not None:
            b_IT_used = b_IT
        elif isotope in _B_IT_OVERRIDES:
            b_IT_used = _B_IT_OVERRIDES[isotope]
        else:
            b_IT_used = 1.0
            flags["b_IT_is_default"] = True

        # Fold b_IT into effective branching ratio
        br_effective = branching_ratio * b_IT_used

        # Ingrowth risk: t_d comparable to metastable half-life
        if t_d_s is not None and t_d_s > 0.1 * hl_m:
            flags["has_metastable_ingrowth_risk"] = True

    # ── Guard against division by zero ──
    denom = efficiency * br_effective * mass_g * t_live_s * S
    if denom <= 0 or not np.isfinite(denom):
        logger.warning(
            f"{isotope} @ {energy_keV:.1f} keV: zero/invalid denominator "
            f"(eff={efficiency:.4g}, BR={br_effective:.4g}, m={mass_g:.4g}, "
            f"t={t_live_s:.1f}, S={S:.4g})"
        )
        return ActivityTrace(
            isotope=isotope,
            energy_keV=energy_keV,
            spectrum_label=spectrum_label,
            isotope_class=isotope_class,
            counts=counts,
            counts_unc=counts_unc,
            efficiency=efficiency,
            efficiency_unc=efficiency_unc,
            branching_ratio=branching_ratio,
            br_unc=br_unc,
            mass_g=mass_g,
            mass_unc_g=mass_unc_g,
            t_live_s=t_live_s,
            lambda_s=lam_used,
            S=S,
            D=D,
            b_IT=b_IT_used,
            A_sp_bq_g=np.nan,
            A_sp_unc_bq_g=np.nan,
            rel_unc=np.nan,
            **flags,
        )

    # ── Core formula ──
    A_sp = (counts * D) / denom

    # ── Uncertainty propagation (quadrature on relative uncertainties) ──
    terms = []
    if counts > 0 and np.isfinite(counts_unc):
        terms.append((counts_unc / counts) ** 2)
    if efficiency > 0 and np.isfinite(efficiency_unc):
        terms.append((efficiency_unc / efficiency) ** 2)
    if br_effective > 0 and np.isfinite(br_unc):
        terms.append((br_unc / br_effective) ** 2)
    if mass_g > 0 and np.isfinite(mass_unc_g) and mass_unc_g > 0:
        terms.append((mass_unc_g / mass_g) ** 2)

    rel_unc = math.sqrt(sum(terms)) if terms else 0.0
    A_sp_unc = A_sp * rel_unc

    return ActivityTrace(
        isotope=isotope,
        energy_keV=energy_keV,
        spectrum_label=spectrum_label,
        isotope_class=isotope_class,
        counts=counts,
        counts_unc=counts_unc,
        efficiency=efficiency,
        efficiency_unc=efficiency_unc,
        branching_ratio=branching_ratio,
        br_unc=br_unc,
        mass_g=mass_g,
        mass_unc_g=mass_unc_g,
        t_live_s=t_live_s,
        lambda_s=lam_used,
        S=S,
        D=D,
        b_IT=b_IT_used,
        A_sp_bq_g=A_sp,
        A_sp_unc_bq_g=A_sp_unc,
        rel_unc=rel_unc,
        **flags,
    )


# =====================================================================
#  Metastable ground-state ingrowth helper
# =====================================================================

def metastable_groundstate_ingrowth(
    A_m_at_EOI: float,
    t_d_s: float,
    half_life_metastable_s: float,
    half_life_groundstate_s: float,
) -> float:
    """Ground-state activity at t_d due to IT decay ingrowth.

    Use when ActivityTrace.has_metastable_ingrowth_risk is True to
    check whether ground-state gamma lines are contaminated by
    metastable feeding.

    Parameters
    ----------
    A_m_at_EOI : float
        Metastable activity at end of irradiation (Bq or Bq/g).
    t_d_s : float
        Decay time from EOI to count start (seconds).
    half_life_metastable_s : float
        Metastable half-life (seconds).
    half_life_groundstate_s : float
        Ground-state half-life (seconds).

    Returns
    -------
    float
        Ground-state activity from ingrowth at time t_d.
    """
    lam_m = LN2 / half_life_metastable_s
    lam_gs = LN2 / half_life_groundstate_s

    if abs(lam_m - lam_gs) < 1e-30:
        # Degenerate case: same half-life
        return A_m_at_EOI * lam_m * t_d_s * math.exp(-lam_m * t_d_s)

    return A_m_at_EOI * (lam_m / (lam_m - lam_gs)) * (
        math.exp(-lam_gs * t_d_s) - math.exp(-lam_m * t_d_s)
    )


# =====================================================================
#  Isotope class classifier
# =====================================================================

def classify_isotope(
    isotope: str,
    is_metastable: bool = False,
) -> IsotopeClass:
    """Classify an isotope into its IsotopeClass.

    Uses classify_bg_category() from nuclear_data_unified to determine
    if the isotope is a background species.  Metastable flag comes from
    parse_isotope() or the hypothesis DataFrame's Metastable column.

    Parameters
    ----------
    isotope : str
        Isotope name (e.g. "Na24", "K40", "Tc99m").
    is_metastable : bool
        Whether the isotope is in a metastable state.

    Returns
    -------
    IsotopeClass
    """
    if is_metastable:
        return IsotopeClass.METASTABLE

    try:
        from nuclear_data_unified import classify_bg_category
        cat = classify_bg_category(isotope)
        if cat in ("natural", "fallout", "cosmogenic"):
            return IsotopeClass.BACKGROUND
    except ImportError:
        pass

    return IsotopeClass.NAA_CANDIDATE


# =====================================================================
#  Batch computation from scored DataFrame
# =====================================================================

def compute_batch_specific_activity(
    scored_df: "pd.DataFrame",
    counts_dict: Dict[str, "np.ndarray"],
    uncs_dict: Dict[str, "np.ndarray"],
    eff_func,
    t_irr_s: float,
    t_d_s: float,
    t_live_s: float,
    mass_g: float,
    mass_unc_g: float = 0.0,
    br_rel_unc: float = 0.05,
) -> List[ActivityTrace]:
    """Compute specific activity for all rows in a scored DataFrame.

    This is the batch entry point for pipeline integration.  It
    iterates over the scored_df (output of prepare_quantification_input
    or tiered classification) and computes one ActivityTrace per row.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Must have columns: Isotope, Spectrum, PeakEnergy, PeakCounts,
        PeakUnc, BRfrac, HalfLife, Metastable (or parseable from name).
    counts_dict : dict
        {spectrum_label: counts_array} — raw peak counts per spectrum.
    uncs_dict : dict
        {spectrum_label: uncs_array} — count uncertainties per spectrum.
    eff_func : callable
        Efficiency model: eff_func(energy_keV) -> (eff, eff_error).
    t_irr_s : float
        Irradiation duration (seconds).
    t_d_s : float
        Decay time, EOI to count start (seconds).
    t_live_s : float
        Detector live time (seconds).
    mass_g : float
        Sample mass (grams).
    mass_unc_g : float
        Mass uncertainty (grams).
    br_rel_unc : float
        Default relative uncertainty on branching ratio (fraction).

    Returns
    -------
    list of ActivityTrace
    """
    import pandas as pd
    from naa_utils import parse_isotope

    traces = []

    for _, row in scored_df.iterrows():
        isotope = str(row.get("Isotope", ""))
        spec = str(row.get("Spectrum", ""))
        energy = float(row.get("PeakEnergy", 0.0) or row.get("DetE", 0.0))
        br_frac = float(row.get("BRfrac", 0.0) or 0.0)
        hl = float(row.get("HalfLife", 0.0) or 0.0)

        # Parse isotope for metastable flag
        elt, mass_num, is_meta = parse_isotope(isotope)
        if elt is None:
            continue

        # Skip if no energy or BR
        if energy <= 0 or br_frac <= 0 or hl <= 0:
            continue

        # Get counts for this peak/spectrum
        raw_counts = float(row.get("PeakCounts", 0.0) or row.get("Counts", 0.0))
        raw_unc = float(row.get("PeakUnc", 0.0) or row.get("Uncertainty", 0.0))
        if raw_counts <= 0:
            continue

        # Efficiency
        eff, eff_err = eff_func(energy)
        if eff <= 0:
            continue

        # Classify
        iso_class = classify_isotope(isotope, is_meta)

        # Metastable half-life: for metastables, hl from the row
        # is already the metastable half-life
        hl_m = hl if is_meta else None

        trace = compute_specific_activity(
            counts=raw_counts,
            counts_unc=raw_unc,
            efficiency=eff,
            efficiency_unc=eff_err,
            branching_ratio=br_frac,
            br_unc=br_frac * br_rel_unc,
            mass_g=mass_g,
            mass_unc_g=mass_unc_g,
            t_live_s=t_live_s,
            isotope_class=iso_class,
            half_life_s=hl,
            energy_keV=energy,
            isotope=isotope,
            spectrum_label=spec,
            t_irr_s=t_irr_s,
            t_d_s=t_d_s,
            half_life_metastable_s=hl_m,
            eff_model=eff_func if hasattr(eff_func, "is_extrapolating") else None,
        )
        traces.append(trace)

    return traces


def compute_pipeline_specific_activity(
    scored_df: "pd.DataFrame",
    edges_df: "pd.DataFrame",
    spectra_dict: Dict[str, object],
    eff_func,
    config: object,
    mass_g: float,
    mass_unc_g: float = 0.0,
    br_rel_unc: float = 0.05,
) -> List[ActivityTrace]:
    """Compute specific activity per gamma line using EM-deconvolved counts.

    Pipeline-aware variant that:
    - Uses ``c_assigned`` / ``u_assigned`` from the edges table (raw
      EM-deconvolved counts per line, before efficiency correction).
    - Extracts per-spectrum timing from ``spectra_dict`` and ``config``
      using the EOI → count-start convention (not midpoint → midpoint).
    - Produces one ActivityTrace per edge (isotope × energy × spectrum).

    Parameters
    ----------
    scored_df : pd.DataFrame
        Confident hypotheses (output of ``prepare_quantification_input``).
        Must have: Isotope, Spectrum, HalfLife, RowID.
    edges_df : pd.DataFrame
        Edge table from EM solver with columns: RowID, Spectrum, DetE,
        BRfrac, Livetime, c_assigned, u_assigned.
    spectra_dict : dict
        {label: Spectrum} with ``.start_time`` (datetime) and
        ``.livetime`` (float seconds).
    eff_func : callable
        Efficiency model: ``eff_func(energy_keV) -> (eff, eff_error)``.
    config : NAAConfig
        Must have ``irr_start``, ``irr_stop`` (datetime or ISO string).
    mass_g : float
        Sample mass (grams).
    mass_unc_g : float
        Mass uncertainty (grams).
    br_rel_unc : float
        Default relative uncertainty on branching ratio.

    Returns
    -------
    list of ActivityTrace
        One trace per (isotope, energy, spectrum) edge.
    """
    import pandas as pd
    from datetime import datetime, timedelta

    try:
        from naa_utils import parse_isotope, parse_time
    except ImportError:
        logger.warning("naa_utils not available, skipping pipeline SA")
        return []

    # ── Extract irradiation timing ──
    irr_start = parse_time(getattr(config, "irr_start", None))
    irr_stop = parse_time(getattr(config, "irr_stop", None))
    if irr_start is None or irr_stop is None:
        logger.warning("irr_start/irr_stop not set on config, cannot compute SA")
        return []
    t_irr_s = (irr_stop - irr_start).total_seconds()

    # ── Per-spectrum decay time (EOI → count start) ──
    spec_timing: Dict[str, Tuple[float, float]] = {}  # {label: (t_d_s, t_live_s)}
    for label, spec in spectra_dict.items():
        s_start = None
        raw_start = getattr(spec, "start_time", None)
        if raw_start is not None:
            s_start = parse_time(raw_start)
        lt = float(getattr(spec, "livetime", 0.0) or 0.0)
        if s_start is not None and lt > 0:
            t_d = (s_start - irr_stop).total_seconds()
            spec_timing[label] = (max(t_d, 0.0), lt)

    if not spec_timing:
        logger.warning("No spectrum timing extracted, cannot compute SA")
        return []

    # ── Filter edges to confident hypotheses ──
    if "RowID" not in scored_df.columns or "RowID" not in edges_df.columns:
        logger.warning("RowID column missing, cannot join scored_df to edges_df")
        return []

    valid_rows = set(scored_df["RowID"].astype(int).unique())

    # Build hypothesis lookup: RowID → (isotope, half_life, spectrum)
    hyp_lookup: Dict[int, dict] = {}
    for _, row in scored_df.iterrows():
        rid = int(row["RowID"])
        hyp_lookup[rid] = {
            "isotope": str(row.get("Isotope", "")),
            "half_life": float(row.get("HalfLife", 0.0) or 0.0),
            "spectrum": str(row.get("Spectrum", "")),
        }

    # ── Iterate over edges ──
    traces = []
    required_cols = {"RowID", "DetE", "BRfrac", "c_assigned", "u_assigned"}
    if not required_cols.issubset(edges_df.columns):
        missing = required_cols - set(edges_df.columns)
        logger.warning(f"Edges missing columns {missing}, skipping SA")
        return []

    for _, edge in edges_df.iterrows():
        rid = int(edge["RowID"])
        if rid not in valid_rows:
            continue

        hyp = hyp_lookup.get(rid)
        if hyp is None:
            continue

        isotope = hyp["isotope"]
        hl = hyp["half_life"]
        spec_label = str(edge.get("Spectrum", hyp["spectrum"]))

        energy = float(edge.get("DetE", 0.0))
        br_frac = float(edge.get("BRfrac", 0.0))
        counts = float(edge.get("c_assigned", 0.0))
        counts_unc = float(edge.get("u_assigned", 0.0))

        # Skip invalid edges
        if energy <= 0 or br_frac <= 0 or hl <= 0 or counts <= 0:
            continue

        # Per-spectrum timing
        timing = spec_timing.get(spec_label)
        if timing is None:
            continue
        t_d_s, t_live_s = timing

        # Efficiency — handle both callable and Efficiency object
        try:
            if hasattr(eff_func, "get_eff"):
                eff = float(eff_func.get_eff(energy))
                eff_err = float(eff_func.get_eff_error(energy)) if hasattr(eff_func, "get_eff_error") else 0.0
            elif callable(eff_func):
                eff_result = eff_func(energy)
                if isinstance(eff_result, tuple):
                    eff, eff_err = eff_result
                else:
                    eff = float(eff_result)
                    eff_err = 0.0
            else:
                continue
        except Exception:
            continue
        if not np.isfinite(eff) or eff <= 0:
            continue

        # Classify
        try:
            elt, mass_num, is_meta = parse_isotope(isotope)
        except Exception:
            continue
        if elt is None:
            continue
        iso_class = classify_isotope(isotope, is_meta)
        hl_m = hl if is_meta else None

        try:
            trace = compute_specific_activity(
                counts=counts,
                counts_unc=counts_unc,
                efficiency=eff,
                efficiency_unc=eff_err,
                branching_ratio=br_frac,
                br_unc=br_frac * br_rel_unc,
                mass_g=mass_g,
                mass_unc_g=mass_unc_g,
                t_live_s=t_live_s,
                isotope_class=iso_class,
                half_life_s=hl,
                energy_keV=energy,
                isotope=isotope,
                spectrum_label=spec_label,
                t_irr_s=t_irr_s,
                t_d_s=t_d_s,
                half_life_metastable_s=hl_m,
                eff_model=eff_func if hasattr(eff_func, "is_extrapolating") else None,
            )
            traces.append(trace)
        except Exception as exc:
            logger.debug(f"SA compute failed for {isotope} @ {energy:.1f} keV: {exc}")

    return traces


def traces_to_dataframe(traces: Sequence[ActivityTrace]) -> "pd.DataFrame":
    """Convert a list of ActivityTrace objects to a DataFrame.

    All trace fields are included so that intermediate values (S, D,
    b_IT, all flags) are visible in output.

    Parameters
    ----------
    traces : sequence of ActivityTrace

    Returns
    -------
    pd.DataFrame
        One row per trace, all fields as columns.
    """
    import pandas as pd
    from dataclasses import asdict

    if not traces:
        return pd.DataFrame()

    rows = []
    for t in traces:
        d = asdict(t)
        # Convert IsotopeClass enum to string for serialization
        d["isotope_class"] = t.isotope_class.value
        rows.append(d)

    return pd.DataFrame(rows)
