"""
Concentration calculation for isotope results.

This module converts scored isotope candidates into final concentration
estimates using the standard NAA weight fraction formula.  Concentrations
are calculated by combining measured activities, detector efficiencies,
irradiation parameters, and sample mass.

Physics (from NE104 Lab7 handout, Equation 3):

    w_element     d/s      A
    --------- = ----- × -------- × t½ × exp(Δt × ln2 / t½)
    w_sample    N₀ × I.A.  ln2       1
                                  --------------------
                                  φ × σ × ΔT_irrad

Where:
    d/s        = activity (Bq)
    A          = atomic mass number
    N₀         = 6.022 × 10²³ (Avogadro)
    I.A.       = isotopic abundance (fraction)
    t½         = half-life (seconds)
    Δt         = decay time (seconds, midpoint irradiation → midpoint measurement)
    φ          = neutron flux (n/cm²/s)
    σ          = capture cross-section (barns → ×10⁻²⁴ cm²)
    ΔT_irrad   = irradiation duration (seconds)

Features:
  - Auto-extracts measurement midpoints from spectra_dict (spectrum.start_time + livetime/2)
  - Pathway-aware: uses correct parent (NGParent or NPParent) based on winning hypothesis
  - 7-term uncertainty propagation with per-term budget reporting
  - Saturation factor for short-lived isotopes
  - Logs clear skip reasons for diagnostic transparency
"""

from typing import Any, Dict, Optional
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import math
import logging

from naa_utils import parse_isotope, normalise_isotope_name, parse_time, parse_dt, as_float
from naa_nuclear_data import get_natural_abundance, get_cross_section

logger = logging.getLogger(__name__)

# Physical constants
N_AVOGADRO = 6.022e23
LN2 = math.log(2)

# v0.9.7: Uncertainty safeguards
ACTIVITY_UNC_REL_CAP = 2.0       # C5: cap activity rel_unc at 200%
CONC_UNC_RELIABILITY_THRESHOLD = 10.0  # C6: unc > 10× conc = unreliable


def _cap_activity_uncertainty(
    activity: float,
    unc: float,
    rel_cap: float = ACTIVITY_UNC_REL_CAP,
) -> tuple:
    """
    C5: Cap activity uncertainty at rel_cap × activity.

    Returns (capped_unc, was_capped).
    """
    if activity <= 0 or not np.isfinite(activity):
        return unc, False
    rel = abs(unc / activity)
    if rel > rel_cap:
        return abs(activity * rel_cap), True
    return unc, False


def _assess_quantification_reliability(
    conc: float,
    unc: float,
    threshold: float = CONC_UNC_RELIABILITY_THRESHOLD,
) -> bool:
    """
    C6: Check if a concentration estimate is reliable.

    Returns True if unc <= threshold × conc.
    Returns False if conc is zero/negative or unc exceeds threshold.
    """
    if conc <= 0 or not np.isfinite(conc):
        return False
    return (unc / conc) <= threshold


# =====================================================================
#  Measurement-time extraction from spectra objects
# =====================================================================

def _extract_measurement_midpoints(
    spectra_dict: Dict[str, Any],
) -> Dict[str, datetime]:
    """
    Extract measurement midpoints from becquerel Spectrum objects.

    For each spectrum:  midpoint = start_time + livetime / 2

    Parameters
    ----------
    spectra_dict : dict[str, Spectrum]
        {label: spectrum_object} where each object has
        .start_time (datetime) and .livetime (float, seconds).

    Returns
    -------
    dict[str, datetime]
        {label: measurement_midpoint_datetime}
    """
    midpoints = {}
    for label, spec in spectra_dict.items():
        s_start = parse_dt(getattr(spec, "start_time", None))
        lt = float(getattr(spec, "livetime", 0.0) or 0.0)
        if s_start is not None and lt > 0:
            midpoints[label] = s_start + timedelta(seconds=lt / 2.0)
        elif s_start is not None:
            # livetime unknown — use start_time as approximation
            midpoints[label] = s_start
    return midpoints


# =====================================================================
#  Analysis Methods: Calculate Concentration
# =====================================================================

def calculate_concentrations(
    scored_df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    sample_mass_g: float,
    config: "NAAConfig",
    measurement_times: Optional[Dict[str, datetime]] = None,
    spectra_dict: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Compute concentrations of isotopes from scored candidate table.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Output of ``score_isotopes()``, must have columns:
        Isotope, Spectrum, AvgActivity, AvgActivityUncertainty,
        HalfLife, NGParent, NGParentAbun.
        May also have NGParent_XSth (pre-computed cross-section).
    nuclear_data : dict
        Loaded nuclear data (xs_lut, natural_abundance).
    sample_mass_g : float
        Mass of the irradiated sample in grams.
    config : NAAConfig
        Must have: flux_thermal, irr_start, irr_stop set.
    measurement_times : dict, optional
        {spec_label: datetime} for the midpoint of each measurement.
        Takes priority over auto-extraction from spectra_dict.
    spectra_dict : dict, optional
        {spec_label: Spectrum} with .start_time and .livetime.
        Used to auto-compute measurement midpoints when
        measurement_times is not provided.

    Returns
    -------
    pd.DataFrame
        Concentration table with columns:
        Isotope, Spectrum, Element, MassNumber,
        Concentration_ppm, ConcentrationUnc_ppm,
        WeightFraction, WeightFractionUnc,
        Activity, ActivityUnc, HalfLife,
        NGParent, NatAbundance, CrossSection_barn,
        DecayTime_s, IrradTime_s, Flux
    """

    xs_lut = nuclear_data.get("xs_lut", pd.DataFrame())
    abund_dict = nuclear_data.get("natural_abundance", {})

    # Parse irradiation times
    irr_start = parse_time(config.irr_start)
    irr_stop = parse_time(config.irr_stop)
    irr_duration = (irr_stop - irr_start).total_seconds()
    irr_midpoint = irr_start + (irr_stop - irr_start) / 2

    flux_thermal = config.flux_thermal
    if flux_thermal is None or flux_thermal <= 0:
        raise ValueError("flux_thermal must be positive")

    # ── Build measurement midpoints ──
    # Priority: explicit measurement_times > auto-extracted from spectra_dict
    meas_midpoints = {}
    if spectra_dict is not None:
        meas_midpoints = _extract_measurement_midpoints(spectra_dict)
        n_auto = len(meas_midpoints)
        if n_auto > 0:
            logger.info(
                f"Auto-extracted measurement midpoints for {n_auto} spectra: "
                + ", ".join(
                    f"{k}: {v.strftime('%Y-%m-%d %H:%M')}"
                    for k, v in sorted(meas_midpoints.items())
                )
            )
    if measurement_times:
        # Explicit times override auto-extracted
        meas_midpoints.update(measurement_times)
        logger.info(f"Using explicit measurement_times for {list(measurement_times.keys())}")

    if not meas_midpoints:
        logger.warning(
            "No measurement times available! Decay correction will be ZERO. "
            "Pass spectra_dict= or measurement_times= for proper decay correction."
        )

    # ── Uncertainty model params from config ──
    flux_rel_unc = getattr(config, "flux_rel_unc", 0.10)
    _dt_unc_cfg = getattr(config, "decay_time_unc", None)
    dt_unc = _dt_unc_cfg if _dt_unc_cfg is not None else 60.0  # 60s default (was 1000s)
    tirrad_unc = getattr(config, "irrad_time_unc", 1.0)
    xs_rel_unc = getattr(config, "xs_rel_unc", 0.05)
    abundance_rel_unc = getattr(config, "abundance_rel_unc", 0.01)
    hl_rel_unc_fallback = getattr(config, "halflife_rel_unc_fallback", 0.001)

    results = []
    skip_log = []

    for _, row in scored_df.iterrows():
        isotope = row["Isotope"]
        spec = row["Spectrum"]
        avg_act = row.get("AvgActivity", np.nan)
        avg_unc = row.get("AvgActivityUncertainty", np.nan)
        hl = row.get("HalfLife", np.nan)

        elt, mass, is_meta = parse_isotope(isotope)
        if elt is None or mass is None:
            skip_log.append((isotope, spec, "unparseable_isotope"))
            continue

        # Skip metastable isomers (no direct quantification)
        if is_meta:
            skip_log.append((isotope, spec, "metastable"))
            continue

        # Skip if no valid activity
        if not np.isfinite(avg_act) or avg_act <= 0:
            skip_log.append((isotope, spec, "no_valid_activity"))
            continue

        # ── Determine reaction pathway: (n,γ) vs (n,p) ──
        # The winning hypothesis tells us which pathway produced this isotope.
        # Using the wrong parent → wrong abundance → wrong σ → wrong concentration.
        hypothesis = str(row.get("Hypothesis", "")).strip()
        parent_type = str(row.get("ParentType", "")).strip().lower()
        is_np_pathway = hypothesis.endswith("_np") or parent_type == "n,p"

        if is_np_pathway:
            # (n,p) pathway: use NPParent, NPParentAbun, NPParent_XSth
            parent = row.get("NPParent")
            parent_abun_col = "NPParentAbun"
            parent_xs_col = "NPParent_XSth"
            reaction = "(n,p)"
            pathway_label = "n,p"
            # Fallback to NGParent if NPParent is missing
            if parent is None or (isinstance(parent, float) and np.isnan(parent)):
                parent = row.get("NGParent")
                parent_abun_col = "NGParentAbun"
                parent_xs_col = "NGParent_XSth"
                reaction = "(n,g)"
                pathway_label = "n,g (fallback from n,p)"
                logger.debug(f"{isotope}/{spec}: NPParent missing, falling back to NGParent")
        else:
            # (n,γ) pathway (default): use NGParent
            parent = row.get("NGParent")
            parent_abun_col = "NGParentAbun"
            parent_xs_col = "NGParent_XSth"
            reaction = "(n,g)"
            pathway_label = "n,g"
            # Fallback to NPParent if NGParent is missing
            if parent is None or (isinstance(parent, float) and np.isnan(parent)):
                parent = row.get("NPParent")
                parent_abun_col = "NPParentAbun"
                parent_xs_col = "NPParent_XSth"
                reaction = "(n,p)"
                pathway_label = "n,p (fallback from n,g)"
                logger.debug(f"{isotope}/{spec}: NGParent missing, falling back to NPParent")

        if parent is None or (isinstance(parent, float) and np.isnan(parent)):
            skip_log.append((isotope, spec, "no_parent"))
            continue

        # Natural abundance of the parent (fraction, not %)
        # Try pre-computed abundance from scored_df first
        nat_ab = as_float(row.get(parent_abun_col), np.nan)
        if not np.isfinite(nat_ab) or nat_ab <= 0:
            nat_ab = get_natural_abundance(parent, abund_dict)
        if np.isnan(nat_ab) or nat_ab <= 0:
            skip_log.append((isotope, spec, f"no_abundance_for_{parent}"))
            continue

        # ── Cross-section (barns) ──
        # Strategy: use pre-computed XS from filter/scorer if available,
        # otherwise fall through to LUT + live scrape.
        # For (n,p) threshold reactions, thermal XS is typically NaN —
        # fall back to fast XS with flux_fast.
        xs_barns = np.nan
        use_fast_flux = False  # track whether we ended up using fast XS

        # 1. Try pre-computed thermal XS from the scored_df row
        precomp = as_float(row.get(parent_xs_col), np.nan)
        if np.isfinite(precomp) and precomp > 0:
            xs_barns = float(precomp)

        # 2. Fall back to LUT lookup (thermal)
        if not np.isfinite(xs_barns) or xs_barns <= 0:
            xs_barns = get_cross_section(xs_lut, parent, reaction, "thermal")

        # 3. For (n,p) pathways: try fast XS if thermal is missing
        if (not np.isfinite(xs_barns) or xs_barns <= 0) and is_np_pathway:
            # Try pre-computed fast XS column (NPParent_XSfast or XSfast)
            fast_xs_col = parent_xs_col.replace("XSth", "XSfast")
            precomp_fast = as_float(row.get(fast_xs_col), np.nan)
            if not (np.isfinite(precomp_fast) and precomp_fast > 0):
                precomp_fast = as_float(row.get("XSfast"), np.nan)
            if np.isfinite(precomp_fast) and precomp_fast > 0:
                xs_barns = float(precomp_fast)
                use_fast_flux = True
            else:
                # LUT lookup (fast)
                xs_fast_lut = get_cross_section(xs_lut, parent, reaction, "fast")
                if np.isfinite(xs_fast_lut) and xs_fast_lut > 0:
                    xs_barns = float(xs_fast_lut)
                    use_fast_flux = True
            if use_fast_flux:
                logger.info(
                    f"{isotope}/{spec}: using fast XS ({xs_barns:.4g} b) "
                    f"for {reaction} pathway (thermal XS unavailable)"
                )

        if not np.isfinite(xs_barns) or xs_barns <= 0:
            skip_log.append((isotope, spec, f"no_xs_for_{parent}"))
            continue

        xs_cm2 = xs_barns * 1e-24  # convert barns → cm²

        # Select appropriate flux for this pathway
        flux = flux_thermal
        if use_fast_flux:
            _flux_fast = getattr(config, "flux_fast", None)
            if _flux_fast is not None and _flux_fast > 0:
                flux = _flux_fast
            else:
                logger.warning(
                    f"{isotope}/{spec}: fast XS found but flux_fast not set, "
                    f"using flux_thermal as approximation"
                )

        # Half-life
        if not np.isfinite(hl) or hl <= 0:
            skip_log.append((isotope, spec, "no_halflife"))
            continue

        # ── Decay time ──
        if spec in meas_midpoints:
            meas_mid = meas_midpoints[spec]
            decay_time = (meas_mid - irr_midpoint).total_seconds()
        else:
            # Last resort: no decay correction
            decay_time = 0.0
            logger.debug(
                f"No measurement time for {spec}/{isotope}, decay_time=0"
            )

        # ── NAA weight fraction formula ──
        weight_frac = _element_weight_fraction(
            activity=avg_act,
            mass_number=mass,
            iso_abundance=nat_ab,
            half_life=hl,
            flux=flux,
            xs_cm2=xs_cm2,
            irr_time=irr_duration,
            decay_time=decay_time,
            sample_mass=sample_mass_g,
        )

        # ── Half-life uncertainty ──
        # Try data-derived first (from isotope layer), else fallback
        hl_unc_abs = float(row.get("HalfLifeUnc_s", 0.0) or 0.0)
        if not np.isfinite(hl_unc_abs) or hl_unc_abs <= 0:
            hl_unc_abs = hl * hl_rel_unc_fallback  # 0.1% fallback

        # ── C5: Cap activity uncertainty at 200% relative (v0.9.7) ──
        avg_unc, _unc_capped = _cap_activity_uncertainty(avg_act, avg_unc)

        # ── Uncertainty propagation ──
        weight_frac_unc, unc_budget = _propagate_uncertainty(
            weight_frac=weight_frac,
            activity=avg_act,
            activity_unc=avg_unc,
            flux=flux,
            decay_time=decay_time,
            irr_time=irr_duration,
            half_life=hl,
            flux_rel_unc=flux_rel_unc,
            dt_unc=dt_unc,
            tirrad_unc=tirrad_unc,
            xs_rel_unc=xs_rel_unc,
            abundance_rel_unc=abundance_rel_unc,
            halflife_unc=hl_unc_abs,
            return_budget=True,
        )

        # Convert to ppm
        conc_ppm_raw = weight_frac * 1e6
        conc_unc_ppm = abs(weight_frac_unc * 1e6)  # always positive

        # Floor negative concentrations at zero (unphysical) but keep uncertainty
        if conc_ppm_raw < 0:
            logger.debug(
                f"{isotope}/{spec}: negative concentration {conc_ppm_raw:.2f} ppm "
                f"(clamped to 0, unc={conc_unc_ppm:.2f})"
            )
            conc_ppm = 0.0
        else:
            conc_ppm = conc_ppm_raw

        # Quantifiability: flag when uncertainty exceeds the measurement
        _rel_unc = (conc_unc_ppm / conc_ppm) if conc_ppm > 0 else float("inf")
        quantifiable = _rel_unc < 1.0  # <100% relative uncertainty

        # C6: Flag reliability (v0.9.7) — unc > 10× conc = unreliable
        reliable = _assess_quantification_reliability(conc_ppm, conc_unc_ppm)

        results.append({
            "Isotope": isotope,
            "Spectrum": spec,
            "Element": elt,
            "MassNumber": mass,
            "Concentration_ppm": conc_ppm,
            "ConcentrationUnc_ppm": conc_unc_ppm,
            "Quantifiable": quantifiable,
            "Reliable": reliable,
            "WeightFraction": weight_frac,
            "WeightFractionUnc": weight_frac_unc,
            "Activity_Bq": avg_act,
            "ActivityUnc_Bq": avg_unc,
            "HalfLife_s": hl,
            "HalfLifeUnc_s": hl_unc_abs,
            "Parent": parent,
            "ParentPathway": pathway_label,
            "NatAbundance": nat_ab,
            "CrossSection_barn": xs_barns,
            "Reaction": reaction,
            "DecayTime_s": decay_time,
            "IrradTime_s": irr_duration,
            "Flux_n_cm2_s": flux,
            "Confidence": row.get("Confidence", np.nan),
            "UncertaintyBudget": unc_budget,
        })

    result_df = pd.DataFrame(results)

    # ── Log skip summary ──
    if skip_log:
        from collections import Counter
        reason_counts = Counter(r for _, _, r in skip_log)
        logger.info(
            f"Quantification skipped {len(skip_log)} rows: "
            + ", ".join(f"{r}={n}" for r, n in reason_counts.most_common())
        )

    if not result_df.empty:
        # Apply concentration sanity bounds
        conc_min = getattr(config, "conc_min_ppm", 0.0)
        conc_max = getattr(config, "conc_max_ppm", 1e6)
        mask_valid = (
            (result_df["Concentration_ppm"] >= conc_min)
            & (result_df["Concentration_ppm"] <= conc_max)
        )
        n_dropped = (~mask_valid).sum()
        if n_dropped > 0:
            dropped_isos = result_df.loc[~mask_valid, ["Isotope", "Concentration_ppm"]].to_dict("records")
            logger.warning(
                f"Dropped {n_dropped} unphysical concentrations "
                f"(outside [{conc_min}, {conc_max}] ppm): "
                f"{dropped_isos[:5]}{'...' if n_dropped > 5 else ''}"
            )
        result_df = result_df[mask_valid].copy()

        result_df = result_df.sort_values(
            "Concentration_ppm", ascending=False
        ).reset_index(drop=True)

    logger.info(
        f"Quantification complete: {len(result_df)} concentration estimates"
    )

    return result_df


def aggregate_concentrations(
    conc_df: pd.DataFrame,
    outlier_log_ratio: float = 2.0,
) -> pd.DataFrame:
    """
    Aggregate concentrations across spectra for the same element.

    Uses inverse-variance weighted average when multiple spectra
    provide estimates for the same element, AFTER rejecting outlier
    spectra whose concentrations disagree by more than
    10^outlier_log_ratio with the median.

    The outlier rejection is critical because the EM deconvolution
    can sometimes assign near-zero activity to an isotope in a
    spectrum where it's genuinely present (shared-peak competition),
    producing concentrations ~10^-11 ppm alongside correct values
    of ~10^3 ppm. Without rejection, inverse-variance weighting
    lets these garbage values (with tiny uncertainties) dominate
    and pull the average to zero.

    Parameters
    ----------
    conc_df : pd.DataFrame
        Output of ``calculate_concentrations()``.
    outlier_log_ratio : float
        Maximum allowed log10 deviation from median concentration.
        Default 2.0 means spectra within 100× of median are kept.
        Spectra outside this range are flagged and excluded.

    Returns
    -------
    pd.DataFrame
        One row per element with columns:
        Element, AvgConcentration_ppm, AvgConcentrationUnc_ppm,
        NumSpectra, NumUsed, Isotopes, Spectra, AvgConfidence,
        OutlierSpectra
    """
    if conc_df.empty:
        return pd.DataFrame(columns=[
            "Element", "AvgConcentration_ppm", "AvgConcentrationUnc_ppm",
            "NumSpectra", "NumUsed", "Isotopes", "Spectra", "AvgConfidence",
            "OutlierSpectra",
        ])

    rows = []
    for elt, grp in conc_df.groupby("Element"):
        concs = grp["Concentration_ppm"].values
        uncs = grp["ConcentrationUnc_ppm"].values

        valid = np.isfinite(concs) & np.isfinite(uncs) & (uncs > 0) & (concs > 0)
        n_total = valid.sum()

        if n_total == 0:
            avg_c, avg_u = np.nan, np.nan
            n_used = 0
            outlier_specs = []
        elif n_total == 1:
            avg_c = float(concs[valid][0])
            avg_u = float(uncs[valid][0])
            n_used = 1
            outlier_specs = []
        else:
            # ── Outlier rejection: remove spectra whose concentration ──
            # ── is more than 10^ratio BELOW the maximum.              ──
            #
            # In NAA, the spectrum giving the HIGHEST concentration for
            # an element is almost always the correct one — the element
            # is genuinely present and well-measured.  Lower values
            # typically arise from EM deconvolution failure (assigning
            # near-zero counts to a real isotope because of shared-peak
            # competition).  So we reference from the MAX, not median.
            log_concs = np.log10(concs[valid])
            max_log = np.max(log_concs)

            # Keep values within outlier_log_ratio of the max (in log space)
            inlier_mask_local = (max_log - log_concs) <= outlier_log_ratio
            inlier_mask = valid.copy()
            inlier_idx = np.where(valid)[0]
            for j, idx in enumerate(inlier_idx):
                if not inlier_mask_local[j]:
                    inlier_mask[idx] = False

            n_outliers = n_total - inlier_mask.sum()
            n_used = int(inlier_mask.sum())

            # Collect outlier spectrum names for diagnostics
            outlier_specs = []
            if n_outliers > 0 and "Spectrum" in grp.columns:
                outlier_rows = grp.iloc[~inlier_mask & valid]
                if hasattr(outlier_rows, 'iterrows'):
                    for _, orow in grp[~inlier_mask & valid].iterrows():
                        outlier_specs.append(
                            f"{orow.get('Spectrum','?')}:"
                            f"{orow.get('Isotope','?')}="
                            f"{orow.get('Concentration_ppm', 0):.2e}"
                        )
                logger.info(
                    f"  {elt}: rejected {n_outliers} outlier spectra "
                    f"(>{10**outlier_log_ratio:.0f}× from median): "
                    f"{outlier_specs}"
                )

            if n_used == 0:
                # All were outliers relative to each other — fall back to median
                avg_c = float(np.median(concs[valid]))
                avg_u = float(np.median(uncs[valid]))
                n_used = n_total
                outlier_specs = ["(all outliers, used median)"]
            elif n_used == 1:
                avg_c = float(concs[inlier_mask][0])
                avg_u = float(uncs[inlier_mask][0])
            else:
                # Inverse-variance weighted average on inliers only
                w = 1.0 / np.square(uncs[inlier_mask])
                avg_c = float(np.sum(w * concs[inlier_mask]) / np.sum(w))
                avg_u = float(np.sqrt(1.0 / np.sum(w)))

        rows.append({
            "Element": elt,
            "AvgConcentration_ppm": avg_c,
            "AvgConcentrationUnc_ppm": avg_u,
            "NumSpectra": grp["Spectrum"].nunique(),
            "NumUsed": n_used,
            "Isotopes": sorted(grp["Isotope"].unique().tolist()),
            "Spectra": sorted(grp["Spectrum"].unique().tolist()),
            "AvgConfidence": grp["Confidence"].mean() if "Confidence" in grp.columns else np.nan,
            "OutlierSpectra": outlier_specs,
        })

    result = pd.DataFrame(rows)
    return result.sort_values(
        "AvgConcentration_ppm", ascending=False
    ).reset_index(drop=True)


# =====================================================================
#  INTERNAL PHYSICS
# =====================================================================

def _element_weight_fraction(
    activity: float,
    mass_number: int,
    iso_abundance: float,
    half_life: float,
    flux: float,
    xs_cm2: float,
    irr_time: float,
    decay_time: float,
    sample_mass: float,
) -> float:
    """
    Calculate element weight fraction using the NAA formula.

    w_element / w_sample =
        (d/s) × (A / N₀) × (t½ / ln2) ×
        exp(Δt × ln2 / t½) / (φ × σ × ΔT_irrad × I.A.)

    Returns weight fraction (dimensionless, e.g. 1e-6 = 1 ppm).
    """
    if any(
        v <= 0 for v in [
            activity, mass_number, iso_abundance, half_life,
            flux, xs_cm2, irr_time, sample_mass,
        ]
    ):
        return np.nan

    # Decay correction factor
    decay_factor = math.exp(decay_time * LN2 / half_life)

    # Saturation factor: fraction of equilibrium activity reached
    # during irradiation.  (1 - exp(-λ·T_irr)) is exact; the old
    # approximation λ·T_irr overestimates concentration for short-
    # lived isotopes (t½ ≲ T_irr) by up to an order of magnitude.
    lam = LN2 / half_life
    saturation = 1.0 - math.exp(-lam * irr_time)
    if saturation <= 0:
        return np.nan
    if saturation < 0.01:
        logger.warning(
            f"Saturation={saturation:.4e} (<1%%) for A={mass_number}, "
            f"t½={half_life:.1f}s, T_irr={irr_time:.1f}s — "
            f"concentration unreliable"
        )
        return np.nan

    # NAA formula  (saturation replaces the old raw irr_time × LN2/t½)
    numerator = activity * mass_number * decay_factor
    denominator = (
        N_AVOGADRO * iso_abundance
        * flux * xs_cm2 * saturation
        * sample_mass
    )

    return numerator / denominator


def _propagate_uncertainty(
    weight_frac: float,
    activity: float,
    activity_unc: float,
    flux: float,
    decay_time: float,
    irr_time: float,
    half_life: float,
    flux_rel_unc: float = 0.10,
    dt_unc: float = 60.0,
    tirrad_unc: float = 1.0,
    xs_rel_unc: float = 0.05,
    abundance_rel_unc: float = 0.01,
    halflife_unc: float = 0.0,
    return_budget: bool = False,
) -> "float | tuple[float, dict]":
    """
    Propagate uncertainties to weight fraction via partial derivatives.

    Seven sources of uncertainty (quadrature sum):

      1. Activity measurement (counting + efficiency + EM partition)
      2. Neutron flux (relative, typically ~10%)
      3. Cross-section (relative, typically ~5%)
      4. Isotopic abundance (relative, typically ~1%)
      5. Half-life (absolute seconds — affects decay factor + saturation)
      6. Decay time (absolute seconds — only when decay_time > 0)
      7. Irradiation time (absolute seconds — via saturation factor)

    Parameters
    ----------
    weight_frac : float
        Computed weight fraction (the concentration value).
    activity, activity_unc : float
        Measured activity and its uncertainty (Bq).
    flux : float
        Neutron flux (n/cm²/s).
    decay_time : float
        Seconds from irradiation end to measurement midpoint.
    irr_time : float
        Irradiation duration (seconds).
    half_life : float
        Half-life (seconds).
    flux_rel_unc : float
        Relative flux uncertainty (default 0.10 = 10%).
    dt_unc : float
        Absolute decay-time uncertainty (seconds).
    tirrad_unc : float
        Absolute irradiation-time uncertainty (seconds).
    xs_rel_unc : float
        Relative cross-section uncertainty (default 0.05 = 5%).
    abundance_rel_unc : float
        Relative isotopic-abundance uncertainty (default 0.01 = 1%).
    halflife_unc : float
        Absolute half-life uncertainty (seconds, 0 = skip).
    return_budget : bool
        If True, return (total_unc, budget_dict) with per-term
        relative contributions.

    Returns
    -------
    float or (float, dict)
        Total uncertainty, and optionally the per-term budget.
    """
    if not np.isfinite(weight_frac) or weight_frac <= 0:
        if return_budget:
            return np.nan, {}
        return np.nan

    # Fix 1A: never zero out activity uncertainty — use 50% fallback
    if not np.isfinite(activity_unc) or activity_unc <= 0:
        activity_unc = abs(activity) * 0.50 if activity > 0 else 0.0
        logger.debug("Activity unc invalid, using 50%% fallback: %.4g",
                      activity_unc)

    wf = weight_frac
    lam = LN2 / half_life if half_life > 0 else 0.0
    sat = 1.0 - math.exp(-lam * irr_time) if (lam > 0 and irr_time > 0) else 1.0

    # Term 1: Activity (counting + efficiency + EM partition)
    term_act = (wf / activity * activity_unc) ** 2 if activity > 0 else 0.0

    # Term 2: Flux  (∂wf/∂φ = -wf/φ → relative form: wf × flux_rel_unc)
    term_flux = (wf * flux_rel_unc) ** 2

    # Term 3: Cross-section  (∂wf/∂σ = -wf/σ → relative)
    term_xs = (wf * xs_rel_unc) ** 2

    # Term 4: Isotopic abundance  (∂wf/∂θ = -wf/θ → relative)
    term_abun = (wf * abundance_rel_unc) ** 2

    # Term 5: Half-life (affects decay factor AND saturation)
    #   decay_factor = exp(λ·Td) where λ = ln2/hl
    #   ∂(decay_factor)/∂hl = -Td·ln2/hl² · decay_factor
    #   saturation S = 1-exp(-λ·Ti)
    #   ∂(1/S)/∂hl = -λ·Ti·exp(-λ·Ti) / (hl·S²) ... simplifies via chain
    #   Combined: ∂wf/∂hl = wf × [Td·ln2/hl² - λ·Ti·exp(-λ·Ti)/(hl·S)]
    if half_life > 0 and halflife_unc > 0:
        d_decay = (decay_time * LN2 / (half_life ** 2)
                   if decay_time > 0 else 0.0)
        d_sat = ((lam * irr_time * math.exp(-lam * irr_time)
                  / (half_life * sat))
                 if (sat > 0 and lam > 0 and irr_time > 0) else 0.0)
        term_hl = (wf * abs(d_decay - d_sat) * halflife_unc) ** 2
    else:
        term_hl = 0.0

    # Term 6: Decay time  (∂wf/∂Td = wf × λ)
    # Fix 1B: only contribute when decay correction is actually applied
    if decay_time > 0 and half_life > 0:
        term_dt = (wf * lam * dt_unc) ** 2
    else:
        term_dt = 0.0

    # Term 7: Irradiation time  (∂wf/∂Ti = wf × λ·exp(-λTi)/S)
    if sat > 0 and lam > 0:
        term_tirrad = (wf * lam * math.exp(-lam * irr_time)
                       / sat * tirrad_unc) ** 2
    else:
        term_tirrad = 0.0

    total_var = (term_act + term_flux + term_xs + term_abun
                 + term_hl + term_dt + term_tirrad)
    total_unc = math.sqrt(total_var) if total_var > 0 else 0.0

    if return_budget:
        budget = {}
        if wf > 0:
            budget = {
                "activity": math.sqrt(term_act) / wf,
                "flux": math.sqrt(term_flux) / wf,
                "cross_section": math.sqrt(term_xs) / wf,
                "abundance": math.sqrt(term_abun) / wf,
                "half_life": math.sqrt(term_hl) / wf,
                "decay_time": math.sqrt(term_dt) / wf,
                "irrad_time": math.sqrt(term_tirrad) / wf,
            }
        return total_unc, budget

    return total_unc

# =====================================================================
#  Pre-quantification pipeline: HL gate + pathway filter
# =====================================================================

def _consolidate_ambiguous_pathways(
    df: pd.DataFrame,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Merge activity from loser pathways into the winner for ambiguous groups.

    For each (Spectrum, Isotope) group where PathwayAmbiguous=True:
      - Winner = row with DominantPathway=True
      - Loser(s) = rows with DominantPathway=False
      - Winner.AvgActivity += sum(Loser.AvgActivity)
      - Winner.AvgActivityUncertainty = sqrt(winner² + sum(loser²))

    This restores 100% of peak counts to the winning pathway, preventing
    activity starvation and uncertainty explosion from 50/50 count splitting.

    Parameters
    ----------
    df : pd.DataFrame
        Must have: Isotope, Spectrum, DominantPathway, PathwayAmbiguous.
    verbose : bool
        Print consolidation summary.

    Returns
    -------
    pd.DataFrame
        Same DataFrame with winner rows' activity columns updated.
    """
    if not all(c in df.columns for c in
               ["Isotope", "Spectrum", "DominantPathway", "PathwayAmbiguous"]):
        return df

    df = df.copy()

    # Detect activity column names (solver uses both variants)
    act_col = "AvgActivity"
    unc_col = "AvgActivityUncertainty"
    if act_col not in df.columns and "AvgActivity_iterative" in df.columns:
        act_col = "AvgActivity_iterative"
    if unc_col not in df.columns and "AvgActivityUnc_iterative" in df.columns:
        unc_col = "AvgActivityUnc_iterative"

    if act_col not in df.columns:
        return df

    n_consolidated = 0
    ambig = df[df["PathwayAmbiguous"] == True]

    for (spec, iso), grp in ambig.groupby(["Spectrum", "Isotope"]):
        winners = grp[grp["DominantPathway"] == True]
        losers = grp[grp["DominantPathway"] == False]
        if winners.empty or losers.empty:
            continue

        winner_idx = winners.index[0]
        loser_act_sum = losers[act_col].sum()

        # Merge activity
        df.loc[winner_idx, act_col] += loser_act_sum

        # Merge uncertainty in quadrature
        if unc_col in df.columns:
            winner_unc = float(df.loc[winner_idx, unc_col] or 0.0)
            loser_unc_sq = (losers[unc_col].fillna(0.0) ** 2).sum()
            df.loc[winner_idx, unc_col] = np.sqrt(winner_unc ** 2 + loser_unc_sq)

        n_consolidated += 1

    if verbose and n_consolidated > 0:
        print(f"  Pathway consolidation: merged activity for "
              f"{n_consolidated} ambiguous isotope-spectrum groups")

    return df


# =====================================================================
#  Secular equilibrium detection & activity linkage (v0.9.7)
# =====================================================================

# Known parent-daughter pairs where secular equilibrium is common in NAA.
# Format: (parent, daughter, daughter_half_life_s, n_halflives_for_eq)
_SECULAR_EQ_PAIRS = [
    ("Mo99", "Tc99m", 6.0058 * 3600.0, 6),  # Tc99m t½=6h, eq after ~36h
]


def _detect_secular_equilibrium(
    isotopes,
    decay_time_s: float,
) -> list:
    """
    Detect which parent-daughter pairs are in secular equilibrium.

    Returns list of (parent, daughter) tuples where:
    - Both parent and daughter are in the isotope list
    - decay_time_s > n_halflives × daughter_half_life

    Parameters
    ----------
    isotopes : list[str]
        Detected isotope names.
    decay_time_s : float
        Time from irradiation end to counting start (seconds).

    Returns
    -------
    list of (parent, daughter) tuples
    """
    iso_set = set(isotopes)
    pairs = []
    for parent, daughter, hl_daughter, n_hl in _SECULAR_EQ_PAIRS:
        if parent in iso_set and daughter in iso_set:
            if decay_time_s > n_hl * hl_daughter:
                pairs.append((parent, daughter))
    return pairs


def flag_secular_equilibrium(
    df: pd.DataFrame,
    decay_time_s: float,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Flag and adjust activities for secular-equilibrium daughter isotopes.

    When a parent-daughter pair is in secular equilibrium (e.g. Mo99 → Tc99m
    after ~36 hours), the daughter's activity equals the parent's activity.
    The pipeline's independent estimate of daughter activity is typically
    overestimated because it doesn't account for the feeding relationship.

    This function:
    1. Flags daughter rows with SecularEqDaughter=True
    2. Sets daughter activity = parent activity (per spectrum)
    3. Preserves original activity in OriginalActivity column

    Parameters
    ----------
    df : pd.DataFrame
        Must have: Isotope, Spectrum, AvgActivity columns.
    decay_time_s : float
        Time from irradiation end to counting start (seconds).
    verbose : bool
        Print diagnostic.

    Returns
    -------
    pd.DataFrame
        Copy of df with SecularEqDaughter flag and adjusted activities.
    """
    df = df.copy()
    df["SecularEqDaughter"] = False

    isotopes = df["Isotope"].unique().tolist()
    eq_pairs = _detect_secular_equilibrium(isotopes, decay_time_s)

    if not eq_pairs:
        return df

    for parent, daughter in eq_pairs:
        for spec in df["Spectrum"].unique():
            parent_mask = (df["Isotope"] == parent) & (df["Spectrum"] == spec)
            daughter_mask = (df["Isotope"] == daughter) & (df["Spectrum"] == spec)

            parent_rows = df[parent_mask]
            daughter_rows = df[daughter_mask]

            if parent_rows.empty or daughter_rows.empty:
                continue

            parent_activity = parent_rows["AvgActivity"].iloc[0]
            parent_unc = parent_rows.get("AvgActivityUncertainty",
                                         pd.Series([0.0])).iloc[0]

            # Save original and link to parent
            df.loc[daughter_mask, "SecularEqDaughter"] = True
            if "OriginalActivity" not in df.columns:
                df["OriginalActivity"] = df["AvgActivity"].copy()
            df.loc[daughter_mask, "OriginalActivity"] = df.loc[
                daughter_mask, "AvgActivity"
            ]
            df.loc[daughter_mask, "AvgActivity"] = parent_activity
            if "AvgActivityUncertainty" in df.columns:
                df.loc[daughter_mask, "AvgActivityUncertainty"] = parent_unc

        if verbose:
            orig = daughter_rows["AvgActivity"].iloc[0] if not daughter_rows.empty else 0
            print(f"  Secular equilibrium: {daughter} activity linked to "
                  f"{parent} ({orig:.1f} → {parent_activity:.1f} Bq)")

    return df


def prepare_quantification_input(
    confident_df: pd.DataFrame,
    config: "NAAConfig",
    spectra_dict: dict = None,
    max_halflives: float = 10.0,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Prepare scored confident hypotheses for concentration calculation.

    Steps:
      0. Consolidate ambiguous pathway activity into the winner
      0b. Secular equilibrium linkage (v0.9.7): link daughter activities
          to parent when in secular equilibrium (e.g. Tc99m → Mo99)
      1. Filter to dominant pathways only (remove secondary ng/np)
      2. Map solver column names to quantification column names
      3. Half-life gate: drop spectrum-isotope pairs where the decay
         correction would be unreasonable (n_hl > max_halflives)

    Parameters
    ----------
    confident_df : pd.DataFrame
        Tier 1+2 hypotheses from tiered classification.
        Must have: Isotope, Spectrum, HalfLife.
    config : NAAConfig
        With irr_start, irr_stop set.
    spectra_dict : dict, optional
        {spec_label: Spectrum} for measurement midpoint extraction.
    max_halflives : float
        Maximum number of half-lives of decay before rejection.
    verbose : bool
        Print diagnostic summary.

    Returns
    -------
    pd.DataFrame
        Filtered and column-mapped DataFrame ready for
        calculate_concentrations().
    """
    df = confident_df.copy()

    # ── 0. Consolidate ambiguous pathway activity into the winner ──
    df = _consolidate_ambiguous_pathways(df, verbose=verbose)

    # ── 0b. Secular equilibrium linkage (v0.9.7) ──
    irr_stop_dt = parse_time(config.irr_stop)
    if irr_stop_dt and spectra_dict:
        # Use earliest measurement start as proxy for decay time
        mids = _extract_measurement_midpoints(spectra_dict)
        if mids:
            earliest_meas = min(mids.values())
            decay_time_s = (earliest_meas - irr_stop_dt).total_seconds()
            if decay_time_s > 0:
                df = flag_secular_equilibrium(df, decay_time_s, verbose=verbose)

    # ── 1. Pathway filter ──
    if "DominantPathway" in df.columns:
        n_before = len(df)
        df = df[df["DominantPathway"]].copy()
        n_suppressed = n_before - len(df)
        if verbose and n_suppressed > 0:
            print(f"  Pathway filter: {n_before} → {len(df)} "
                  f"({n_suppressed} secondary pathways removed)")

    # ── 2. Column mapping (solver → quantification) ──
    col_map = {
        "AvgActivity_iterative": "AvgActivity",
        "AvgActivityUnc_iterative": "AvgActivityUncertainty",
    }
    for old_name, new_name in col_map.items():
        if old_name in df.columns and new_name not in df.columns:
            df[new_name] = df[old_name]

    # ── 3. Half-life gate ──
    irr_start = parse_time(config.irr_start)
    irr_stop = parse_time(config.irr_stop)
    irr_mid = irr_start + (irr_stop - irr_start) / 2

    meas_mids = {}
    if spectra_dict is not None:
        meas_mids = _extract_measurement_midpoints(spectra_dict)

    n_before_gate = len(df)
    keep_mask = []
    gate_log = []

    for idx, row in df.iterrows():
        iso = row.get("Isotope", "")
        spec = row.get("Spectrum", "")
        hl = float(row.get("HalfLife", 0))

        if hl <= 0 or not np.isfinite(hl):
            keep_mask.append(True)
            continue

        if spec not in meas_mids:
            keep_mask.append(True)
            continue

        t_decay = (meas_mids[spec] - irr_mid).total_seconds()
        n_hl = t_decay / hl

        if n_hl > max_halflives:
            keep_mask.append(False)
            correction = math.exp(t_decay * LN2 / hl)
            gate_log.append({
                "Isotope": iso, "Spectrum": spec,
                "n_halflives": round(n_hl, 1),
                "correction": f"{correction:.0e}",
            })
        else:
            keep_mask.append(True)

    df = df[keep_mask].copy()
    n_gated = n_before_gate - len(df)

    if verbose:
        print(f"  HL gate (max {max_halflives}): "
              f"{n_before_gate} → {len(df)} ({n_gated} removed)")
        if gate_log:
            for g in gate_log[:10]:
                print(f"    {g['Isotope']:12s} {g['Spectrum']:8s} "
                      f"n_hl={g['n_halflives']}  correction={g['correction']}")

    return df
