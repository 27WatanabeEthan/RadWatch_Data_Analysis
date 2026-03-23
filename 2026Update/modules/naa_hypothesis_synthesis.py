"""
Hypothesis synthesis from ActivityTrace objects.

Consumes the per-line ActivityTrace list produced by
``compute_pipeline_specific_activity()`` and runs cross-isotope
diagnostic checks that are impossible from single-line data alone.

Three diagnostic axes:

1. **Intra-isotope line consistency**
   Same isotope, same spectrum, multiple gamma lines → A_sp should agree.
   Disagreement flags peak interference, wrong BR, or misassigned line.

2. **Cross-spectrum consistency**
   Same isotope across spectra → EOI activity (A_sp × S) should match
   after decay correction.  Disagreement flags timing errors or
   half-life mismatch.

3. **Edge-case surfacing**
   Collects and reports all ActivityTrace flags (extrapolated efficiency,
   short-lived background, metastable ingrowth risk, default b_IT).

No isotope-pair ratio diagnostics yet — those require element-level
grouping and will be added when quantification switches to the
specific-activity path.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# =====================================================================
#  Data structures
# =====================================================================


@dataclass
class LineConsistency:
    """Result of intra-isotope line consistency check for one (isotope, spectrum)."""

    isotope: str
    spectrum: str
    n_lines: int
    energies: List[float]
    a_sp_values: List[float]
    a_sp_uncs: List[float]
    weighted_mean: float
    weighted_unc: float
    chi2_red: float  # reduced chi-squared (should be ~1 if consistent)
    is_consistent: bool  # chi2_red < threshold

    def summary(self) -> str:
        tag = "OK" if self.is_consistent else "INCONSISTENT"
        return (
            f"{self.isotope} [{self.spectrum}] {self.n_lines} lines: "
            f"A_sp={self.weighted_mean:.3e} +/- {self.weighted_unc:.3e} Bq/g, "
            f"chi2/dof={self.chi2_red:.2f} [{tag}]"
        )


@dataclass
class SpectrumConsistency:
    """Result of cross-spectrum consistency check for one isotope."""

    isotope: str
    n_spectra: int
    spectra: List[str]
    eoi_activities: List[float]  # A_sp * S per spectrum
    eoi_uncs: List[float]
    weighted_mean_eoi: float
    weighted_unc_eoi: float
    chi2_red: float
    is_consistent: bool
    max_ratio: float  # max/min EOI activity ratio

    def summary(self) -> str:
        tag = "OK" if self.is_consistent else "INCONSISTENT"
        return (
            f"{self.isotope} across {self.n_spectra} spectra: "
            f"EOI={self.weighted_mean_eoi:.3e} +/- {self.weighted_unc_eoi:.3e} Bq/g, "
            f"chi2/dof={self.chi2_red:.2f}, max_ratio={self.max_ratio:.2f} [{tag}]"
        )


@dataclass
class EdgeCaseReport:
    """Collection of flagged ActivityTrace objects."""

    extrapolated_efficiency: List[dict] = field(default_factory=list)
    short_lived_background: List[dict] = field(default_factory=list)
    metastable_ingrowth_risk: List[dict] = field(default_factory=list)
    b_IT_default: List[dict] = field(default_factory=list)

    @property
    def total_flags(self) -> int:
        return (
            len(self.extrapolated_efficiency)
            + len(self.short_lived_background)
            + len(self.metastable_ingrowth_risk)
            + len(self.b_IT_default)
        )

    def summary(self) -> str:
        parts = []
        if self.extrapolated_efficiency:
            parts.append(f"extrapolated_eff={len(self.extrapolated_efficiency)}")
        if self.short_lived_background:
            parts.append(f"short_lived_bg={len(self.short_lived_background)}")
        if self.metastable_ingrowth_risk:
            parts.append(f"meta_ingrowth={len(self.metastable_ingrowth_risk)}")
        if self.b_IT_default:
            parts.append(f"b_IT_default={len(self.b_IT_default)}")
        if not parts:
            return "No edge-case flags"
        return f"Edge cases: {', '.join(parts)}"


@dataclass
class SynthesisResult:
    """Full hypothesis synthesis output."""

    line_checks: List[LineConsistency]
    spectrum_checks: List[SpectrumConsistency]
    edge_cases: EdgeCaseReport
    hypothesis_strings: List[str]  # human-readable diagnostic summary
    n_traces: int
    n_isotopes: int

    @property
    def n_inconsistent_lines(self) -> int:
        return sum(1 for lc in self.line_checks if not lc.is_consistent)

    @property
    def n_inconsistent_spectra(self) -> int:
        return sum(1 for sc in self.spectrum_checks if not sc.is_consistent)


# =====================================================================
#  Core analysis functions
# =====================================================================


def _weighted_mean_chi2(
    values: Sequence[float], uncs: Sequence[float]
) -> Tuple[float, float, float]:
    """Inverse-variance weighted mean with reduced chi-squared.

    Returns (mean, unc, chi2_red).  If only one value, chi2_red = 0.
    If any uncertainty is zero, falls back to unweighted mean.
    """
    vals = np.asarray(values, dtype=float)
    sigmas = np.asarray(uncs, dtype=float)
    n = len(vals)

    if n == 0:
        return np.nan, np.nan, np.nan
    if n == 1:
        return float(vals[0]), float(sigmas[0]), 0.0

    # Guard against zero uncertainties
    if np.any(sigmas <= 0):
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        chi2_red = float(np.var(vals) / (mean**2 + 1e-30)) if mean != 0 else 0.0
        return mean, std, chi2_red

    w = 1.0 / sigmas**2
    w_sum = np.sum(w)
    mean = float(np.sum(w * vals) / w_sum)
    unc = float(np.sqrt(1.0 / w_sum))
    dof = n - 1
    chi2 = float(np.sum(w * (vals - mean) ** 2))
    chi2_red = chi2 / dof if dof > 0 else 0.0
    return mean, unc, chi2_red


def check_line_consistency(
    traces: Sequence, chi2_threshold: float = 3.0
) -> List[LineConsistency]:
    """Check intra-isotope line consistency within each spectrum.

    Groups traces by (isotope, spectrum).  For groups with 2+ lines,
    computes reduced chi-squared of A_sp values.  Chi2/dof > threshold
    indicates the gamma lines are giving inconsistent specific activities.

    Parameters
    ----------
    traces : sequence of ActivityTrace
    chi2_threshold : float
        Reduced chi-squared above which lines are flagged inconsistent.

    Returns
    -------
    list of LineConsistency
        One entry per (isotope, spectrum) group with 2+ lines.
    """
    from collections import defaultdict

    groups: Dict[Tuple[str, str], list] = defaultdict(list)
    for t in traces:
        groups[(t.isotope, t.spectrum_label)].append(t)

    results = []
    for (iso, spec), group in sorted(groups.items()):
        if len(group) < 2:
            continue

        energies = [t.energy_keV for t in group]
        a_sp = [t.A_sp_bq_g for t in group]
        a_sp_unc = [t.A_sp_unc_bq_g for t in group]

        mean, unc, chi2_red = _weighted_mean_chi2(a_sp, a_sp_unc)

        results.append(
            LineConsistency(
                isotope=iso,
                spectrum=spec,
                n_lines=len(group),
                energies=energies,
                a_sp_values=a_sp,
                a_sp_uncs=a_sp_unc,
                weighted_mean=mean,
                weighted_unc=unc,
                chi2_red=chi2_red,
                is_consistent=chi2_red <= chi2_threshold,
            )
        )

    return results


def check_spectrum_consistency(
    traces: Sequence, chi2_threshold: float = 5.0
) -> List[SpectrumConsistency]:
    """Check cross-spectrum consistency for each isotope.

    For each isotope seen in 2+ spectra, computes EOI activity
    (A_sp * S = A_EOI/m) per spectrum and checks consistency.
    EOI activity should be identical across spectra (same sample,
    same irradiation) — differences indicate timing or half-life
    problems.

    Parameters
    ----------
    traces : sequence of ActivityTrace
    chi2_threshold : float
        Reduced chi-squared above which spectra are flagged inconsistent.

    Returns
    -------
    list of SpectrumConsistency
        One entry per isotope with 2+ spectra.
    """
    from collections import defaultdict

    # First get best (highest-count) trace per (isotope, spectrum)
    best: Dict[Tuple[str, str], object] = {}
    for t in traces:
        key = (t.isotope, t.spectrum_label)
        if key not in best or t.counts > best[key].counts:
            best[key] = t

    # Group by isotope
    iso_groups: Dict[str, List[object]] = defaultdict(list)
    for (iso, _), t in best.items():
        iso_groups[iso].append(t)

    results = []
    for iso, group in sorted(iso_groups.items()):
        if len(group) < 2:
            continue

        spectra = [t.spectrum_label for t in group]
        # EOI activity = A_sp * S
        eoi = [t.A_sp_bq_g * t.S for t in group]
        # Propagate uncertainty: sigma_eoi = sigma_A_sp * S
        eoi_unc = [t.A_sp_unc_bq_g * t.S for t in group]

        mean, unc, chi2_red = _weighted_mean_chi2(eoi, eoi_unc)

        eoi_arr = np.array(eoi)
        max_ratio = float(np.max(eoi_arr) / np.min(eoi_arr)) if np.min(eoi_arr) > 0 else np.inf

        results.append(
            SpectrumConsistency(
                isotope=iso,
                n_spectra=len(group),
                spectra=spectra,
                eoi_activities=eoi,
                eoi_uncs=eoi_unc,
                weighted_mean_eoi=mean,
                weighted_unc_eoi=unc,
                chi2_red=chi2_red,
                is_consistent=chi2_red <= chi2_threshold,
                max_ratio=max_ratio,
            )
        )

    return results


def collect_edge_cases(traces: Sequence) -> EdgeCaseReport:
    """Collect all flagged ActivityTrace objects into an EdgeCaseReport."""
    report = EdgeCaseReport()
    for t in traces:
        info = {"isotope": t.isotope, "energy_keV": t.energy_keV, "spectrum": t.spectrum_label}
        if t.is_extrapolated_efficiency:
            report.extrapolated_efficiency.append(info)
        if t.is_short_lived_background:
            report.short_lived_background.append(info)
        if t.has_metastable_ingrowth_risk:
            report.metastable_ingrowth_risk.append(info)
        if t.b_IT_is_default:
            report.b_IT_default.append(info)
    return report


def _build_hypothesis_strings(
    line_checks: List[LineConsistency],
    spectrum_checks: List[SpectrumConsistency],
    edge_cases: EdgeCaseReport,
    traces: Sequence,
) -> List[str]:
    """Build human-readable diagnostic hypothesis strings."""
    strings = []

    # Count isotopes
    isotopes = sorted(set(t.isotope for t in traces))
    strings.append(f"Hypothesis synthesis: {len(traces)} traces, {len(isotopes)} isotopes")

    # Line consistency
    inconsistent_lines = [lc for lc in line_checks if not lc.is_consistent]
    if inconsistent_lines:
        strings.append(f"LINE INCONSISTENCY: {len(inconsistent_lines)} isotope×spectrum groups")
        for lc in inconsistent_lines:
            a_sp_strs = [f"{a:.2e}" for a in lc.a_sp_values]
            strings.append(
                f"  {lc.isotope} [{lc.spectrum}]: chi2/dof={lc.chi2_red:.1f}, "
                f"A_sp=[{', '.join(a_sp_strs)}] at {[f'{e:.1f}' for e in lc.energies]} keV"
            )
    else:
        n_checked = len(line_checks)
        strings.append(
            f"Line consistency: {n_checked} multi-line groups checked, all consistent"
            if n_checked > 0
            else "Line consistency: no multi-line groups to check"
        )

    # Spectrum consistency
    inconsistent_spectra = [sc for sc in spectrum_checks if not sc.is_consistent]
    if inconsistent_spectra:
        strings.append(f"SPECTRUM INCONSISTENCY: {len(inconsistent_spectra)} isotopes")
        for sc in inconsistent_spectra:
            strings.append(
                f"  {sc.isotope}: chi2/dof={sc.chi2_red:.1f}, "
                f"max_ratio={sc.max_ratio:.2f} across {sc.spectra}"
            )
    else:
        n_checked = len(spectrum_checks)
        strings.append(
            f"Spectrum consistency: {n_checked} multi-spectrum isotopes checked, all consistent"
            if n_checked > 0
            else "Spectrum consistency: no multi-spectrum isotopes to check"
        )

    # Edge cases
    if edge_cases.total_flags > 0:
        strings.append(edge_cases.summary())
    else:
        strings.append("Edge cases: none flagged")

    return strings


# =====================================================================
#  Main entry point
# =====================================================================


def synthesize_hypotheses(
    traces: Sequence,
    line_chi2_threshold: float = 3.0,
    spectrum_chi2_threshold: float = 5.0,
) -> SynthesisResult:
    """Run full hypothesis synthesis on a list of ActivityTrace objects.

    Parameters
    ----------
    traces : sequence of ActivityTrace
        Output of ``compute_pipeline_specific_activity()`` or
        ``compute_batch_specific_activity()``.
    line_chi2_threshold : float
        Reduced chi-squared threshold for intra-isotope line consistency.
    spectrum_chi2_threshold : float
        Reduced chi-squared threshold for cross-spectrum consistency.

    Returns
    -------
    SynthesisResult
        Full diagnostic output with consistency checks, edge cases,
        and human-readable hypothesis strings.
    """
    if not traces:
        return SynthesisResult(
            line_checks=[],
            spectrum_checks=[],
            edge_cases=EdgeCaseReport(),
            hypothesis_strings=["No traces to synthesize"],
            n_traces=0,
            n_isotopes=0,
        )

    line_checks = check_line_consistency(traces, chi2_threshold=line_chi2_threshold)
    spectrum_checks = check_spectrum_consistency(traces, chi2_threshold=spectrum_chi2_threshold)
    edge_cases = collect_edge_cases(traces)
    hypothesis_strings = _build_hypothesis_strings(
        line_checks, spectrum_checks, edge_cases, traces
    )

    isotopes = set(t.isotope for t in traces)

    return SynthesisResult(
        line_checks=line_checks,
        spectrum_checks=spectrum_checks,
        edge_cases=edge_cases,
        hypothesis_strings=hypothesis_strings,
        n_traces=len(traces),
        n_isotopes=len(isotopes),
    )


def print_synthesis(result: SynthesisResult) -> None:
    """Print synthesis results to stdout."""
    print("=" * 70)
    print("  HYPOTHESIS SYNTHESIS")
    print("=" * 70)
    for s in result.hypothesis_strings:
        print(f"  {s}")

    if result.line_checks:
        print(f"\n  Line consistency details ({len(result.line_checks)} groups):")
        for lc in result.line_checks:
            print(f"    {lc.summary()}")

    if result.spectrum_checks:
        print(f"\n  Spectrum consistency details ({len(result.spectrum_checks)} isotopes):")
        for sc in result.spectrum_checks:
            print(f"    {sc.summary()}")

    print("=" * 70)
