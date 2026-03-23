"""
Peak extraction, background subtraction, and calibration routines.

Pipeline:
    load_spectra    → raw spectra + bg-subtracted spectra + per-spectrum aligned BGs
    find_peaks      → energy lists per spectrum (on spec_sub; optionally spec_raw)
    combine_peaks   → domain classification (sub_peaks / raw_only / all_peaks)
    get_counts      → counts via one or more methods (PF / SideBand / Interpolation)

Calibration policy:
    - cal_source controls where calibration comes from (bg_embedded,
      bg_autocal, all_embedded, all_autocal).
    - grid_align controls which spectrum is rebinned for subtraction
      (bg_to_sample or sample_to_bg).
    - Polynomial order = min(n_matched_anchors - 1, cal_max_poly_order).
        2 anchors → linear, 3 → quadratic, 4+ → cubic (capped).
    - Gain consistency validated across spectra from same detector.
    - Diagnostics dict returned alongside spectra for inspection.

v1_naa_peak_layer.py is DEPRECATED — use this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import pandas as pd
import numpy as np
import warnings
import logging
import time
import becquerel as bq
from becquerel import Spectrum
import matplotlib.pyplot as plt

from naa_utils import merge_close
from naa_plotting import plot_peakfinder_diagnostics


# ═════════════════════════════════════════════════════════════════
#  PeakExtractionResult — typed container for peak_tables dict
# ═════════════════════════════════════════════════════════════════

@dataclass
class PeakExtractionResult:
    """
    Typed container for the dict returned by ``run_peak_extraction()``.

    Replaces the loosely-typed ``Dict`` that was previously passed around
    as ``peak_tables``.  All six core keys are explicit fields; an
    ``extras`` dict holds any additional keys (e.g. ``escape_analysis``)
    that notebooks or post-processing steps may attach.

    Fields
    ------
    combined_peaks : Dict[str, Dict[str, List[float]]]
        ``{spec_label: {"sub_peaks": [...], "raw_only": [...], "all_peaks": [...]}}``
    counts : Dict[str, Tuple[Dict, Dict]]
        ``{method_name: (counts_dict, uncs_dict)}``
        where ``counts_dict = {spec_label: {"sub_peaks": arr, "raw_only": arr, "all_peaks": arr}}``
    spectra_raw : Dict[str, Spectrum]
        Raw (calibrated) becquerel Spectrum objects keyed by spectrum label.
    spectra_sub : Dict[str, Spectrum]
        Background-subtracted becquerel Spectrum objects keyed by spectrum label.
    bg_aligned : Dict[str, Spectrum]
        Per-spectrum aligned background Spectrum objects keyed by spectrum label.
    cal_diagnostics : Dict[str, Dict[str, Any]]
        Calibration diagnostics per spectrum (anchors found, polynomial
        coefficients, gain, residuals, etc.).  Empty dict when calibration
        is embedded/trusted without fitting.
    extras : Dict[str, Any]
        Catch-all for keys added after extraction (e.g. ``escape_analysis``).
    """

    combined_peaks: Dict[str, Dict[str, List[float]]]
    counts: Dict[str, Tuple[Dict, Dict]]
    spectra_raw: Dict[str, "Spectrum"]
    spectra_sub: Dict[str, "Spectrum"]
    bg_aligned: Dict[str, "Spectrum"]
    cal_diagnostics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)

    # ── dict-like access for backward compatibility ──────────────

    _FIELD_KEYS = frozenset({
        "combined_peaks", "counts", "spectra_raw", "spectra_sub",
        "bg_aligned", "cal_diagnostics",
    })

    def __getitem__(self, key: str) -> Any:
        if key in self._FIELD_KEYS:
            return getattr(self, key)
        return self.extras[key]

    def __contains__(self, key: str) -> bool:
        return key in self._FIELD_KEYS or key in self.extras

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._FIELD_KEYS:
            return getattr(self, key)
        return self.extras.get(key, default)

    def keys(self):
        return set(self._FIELD_KEYS) | set(self.extras.keys())

    # ── Conversion helpers ───────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a plain dict (for cache serialization / legacy code)."""
        d: Dict[str, Any] = {
            "combined_peaks": self.combined_peaks,
            "counts": self.counts,
            "spectra_raw": self.spectra_raw,
            "spectra_sub": self.spectra_sub,
            "bg_aligned": self.bg_aligned,
            "cal_diagnostics": self.cal_diagnostics,
        }
        d.update(self.extras)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PeakExtractionResult":
        """
        Build from a plain dict (e.g. one loaded from cache or returned
        by ``run_peak_extraction()``).

        Any keys beyond the six core fields are placed in ``extras``.
        """
        extras = {
            k: v for k, v in d.items()
            if k not in cls._FIELD_KEYS
        }
        return cls(
            combined_peaks=d.get("combined_peaks", {}),
            counts=d.get("counts", {}),
            spectra_raw=d.get("spectra_raw", {}),
            spectra_sub=d.get("spectra_sub", {}),
            bg_aligned=d.get("bg_aligned", {}),
            cal_diagnostics=d.get("cal_diagnostics", {}),
            extras=extras,
        )


# ── Guarded imports for counting methods ─────────────────────────
try:
    import PF as pf
except ImportError:
    pf = None
    warnings.warn(
        "PF.py not found. PF counting will not be available.",
        ImportWarning,
    )

try:
    import SideBand as sb_module
except ImportError:
    sb_module = None
    warnings.warn(
        "SideBand.py not found. SideBand counting will not be available.",
        ImportWarning,
    )

try:
    import interpolation_ROI as interp_module
except ImportError:
    interp_module = None
    warnings.warn(
        "interpolation_ROI.py not found. Interpolation counting will not be available.",
        ImportWarning,
    )

logger = logging.getLogger(__name__)


# ── Reference peaks for calibration ──────────────────────────────
REFERENCE_PEAKS = {
    "Annihilation": 511.0,
    "Cs-137":       661.7,
    "Na-24_1":     1368.6,
    "K-40":        1460.82,
    "Tl-208":      2614.51,
    "Na-24_2":     2754.0,
}


# ═════════════════════════════════════════════════════════════════
# 0.  PER-SPECTRUM AUTO-CALIBRATION (with diagnostics)
# ═════════════════════════════════════════════════════════════════

def _match_anchors(
    detected_channels: np.ndarray,
    reference_energies: List[float],
    gain_guess: float,
    tol_keV: float,
) -> List[Tuple[float, float]]:
    """
    Match detected channel peaks to reference energies using a
    coarse gain estimate.

    Returns list of (channel, energy) pairs for matched anchors.
    """
    matches = []
    for ref_E in reference_energies:
        expected_ch = ref_E / gain_guess
        diffs = np.abs(detected_channels - expected_ch)
        best_idx = int(np.argmin(diffs))
        best_ch = float(detected_channels[best_idx])
        # Check within tolerance in energy space
        est_E = best_ch * gain_guess
        if abs(est_E - ref_E) <= tol_keV:
            matches.append((best_ch, ref_E))
    return matches


def _fit_calibration_poly(
    matches: List[Tuple[float, float]],
    max_order: int = 3,
    forced_order: Optional[int] = None,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """
    Fit channel → energy polynomial from matched anchor pairs.

    Order = min(n_matches - 1, max_order) unless forced.

    Returns (poly_coeffs, order, residuals_keV).
    """
    channels = np.array([m[0] for m in matches])
    energies = np.array([m[1] for m in matches])
    n = len(matches)

    if forced_order is not None:
        order = min(int(forced_order), n - 1)
    else:
        order = min(n - 1, max_order)
    order = max(order, 1)  # at least linear

    coeffs = np.polyfit(channels, energies, order)
    fitted = np.polyval(coeffs, channels)
    residuals = energies - fitted

    return coeffs, order, residuals


def _autocalibrate_spectrum(
    spec: Spectrum,
    config: "NAAConfig",
    *,
    required_energies: Optional[Sequence[float]] = None,
    optional_energies: Optional[Sequence[float]] = None,
    plot: Optional[bool] = None,
    label: str = "",
) -> Tuple[Spectrum, dict]:
    """
    Calibrate a Spectrum using becquerel PeakFinder + AutoCalibrator.

    Returns (calibrated_spectrum, diagnostics_dict).

    The diagnostics dict contains:
        - label, n_channels
        - required_energies, optional_energies
        - detected_channels (all peaks found by PeakFinder)
        - matched_anchors: [(channel, energy, residual_keV), ...]
        - n_matched, poly_order, poly_coeffs
        - gain (keV/ch from linear term), offset (keV)
        - residuals_keV, max_residual_keV
        - fit_time_s, total_time_s
        - status: "ok" | "failed"
    """
    diag = {
        "label": label,
        "status": "pending",
        "n_channels": 0,
        "required_energies": [],
        "optional_energies": [],
        "detected_channels": [],
        "matched_anchors": [],
        "n_matched": 0,
        "poly_order": 0,
        "poly_coeffs": [],
        "gain": np.nan,
        "offset": np.nan,
        "residuals_keV": [],
        "max_residual_keV": np.nan,
        "fit_time_s": 0.0,
        "total_time_s": 0.0,
    }

    if spec is None:
        raise ValueError("_autocalibrate_spectrum: spec is None")

    if not bool(getattr(config, "cal_enable", True)):
        diag["status"] = "disabled"
        return spec, diag

    fail_policy = str(getattr(config, "cal_fail_policy", "raise")).strip().lower()
    verbose = bool(getattr(config, "cal_verbose", False))

    def _p(msg: str):
        if verbose:
            print(msg, flush=True)

    # Resolve energies
    if required_energies is None:
        required_energies = (
            getattr(config, "cal_fit_energies", None)
            or getattr(config, "cal_required_peaks", None)
            or [511.0, 1460.82, 2614.51]
        )
    if optional_energies is None:
        optional_energies = (
            getattr(config, "cal_optional_energies", None)
            or getattr(config, "cal_optional_peaks", None)
            or []
        )
    if plot is None:
        plot = bool(getattr(config, "cal_plot", False))

    required_energies = [float(x) for x in list(required_energies)]
    optional_energies = [float(x) for x in list(optional_energies)] if optional_energies else []
    all_reference = sorted(set(required_energies + optional_energies))

    diag["required_energies"] = required_energies
    diag["optional_energies"] = optional_energies

    if len(required_energies) == 0:
        raise ValueError("_autocalibrate_spectrum: required_energies is empty")

    # Reset existing calibration
    if bool(getattr(config, "cal_reset_existing", True)):
        try:
            spec.rm_calibration()
        except Exception:
            pass

    # Coarse rebin for calibration peakfinding
    rebin_factor = int(getattr(config, "cal_rebin_factor", 1) or 1)
    cal_spec = spec
    if rebin_factor > 1:
        try:
            _p(f"[AutoCal {label}] coarse rebin x{rebin_factor} ...")
            cal_spec = spec.rebin(rebin_factor)
        except Exception as e:
            _p(f"[AutoCal {label}] coarse rebin failed: {e}")
            cal_spec = spec

    nchan = len(cal_spec.counts_vals)
    diag["n_channels"] = nchan

    # PeakFinder kernel
    kernel = bq.GaussianPeakFilter(
        float(getattr(config, "cal_kernel_center", 3700.0)),
        float(getattr(config, "cal_kernel_width", 10.0)),
        float(getattr(config, "cal_kernel_fwhm", 5.0)),
    )

    t_total = time.time()
    t0 = time.time()
    _p(f"[AutoCal {label}] init PeakFinder (nchan={nchan}) ...")
    finder = bq.PeakFinder(cal_spec, kernel)
    _p(f"[AutoCal {label}] PeakFinder init done in {time.time()-t0:.2f}s")

    cal = bq.AutoCalibrator(finder)

    t1 = time.time()
    _p(f"[AutoCal {label}] find_peaks(min_snr={getattr(config,'cal_min_snr',6.0)}) ...")
    cal.peakfinder.find_peaks(
        min_snr=float(getattr(config, "cal_min_snr", 6.0)),
        xmin=float(getattr(config, "cal_xmin_kev", 400.0)),
    )
    detected_channels = np.array(getattr(cal.peakfinder, 'channels', []))
    _p(f"[AutoCal {label}] find_peaks done in {time.time()-t1:.2f}s | npeaks={len(detected_channels)}")
    diag["detected_channels"] = detected_channels.tolist()

    # Fit calibration via becquerel AutoCalibrator
    gain_range = tuple(getattr(config, "cal_gain_range", (0.3, 10.0)))
    de_max = float(getattr(config, "cal_de_max", 25.0))

    t2 = time.time()
    _p(f"[AutoCal {label}] fit(required={required_energies}, optional={optional_energies or None}) ...")

    try:
        cal.fit(
            required_energies,
            optional=(optional_energies if len(optional_energies) else None),
            gain_range=list(gain_range),
            de_max=de_max,
        )
        diag["fit_time_s"] = time.time() - t2
        _p(f"[AutoCal {label}] fit done in {diag['fit_time_s']:.2f}s")
    except Exception as e:
        msg = f"[AutoCal {label}] fit FAILED: {e}"
        diag["status"] = "failed"
        diag["error"] = str(e)
        diag["total_time_s"] = time.time() - t_total
        if fail_policy == "warn":
            warnings.warn(msg)
            return spec, diag
        raise

    # ── Apply calibration to ORIGINAL spectrum FIRST ──
    # We must do this before extracting diagnostics, because the
    # bq.AutoCalibrator / Calibration internal API varies by version.
    # After apply_calibration, the spectrum's bin_edges_kev are authoritative.
    try:
        spec.apply_calibration(cal.cal)
    except Exception:
        try:
            cal.peakfinder.spectrum.apply_calibration(cal.cal)
            spec = cal.peakfinder.spectrum
        except Exception as e:
            msg = f"[AutoCal {label}] apply_calibration FAILED: {e}"
            diag["status"] = "failed"
            diag["error"] = str(e)
            diag["total_time_s"] = time.time() - t_total
            if fail_policy == "warn":
                warnings.warn(msg)
                return spec, diag
            raise

    diag["status"] = "ok"
    diag["total_time_s"] = time.time() - t_total

    # ── Extract diagnostics from the NOW-CALIBRATED spectrum ──
    # The gain printed by bq internally (e.g. "found best gain: 0.484")
    # is the slope of the channel→energy mapping. We recover it from
    # the calibrated spectrum's bin edges.
    try:
        edges = spec.bin_edges_kev
        # gain = average keV per channel from bin edges
        gains_per_ch = np.diff(edges)
        gain_from_spec = float(np.median(gains_per_ch))
        offset_from_spec = float(edges[0])
        diag["gain"] = gain_from_spec
        diag["offset"] = offset_from_spec
    except Exception:
        # Fallback: try AutoCalibrator's own gain attribute
        gain_from_spec = float(getattr(cal, 'gain', np.nan))
        diag["gain"] = gain_from_spec
        offset_from_spec = 0.0

    # Also try to capture whatever the AutoCalibrator knows
    for attr_name in ['gain', 'best_gain', '_gain']:
        val = getattr(cal, attr_name, None)
        if val is not None:
            try:
                v = float(val)
                if np.isfinite(v) and v > 0:
                    diag[f"autocal_{attr_name}"] = v
            except Exception:
                pass

    # Try to get cal object coefficients (varies by bq version)
    cal_obj = getattr(cal, 'cal', None)
    if cal_obj is not None:
        for attr in ['params', 'coeffs', 'p', '_p', 'slope', 'intercept']:
            val = getattr(cal_obj, attr, None)
            if val is not None:
                try:
                    diag[f"cal_obj_{attr}"] = [float(x) for x in np.atleast_1d(val)]
                except Exception:
                    diag[f"cal_obj_{attr}"] = str(val)

    # ── Match reference anchors against calibrated peak positions ──
    # Now that the spectrum is calibrated, map detected channel indices
    # to keV using the calibrated bin_centers.
    tol = float(getattr(config, "cal_anchor_tol_keV", -1))
    if tol <= 0:
        tol = 2.0 * float(getattr(config, "delta_e", 0.8))

    if len(detected_channels) > 0:
        try:
            bin_centers = spec.bin_centers_kev
            # detected_channels are integer channel indices → look up calibrated energy
            cal_energies = np.array([
                float(bin_centers[int(round(ch))]) if int(round(ch)) < len(bin_centers)
                else float(ch) * gain_from_spec
                for ch in detected_channels
            ])
        except Exception:
            cal_energies = detected_channels * gain_from_spec

        matched = []
        used_channels = set()
        for ref_E in all_reference:
            diffs = np.abs(cal_energies - ref_E)
            best_idx = int(np.argmin(diffs))
            if diffs[best_idx] <= tol and best_idx not in used_channels:
                resid = float(cal_energies[best_idx] - ref_E)
                matched.append({
                    "channel": float(detected_channels[best_idx]),
                    "ref_energy": ref_E,
                    "cal_energy": float(cal_energies[best_idx]),
                    "residual_keV": resid,
                    "is_required": ref_E in required_energies,
                })
                used_channels.add(best_idx)

        diag["matched_anchors"] = matched
        diag["n_matched"] = len(matched)
        diag["cal_peak_energies"] = cal_energies.tolist()
        residuals = [m["residual_keV"] for m in matched]
        diag["residuals_keV"] = residuals
        diag["max_residual_keV"] = float(np.max(np.abs(residuals))) if residuals else np.nan

    # Determine effective polynomial order
    n_matched = diag["n_matched"]
    max_poly = int(getattr(config, "cal_max_poly_order", 3))
    cfg_order = getattr(config, "cal_poly_order", "auto")
    if str(cfg_order).lower() == "auto":
        poly_order = min(max(n_matched - 1, 1), max_poly)
    else:
        poly_order = min(int(cfg_order), max_poly)
    diag["poly_order"] = poly_order

    # Optional plots
    if plot:
        try:
            plt.figure()
            plt.title(f"AutoCal peaks: {label}".strip())
            cal.plot()
            plt.tight_layout()
        except Exception:
            pass

    # Log summary
    max_res = diag.get('max_residual_keV', np.nan)
    max_res_str = f"{max_res:.3f}" if np.isfinite(max_res) else "N/A"
    _p(
        f"[AutoCal {label}] gain={diag['gain']:.6f} keV/ch | "
        f"matched {diag['n_matched']}/{len(all_reference)} anchors | "
        f"poly_order={diag['poly_order']} | "
        f"max_resid={max_res_str} keV"
    )

    return spec, diag


# ═════════════════════════════════════════════════════════════════
# 0b.  GAIN CONSISTENCY CHECK
# ═════════════════════════════════════════════════════════════════

def validate_gain_consistency(
    cal_diagnostics: Dict[str, dict],
    max_spread: float = 0.15,
) -> dict:
    """
    Check that all spectra from the same detector have consistent gains.

    Parameters
    ----------
    cal_diagnostics : {label: diag_dict} from _autocalibrate_spectrum
    max_spread : float
        Max fractional spread (max-min)/mean before warning.

    Returns
    -------
    dict with keys:
        gains: {label: gain}
        mean_gain, min_gain, max_gain, spread
        consistent: bool
        message: str
    """
    gains = {}
    for label, diag in cal_diagnostics.items():
        if label.startswith("_"):
            continue  # skip meta-entries like _gain_check
        g = diag.get("gain", np.nan)
        if np.isfinite(g) and g > 0:
            gains[label] = g

    if len(gains) < 2:
        return {
            "gains": gains,
            "mean_gain": list(gains.values())[0] if gains else np.nan,
            "min_gain": np.nan, "max_gain": np.nan,
            "spread": 0.0,
            "consistent": True,
            "message": "Only one spectrum; consistency check skipped.",
        }

    vals = np.array(list(gains.values()))
    mean_g = float(np.mean(vals))
    min_g = float(np.min(vals))
    max_g = float(np.max(vals))
    spread = (max_g - min_g) / mean_g if mean_g > 0 else np.inf
    ok = spread <= max_spread

    msg = (
        f"Gain consistency: mean={mean_g:.4f}, min={min_g:.4f}, max={max_g:.4f}, "
        f"spread={spread:.3f} ({'OK' if ok else 'WARNING: exceeds ' + str(max_spread)})"
    )

    if not ok:
        warnings.warn(
            f"Calibration gain spread {spread:.3f} exceeds threshold {max_spread}. "
            f"Gains: {gains}. Check calibration anchors.",
            UserWarning,
        )

    return {
        "gains": gains,
        "mean_gain": mean_g,
        "min_gain": min_g,
        "max_gain": max_g,
        "spread": spread,
        "consistent": ok,
        "message": msg,
    }


# ═════════════════════════════════════════════════════════════════
# 0c.  CALIBRATION DIAGNOSTICS REPORT
# ═════════════════════════════════════════════════════════════════

def print_calibration_report(
    cal_diagnostics: Dict[str, dict],
    gain_check: Optional[dict] = None,
):
    """
    Print a human-readable calibration diagnostics report.

    Call this after load_spectra() for QC inspection.
    """
    grid_align = cal_diagnostics.get("_grid_align", "bg_to_sample")

    print("\n" + "=" * 70)
    print("  CALIBRATION DIAGNOSTICS REPORT")
    print(f"  grid_align={grid_align!r}")
    print("=" * 70)

    for label, diag in cal_diagnostics.items():
        if label.startswith("_"):
            continue  # skip meta-entries like _gain_check, _grid_align

        status = diag.get("status", "?")
        cal_source = diag.get("cal_source", diag.get("cal_mode", "?"))
        cal_mode = diag.get("cal_mode", "autocal")
        n_ch = diag.get("n_channels", "?")
        gain = diag.get("gain", np.nan)
        offset = diag.get("offset", np.nan)

        print(f"\n  [{label}]  status={status}  source={cal_source}")
        print(f"    Channels: {n_ch}")
        print(f"    Gain: {gain:.6f} keV/ch")
        print(f"    Offset: {offset:.3f} keV" if np.isfinite(offset) else "    Offset: N/A")

        # Transfer mode: show BG gain and original sample gain
        if cal_mode == "transfer_from_bg":
            bg_g = diag.get("bg_gain", np.nan)
            orig_g = diag.get("sample_original_gain", np.nan)
            if np.isfinite(orig_g):
                print(f"    Original embedded gain: {orig_g:.6f} keV/ch (stripped)")
            print(f"    Applied BG gain: {bg_g:.6f} keV/ch")

        elif cal_mode == "embedded_trusted":
            print(f"    (Embedded calibration trusted as ground truth)")

        else:
            # AutoCal-style diagnostics
            n_det = len(diag.get("detected_channels", []))
            n_match = diag.get("n_matched", 0)
            n_ref = len(diag.get("required_energies", [])) + len(diag.get("optional_energies", []))
            order = diag.get("poly_order", "?")
            max_res = diag.get("max_residual_keV", np.nan)
            ft = diag.get("fit_time_s", 0)
            tt = diag.get("total_time_s", 0)

            print(f"    PeakFinder detected: {n_det} peaks")
            print(f"    Anchors matched: {n_match}/{n_ref}")
            print(f"    Poly order: {order}")
            print(f"    Max residual: {max_res:.3f} keV" if np.isfinite(max_res) else "    Max residual: N/A")
            print(f"    Timing: fit={ft:.2f}s, total={tt:.2f}s")

            matched = diag.get("matched_anchors", [])
            if matched:
                print(f"    {'Reference':>10s}  {'Calibrated':>10s}  {'Residual':>10s}  {'Required':>8s}")
                for m in matched:
                    req = "YES" if m.get("is_required") else "opt"
                    print(
                        f"    {m['ref_energy']:10.2f}  {m['cal_energy']:10.2f}  "
                        f"{m['residual_keV']:+10.3f}  {req:>8s}"
                    )

            # Show unmatched required energies
            matched_refs = {m["ref_energy"] for m in matched}
            req = diag.get("required_energies", [])
            unmatched_req = [e for e in req if e not in matched_refs]
            if unmatched_req:
                print(f"    ⚠ UNMATCHED required anchors: {unmatched_req}")

    # Gain consistency
    if gain_check is not None:
        print(f"\n  {gain_check['message']}")
        if not gain_check["consistent"]:
            print("  ⚠ Gains are inconsistent! Check calibration.")
            for lbl, g in gain_check.get("gains", {}).items():
                print(f"    {lbl}: {g:.6f} keV/ch")

    print("\n" + "=" * 70 + "\n")


def plot_calibration_diagnostics(
    cal_diagnostics: Dict[str, dict],
    figsize: Tuple[float, float] = (14, 5),
):
    """
    Plot calibration residuals and anchor matches for all spectra.
    """
    labels = list(cal_diagnostics.keys())
    n = len(labels)
    if n == 0:
        return

    fig, axes = plt.subplots(1, min(n, 4), figsize=figsize, squeeze=False)
    axes = axes.flatten()

    for i, label in enumerate(labels[:4]):
        ax = axes[i]
        diag = cal_diagnostics[label]
        matched = diag.get("matched_anchors", [])

        if not matched:
            ax.text(0.5, 0.5, f"{label}\nNo anchors matched",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(label)
            continue

        refs = [m["ref_energy"] for m in matched]
        resids = [m["residual_keV"] for m in matched]
        required = [m.get("is_required", False) for m in matched]
        colors = ["red" if r else "steelblue" for r in required]

        ax.bar(range(len(refs)), resids, color=colors, edgecolor="black", alpha=0.8)
        ax.set_xticks(range(len(refs)))
        ax.set_xticklabels([f"{r:.0f}" for r in refs], rotation=45, fontsize=8)
        ax.set_ylabel("Residual (keV)")
        ax.set_title(f"{label} (gain={diag.get('gain', np.nan):.4f})")
        ax.axhline(0, color="gray", linewidth=0.5)

        # Tolerance band
        tol = diag.get("max_residual_keV", 2.0)
        if np.isfinite(tol):
            ax.axhline(tol, color="orange", linestyle="--", alpha=0.5, linewidth=0.5)
            ax.axhline(-tol, color="orange", linestyle="--", alpha=0.5, linewidth=0.5)

    plt.suptitle("Calibration Anchor Residuals (red=required)", fontsize=12)
    plt.tight_layout()
    plt.show()
    return fig


# ═════════════════════════════════════════════════════════════════
# 0d.  TRANSFER CALIBRATION FROM BACKGROUND
# ═════════════════════════════════════════════════════════════════

def _transfer_bg_calibration(
    bg_spec: Spectrum,
    sample_spec: Spectrum,
    label: str = "",
    verbose: bool = False,
) -> Tuple[Spectrum, dict]:
    """
    Apply the background spectrum's energy calibration to a sample spectrum.

    This is correct when both spectra were acquired on the SAME detector
    with the SAME amplifier gain setting (standard for NAA experiments).
    The background's embedded calibration (from GammaVision) is trusted
    as the source of truth.

    Strategy:
        1. Extract gain (keV/ch) and offset (keV) from BG's bin edges.
        2. Strip any existing (possibly bad) calibration from the sample.
        3. Build a LinearEnergyCal from the BG's gain+offset.
        4. apply_calibration() on the sample — this is the proper
           becquerel API, so downstream .is_calibrated, .bin_edges_kev,
           .bin_centers_kev all work natively.

    If apply_calibration() fails (API differences across bq versions),
    falls back to reconstructing the Spectrum with explicit bin_edges_kev.

    Parameters
    ----------
    bg_spec : Spectrum
        Background spectrum with trusted calibration.
    sample_spec : Spectrum
        Sample spectrum (may have bad embedded cal).
    label : str
        Label for diagnostics.
    verbose : bool
        Print status messages.

    Returns
    -------
    (calibrated_sample, diagnostics_dict)
    """
    diag = {
        "label": label,
        "status": "pending",
        "cal_mode": "transfer_from_bg",
        "n_channels": 0,
        "gain": np.nan,
        "offset": np.nan,
        "bg_gain": np.nan,
        "sample_original_gain": np.nan,
        "method": "",
    }

    def _p(msg):
        if verbose:
            print(msg, flush=True)

    if not bg_spec.is_calibrated:
        raise ValueError(
            f"[TransferCal {label}] Background spectrum is not calibrated. "
            "Cannot transfer calibration."
        )

    # ── Extract BG calibration parameters from its bin edges ─────
    bg_edges = np.asarray(bg_spec.bin_edges_kev, dtype=float)
    bg_gains = np.diff(bg_edges)
    bg_gain = float(np.median(bg_gains))
    bg_offset = float(bg_edges[0])
    n_bg_ch = len(bg_edges) - 1
    diag["bg_gain"] = bg_gain
    diag["n_channels"] = n_bg_ch

    # ── Record the sample's original (possibly bad) gain ─────────
    if sample_spec.is_calibrated:
        try:
            orig_edges = np.asarray(sample_spec.bin_edges_kev, dtype=float)
            orig_gain = float(np.median(np.diff(orig_edges)))
            orig_offset = float(orig_edges[0])
            diag["sample_original_gain"] = orig_gain
            diag["sample_original_offset"] = orig_offset

            # Warn if sample's own calibration differs significantly from BG
            gain_diff_pct = abs(orig_gain - bg_gain) / bg_gain * 100
            offset_diff = abs(orig_offset - bg_offset)
            if gain_diff_pct > 1.0 or offset_diff > 2.0:
                _p(f"[TransferCal {label}] WARNING: sample has its own "
                   f"calibration (gain={orig_gain:.6f}, offset={orig_offset:.2f}) "
                   f"that differs from BG (gain={bg_gain:.6f}, offset={bg_offset:.2f}). "
                   f"Gain diff={gain_diff_pct:.1f}%, offset diff={offset_diff:.1f} keV. "
                   f"Consider cal_source='all_embedded' if sample cal is trusted.")
        except Exception:
            pass

    # ── Verify channel counts match ──────────────────────────────
    n_sample_ch = len(sample_spec.counts_vals)
    if n_sample_ch != n_bg_ch:
        raise ValueError(
            f"[TransferCal {label}] Channel count mismatch: "
            f"sample has {n_sample_ch}, background has {n_bg_ch}. "
            "Cannot transfer calibration between different MCA settings."
        )

    # ── Strip existing (bad) calibration from sample ─────────────
    try:
        sample_spec.rm_calibration()
        _p(f"[TransferCal {label}] Stripped existing sample calibration")
    except Exception:
        pass  # uncalibrated or rm_calibration not available

    # ── Approach 1: becquerel LinearEnergyCal.from_points ────────
    # Build a linear cal from two (channel, energy) anchor points
    # derived from the BG's bin edges.
    #   channel 0   → bg_offset keV
    #   channel N-1 → bg_offset + (N-1)*bg_gain keV
    try:
        ch_lo = 0.0
        ch_hi = float(n_bg_ch - 1)
        e_lo = bg_offset
        e_hi = bg_offset + ch_hi * bg_gain

        cal_obj = bq.LinearEnergyCal.from_points(
            channels=np.array([ch_lo, ch_hi]),
            energies=np.array([e_lo, e_hi]),
        )
        sample_spec.apply_calibration(cal_obj)

        diag["gain"] = bg_gain
        diag["offset"] = bg_offset
        diag["status"] = "ok"
        diag["method"] = "apply_calibration"

        _p(
            f"[TransferCal {label}] Applied BG calibration via apply_calibration: "
            f"gain={bg_gain:.6f} keV/ch, offset={bg_offset:.3f} keV"
        )
        return sample_spec, diag

    except Exception as e:
        _p(f"[TransferCal {label}] apply_calibration failed ({e}), using bin_edges fallback")

    # ── Approach 2: fallback — rebuild Spectrum with BG bin edges ─
    # This is equivalent but constructs a new Spectrum object instead
    # of mutating the existing one.
    counts = np.asarray(sample_spec.counts_vals, dtype=float).copy()
    try:
        uncs = np.asarray(sample_spec.counts_uncs, dtype=float).copy()
    except Exception:
        uncs = np.sqrt(np.maximum(counts, 0.0))

    cal_spec = Spectrum(
        counts=counts,
        uncs=uncs,
        bin_edges_kev=bg_edges.copy(),
        livetime=getattr(sample_spec, "livetime", None),
        realtime=getattr(sample_spec, "realtime", None),
        start_time=getattr(sample_spec, "start_time", None),
    )

    diag["gain"] = bg_gain
    diag["offset"] = bg_offset
    diag["status"] = "ok"
    diag["method"] = "bin_edges_rebuild"

    _p(
        f"[TransferCal {label}] Applied BG calibration via bin_edges rebuild: "
        f"gain={bg_gain:.6f} keV/ch, offset={bg_offset:.3f} keV"
    )

    return cal_spec, diag


def _qc_calibrated_spectrum(
    spec: Spectrum,
    label: str,
    anchor_energies: List[float],
    *,
    snr: float = 6.0,
    xmin_kev: float = 50.0,
    match_window_keV: float = 10.0,
) -> dict:
    """
    Quick QC: peakfind on a calibrated spectrum and report anchor residuals.

    Returns dict with anchor match results for logging.
    """
    qc = {"label": label, "anchors": [], "n_matched": 0}

    if not spec.is_calibrated:
        qc["error"] = "not calibrated"
        return qc

    try:
        kernel = bq.GaussianPeakFilter(662, 3, fwhm_at_0=0.2)
        pf_spec = spec
        if len(spec.counts_vals) > 4096:
            new_edges = np.linspace(spec.bin_edges_kev[0], spec.bin_edges_kev[-1], 4097)
            pf_spec = spec.rebin(new_edges)
        finder = bq.PeakFinder(pf_spec, kernel)
        finder.reset()
        finder.find_peaks(min_snr=float(snr), xmin=float(xmin_kev))
        peaks = np.take(pf_spec.bin_centers_kev, finder.centroids)
        peaks = np.sort(np.round(peaks, 2))
    except Exception as e:
        qc["error"] = str(e)
        return qc

    for E_ref in anchor_energies:
        if len(peaks) == 0:
            qc["anchors"].append({"ref": E_ref, "found": np.nan, "resid": np.nan, "status": "MISSING"})
            continue

        diffs = np.abs(peaks - E_ref)
        best_idx = int(np.argmin(diffs))
        best_E = float(peaks[best_idx])
        resid = best_E - E_ref

        if abs(resid) > match_window_keV:
            qc["anchors"].append({"ref": E_ref, "found": np.nan, "resid": np.nan, "status": "MISSING"})
        else:
            qc["anchors"].append({"ref": E_ref, "found": best_E, "resid": resid, "status": "OK"})
            qc["n_matched"] += 1

    return qc


# ═════════════════════════════════════════════════════════════════
# 1.  LOAD SPECTRA + BACKGROUND SUBTRACTION
# ═════════════════════════════════════════════════════════════════

def subtract_background(sample_spec: Spectrum, background_spec: Spectrum) -> Spectrum:
    """
    Subtract background in counts-space with livetime scaling.
    """
    if not isinstance(sample_spec, Spectrum) or not isinstance(background_spec, Spectrum):
        raise TypeError("Both arguments must be becquerel Spectrum objects.")
    if not sample_spec.is_calibrated or not background_spec.is_calibrated:
        raise ValueError("Both spectra must be calibrated before subtraction.")
    if not np.array_equal(sample_spec.bin_edges_kev, background_spec.bin_edges_kev):
        raise ValueError("Bin edges must match. Rebin background onto sample axis first.")
    if sample_spec.livetime is None or background_spec.livetime is None:
        raise ValueError("Both spectra must have livetimes.")
    if sample_spec.livetime <= 0 or background_spec.livetime <= 0:
        raise ValueError("Livetimes must be positive.")

    scale = sample_spec.livetime / background_spec.livetime
    scaled_bg_counts = background_spec.counts_vals * scale
    scaled_bg_uncs = background_spec.counts_uncs * scale

    net_vals = sample_spec.counts_vals - scaled_bg_counts
    net_uncs = np.sqrt(sample_spec.counts_uncs**2 + scaled_bg_uncs**2)

    neg = net_vals < 0
    if np.any(neg):
        warnings.warn(
            f"{neg.sum()} bins have negative counts after BG subtraction; set to 0.",
            UserWarning,
        )
        net_vals[neg] = 0
        net_uncs[neg] = 0

    return Spectrum(
        counts=net_vals,
        uncs=net_uncs,
        bin_edges_kev=sample_spec.bin_edges_kev,
        livetime=sample_spec.livetime,
        realtime=getattr(sample_spec, "realtime", None),
        **sample_spec.attrs,
    )


def load_spectra(spectra_files: dict, background_file: str, config: "NAAConfig"):
    """
    Load .Spe files, calibrate, validate gain consistency, align grids,
    and subtract background.

    Calibration source (config.cal_source):
        "bg_embedded"   — Trust BG embedded cal, transfer to samples. (DEFAULT)
        "bg_autocal"    — AutoCal BG, transfer fitted cal to samples.
        "all_embedded"  — Trust each file's own embedded .Spe cal.
        "all_autocal"   — AutoCal every spectrum independently.

    Grid alignment (config.grid_align):
        "bg_to_sample"  — Rebin BG onto sample grid (preserves sample bins). (DEFAULT)
        "sample_to_bg"  — Rebin sample onto BG grid (preserves BG bins).

    Returns
    -------
    spectra_dict      : dict[str, Spectrum]
    sub_spectra_dict  : dict[str, Spectrum]
    bg_aligned_dict   : dict[str, Spectrum]
    cal_diagnostics   : dict[str, dict]
    """
    cal_source = str(getattr(config, "cal_source", "bg_embedded")).strip().lower()
    grid_align = str(getattr(config, "grid_align", "bg_to_sample")).strip().lower()
    verbose = bool(getattr(config, "cal_verbose", False))
    zero_pad = bool(getattr(config, "bg_zero_pad_warnings", False))
    cal_diagnostics = {}

    def _p(msg):
        if verbose:
            print(msg, flush=True)

    _p(f"── Loading spectra (cal_source={cal_source!r}, grid_align={grid_align!r}) ──")

    # ── Load background ──────────────────────────────────────────
    bg_master = Spectrum.from_file(background_file)

    if cal_source in ("bg_embedded", "all_embedded"):
        # Trust BG's embedded calibration as ground truth.
        if not bg_master.is_calibrated:
            if cal_source == "bg_embedded":
                raise ValueError(
                    "cal_source='bg_embedded' requires the background .Spe file "
                    "to have a valid embedded calibration. This file does not: "
                    f"{background_file}"
                )
            else:
                warnings.warn(
                    f"cal_source='all_embedded' but background is NOT calibrated: "
                    f"{background_file}",
                    UserWarning,
                )
        bg_edges = np.asarray(bg_master.bin_edges_kev, dtype=float) if bg_master.is_calibrated else None
        bg_gain = float(np.median(np.diff(bg_edges))) if bg_edges is not None else np.nan
        cal_diagnostics["background"] = {
            "label": "background",
            "status": "ok" if bg_master.is_calibrated else "uncalibrated",
            "cal_source": cal_source,
            "cal_mode": "embedded_trusted",   # backward compat key
            "n_channels": len(bg_master.counts_vals),
            "gain": bg_gain,
            "offset": float(bg_edges[0]) if bg_edges is not None else np.nan,
        }
        _p(
            f"[Background] Using embedded calibration: "
            f"gain={bg_gain:.6f} keV/ch, is_calibrated={bg_master.is_calibrated}"
        )

    elif cal_source in ("bg_autocal", "all_autocal"):
        # Run AutoCalibrator on background
        bg_master, bg_diag = _autocalibrate_spectrum(bg_master, config, label="background")
        bg_diag["cal_source"] = cal_source
        cal_diagnostics["background"] = bg_diag

    else:
        raise ValueError(
            f"Unknown cal_source={cal_source!r}. "
            "Use 'bg_embedded', 'bg_autocal', 'all_embedded', or 'all_autocal'."
        )

    # ── Load and calibrate each sample spectrum ───────────────────
    spectra_dict = {}
    sub_spectra_dict = {}
    bg_aligned_dict = {}

    for label, path in spectra_files.items():
        raw = Spectrum.from_file(path)

        if cal_source in ("bg_embedded", "bg_autocal"):
            # Transfer BG calibration to sample
            raw, diag = _transfer_bg_calibration(
                bg_master, raw, label=label, verbose=verbose,
            )
            diag["cal_source"] = cal_source
            cal_diagnostics[label] = diag

        elif cal_source == "all_embedded":
            # Trust whatever embedded cal is in the file
            if raw.is_calibrated:
                edges = np.asarray(raw.bin_edges_kev, dtype=float)
                gain = float(np.median(np.diff(edges)))
            else:
                gain = np.nan
            cal_diagnostics[label] = {
                "label": label,
                "status": "ok" if raw.is_calibrated else "uncalibrated",
                "cal_source": cal_source,
                "cal_mode": "embedded",   # backward compat key
                "n_channels": len(raw.counts_vals),
                "gain": gain,
                "offset": float(edges[0]) if raw.is_calibrated else np.nan,
            }

        elif cal_source == "all_autocal":
            raw, diag = _autocalibrate_spectrum(raw, config, label=label)
            diag["cal_source"] = cal_source
            cal_diagnostics[label] = diag

        # ── Grid alignment and background subtraction ────────────
        if grid_align == "bg_to_sample":
            bg_on_grid = bg_master.rebin_like(raw, zero_pad_warnings=zero_pad)
            sample_on_grid = raw
        elif grid_align == "sample_to_bg":
            sample_on_grid = raw.rebin(bg_master.bin_edges_kev, zero_pad_warnings=zero_pad)
            bg_on_grid = bg_master
        else:
            raise ValueError(
                f"Unknown grid_align={grid_align!r}. "
                "Use 'bg_to_sample' or 'sample_to_bg'."
            )

        spectra_dict[label] = sample_on_grid
        bg_aligned_dict[label] = bg_on_grid
        sub_spectra_dict[label] = subtract_background(sample_on_grid, bg_on_grid)

    # ── Gain consistency check ───────────────────────────────────
    max_spread = float(getattr(config, "cal_gain_consistency_max_spread", 0.15))
    gain_check = validate_gain_consistency(cal_diagnostics, max_spread=max_spread)
    cal_diagnostics["_gain_check"] = gain_check
    cal_diagnostics["_grid_align"] = grid_align

    # ── Print report ─────────────────────────────────────────────
    if verbose:
        print_calibration_report(cal_diagnostics, gain_check)

    return spectra_dict, sub_spectra_dict, bg_aligned_dict, cal_diagnostics


# ═════════════════════════════════════════════════════════════════
# 2.  PEAK FINDING
# ═════════════════════════════════════════════════════════════════

def get_energies(sample_spec, snr=5.0, verbose=True, plot=False):
    """
    Detect peaks using becquerel's GaussianPeakFilter + PeakFinder.
    """
    if sample_spec is None:
        raise ValueError("get_energies: sample_spec is None.")

    snr = float(snr)
    kernel = bq.GaussianPeakFilter(662, 3, fwhm_at_0=0.2)

    n_chan = len(sample_spec.counts_vals)
    print(f"    Building {n_chan}×{n_chan} kernel matrix ... ", end="", flush=True)
    t0 = time.time()
    finder = bq.PeakFinder(sample_spec, kernel)
    dt = time.time() - t0
    print(f"done {dt:.1f}s")

    finder.reset()
    finder.find_peaks(min_snr=snr, xmin=sample_spec.bin_edges_kev[0])

    energies = np.take(sample_spec.bin_centers_kev, finder.centroids)
    energies = np.round(energies, 2)

    if verbose:
        print(f"    Detected {len(energies)} peaks: {energies}")

    if plot:
        plot_peakfinder_diagnostics(sample_spec, finder)

    return energies


def find_peaks(spectra_dict, sub_spectra_dict, config):
    """
    Run peak finding on spec_sub (always) and spec_raw (optionally).
    """
    snr = float(config.peakfinder_snr)
    verbose = bool(config.peakfinder_verbose)
    plot = bool(config.peakfinder_plot)
    plot_raw = bool(getattr(config, "peakfinder_plot_raw", False))
    plot_sub = bool(getattr(config, "peakfinder_plot_sub", True))
    do_raw = bool(getattr(config, "peakfinder_find_raw", True))

    raw_energies = {}
    sub_energies = {}
    total = len(spectra_dict)

    for i, label in enumerate(spectra_dict, 1):
        spec_raw = spectra_dict[label]
        spec_sub = sub_spectra_dict[label]

        print(f"[{i}/{total}] Peak-finding on spec_sub for '{label}' ...")
        sub_energies[label] = get_energies(
            spec_sub, snr=snr, verbose=verbose,
            plot=(plot and plot_sub),
        )

        if do_raw:
            print(f"[{i}/{total}] Peak-finding on spec_raw for '{label}' ...")
            raw_energies[label] = get_energies(
                spec_raw, snr=snr, verbose=verbose,
                plot=(plot and plot_raw),
            )
        else:
            raw_energies[label] = np.array([])

    print("Peak finding complete.")
    return raw_energies, sub_energies


# ═════════════════════════════════════════════════════════════════
# 3.  COMBINE PEAK SETS
# ═════════════════════════════════════════════════════════════════

def combine_filtered_energies(raw_dict, sub_dict, lower_limit, upper_limit, delta_e=1.0):
    """Classify peaks into sub_peaks, raw_only, and all_peaks."""
    result = {}
    all_specs = set(raw_dict) | set(sub_dict)

    for spec in all_specs:
        raw_peaks = sorted(float(e) for e in raw_dict.get(spec, [])
                           if lower_limit <= e <= upper_limit)
        sub_peaks = sorted(float(e) for e in sub_dict.get(spec, [])
                           if lower_limit <= e <= upper_limit)

        raw_only = [round(e, 2) for e in raw_peaks
                    if not any(abs(e - s) <= delta_e for s in sub_peaks)]

        sub_peaks = merge_close(sub_peaks, delta_e)
        raw_only = merge_close(raw_only, delta_e)
        all_peaks = merge_close(sorted(set(raw_peaks + sub_peaks)), delta_e)

        result[spec] = {"sub_peaks": sub_peaks, "raw_only": raw_only, "all_peaks": all_peaks}

    return result


def combine_peaks(raw_dict, sub_dict, config):
    return combine_filtered_energies(
        raw_dict, sub_dict,
        lower_limit=config.lower_energy,
        upper_limit=config.upper_energy,
        delta_e=config.delta_e,
    )


# ═════════════════════════════════════════════════════════════════
# 4.  GET COUNTS
# ═════════════════════════════════════════════════════════════════

def _finalize_counts(counts, uncs, energies, config):
    counts = np.asarray(counts, dtype=float)
    uncs = np.asarray(uncs, dtype=float)
    energies = np.asarray(energies, dtype=float)

    if config.count_round_counts:
        counts = np.rint(counts).astype(float)

    if config.count_repair_uncs_with_sqrtN:
        poisson_floor = np.sqrt(np.maximum(np.abs(counts), 1.0))
        bad = (uncs <= 0) | ~np.isfinite(uncs)
        # v0.9.7: Also cap uncertainties that exceed 3× Poisson.
        # When PeakFinder's Gaussian fit fails (e.g. broad peak on structured
        # continuum), it reports unc >> sqrt(N). The Poisson uncertainty is
        # the minimum statistical uncertainty — the fit can't be worse than
        # "I just counted photons." Capping prevents bad Gaussian fits from
        # killing downstream scores via artificially huge uncertainties.
        overestimated = np.isfinite(uncs) & (uncs > 0) & (uncs > poisson_floor * 3.0)
        n_bad = int(bad.sum())
        n_over = int(overestimated.sum())
        if n_bad > 0 or n_over > 0:
            logger.info(f"Count unc repair: {n_bad} bad (<=0/NaN), "
                        f"{n_over} overestimated (>3x sqrtN) -> capped at 3x sqrtN")
        uncs = np.where(bad, poisson_floor, uncs)
        uncs = np.where(overestimated, poisson_floor * 3.0, uncs)

    if config.count_drop_nonpositive:
        keep = counts > 0
        return counts[keep], uncs[keep], energies[keep]

    return counts, uncs, energies


def _run_pf(spectrum, energies, background, config):
    if pf is None:
        raise ImportError("PF.py not available.")
    if not energies:
        return np.array([]), np.array([]), np.array([])
    obj = pf.PF(source_energies=list(energies), spectrum=spectrum, background=background)
    c, u = obj.get_counts()
    return _finalize_counts(c, u, energies, config)


def _run_sideband(spectrum, energies, background, config):
    if sb_module is None:
        raise ImportError("SideBand.py not available.")
    if not energies:
        return np.array([]), np.array([]), np.array([])
    sb_obj = sb_module.SideBand(
        spec=spectrum, env_bg=background,
        e_peaks=list(energies), sub_type=int(config.sideband_sub_type),
    )
    c, u = sb_obj.get_counts(verbose=bool(config.sideband_verbose))
    return _finalize_counts(c, u, energies, config)


def _run_interp(spectrum, energies, background, config):
    if interp_module is None:
        raise ImportError("interpolation_ROI.py not available.")
    if not energies:
        return np.array([]), np.array([]), np.array([])
    roi_obj = interp_module.ROI(
        spec=spectrum, bg=background,
        energy_peaks=[np.asarray(energies, dtype=float)],
        sub_type=int(config.interp_sub_type),
        poly_degree=int(config.interp_poly_degree),
    )
    c, u = roi_obj.get_counts(labels=["set1"], verbose=bool(config.interp_verbose))
    return _finalize_counts(c, u, energies, config)


_METHOD_RUNNERS = {
    "pf": _run_pf,
    "sideband": _run_sideband,
    "sb": _run_sideband,
    "interpolation": _run_interp,
    "interp": _run_interp,
}


def get_counts(combined_energy_dict, spectra_dict, bg_aligned_dict, config):
    results = {}
    for method_name in config.methods:
        method_key = method_name.strip().lower()
        if method_key not in _METHOD_RUNNERS:
            raise ValueError(f"Unknown counting method: '{method_name}'.")

        runner = _METHOD_RUNNERS[method_key]
        counts_dict = {}
        uncs_dict = {}

        for label, energy_sets in combined_energy_dict.items():
            spec_raw = spectra_dict[label]
            aligned_bg = bg_aligned_dict[label]

            sub_peaks = list(energy_sets.get("sub_peaks", []))
            raw_only = list(energy_sets.get("raw_only", []))
            all_peaks = list(energy_sets.get("all_peaks", []))

            print(f"  {method_name} counting '{label}': "
                  f"{len(sub_peaks)} sub, {len(raw_only)} raw_only, {len(all_peaks)} all ...")

            c_sub, u_sub, e_sub = runner(spec_raw, sub_peaks, aligned_bg, config)
            c_raw, u_raw, e_raw = runner(spec_raw, raw_only, aligned_bg, config)
            c_all, u_all, e_all = runner(spec_raw, all_peaks, aligned_bg, config)

            combined_energy_dict[label]["sub_peaks"] = e_sub.tolist()
            combined_energy_dict[label]["raw_only"] = e_raw.tolist()
            combined_energy_dict[label]["all_peaks"] = e_all.tolist()

            counts_dict[label] = {"sub_peaks": c_sub, "raw_only": c_raw, "all_peaks": c_all}
            uncs_dict[label] = {"sub_peaks": u_sub, "raw_only": u_raw, "all_peaks": u_all}

        results[method_name] = (counts_dict, uncs_dict)

    return results


# ═════════════════════════════════════════════════════════════════
# 5.  ORCHESTRATOR
# ═════════════════════════════════════════════════════════════════

def run_peak_extraction(spectra_files, background_file, config):
    """
    Full peak layer: load → calibrate → peak find → combine → count.

    Returns dict with spectra, counts, AND calibration diagnostics.
    """
    print("── Loading spectra ──")
    spectra_dict, sub_spectra_dict, bg_aligned_dict, cal_diagnostics = load_spectra(
        spectra_files, background_file, config
    )

    print("── Finding peaks ──")
    raw_energies, sub_energies = find_peaks(spectra_dict, sub_spectra_dict, config)

    print("── Combining peak sets ──")
    combined = combine_peaks(raw_energies, sub_energies, config)
    for label, d in combined.items():
        print(f"  {label}: {len(d['sub_peaks'])} sub, {len(d['raw_only'])} raw_only, {len(d['all_peaks'])} all")

    print(f"── Counting peaks ({', '.join(config.methods)}) ──")
    counts = get_counts(combined, spectra_dict, bg_aligned_dict, config)

    peak_tables = {
        "combined_peaks": combined,
        "counts": counts,
        "spectra_raw": spectra_dict,
        "spectra_sub": sub_spectra_dict,
        "bg_aligned": bg_aligned_dict,
        "cal_diagnostics": cal_diagnostics,
    }

    print("── Peak extraction complete ──")
    return peak_tables


# ═════════════════════════════════════════════════════════════════
# 6.  ESCAPE PEAKS
# ═════════════════════════════════════════════════════════════════

def find_escape_peaks(
    combined_peaks: dict,
    delta_e: float = 1.0,
    sigma_match: float = None,
) -> dict:
    """
    Scan detected peak energies for single-escape and double-escape candidates.

    Parameters
    ----------
    combined_peaks : dict
        {spec_label: {"sub_peaks": [...], "raw_only": [...], "all_peaks": [...]}}
    delta_e : float
        Maximum search radius (keV) for SE/DE matching.
    sigma_match : float, optional
        If provided, computes a Gaussian quality factor for each match:
            q = exp(-0.5 * (offset / sigma_match)^2)
        where offset = |E_detected - E_expected|.
        When None, q defaults to 1.0 for all matches (old behaviour).

    Returns
    -------
    dict : {spec_label: {E_detected: {"EscapeType": str,
                                       "ParentEnergy": float,
                                       "PeakDomain": str,
                                       "Quality_q": float,
                                       "Offset_keV": float}}}
    """
    import math

    escape_dict = {}
    for spec_label, peak_sets in combined_peaks.items():
        sub_peaks = set(peak_sets.get("sub_peaks", []))
        raw_only = set(peak_sets.get("raw_only", []))
        all_peaks = sorted(peak_sets.get("all_peaks", []))

        spec_escapes = {}
        parents = [E for E in all_peaks if E > 1022.0]

        for E_parent in parents:
            se_target = E_parent - 511.0
            de_target = E_parent - 1022.0

            for E_det in all_peaks:
                if E_det >= E_parent:
                    continue

                if any(abs(E_det - s) <= delta_e for s in sub_peaks):
                    domain = "sub"
                elif any(abs(E_det - r) <= delta_e for r in raw_only):
                    domain = "raw"
                else:
                    domain = "sub"

                # Check single escape
                se_offset = abs(E_det - se_target)
                if se_offset <= delta_e and E_det not in spec_escapes:
                    q = (math.exp(-0.5 * (se_offset / sigma_match) ** 2)
                         if sigma_match and sigma_match > 0
                         else 1.0)
                    spec_escapes[E_det] = {
                        "EscapeType": "single",
                        "ParentEnergy": E_parent,
                        "PeakDomain": domain,
                        "Quality_q": q,
                        "Offset_keV": se_offset,
                    }

                # Check double escape
                de_offset = abs(E_det - de_target)
                if de_offset <= delta_e and E_det not in spec_escapes:
                    q = (math.exp(-0.5 * (de_offset / sigma_match) ** 2)
                         if sigma_match and sigma_match > 0
                         else 1.0)
                    spec_escapes[E_det] = {
                        "EscapeType": "double",
                        "ParentEnergy": E_parent,
                        "PeakDomain": domain,
                        "Quality_q": q,
                        "Offset_keV": de_offset,
                    }

        escape_dict[spec_label] = spec_escapes

    return escape_dict
