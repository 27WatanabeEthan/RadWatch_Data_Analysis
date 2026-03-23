"""
Miscellaneous helper functions for the NAA pipeline.

Centralises small utilities used across multiple modules so that
naa_nuclear_data, naa_isotope_layer, naa_scoring, and naa_quantification
can all import from here without circular dependencies.

ALL small helpers live here — do not redefine as_list, as_float,
br_to_frac, or parse_dt in other modules.
"""

import re
import ast
import numpy as np
import pandas as pd
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
from pathlib import Path
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


# ─── regex for isotope name parsing ──────────────────────────────────
_ISO_RE = re.compile(r"^([A-Za-z]+)-?(\d+)(m?)$", re.IGNORECASE)


# =====================================================================
#  Generic data helpers (used everywhere)
# =====================================================================

def as_list(x) -> List[Any]:
    """Coerce anything to a flat list. Handles None, scalars, arrays,
    stringified lists like '[1,2,3]', and pd.Series."""
    if x is None:
        return []
    if isinstance(x, str):
        s = x.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                v = ast.literal_eval(s)
                return list(v) if isinstance(v, (list, tuple, np.ndarray)) else []
            except Exception:
                return []
        return [x]
    if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
        return list(x)
    try:
        return list(x)
    except Exception:
        return [x]


def as_float(x, default=np.nan) -> float:
    """Convert to float; return default if non-finite or unconvertible."""
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def br_to_frac(br: float) -> float:
    """Convert branching ratio to fraction.
    Accepts 0..100 (percent) or 0..1 (fraction).
    Returns value in 0..1 range, or np.nan if invalid."""
    if not np.isfinite(br) or br <= 0:
        return np.nan
    return br / 100.0 if br > 1.0 else br


# =====================================================================
#  Datetime helpers
# =====================================================================

_TIME_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
]


def parse_dt(t) -> Optional[datetime]:
    """Parse a time value into a datetime. Accepts datetime, str, or None.
    Returns None on failure (does not raise)."""
    if t is None:
        return None
    if isinstance(t, datetime):
        return t
    if isinstance(t, str):
        s = t.strip()
        if not s:
            return None
        # Try fromisoformat first (fast)
        try:
            return datetime.fromisoformat(s)
        except Exception:
            pass
        for fmt in _TIME_FORMATS:
            try:
                return datetime.strptime(s, fmt)
            except Exception:
                continue
    return None


def parse_time(t: Union[datetime, str]) -> datetime:
    """Parse a time value into a datetime. Raises on failure."""
    result = parse_dt(t)
    if result is not None:
        return result
    fmt_list = ", ".join(_TIME_FORMATS)
    raise ValueError(
        f"Could not parse time '{t}'. Expected formats: {fmt_list}"
    )


# =====================================================================
#  Isotope name helpers
# =====================================================================

def parse_isotope(iso_name: str) -> Tuple[Optional[str], Optional[int], bool]:
    """Parse isotope names like 'Cs-137', 'Cs137', 'Na24', 'Tc99m'.
    Returns (element, mass, is_metastable)."""
    if not isinstance(iso_name, str):
        return None, None, False

    s = iso_name.strip().replace("_", "").replace(" ", "").replace("-", "")
    if not s:
        return None, None, False

    is_meta = s.endswith("m") or s.endswith("M")
    if is_meta:
        s = s[:-1]

    m = re.match(r"^([A-Za-z]+)(\d+)$", s)
    if not m:
        return None, None, is_meta

    elt, mass = m.groups()
    return elt.capitalize(), int(mass), is_meta


def normalise_isotope_name(iso_name: str) -> str:
    """Normalise to 'El123' or 'El123m' format."""
    elt, mass, meta = parse_isotope(iso_name)
    if elt is None or mass is None:
        return str(iso_name).strip()
    return f"{elt}{mass}{'m' if meta else ''}"


def isotope_to_upper(iso_name: str) -> str:
    """Normalise to all-caps format (e.g., 'NA24')."""
    elt, mass, meta = parse_isotope(iso_name)
    if elt is None or mass is None:
        return re.sub(r"[^A-Za-z0-9]", "", str(iso_name)).upper()
    return f"{elt.upper()}{mass}{'M' if meta else ''}"


# =====================================================================
#  Nuclear-reaction parent helpers
# =====================================================================

def get_ng_parent(iso_name: str) -> Optional[str]:
    """Return the (n,g) capture parent: El-(A-1)."""
    elt, mass, is_meta = parse_isotope(iso_name)
    if elt is None or mass is None or mass <= 1 or is_meta:
        return None
    return f"{elt}{mass - 1}"


def get_np_parent(iso_name: str) -> Optional[str]:
    """Return the (n,p) reaction parent from naa_np_reactions LUT."""
    try:
        from NAA import naa_np_reactions as npr
    except ImportError:
        try:
            import naa_np_reactions as npr
        except ImportError:
            return None

    key = isotope_to_upper(iso_name)
    result = npr.np_reaction(key)
    if result is None:
        return None
    return normalise_isotope_name(result)


# =====================================================================
#  Numeric / data helpers
# =====================================================================

def safe_divide(numerator: float, denominator: float,
                default: float = 0.0) -> float:
    """Divide safely; return default if denominator is zero or NaN."""
    if denominator == 0 or not np.isfinite(denominator):
        return default
    return numerator / denominator


def extract_nominal_float(val) -> float:
    """Convert NNDC-style strings like '12.3(4)' to float."""
    try:
        s = str(val).replace("(", "").replace(")", "").replace("+/-", "±")
        if "±" in s:
            s = s.split("±")[0].strip()
        return float(s)
    except (ValueError, TypeError):
        return np.nan


def merge_close(vals, tol: float) -> list:
    """Merge values within ±tol by averaging consecutive close values."""
    if not vals:
        return []
    vals = sorted(vals)
    merged = [vals[0]]
    for v in vals[1:]:
        if abs(v - merged[-1]) <= tol:
            merged[-1] = round((merged[-1] + v) / 2, 3)
        else:
            merged.append(round(v, 3))
    return merged


def merge_dicts(dicts: Iterable[Dict[Any, Any]]) -> Dict[Any, Any]:
    """Merge multiple dictionaries; later keys overwrite earlier ones."""
    result: Dict[Any, Any] = {}
    for d in dicts:
        result.update(d)
    return result


# =====================================================================
#  DataFrame helpers
# =====================================================================

def dict_to_dataframe(result_dict: Dict[str, list]) -> pd.DataFrame:
    """Flatten {spectrum_label: [row_dict, ...]} → single DataFrame."""
    rows = []
    for label, entries in result_dict.items():
        for entry in entries:
            entry["Spectrum"] = label
            rows.append(entry)
    return pd.DataFrame(rows)


# =====================================================================
#  File / path helpers
# =====================================================================

def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


# =====================================================================
#  Efficiency caching
# =====================================================================

def make_eff_cache(eff_func: Any):
    """
    Return get_eff_cached(E) -> (eff, eff_err) with memoization.

    Supports two interfaces:
      A) eff_func.get_eff(E), eff_func.get_eff_error(E)
      B) eff_func(E)  (callable only; error assumed 0)
    """
    cache: Dict[float, Tuple[float, float]] = {}

    def _eval_eff(E: float) -> Tuple[float, float]:
        if hasattr(eff_func, "get_eff"):
            eff_val = float(eff_func.get_eff(E))
            eff_err = float(getattr(eff_func, "get_eff_error", lambda _E: 0.0)(E))
            return eff_val, eff_err
        eff_val = float(eff_func(E))
        return eff_val, 0.0

    def get_eff_cached(E) -> Tuple[float, float]:
        if eff_func is None:
            return 1.0, 0.0
        try:
            E = float(E)
        except Exception:
            return 1.0, 0.0

        if E not in cache:
            try:
                eff_val, eff_err = _eval_eff(E)
                if not np.isfinite(eff_val) or eff_val <= 0:
                    eff_val = 1.0
                if not np.isfinite(eff_err) or eff_err < 0:
                    eff_err = 0.0
                eff_val = float(np.clip(eff_val, 1e-12, 1.0))
                cache[E] = (eff_val, eff_err)
            except Exception:
                cache[E] = (1.0, 0.0)

        return cache[E]

    return get_eff_cached


# =====================================================================
#  Spectrum suitability scoring for isotope detection
# =====================================================================

def spectrum_suitability(
    half_life_s: float,
    irr_duration_s: float,
    decay_s: float,
    livetime_s: float,
    max_half_lives: float = 20.0,
) -> float:
    """
    Score how suitable a spectrum is for detecting an isotope.

    Considers:
      1. Signal preservation: buildup × survival.
      2. Timing sweet-spot: penalises extreme n_hl.
      3. S/B advantage: later spectra have less Compton background
         from short-lived isotopes — important for long-lived targets.

    Parameters
    ----------
    half_life_s : float
        Isotope half-life in seconds.
    irr_duration_s : float
        Irradiation duration in seconds.
    decay_s : float
        Decay time from end-of-irradiation to spectrum start (seconds).
    livetime_s : float
        Spectrum live-time in seconds.
    max_half_lives : float
        Hard cut-off — isotope is effectively dead beyond this.

    Returns
    -------
    float in [0, 1].  Higher = more suitable.
    """
    if half_life_s is None or not np.isfinite(half_life_s) or half_life_s <= 0:
        return 0.0

    lam = np.log(2.0) / half_life_s
    n_hl = decay_s / half_life_s if half_life_s > 0 else np.inf

    if not np.isfinite(n_hl) or n_hl > max_half_lives:
        return 0.0

    # Buildup during irradiation
    buildup = 1.0 - np.exp(-lam * max(irr_duration_s, 0.0))

    # Survival through decay period
    survival = np.exp(-lam * max(decay_s, 0.0))

    signal = float(buildup * survival)
    if signal < 1e-15:
        return 0.0

    # Timing sweet-spot: prefer 0.3 – 5 half-lives of decay
    if n_hl <= 5.0:
        timing = 1.0
    elif n_hl <= 10.0:
        timing = float(np.exp(-0.3 * (n_hl - 5.0)))
    else:
        timing = float(np.exp(-0.6 * (n_hl - 5.0)))

    # S/B advantage for later spectra.
    # Key physics: short-lived isotopes (Na24, K42, …) create Compton
    # continuum that masks weaker long-lived peaks.  In later spectra
    # this background decays away, improving S/B for long-lived targets.
    # This factor only matters when n_hl < 1 (isotope barely decays
    # between spectra, but background does).
    sb_boost = 0.0
    if n_hl < 1.0:
        bg_hl = 12.0 * 3600.0          # ~12 h representative BG half-life
        bg_lam = np.log(2.0) / bg_hl
        bg_survival = np.exp(-bg_lam * max(decay_s, 0.0))
        # log-scale improvement, capped at 1.0
        sb_boost = min(np.log10(1.0 / max(bg_survival, 1e-30)) / 10.0, 1.0)

    score = signal * timing * (1.0 + sb_boost)

    return float(np.clip(score, 0.0, 1.0))


def select_best_spectrum(
    half_life_s: float,
    spec_timing: dict,
    irr_duration_s: float,
) -> Tuple[str, float, str]:
    """
    Pick the optimal measurement spectrum for an isotope.

    Parameters
    ----------
    half_life_s : float
        Isotope half-life in seconds.
    spec_timing : dict
        {spec_label: {"decay_s": float, "livetime_s": float}}
    irr_duration_s : float
        Irradiation duration in seconds.

    Returns
    -------
    (best_spec_label, best_score, reason_str)
    """
    if half_life_s is None or not np.isfinite(half_life_s) or half_life_s <= 0:
        return ("", 0.0, "invalid half-life")

    scores = {}
    for label, tinfo in spec_timing.items():
        ds = float(tinfo.get("decay_s", 0.0))
        lt = float(tinfo.get("livetime_s", 0.0))
        scores[label] = spectrum_suitability(
            half_life_s, irr_duration_s, ds, lt,
        )

    if not scores:
        return ("", 0.0, "no spectra")

    best = max(scores, key=scores.get)
    best_score = scores[best]
    n_hl_best = spec_timing[best]["decay_s"] / half_life_s

    # Build reason string
    if half_life_s < 3600:
        reason = "short-lived — earliest spectrum preserves signal"
    elif half_life_s < 86400 * 3:
        if n_hl_best < 3:
            reason = "medium-lived — good signal & timing"
        else:
            reason = "medium-lived — some decay but acceptable"
    elif half_life_s < 86400 * 30:
        reason = "long-lived — later spectrum reduces short-lived background"
    else:
        reason = "very long-lived — all spectra similar, latest has best S/B"

    return (best, best_score, reason)


# =====================================================================
#  Formatting helpers
# =====================================================================

def format_halflife(hl_s: float) -> str:
    """Format a half-life in seconds to a human-readable string."""
    if hl_s is None or not np.isfinite(hl_s) or hl_s <= 0:
        return "?"
    if hl_s < 60:
        return f"{hl_s:.1f}s"
    if hl_s < 3600:
        return f"{hl_s / 60:.1f}m"
    if hl_s < 86400:
        return f"{hl_s / 3600:.1f}h"
    if hl_s < 3.156e7:
        return f"{hl_s / 86400:.1f}d"
    return f"{hl_s / 3.156e7:.1f}y"


def match_tolerance(energy_keV: float, delta_e: float = 5.0) -> float:
    """
    Energy-dependent peak-to-line matching tolerance.

    Accounts for calibration transfer residuals that grow with energy:
      - E < 400 keV:  delta_e (typically 5.0 keV)
      - 400-800 keV:  max(delta_e, 5.5 keV)
      - E > 800 keV:  max(delta_e, E × 0.005) — scales to ±0.5%

    Examples at delta_e=5.0:
      500 keV → 5.5, 1000 → 5.0, 1200 → 6.0, 1500 → 7.5 keV
    """
    if energy_keV < 400:
        return delta_e
    elif energy_keV < 800:
        return max(delta_e, 5.5)
    else:
        return max(delta_e, energy_keV * 0.005)


# =====================================================================
#  Adaptive tolerance from calibration residuals
# =====================================================================

def adaptive_tolerance(
    cal_matches: list,
    confidence: float = 3.0,
    ext_factor: float = 5.0,
    mad_floor: float = 0.3,
    delta_e_floor: float = 2.0,
    delta_e_cap: float = 12.0,
    verbose: bool = True,
) -> dict:
    """
    Derive energy-matching parameters from calibration anchor residuals.

    Instead of hardcoding delta_e=5.0 and sigma_match=2.0, this function
    computes them from the actual offset distribution of known anchor lines.

    Parameters
    ----------
    cal_matches : list of (E_lib, E_det, residual, spectrum) tuples
        Output of ``run_calibration_diagnostic()`` or equivalent.
        Each residual = E_detected - E_library (signed, keV).
    confidence : float
        Number of MADs beyond the median offset for delta_e (default 3.0).
        Higher = wider tolerance = fewer misses but more false matches.
    ext_factor : float
        Number of MADs for delta_e_ext (extended search, default 5.0).
    mad_floor : float
        Minimum MAD (keV). Prevents collapse to zero when all residuals
        are identical (e.g. only 2 anchors with same offset).
    delta_e_floor : float
        Absolute minimum delta_e (keV). Safety net for excellent
        calibrations where the formula would give < 2 keV.
    delta_e_cap : float
        Absolute maximum delta_e (keV). Safety net for terrible
        calibrations — if you need > 12 keV tolerance, fix the
        calibration instead.
    verbose : bool
        Print the derived parameters.

    Returns
    -------
    dict with keys:
        delta_e       : float  — tight matching tolerance (keV)
        delta_e_ext   : float  — extended search radius (keV)
        sigma_match   : float  — Gaussian quality width (keV)
        median_offset : float  — systematic shift (signed, keV)
        mad           : float  — median absolute deviation of residuals
        n_anchors     : int    — number of anchors used
        method        : str    — "adaptive" or "fallback"

    Example
    -------
    >>> cal_matches = run_calibration_diagnostic(anchors, peaks, delta_e=6.0)
    >>> tol = adaptive_tolerance(cal_matches)
    >>> config.delta_e = tol["delta_e"]
    >>> # sigma_match = tol["sigma_match"]  for extended_line_search
    """
    # Fallback if not enough data
    if not cal_matches or len(cal_matches) < 2:
        result = {
            "delta_e": 5.0,
            "delta_e_ext": 6.0,
            "sigma_match": 2.0,
            "median_offset": 0.0,
            "mad": 2.0,
            "n_anchors": len(cal_matches) if cal_matches else 0,
            "method": "fallback",
        }
        if verbose:
            print(f"  adaptive_tolerance: <2 anchors, using fallback "
                  f"(delta_e={result['delta_e']:.1f}, "
                  f"sigma={result['sigma_match']:.1f})")
        return result

    residuals = np.array([m[2] for m in cal_matches], dtype=float)
    n = len(residuals)

    # Core statistics
    median_offset = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - median_offset)))
    mad = max(mad, mad_floor)

    # Derive parameters
    #   delta_e covers |median_offset| + confidence × MAD
    #   This accounts for both the systematic shift AND the spread
    raw_delta_e = abs(median_offset) + confidence * mad
    delta_e = float(np.clip(raw_delta_e, delta_e_floor, delta_e_cap))

    raw_delta_e_ext = abs(median_offset) + ext_factor * mad
    delta_e_ext = float(np.clip(raw_delta_e_ext, delta_e + 0.5, delta_e_cap + 2.0))

    # sigma_match = the actual spread (MAD), not the systematic offset
    # This is what the Gaussian quality factor should penalize against
    sigma_match = float(mad)

    result = {
        "delta_e": round(delta_e, 2),
        "delta_e_ext": round(delta_e_ext, 2),
        "sigma_match": round(sigma_match, 2),
        "median_offset": round(median_offset, 2),
        "mad": round(mad, 2),
        "n_anchors": n,
        "method": "adaptive",
    }

    if verbose:
        print(f"\n  adaptive_tolerance ({n} anchors):")
        print(f"    Median offset: {median_offset:+.2f} keV")
        print(f"    MAD:           {mad:.2f} keV")
        print(f"    delta_e:       {delta_e:.2f} keV  "
              f"(|offset| + {confidence}×MAD, "
              f"raw={raw_delta_e:.2f})")
        print(f"    delta_e_ext:   {delta_e_ext:.2f} keV  "
              f"(|offset| + {ext_factor}×MAD)")
        print(f"    sigma_match:   {sigma_match:.2f} keV  (= MAD)")

    return result


def extract_gain_map(spectra_dict: Dict[str, Any]) -> Dict[str, float]:
    """
    Extract gain (keV/channel) from loaded Spectrum objects.

    Used to build the gain_map parameter for apply_energy_correction().
    Spectra with the same gain share the same MCA calibration group and
    can inherit energy corrections from each other.

    Parameters
    ----------
    spectra_dict : dict
        {spec_label: becquerel.Spectrum} — raw loaded spectra.

    Returns
    -------
    dict
        {spec_label: gain_keV_per_ch}
    """
    gain_map = {}
    for label, spec in spectra_dict.items():
        try:
            cal = spec.bin_centers_kev
            if len(cal) > 1:
                gain_map[label] = float((cal[-1] - cal[0]) / (len(cal) - 1))
        except Exception:
            pass
    return gain_map


def apply_energy_correction(
    combined_peaks: Dict[str, Dict[str, list]],
    reference_lines: Optional[Dict[str, float]] = None,
    match_tolerance: float = 7.0,
    min_energy_span: float = 400.0,
    min_anchors_for_own_fit: int = 2,
    gain_map: Optional[Dict[str, float]] = None,
    gain_tolerance: float = 0.001,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Per-spectrum energy correction using selective anchor matching.

    Uses a small set of strong, well-separated reference gamma lines.
    Each detected peak can match at most ONE reference line (closest wins).

    Strategy:
      1. Match detected peaks to reference lines within ±match_tolerance.
      2. Deduplicate: if two references match the same detected peak, keep
         the closest reference. If two detected peaks match the same reference,
         keep the closest detected peak.
      3. If ≥min_anchors_for_own_fit anchors spanning ≥min_energy_span keV:
         linear fit (E_true = m*E_obs + c).
         If ≥2 anchors but narrow span: constant offset (median residual).
         If 1 anchor: constant offset from that single match.
         If 0 anchors: try same-gain inheritance (see step 3b).
      3b. Same-gain inheritance: if gain_map provided and a spectrum has <2
          anchors, inherit the correction (slope, intercept) from another
          spectrum with the same gain (within gain_tolerance relative).
      4. Apply correction to all peak domains IN PLACE.

    Parameters
    ----------
    combined_peaks : dict
        {spec_label: {"sub_peaks": [...], "raw_only": [...], "all_peaks": [...]}}
        Modified in place.
    reference_lines : dict, optional
        {name: energy_keV} of known reference gamma lines.
        If None, uses the v0.9.7 unified set (13 lines).
    match_tolerance : float
        Max distance (keV) between detected and reference energy for a match.
    min_energy_span : float
        Minimum span (keV) between lowest and highest anchor for linear fit.
    min_anchors_for_own_fit : int
        Minimum anchors for a spectrum to compute its own correction (default 2).
        Below this, inheritance is attempted.
    gain_map : dict, optional
        {spec_label: gain_keV_per_ch} — used for same-gain inheritance.
        Spectra with same gain (within gain_tolerance) share corrections.
    gain_tolerance : float
        Relative tolerance for gain matching (default 0.001 = 0.1%).
    verbose : bool
        Print per-spectrum diagnostics.

    Returns
    -------
    dict with correction metadata per spectrum.
    """
    if reference_lines is None:
        reference_lines = {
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

    results = {}
    total_corrected = 0

    # ── First pass: compute per-spectrum anchor matches and corrections ──
    for spec_label, peaks_dict in combined_peaks.items():
        all_peaks = np.array(peaks_dict.get('all_peaks', []), dtype=float)
        if len(all_peaks) == 0:
            continue

        # Step 1: Match each reference to nearest detected peak
        raw_matches = []  # [(ref_name, ref_E, det_E, det_idx, residual)]
        for name, ref_E in reference_lines.items():
            dists = np.abs(all_peaks - ref_E)
            best_idx = int(np.argmin(dists))
            if dists[best_idx] <= match_tolerance:
                det_E = float(all_peaks[best_idx])
                raw_matches.append((name, ref_E, det_E, best_idx, det_E - ref_E))

        # Step 2: Deduplicate by detected peak index
        by_det_idx: Dict[int, list] = {}
        for match in raw_matches:
            idx = match[3]
            if idx not in by_det_idx or abs(match[4]) < abs(by_det_idx[idx][4]):
                by_det_idx[idx] = match

        # Deduplicate by reference energy
        by_ref: Dict[float, list] = {}
        for match in by_det_idx.values():
            ref_E = match[1]
            if ref_E not in by_ref or abs(match[4]) < abs(by_ref[ref_E][4]):
                by_ref[ref_E] = match

        anchors = list(by_ref.values())
        anchors.sort(key=lambda m: m[1])

        # Step 3: Compute correction with outlier rejection
        n_anchors = len(anchors)
        if n_anchors >= min_anchors_for_own_fit:
            obs = np.array([m[2] for m in anchors])
            true = np.array([m[1] for m in anchors])
            resid_before = obs - true
            energy_span = float(true.max() - true.min())

            # 3a: Iterative outlier rejection — remove anchors whose
            # residual exceeds 2× MAD after fitting, then refit.
            # This catches wrong peak matches (e.g. 599 keV matched to 609 keV ref).
            working_anchors = list(anchors)
            for _round in range(2):  # max 2 rejection rounds
                if len(working_anchors) < min_anchors_for_own_fit:
                    break
                _obs = np.array([m[2] for m in working_anchors])
                _true = np.array([m[1] for m in working_anchors])
                _resid = _obs - _true

                if len(_obs) >= 2 and (float(_true.max() - _true.min()) >= min_energy_span):
                    _s, _c = np.polyfit(_obs, _true, 1)
                    _resid_fit = (_s * _obs + _c) - _true
                else:
                    _med = float(np.median(_resid))
                    _resid_fit = _resid - _med

                _mad = float(np.median(np.abs(_resid_fit - np.median(_resid_fit))))
                if _mad < 0.5:
                    _mad = 0.5  # floor to prevent division by near-zero
                _threshold = max(3.0 * _mad, 3.0)  # at least 3 keV

                keep = np.abs(_resid_fit) <= _threshold
                if keep.all():
                    break  # no outliers
                n_reject = (~keep).sum()
                if verbose and n_reject > 0:
                    rejected_names = [working_anchors[i][0] for i in range(len(working_anchors)) if not keep[i]]
                    print(f"  {spec_label}: rejecting {n_reject} outlier anchor(s): "
                          f"{rejected_names} (|resid| > {_threshold:.1f} keV)")
                working_anchors = [working_anchors[i] for i in range(len(working_anchors)) if keep[i]]

            anchors = working_anchors
            n_anchors = len(anchors)
            if n_anchors < min_anchors_for_own_fit:
                # Not enough anchors after rejection — try offset or inheritance
                if n_anchors == 1:
                    obs_val = anchors[0][2]
                    true_val = anchors[0][1]
                    offset = obs_val - true_val
                    results[spec_label] = {
                        "corrected": True, "method": f"offset ({offset:+.2f} keV)",
                        "slope": 1.0, "intercept": float(-offset),
                        "n_anchors": 1, "energy_span": 0.0,
                        "rms_before": abs(offset), "rms_after": 0.0,
                        "anchors": [(anchors[0][0], true_val, obs_val)],
                        "_needs_inheritance": True,
                    }
                else:
                    results[spec_label] = {
                        "corrected": False, "n_anchors": 0,
                        "_needs_inheritance": True,
                    }
                continue

            obs = np.array([m[2] for m in anchors])
            true = np.array([m[1] for m in anchors])
            resid_before = obs - true
            energy_span = float(true.max() - true.min())

            if energy_span >= min_energy_span and n_anchors >= 3:
                slope, intercept = np.polyfit(obs, true, 1)
                method = "linear"
            else:
                # Offset-only: safer when few anchors or narrow span
                offset = float(np.median(resid_before))
                slope = 1.0
                intercept = -offset
                method = f"offset ({offset:+.2f} keV)"

            resid_after = (slope * obs + intercept) - true
            rms_before = float(np.sqrt(np.mean(resid_before**2)))
            rms_after = float(np.sqrt(np.mean(resid_after**2)))

            # 3b: Minimum improvement gate — don't apply if correction
            # doesn't meaningfully improve RMS (avoids making things worse)
            if rms_after >= rms_before * 0.95:
                # Correction doesn't help enough — fall back to offset
                offset = float(np.median(resid_before))
                slope = 1.0
                intercept = -offset
                resid_after = (obs + (-offset)) - true  # recalc
                rms_after = float(np.sqrt(np.mean(resid_after**2)))
                method = f"offset ({offset:+.2f} keV, linear rejected)"

            results[spec_label] = {
                "corrected": True, "method": method,
                "slope": float(slope), "intercept": float(intercept),
                "n_anchors": n_anchors,
                "energy_span": energy_span,
                "rms_before": rms_before, "rms_after": rms_after,
                "anchors": [(name, ref_E, det_E) for name, ref_E, det_E, _, _ in anchors],
                "_needs_inheritance": False,
            }
        elif n_anchors == 1:
            # Single anchor — use offset, but flag for potential inheritance
            obs_val = anchors[0][2]
            true_val = anchors[0][1]
            offset = obs_val - true_val
            results[spec_label] = {
                "corrected": True, "method": f"offset ({offset:+.2f} keV)",
                "slope": 1.0, "intercept": float(-offset),
                "n_anchors": 1,
                "energy_span": 0.0,
                "rms_before": abs(offset), "rms_after": 0.0,
                "anchors": [(anchors[0][0], true_val, obs_val)],
                "_needs_inheritance": True,  # prefer inherited if available
            }
        else:
            results[spec_label] = {
                "corrected": False, "n_anchors": 0,
                "_needs_inheritance": True,
            }

    # ── Second pass: same-gain inheritance for weak spectra ──
    if gain_map:
        # Find "donor" spectra (good correction, ≥min_anchors)
        donors = {
            label: r for label, r in results.items()
            if r.get("corrected") and r.get("n_anchors", 0) >= min_anchors_for_own_fit
        }

        for spec_label, spec_result in results.items():
            if not spec_result.get("_needs_inheritance"):
                continue
            if spec_label not in gain_map:
                continue

            spec_gain = gain_map[spec_label]

            # Find best donor with matching gain
            best_donor = None
            best_n_anchors = 0
            for donor_label, donor_result in donors.items():
                if donor_label not in gain_map:
                    continue
                donor_gain = gain_map[donor_label]
                rel_diff = abs(spec_gain - donor_gain) / max(spec_gain, donor_gain, 1e-12)
                if rel_diff <= gain_tolerance and donor_result["n_anchors"] > best_n_anchors:
                    best_donor = donor_label
                    best_n_anchors = donor_result["n_anchors"]

            if best_donor is not None:
                donor_r = donors[best_donor]
                if verbose:
                    print(f"  {spec_label}: inheriting correction from {best_donor} "
                          f"(same gain {gain_map[spec_label]:.4f}, "
                          f"{donor_r['n_anchors']} anchors)")

                results[spec_label] = {
                    "corrected": True,
                    "method": f"inherited from {best_donor}",
                    "slope": donor_r["slope"],
                    "intercept": donor_r["intercept"],
                    "n_anchors": spec_result.get("n_anchors", 0),
                    "donor": best_donor,
                    "donor_n_anchors": donor_r["n_anchors"],
                    "energy_span": donor_r.get("energy_span", 0),
                    "rms_before": spec_result.get("rms_before", 0),
                    "rms_after": donor_r.get("rms_after", 0),
                    "anchors": spec_result.get("anchors", []),
                    "_needs_inheritance": False,
                }
            elif verbose and not spec_result.get("corrected"):
                print(f"  {spec_label}: {spec_result.get('n_anchors', 0)} anchors, "
                      f"no same-gain donor — no correction")

    # ── Third pass: apply corrections to peak data ──
    for spec_label, spec_result in results.items():
        if not spec_result.get("corrected"):
            continue

        peaks_dict = combined_peaks.get(spec_label)
        if peaks_dict is None:
            continue

        slope = spec_result["slope"]
        intercept = spec_result["intercept"]
        n_spec = 0
        for domain in ["sub_peaks", "raw_only", "all_peaks"]:
            if domain in peaks_dict and peaks_dict[domain]:
                old = np.array(peaks_dict[domain], dtype=float)
                peaks_dict[domain] = (slope * old + intercept).tolist()
                n_spec += len(old)

        spec_result["n_peaks"] = n_spec
        total_corrected += n_spec

        if verbose:
            method = spec_result["method"]
            n_a = spec_result["n_anchors"]
            rms_b = spec_result.get("rms_before", 0)
            rms_a = spec_result.get("rms_after", 0)
            print(f"  {spec_label}: {n_a} anchors, {method}, "
                  f"RMS {rms_b:.2f} → {rms_a:.2f} keV, {n_spec} peaks corrected")

    # Clean up internal flags
    for r in results.values():
        r.pop("_needs_inheritance", None)

    overall_corrected = any(r.get("corrected", False) for r in results.values())
    corr_results = [r for r in results.values() if r.get("corrected")]
    return {
        "corrected": overall_corrected,
        "per_spectrum": results,
        "n_peaks": total_corrected,
        "mean_rms_before": float(np.mean([r["rms_before"] for r in corr_results])) if corr_results else 0,
        "mean_rms_after": float(np.mean([r["rms_after"] for r in corr_results])) if corr_results else 0,
    }
