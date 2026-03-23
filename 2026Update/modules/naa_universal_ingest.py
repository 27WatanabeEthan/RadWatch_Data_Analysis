"""
Universal data ingestion for the NAA pipeline.

Provides a common ``UniversalSample`` representation that normalises
spectrum data from multiple sources — ORTEC ``.Spe`` directories, UCB Lab 7
Excel workbooks (with pre-extracted peak lists), and UCB Lab 11 Excel
workbooks (raw channel counts with per-channel uncertainty).

Each ingestor returns ``List[UniversalSample]`` so that downstream pipeline
code never needs to know the original file format.

Usage::

    from naa_universal_ingest import ingest_auto, print_ingestion_report

    samples = ingest_auto("path/to/data.xlsx")
    print_ingestion_report(samples)

    # Or use format-specific ingestors:
    from naa_universal_ingest import (
        ingest_spe_directory,
        ingest_lab7_excel,
        ingest_lab11_excel,
    )
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "SpectrumData",
    "TimingInfo",
    "UniversalSample",
    "resolve_timing",
    "build_energy_axis",
    "ingest_spe_directory",
    "ingest_lab7_excel",
    "ingest_lab11_excel",
    "ingest_auto",
    "print_ingestion_report",
    "to_pipeline_inputs",
]


# =====================================================================
#  Core dataclasses
# =====================================================================

@dataclass
class SpectrumData:
    """Minimal spectrum wrapper — carries raw counts plus calibrated bin edges.

    Parameters
    ----------
    counts : np.ndarray
        Raw channel counts (integer or float), length *N*.
    bin_edges_kev : np.ndarray
        Energy-calibrated bin edges, length *N + 1*.
    livetime : float
        Live time in seconds.
    realtime : float
        Real (wall-clock) time in seconds.
    start_time : datetime, optional
        Acquisition start timestamp.
    label : str
        Human-readable label (e.g. ``"Sample 1"``, ``"Background"``).
    counts_uncertainty : np.ndarray, optional
        Per-channel standard deviation (e.g. Lab 11 provides SD columns).
    """

    counts: np.ndarray
    bin_edges_kev: np.ndarray
    livetime: float
    realtime: float
    start_time: Optional[datetime] = None
    label: str = ""
    counts_uncertainty: Optional[np.ndarray] = None

    def __post_init__(self):
        self.counts = np.asarray(self.counts, dtype=float)
        self.bin_edges_kev = np.asarray(self.bin_edges_kev, dtype=float)
        if self.counts_uncertainty is not None:
            self.counts_uncertainty = np.asarray(self.counts_uncertainty, dtype=float)

    @property
    def n_channels(self) -> int:
        return len(self.counts)

    @property
    def energy_range_kev(self) -> Tuple[float, float]:
        return (float(self.bin_edges_kev[0]), float(self.bin_edges_kev[-1]))


@dataclass
class TimingInfo:
    """Normalised irradiation / decay / counting timing.

    Parameters
    ----------
    irr_duration_s : float
        Irradiation duration in seconds.
    decay_time_s : float
        Cooling time from end-of-bombardment (EOB) to start of counting.
    count_time_s : float
        Live time during counting.
    mode : str
        ``"absolute"`` if computed from timestamps, ``"relative"`` if given
        directly as durations.
    flux_thermal : float, optional
        Thermal neutron flux (n/cm^2/s).
    flux_fast : float, optional
        Fast (epithermal) neutron flux (n/cm^2/s).
    flux_total : float, optional
        Total neutron flux (n/cm^2/s).
    warnings : list of str
        Any warnings generated during timing resolution.
    """

    irr_duration_s: float
    decay_time_s: float
    count_time_s: float
    mode: str  # "absolute" or "relative"
    flux_thermal: Optional[float] = None
    flux_fast: Optional[float] = None
    flux_total: Optional[float] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class UniversalSample:
    """Format-agnostic representation of one NAA sample.

    Downstream pipeline code receives ``UniversalSample`` instances
    regardless of the original data format (`.Spe`, Lab 7 Excel,
    Lab 11 Excel, etc.).

    Parameters
    ----------
    sample_id : str
        Machine-friendly identifier (e.g. ``"lab7_sample1"``).
    sample_label : str
        Human-readable label (e.g. ``"Sample 1"``).
    mass_g : float, optional
        Sample mass in grams.
    mass_unc_g : float, optional
        Uncertainty on sample mass in grams.
    matrix_type : str
        Matrix classification (e.g. ``"fish_tissue"``, ``"unknown"``).
    spectra : dict of str -> SpectrumData
        Keyed by spectrum label (e.g. ``"spec30m"``, ``"raw"``).
    background : SpectrumData, optional
        Background spectrum, if available.
    external_peaks : dict of str -> pd.DataFrame, optional
        Pre-extracted peak lists keyed by spectrum label.
    timing : TimingInfo, optional
        Resolved timing information.
    energy_cal_coeffs : list of float, optional
        Polynomial calibration coefficients ``[intercept, gain, ...]``.
    source_format : str
        Origin format identifier (``"spe"``, ``"lab7_excel"``, ``"lab11_excel"``).
    facility : str
        Facility name.
    ingestion_log : list of str
        Informational messages from ingestion.
    ingestion_warnings : list of str
        Warnings from ingestion (non-fatal issues).
    """

    sample_id: str
    sample_label: str
    mass_g: Optional[float] = None
    mass_unc_g: Optional[float] = None
    matrix_type: str = "unknown"
    spectra: Dict[str, SpectrumData] = field(default_factory=dict)
    background: Optional[SpectrumData] = None
    external_peaks: Optional[Dict[str, pd.DataFrame]] = None
    timing: Optional[TimingInfo] = None
    energy_cal_coeffs: Optional[List[float]] = None
    source_format: str = "unknown"
    facility: str = ""
    ingestion_log: List[str] = field(default_factory=list)
    ingestion_warnings: List[str] = field(default_factory=list)


# =====================================================================
#  Helper: build energy axis
# =====================================================================

def build_energy_axis(n_channels: int, coefficients: List[float]) -> np.ndarray:
    """Build bin-edge energies from polynomial calibration coefficients.

    Parameters
    ----------
    n_channels : int
        Number of channels in the spectrum.
    coefficients : list of float
        Polynomial coefficients ``[intercept, gain, quadratic, ...]``.
        ``E(ch) = coefficients[0] + coefficients[1] * ch + ...``

    Returns
    -------
    np.ndarray
        Array of length ``n_channels + 1`` giving the low edge of each
        bin, plus the upper edge of the last bin.  Bin edges are computed
        at channel boundaries (0, 1, 2, ..., n_channels).
    """
    edges = np.arange(n_channels + 1, dtype=float)  # 0 .. n_channels
    result = np.zeros_like(edges)
    for i, c in enumerate(coefficients):
        result += c * edges ** i
    return result


# =====================================================================
#  Timing resolution
# =====================================================================

def resolve_timing(
    irr_start: Optional[Union[str, datetime]] = None,
    irr_stop: Optional[Union[str, datetime]] = None,
    irr_duration_s: Optional[float] = None,
    cooling_time_s: Optional[float] = None,
    eob_datetime: Optional[Union[str, datetime]] = None,
    spectrum_start: Optional[Union[str, datetime]] = None,
    livetime: Optional[float] = None,
    flux_thermal: Optional[float] = None,
    flux_fast: Optional[float] = None,
    flux_total: Optional[float] = None,
    flux_ratio_thermal: float = 0.95,
    verbose: int = 1,
) -> TimingInfo:
    """Resolve irradiation, decay, and counting timing from mixed inputs.

    Supports two paths:

    **Path A — absolute timestamps:** Provide ``irr_start``/``irr_stop``
    (or ``eob_datetime``) plus ``spectrum_start``.  Cooling time is
    computed as ``spectrum_start - irr_stop``.

    **Path B — relative durations:** Provide ``irr_duration_s``,
    ``cooling_time_s``, and ``livetime`` directly.

    When only ``flux_total`` is given (no ``flux_thermal``/``flux_fast``),
    it is split using ``flux_ratio_thermal``.

    Parameters
    ----------
    irr_start, irr_stop : str or datetime, optional
        Irradiation start/stop timestamps (Path A).
    irr_duration_s : float, optional
        Irradiation duration in seconds (Path B, or override for Path A).
    cooling_time_s : float, optional
        Cooling time in seconds (Path B).
    eob_datetime : str or datetime, optional
        End-of-bombardment timestamp (alternative to irr_stop).
    spectrum_start : str or datetime, optional
        Spectrum acquisition start (Path A).
    livetime : float, optional
        Live counting time in seconds.
    flux_thermal, flux_fast, flux_total : float, optional
        Neutron flux values.
    flux_ratio_thermal : float
        Fraction of ``flux_total`` assigned to thermal (default 0.95).
    verbose : int
        Verbosity level (0 = silent, 1 = warnings).

    Returns
    -------
    TimingInfo
        Resolved timing information.

    Raises
    ------
    ValueError
        If insufficient information is provided for either path.
    """
    warnings_list: List[str] = []

    def _to_dt(val: Union[str, datetime, None]) -> Optional[datetime]:
        if val is None:
            return None
        if isinstance(val, datetime):
            return val
        try:
            return datetime.fromisoformat(str(val))
        except (ValueError, TypeError):
            # Try common formats
            for fmt in ("%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M:%S",
                        "%m/%d/%y %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
                try:
                    return datetime.strptime(str(val), fmt)
                except ValueError:
                    continue
            warnings_list.append(f"Could not parse datetime: {val!r}")
            return None

    irr_start_dt = _to_dt(irr_start)
    irr_stop_dt = _to_dt(irr_stop) or _to_dt(eob_datetime)
    spectrum_start_dt = _to_dt(spectrum_start)

    resolved_irr_duration: Optional[float] = irr_duration_s
    resolved_cooling: Optional[float] = cooling_time_s
    resolved_livetime: Optional[float] = livetime
    mode = "relative"

    # ── Path A: absolute timestamps ──
    if irr_start_dt and irr_stop_dt:
        mode = "absolute"
        if resolved_irr_duration is None:
            resolved_irr_duration = (irr_stop_dt - irr_start_dt).total_seconds()
        if spectrum_start_dt and resolved_cooling is None:
            resolved_cooling = (spectrum_start_dt - irr_stop_dt).total_seconds()
            if resolved_cooling < 0:
                warnings_list.append(
                    f"Negative cooling time ({resolved_cooling:.0f} s) — "
                    f"spectrum_start ({spectrum_start_dt}) is before irr_stop ({irr_stop_dt})")

    # ── Validate minimums ──
    if resolved_irr_duration is None:
        raise ValueError(
            "Cannot resolve irradiation duration. Provide irr_start+irr_stop "
            "or irr_duration_s.")
    if resolved_cooling is None:
        raise ValueError(
            "Cannot resolve cooling time. Provide spectrum_start with "
            "irr_stop, or cooling_time_s directly.")
    if resolved_livetime is None:
        warnings_list.append("No livetime provided — defaulting to 0.")
        resolved_livetime = 0.0

    # ── Flux splitting ──
    if flux_thermal is None and flux_fast is None and flux_total is not None:
        flux_thermal = flux_total * flux_ratio_thermal
        flux_fast = flux_total * (1.0 - flux_ratio_thermal)
        warnings_list.append(
            f"Split flux_total={flux_total:.3e} into thermal={flux_thermal:.3e} "
            f"({flux_ratio_thermal*100:.0f}%) and fast={flux_fast:.3e}")
    elif flux_thermal is not None and flux_fast is not None and flux_total is None:
        flux_total = flux_thermal + flux_fast

    if verbose >= 1 and warnings_list:
        for w in warnings_list:
            logger.info(f"resolve_timing: {w}")

    return TimingInfo(
        irr_duration_s=resolved_irr_duration,
        decay_time_s=resolved_cooling,
        count_time_s=resolved_livetime,
        mode=mode,
        flux_thermal=flux_thermal,
        flux_fast=flux_fast,
        flux_total=flux_total,
        warnings=warnings_list,
    )


# =====================================================================
#  Helper: safe cell read
# =====================================================================

def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert a cell value to float, returning *default* on failure."""
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    """Convert a cell value to int, returning *default* on failure."""
    if value is None:
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


# =====================================================================
#  1. ingest_spe_directory
# =====================================================================

def ingest_spe_directory(
    data_dir: str,
    background_pattern: str = "background*",
    verbose: int = 1,
) -> List[UniversalSample]:
    """Wrap existing ``.Spe`` file discovery into ``UniversalSample`` objects.

    Delegates to :func:`naa_metadata_discovery.discover_samples` for
    filename parsing, header extraction, and irradiation matching, then
    converts each ``SampleMeta`` into a ``UniversalSample``.

    Parameters
    ----------
    data_dir : str
        Directory containing ``.Spe`` files.
    background_pattern : str
        Glob pattern for background files (case-insensitive).
    verbose : int
        Verbosity level.

    Returns
    -------
    list of UniversalSample
    """
    from naa_metadata_discovery import (
        discover_samples,
        parse_spe_header,
        SampleMeta,
    )

    data_path = Path(data_dir).resolve()
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    # Discover samples
    discovered = discover_samples(
        str(data_path),
        verbose=(verbose >= 1),
        require_irradiation=False,
    )

    # Find background file(s)
    bg_files = sorted(data_path.glob(f"*.[Ss][Pp][Ee]"))
    bg_file = None
    bg_pat = re.compile(background_pattern, re.IGNORECASE)
    for f in bg_files:
        if bg_pat.search(f.stem):
            bg_file = f
            break

    bg_spectrum: Optional[SpectrumData] = None
    if bg_file is not None:
        try:
            import becquerel as bq
            bg_bq = bq.Spectrum.from_file(str(bg_file))
            bg_header = parse_spe_header(str(bg_file))
            bg_counts = np.array(bg_bq.counts_vals, dtype=float)
            bg_edges = np.array(bg_bq.bin_edges_kev, dtype=float)
            bg_spectrum = SpectrumData(
                counts=bg_counts,
                bin_edges_kev=bg_edges,
                livetime=float(bg_header.get("livetime_s", 0)),
                realtime=float(bg_header.get("realtime_s", 0)),
                start_time=bg_header.get("meas_date"),
                label="Background",
            )
        except Exception as e:
            logger.warning(f"Could not load background {bg_file}: {e}")

    # Convert each SampleMeta → UniversalSample
    samples: List[UniversalSample] = []
    for sid, meta in sorted(discovered.items()):
        us = UniversalSample(
            sample_id=sid,
            sample_label=meta.species if meta.species != sid else sid,
            mass_g=meta.mass_g if meta.mass_g != 1.0 else None,
            matrix_type=meta.matrix_type,
            source_format="spe",
            facility=meta.facility,
            ingestion_warnings=list(meta.discovery_warnings),
        )

        # Load each spectrum file
        for spec_key, spec_path in meta.spectra_files.items():
            try:
                import becquerel as bq
                sp = bq.Spectrum.from_file(spec_path)
                header = parse_spe_header(spec_path)
                sd = SpectrumData(
                    counts=np.array(sp.counts_vals, dtype=float),
                    bin_edges_kev=np.array(sp.bin_edges_kev, dtype=float),
                    livetime=float(header.get("livetime_s", 0)),
                    realtime=float(header.get("realtime_s", 0)),
                    start_time=header.get("meas_date"),
                    label=spec_key,
                )
                us.spectra[spec_key] = sd
            except Exception as e:
                us.ingestion_warnings.append(
                    f"Could not load spectrum {spec_path}: {e}")

        us.background = bg_spectrum

        # Resolve timing if irradiation data available
        if meta.irr_start and meta.irr_stop:
            earliest_start = None
            earliest_livetime = None
            for sk in sorted(meta.meas_dates.keys()):
                if earliest_start is None:
                    earliest_start = meta.meas_dates[sk]
                    earliest_livetime = meta.livetimes.get(sk)

            try:
                us.timing = resolve_timing(
                    irr_start=meta.irr_start,
                    irr_stop=meta.irr_stop,
                    spectrum_start=earliest_start,
                    livetime=float(earliest_livetime) if earliest_livetime else None,
                    flux_thermal=meta.flux_thermal if meta.flux_thermal else None,
                    flux_fast=meta.flux_fast if meta.flux_fast else None,
                    verbose=verbose,
                )
            except ValueError as e:
                us.ingestion_warnings.append(f"Timing resolution failed: {e}")

        us.ingestion_log.append(
            f"Loaded {len(us.spectra)} spectra from .Spe files")
        samples.append(us)

    if verbose >= 1:
        print(f"ingest_spe_directory: {len(samples)} sample(s) from {data_path}")
    return samples


# =====================================================================
#  2. ingest_lab7_excel
# =====================================================================

def _parse_lab7_peaks(ws, start_row: int, warnings_list: List[str]) -> pd.DataFrame:
    """Extract the pre-fitted peak table from a Lab 7 sample sheet.

    Reads rows starting at *start_row*, collecting rows where column B
    contains a peak type character (``'F'``, ``'M'``, or ``'m'``).

    Returns a DataFrame with the standard pipeline peak columns.
    """
    peaks = []
    for row in ws.iter_rows(min_row=start_row, max_row=ws.max_row, values_only=False):
        peak_type = row[1].value  # column B
        if peak_type not in ("F", "M", "m"):
            continue

        energy = _safe_float(row[3].value, default=np.nan)    # D
        roi_start = _safe_int(row[4].value)                    # E
        roi_end = _safe_int(row[5].value)                      # F
        centroid = _safe_float(row[6].value, default=np.nan)   # G
        net_area = _safe_float(row[7].value, default=np.nan)   # H
        net_area_unc = _safe_float(row[8].value, default=np.nan)  # I
        continuum = _safe_float(row[9].value, default=0.0)     # J
        fwhm = _safe_float(row[10].value, default=np.nan)      # K
        # FWHM sometimes has spaces (e.g. "1. 95") — clean up
        if np.isnan(fwhm) and row[10].value is not None:
            cleaned = str(row[10].value).replace(" ", "")
            try:
                fwhm = float(cleaned)
            except (ValueError, TypeError):
                warnings_list.append(
                    f"Could not parse FWHM value: {row[10].value!r} at "
                    f"energy {energy:.1f} keV")

        peaks.append({
            "energy_keV": energy,
            "net_area": net_area,
            "net_area_unc": net_area_unc,
            "fwhm_keV": fwhm,
            "roi_start": roi_start,
            "roi_end": roi_end,
            "centroid_ch": centroid,
            "continuum_counts": continuum,
            "peak_type": str(peak_type),
        })

    df = pd.DataFrame(peaks)
    return df


def ingest_lab7_excel(
    excel_path: str,
    metadata_csv: Optional[str] = None,
    verbose: int = 1,
) -> List[UniversalSample]:
    """Ingest a UCB Lab 7 (EXP7_DATA.xlsx) workbook.

    Reads four sheets:

    - **Information** — energy calibration, efficiency parameters, flux.
    - **Sample 1** / **Sample 2** — pre-extracted peak lists (57 peaks each).
    - **Spectra** — raw channel counts for Sample 1, Sample 2, Background.

    Parameters
    ----------
    excel_path : str
        Path to ``EXP7_DATA.xlsx``.
    metadata_csv : str, optional
        Path to a CSV with supplementary metadata (mass, irradiation,
        ground truth).  Expected columns match ``lab7_metadata.csv``.
    verbose : int
        Verbosity level.

    Returns
    -------
    list of UniversalSample
        Typically two samples (Sample 1, Sample 2).
    """
    import openpyxl

    xlsx = Path(excel_path).resolve()
    if not xlsx.is_file():
        raise FileNotFoundError(f"Lab 7 Excel file not found: {xlsx}")

    wb = openpyxl.load_workbook(str(xlsx), data_only=True)
    warnings_list: List[str] = []

    # ── Information sheet ──
    ws_info = wb["Information"]

    # Energy calibration: row 4 cols C, D, E (intercept, gain, quadratic)
    cal_intercept = _safe_float(ws_info.cell(4, 3).value, default=0.0)   # C4
    cal_gain = _safe_float(ws_info.cell(4, 4).value, default=1.0)        # D4
    cal_quad_raw = ws_info.cell(4, 5).value                               # E4
    # E4 may be a string like "3.38E-0.8" (typo for 3.38E-08)
    cal_quad = 0.0
    if cal_quad_raw is not None:
        try:
            cal_quad = float(cal_quad_raw)
        except (ValueError, TypeError):
            # Try fixing common typo: "3.38E-0.8" -> "3.38E-08"
            cleaned = str(cal_quad_raw).replace("E-0.", "E-0")
            try:
                cal_quad = float(cleaned)
            except (ValueError, TypeError):
                warnings_list.append(
                    f"Could not parse quadratic cal coefficient: {cal_quad_raw!r}")

    energy_cal_coeffs = [cal_intercept, cal_gain, cal_quad]

    # Neutron flux: row 4 col K
    flux_total = _safe_float(ws_info.cell(4, 11).value)  # K4

    # Irradiation: row 5 — date K5, start time L5, stop time M5, duration N5
    irr_date = ws_info.cell(5, 11).value       # K5 — datetime
    irr_time_start = ws_info.cell(5, 12).value  # L5 — time
    irr_time_stop = ws_info.cell(5, 13).value   # M5 — time
    irr_duration_raw = ws_info.cell(5, 14).value  # N5 — seconds

    irr_duration_s: Optional[float] = None
    if irr_duration_raw is not None:
        irr_duration_s = _safe_float(irr_duration_raw)

    # Build irradiation start/stop datetimes
    irr_start_dt: Optional[datetime] = None
    irr_stop_dt: Optional[datetime] = None
    if irr_date is not None and irr_time_start is not None:
        try:
            if isinstance(irr_date, datetime):
                base_date = irr_date.date()
            else:
                base_date = datetime.strptime(str(irr_date), "%Y-%m-%d").date()
            from datetime import time as dt_time
            if hasattr(irr_time_start, "hour"):
                irr_start_dt = datetime.combine(base_date, irr_time_start)
            if hasattr(irr_time_stop, "hour"):
                irr_stop_dt = datetime.combine(base_date, irr_time_stop)
        except Exception as e:
            warnings_list.append(f"Could not parse irradiation timestamps: {e}")

    # ── Load supplementary CSV metadata ──
    csv_meta: Dict[str, Dict[str, Any]] = {}
    if metadata_csv:
        csv_path = Path(metadata_csv).resolve()
        if csv_path.is_file():
            try:
                with open(csv_path, newline="", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        sid = row.get("sample_id", "").strip()
                        if sid:
                            csv_meta[sid] = dict(row)
            except Exception as e:
                warnings_list.append(f"Could not read metadata CSV: {e}")
        else:
            warnings_list.append(f"Metadata CSV not found: {csv_path}")

    # ── Spectra sheet ──
    ws_spec = wb["Spectra"]

    # Row 2: headers — B="Sample 1", C="Sample 2", D="Background"
    # Also contains background acquisition datetime in H2, I2
    bg_acq_date = ws_spec.cell(2, 8).value   # H2 — datetime
    bg_acq_time = ws_spec.cell(2, 9).value   # I2 — time
    bg_start_dt: Optional[datetime] = None
    if bg_acq_date is not None and bg_acq_time is not None:
        try:
            if isinstance(bg_acq_date, datetime):
                base = bg_acq_date.date()
            else:
                base = datetime.strptime(str(bg_acq_date), "%Y-%m-%d").date()
            if hasattr(bg_acq_time, "hour"):
                bg_start_dt = datetime.combine(base, bg_acq_time)
        except Exception:
            pass

    # Row 3: background livetime in H3
    bg_livetime = _safe_float(ws_spec.cell(3, 8).value, default=0.0)
    # Row 4: B=S1 livetime, C=S2 livetime, D=BG livetime;  H4=BG realtime
    s1_livetime = _safe_float(ws_spec.cell(4, 2).value, default=0.0)
    s2_livetime = _safe_float(ws_spec.cell(4, 3).value, default=0.0)
    bg_livetime_col = _safe_float(ws_spec.cell(4, 4).value, default=0.0)
    bg_realtime = _safe_float(ws_spec.cell(4, 8).value, default=0.0)

    # Prefer the column-D livetime (it is the BG-specific value); row 3 H is
    # a duplicate that matches.  Use the larger of the two as a sanity check.
    if bg_livetime_col > 0:
        bg_livetime = bg_livetime_col

    # Row 5: B=S1 realtime, C=S2 realtime, D=BG realtime
    s1_realtime = _safe_float(ws_spec.cell(5, 2).value, default=0.0)
    s2_realtime = _safe_float(ws_spec.cell(5, 3).value, default=0.0)
    bg_realtime_col = _safe_float(ws_spec.cell(5, 4).value, default=0.0)
    if bg_realtime_col > 0:
        bg_realtime = bg_realtime_col

    # Rows 6 .. end: channel counts (columns B, C, D)
    s1_counts: List[float] = []
    s2_counts: List[float] = []
    bg_counts: List[float] = []

    for row in ws_spec.iter_rows(min_row=6, max_row=ws_spec.max_row, values_only=True):
        s1_counts.append(_safe_float(row[1] if len(row) > 1 else None))   # B
        s2_counts.append(_safe_float(row[2] if len(row) > 2 else None))   # C
        bg_counts.append(_safe_float(row[3] if len(row) > 3 else None))   # D

    n_channels = len(s1_counts)

    # Build energy axis
    bin_edges = build_energy_axis(n_channels, energy_cal_coeffs)

    # Background SpectrumData
    bg_spectrum = SpectrumData(
        counts=np.array(bg_counts),
        bin_edges_kev=bin_edges.copy(),
        livetime=bg_livetime,
        realtime=bg_realtime,
        start_time=bg_start_dt,
        label="Background",
    )

    # ── Sample 1 and Sample 2 peak lists ──
    sample_defs = [
        ("Sample 1", "lab7_sample1", 5, s1_counts, s1_livetime, s1_realtime),
        ("Sample 2", "lab7_sample2", 6, s2_counts, s2_livetime, s2_realtime),
    ]

    # Determine peak-list start rows per sheet
    # Sample 1: peak data starts row 5 (col B has 'F'/'M'/'m')
    # Sample 2: peak data starts row 6
    peak_start_rows = {"Sample 1": 5, "Sample 2": 6}

    samples: List[UniversalSample] = []
    for label, default_sid, peak_start, counts_list, lt, rt in sample_defs:
        sw = warnings_list.copy() if not warnings_list else []
        sample_warnings: List[str] = []

        # CSV metadata lookup
        csv_row = csv_meta.get(default_sid, {})
        mass = _safe_float(csv_row.get("mass_g"), default=0.0) or None
        mass_unc = _safe_float(csv_row.get("mass_unc_g"), default=0.0) or None
        matrix_type = csv_row.get("matrix_type", "unknown") or "unknown"
        sample_label = csv_row.get("sample_label", label) or label
        sid = csv_row.get("sample_id", default_sid) or default_sid

        # Acquisition datetime from CSV
        acq_dt: Optional[datetime] = None
        acq_str = csv_row.get("acquisition_datetime", "")
        if acq_str:
            try:
                acq_dt = datetime.fromisoformat(acq_str)
            except (ValueError, TypeError):
                pass

        # CSV timing overrides
        csv_lt = _safe_float(csv_row.get("livetime_s"), default=0.0)
        csv_rt = _safe_float(csv_row.get("realtime_s"), default=0.0)
        if csv_lt > 0:
            lt = csv_lt
        if csv_rt > 0:
            rt = csv_rt

        # Build SpectrumData
        sd = SpectrumData(
            counts=np.array(counts_list),
            bin_edges_kev=bin_edges.copy(),
            livetime=lt,
            realtime=rt,
            start_time=acq_dt,
            label=label,
        )

        # Extract peaks
        ws_peaks = wb[label]
        peak_df = _parse_lab7_peaks(ws_peaks, peak_start_rows[label], sample_warnings)

        # Resolve timing
        timing: Optional[TimingInfo] = None

        # Prefer CSV-provided timing parameters
        csv_irr_dur = _safe_float(csv_row.get("irr_duration_s"), default=0.0)
        csv_flux_total = _safe_float(csv_row.get("flux_total"), default=0.0)

        use_irr_dur = csv_irr_dur if csv_irr_dur > 0 else irr_duration_s
        use_flux = csv_flux_total if csv_flux_total > 0 else flux_total

        if irr_start_dt and irr_stop_dt and acq_dt:
            try:
                timing = resolve_timing(
                    irr_start=irr_start_dt,
                    irr_stop=irr_stop_dt,
                    irr_duration_s=use_irr_dur,
                    spectrum_start=acq_dt,
                    livetime=lt,
                    flux_total=use_flux if use_flux else None,
                    verbose=verbose,
                )
            except ValueError as e:
                sample_warnings.append(f"Timing resolution failed: {e}")
        elif use_irr_dur and use_irr_dur > 0:
            # Try relative mode with whatever we have
            cooling = None
            if irr_stop_dt and acq_dt:
                cooling = (acq_dt - irr_stop_dt).total_seconds()
            if cooling is not None:
                try:
                    timing = resolve_timing(
                        irr_duration_s=use_irr_dur,
                        cooling_time_s=cooling,
                        livetime=lt,
                        flux_total=use_flux if use_flux else None,
                        verbose=verbose,
                    )
                except ValueError as e:
                    sample_warnings.append(f"Timing resolution failed: {e}")

        us = UniversalSample(
            sample_id=sid,
            sample_label=sample_label,
            mass_g=mass,
            mass_unc_g=mass_unc,
            matrix_type=matrix_type,
            spectra={"raw": sd},
            background=bg_spectrum,
            external_peaks={"raw": peak_df},
            timing=timing,
            energy_cal_coeffs=energy_cal_coeffs,
            source_format="lab7_excel",
            facility="UCB",
            ingestion_log=[
                f"Loaded from {xlsx.name} sheet '{label}'",
                f"Channels: {n_channels}, Peaks: {len(peak_df)}",
            ],
            ingestion_warnings=sample_warnings,
        )
        samples.append(us)

    wb.close()

    if verbose >= 1:
        print(f"ingest_lab7_excel: {len(samples)} sample(s) from {xlsx.name}")
        for s in samples:
            n_peaks = 0
            if s.external_peaks:
                n_peaks = sum(len(df) for df in s.external_peaks.values())
            print(f"  {s.sample_id}: {list(s.spectra.keys())}, "
                  f"{n_peaks} external peaks, "
                  f"mass={s.mass_g} g")

    return samples


# =====================================================================
#  3. ingest_lab11_excel
# =====================================================================

def ingest_lab11_excel(
    excel_path: str,
    metadata_csv: Optional[str] = None,
    verbose: int = 1,
) -> List[UniversalSample]:
    """Ingest a UCB Lab 11 (NAA data.xlsx) workbook.

    Reads a single sheet with columns:

    - **A** = channel number
    - **B** = background counts
    - **C** = SD of background
    - **D** = Etcheverry gross counts
    - **E** = Lewis gross counts
    - **G–L** = metadata (sample name, livetime, cooling time, mass,
      irradiation duration, flux)

    Energy calibration is linear: ``E(ch) = intercept + slope * ch``.

    Parameters
    ----------
    excel_path : str
        Path to ``NAA data.xlsx``.
    metadata_csv : str, optional
        Path to ``lab11_metadata.csv`` for supplementary metadata.
    verbose : int
        Verbosity level.

    Returns
    -------
    list of UniversalSample
        Typically two samples (Etcheverry, Lewis).
    """
    import openpyxl

    xlsx = Path(excel_path).resolve()
    if not xlsx.is_file():
        raise FileNotFoundError(f"Lab 11 Excel file not found: {xlsx}")

    wb = openpyxl.load_workbook(str(xlsx), data_only=True)
    ws = wb[wb.sheetnames[0]]  # Single sheet

    warnings_list: List[str] = []

    # ── Read metadata from G-L columns ──
    # Row 1: headers (H="t live (s)", I="time since EOB (s)", J="m sample(g)",
    #         K="tirrad (s)", L="φ (#/cm2*s)")
    # Row 2: Etcheverry values
    # Row 3: Lewis values
    sample_meta: Dict[str, Dict[str, float]] = {}
    for row_idx, sample_name in [(2, "Etcheverry"), (3, "Lewis")]:
        name_cell = ws.cell(row_idx, 7).value  # G
        if name_cell is not None:
            sample_name = str(name_cell).strip()
        sample_meta[sample_name] = {
            "livetime": _safe_float(ws.cell(row_idx, 8).value),     # H
            "cooling_time": _safe_float(ws.cell(row_idx, 9).value), # I
            "mass_g": _safe_float(ws.cell(row_idx, 10).value),      # J
            "irr_duration": _safe_float(ws.cell(row_idx, 11).value),  # K
            "flux_total": _safe_float(ws.cell(row_idx, 12).value),    # L
        }

    # ── Energy calibration from rows 8-9 ──
    # Row 8 G="slope", H=value
    # Row 9 G="Intercept", H=value
    cal_slope = _safe_float(ws.cell(8, 8).value, default=0.205775)
    cal_intercept = _safe_float(ws.cell(9, 8).value, default=0.2632)
    energy_cal_coeffs = [cal_intercept, cal_slope]

    # ── Read channel data (all rows) ──
    channels: List[int] = []
    bg_counts_list: List[float] = []
    bg_sd_list: List[float] = []
    etch_counts_list: List[float] = []
    lewis_counts_list: List[float] = []

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=True):
        ch = row[0] if len(row) > 0 else None  # A
        if ch is None:
            continue
        try:
            ch_int = int(ch)
        except (ValueError, TypeError):
            continue

        channels.append(ch_int)
        bg_counts_list.append(_safe_float(row[1] if len(row) > 1 else None))     # B
        bg_sd_list.append(_safe_float(row[2] if len(row) > 2 else None))          # C
        etch_counts_list.append(_safe_float(row[3] if len(row) > 3 else None))    # D
        lewis_counts_list.append(_safe_float(row[4] if len(row) > 4 else None))   # E

    n_channels = len(channels)

    # Build energy axis
    bin_edges = build_energy_axis(n_channels, energy_cal_coeffs)

    # ── Load CSV metadata if provided ──
    csv_meta: Dict[str, Dict[str, Any]] = {}
    if metadata_csv:
        csv_path = Path(metadata_csv).resolve()
        if csv_path.is_file():
            try:
                with open(csv_path, newline="", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        sid = row.get("sample_id", "").strip()
                        if sid:
                            csv_meta[sid] = dict(row)
            except Exception as e:
                warnings_list.append(f"Could not read metadata CSV: {e}")

    # ── Background SpectrumData ──
    bg_spectrum = SpectrumData(
        counts=np.array(bg_counts_list),
        bin_edges_kev=bin_edges.copy(),
        livetime=0.0,  # BG livetime not given separately; assume same acq
        realtime=0.0,
        label="Background",
        counts_uncertainty=np.array(bg_sd_list),
    )

    # ── Build samples ──
    sample_defs = [
        ("Etcheverry", "lab11_etcheverry", etch_counts_list),
        ("Lewis", "lab11_lewis", lewis_counts_list),
    ]

    samples: List[UniversalSample] = []
    for label, default_sid, counts_list in sample_defs:
        sample_warnings: List[str] = []

        meta = sample_meta.get(label, {})
        lt = meta.get("livetime", 0.0)
        cooling = meta.get("cooling_time", 0.0)
        mass = meta.get("mass_g", 0.0) or None
        irr_dur = meta.get("irr_duration", 0.0)
        flux = meta.get("flux_total", 0.0)

        # CSV overrides
        csv_row = csv_meta.get(default_sid, {})
        csv_mass = _safe_float(csv_row.get("mass_g"), default=0.0)
        csv_matrix = csv_row.get("matrix_type", "unknown") or "unknown"
        csv_label = csv_row.get("sample_label", label) or label
        sid = csv_row.get("sample_id", default_sid) or default_sid

        if csv_mass > 0:
            mass = csv_mass
        matrix_type = csv_matrix

        sd = SpectrumData(
            counts=np.array(counts_list),
            bin_edges_kev=bin_edges.copy(),
            livetime=lt,
            realtime=lt,  # realtime not provided separately
            label=label,
        )

        # Resolve timing (relative mode)
        timing: Optional[TimingInfo] = None
        if irr_dur > 0 and cooling > 0:
            try:
                timing = resolve_timing(
                    irr_duration_s=irr_dur,
                    cooling_time_s=cooling,
                    livetime=lt,
                    flux_total=flux if flux > 0 else None,
                    verbose=verbose,
                )
            except ValueError as e:
                sample_warnings.append(f"Timing resolution failed: {e}")

        us = UniversalSample(
            sample_id=sid,
            sample_label=csv_label,
            mass_g=mass,
            matrix_type=matrix_type,
            spectra={"raw": sd},
            background=bg_spectrum,
            timing=timing,
            energy_cal_coeffs=energy_cal_coeffs,
            source_format="lab11_excel",
            facility="UCB",
            ingestion_log=[
                f"Loaded from {xlsx.name} column '{label}'",
                f"Channels: {n_channels}",
            ],
            ingestion_warnings=sample_warnings,
        )
        samples.append(us)

    wb.close()

    if verbose >= 1:
        print(f"ingest_lab11_excel: {len(samples)} sample(s) from {xlsx.name}")
        for s in samples:
            print(f"  {s.sample_id}: channels={list(s.spectra.values())[0].n_channels}, "
                  f"mass={s.mass_g} g, "
                  f"timing={'yes' if s.timing else 'no'}")

    return samples


# =====================================================================
#  4. ingest_auto
# =====================================================================

def ingest_auto(
    path: str,
    verbose: int = 1,
    **kwargs,
) -> List[UniversalSample]:
    """Auto-detect format and ingest spectrum data.

    Decision logic:

    - ``.Spe`` file  — treat parent directory as ``data_dir``, call
      :func:`ingest_spe_directory`.
    - ``.xlsx`` with a ``"Spectra"`` sheet — Lab 7 format, call
      :func:`ingest_lab7_excel`.
    - ``.xlsx`` with ``"channel"`` in the first cell — Lab 11 format,
      call :func:`ingest_lab11_excel`.
    - Directory containing ``.Spe`` files — call
      :func:`ingest_spe_directory`.

    Parameters
    ----------
    path : str
        Path to a file or directory.
    verbose : int
        Verbosity level.
    **kwargs
        Passed through to the chosen ingestor.

    Returns
    -------
    list of UniversalSample
    """
    p = Path(path).resolve()

    # ── Directory → Spe directory ──
    if p.is_dir():
        spe_files = list(p.glob("*.[Ss][Pp][Ee]")) + list(p.glob("*.[Ss][Pp][Cc]"))
        if spe_files:
            return ingest_spe_directory(str(p), verbose=verbose, **kwargs)
        # Check for Excel files in the directory
        xlsx_files = list(p.glob("*.xlsx"))
        if len(xlsx_files) == 1:
            return ingest_auto(str(xlsx_files[0]), verbose=verbose, **kwargs)
        raise ValueError(
            f"Directory {p} contains no .Spe or .xlsx files to ingest.")

    # ── Single file ──
    if not p.is_file():
        raise FileNotFoundError(f"Path not found: {p}")

    suffix = p.suffix.lower()

    if suffix in (".spe", ".spc"):
        return ingest_spe_directory(
            str(p.parent), verbose=verbose, **kwargs)

    if suffix == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(str(p), data_only=True, read_only=True)
        sheet_names = wb.sheetnames

        # Lab 7: has a "Spectra" sheet
        if "Spectra" in sheet_names:
            wb.close()
            return ingest_lab7_excel(str(p), verbose=verbose, **kwargs)

        # Lab 11: first cell (A1) of first sheet contains "channel"
        ws = wb[sheet_names[0]]
        first_cell = None
        for row in ws.iter_rows(max_row=1, max_col=1, values_only=True):
            first_cell = row[0] if row else None
            break
        wb.close()

        if first_cell and "channel" in str(first_cell).lower():
            return ingest_lab11_excel(str(p), verbose=verbose, **kwargs)

        raise ValueError(
            f"Excel file {p.name} does not match Lab 7 (no 'Spectra' sheet) "
            f"or Lab 11 (first cell is not 'channel') format.")

    raise ValueError(f"Unsupported file format: {suffix}")


# =====================================================================
#  5. print_ingestion_report
# =====================================================================

def print_ingestion_report(samples: List[UniversalSample]) -> None:
    """Print a diagnostic summary of ingested samples using box drawing.

    Produces one box per sample showing key metadata, spectrum info,
    pre-extracted peaks (if any), timing, and warnings.

    Parameters
    ----------
    samples : list of UniversalSample
        Samples to report on.
    """
    if not samples:
        print("  (no samples to report)")
        return

    for s in samples:
        width = 68
        print(f"\n{'=' * width}")
        print(f"  {s.sample_id}  ({s.sample_label})")
        print(f"{'=' * width}")
        print(f"  Source format : {s.source_format}")
        print(f"  Facility     : {s.facility or '(unknown)'}")
        print(f"  Matrix type  : {s.matrix_type}")
        if s.mass_g is not None:
            mass_str = f"{s.mass_g:.4f} g"
            if s.mass_unc_g:
                mass_str += f" +/- {s.mass_unc_g:.4f} g"
            print(f"  Mass         : {mass_str}")
        else:
            print(f"  Mass         : (not provided)")

        if s.energy_cal_coeffs:
            coeff_str = ", ".join(f"{c:.6g}" for c in s.energy_cal_coeffs)
            print(f"  Energy cal   : [{coeff_str}]")

        # ── Spectra ──
        print(f"  {'─' * (width - 2)}")
        print(f"  Spectra ({len(s.spectra)}):")
        for key, sp in s.spectra.items():
            emin, emax = sp.energy_range_kev
            print(f"    {key:12s}: {sp.n_channels} ch, "
                  f"{emin:.1f}–{emax:.1f} keV, "
                  f"LT={sp.livetime:.0f} s, RT={sp.realtime:.0f} s")

        # ── Background ──
        if s.background is not None:
            bg = s.background
            emin, emax = bg.energy_range_kev
            unc_str = ""
            if bg.counts_uncertainty is not None:
                unc_str = ", has per-channel SD"
            print(f"  Background   : {bg.n_channels} ch, "
                  f"{emin:.1f}–{emax:.1f} keV, "
                  f"LT={bg.livetime:.0f} s{unc_str}")
        else:
            print(f"  Background   : (none)")

        # ── External peaks ──
        if s.external_peaks:
            print(f"  {'─' * (width - 2)}")
            print(f"  Pre-extracted peaks:")
            for key, df in s.external_peaks.items():
                emin_p = df["energy_keV"].min() if len(df) > 0 else 0
                emax_p = df["energy_keV"].max() if len(df) > 0 else 0
                print(f"    {key:12s}: {len(df)} peaks, "
                      f"{emin_p:.1f}–{emax_p:.1f} keV")

        # ── Timing ──
        if s.timing is not None:
            t = s.timing
            print(f"  {'─' * (width - 2)}")
            print(f"  Timing ({t.mode}):")
            print(f"    Irradiation : {t.irr_duration_s:.0f} s")
            print(f"    Cooling     : {t.decay_time_s:.0f} s "
                  f"({t.decay_time_s / 3600:.1f} hr)")
            print(f"    Count time  : {t.count_time_s:.0f} s")
            if t.flux_thermal is not None:
                print(f"    Flux thermal: {t.flux_thermal:.3e} n/cm2/s")
            if t.flux_fast is not None:
                print(f"    Flux fast   : {t.flux_fast:.3e} n/cm2/s")
            if t.flux_total is not None:
                print(f"    Flux total  : {t.flux_total:.3e} n/cm2/s")

        # ── Ingestion log ──
        if s.ingestion_log:
            print(f"  {'─' * (width - 2)}")
            print(f"  Log:")
            for msg in s.ingestion_log:
                print(f"    {msg}")

        # ── Warnings ──
        if s.ingestion_warnings:
            print(f"  {'─' * (width - 2)}")
            print(f"  WARNINGS ({len(s.ingestion_warnings)}):")
            for w in s.ingestion_warnings:
                for line in w.split("\n"):
                    print(f"    {line}")

        print(f"{'=' * width}")


# =====================================================================
#  6. to_pipeline_inputs  —  bridge to run_full_pipeline()
# =====================================================================

class _SpectrumProxy:
    """Lightweight stand-in for ``becquerel.Spectrum``.

    The NAA pipeline accesses ``spectra_dict[label].livetime`` and
    ``spectra_dict[label].start_time`` via ``getattr``.  When a full
    becquerel ``Spectrum`` cannot be constructed easily (e.g. from raw
    NumPy arrays without going through file I/O), this proxy carries the
    same attributes so that downstream code works unchanged.

    Attributes
    ----------
    counts : np.ndarray
        Channel counts.
    bin_edges_kev : np.ndarray
        Energy-calibrated bin edges (length *n_channels + 1*).
    livetime : float
        Live time in seconds.
    realtime : float
        Real (wall-clock) time in seconds.
    start_time : datetime or None
        Acquisition start timestamp.
    label : str
        Human-readable label.
    """

    def __init__(self, spectrum_data: "SpectrumData"):
        self.counts = spectrum_data.counts.copy()
        self.bin_edges_kev = spectrum_data.bin_edges_kev.copy()
        self.livetime = spectrum_data.livetime
        self.realtime = spectrum_data.realtime
        self.start_time = spectrum_data.start_time
        self.label = spectrum_data.label
        self.counts_uncertainty = (
            spectrum_data.counts_uncertainty.copy()
            if spectrum_data.counts_uncertainty is not None
            else None
        )

    def __repr__(self) -> str:
        return (
            f"_SpectrumProxy(label={self.label!r}, "
            f"n_ch={len(self.counts)}, lt={self.livetime:.0f} s)"
        )


def _build_becquerel_spectrum(sd: "SpectrumData"):
    """Try to build a ``becquerel.Spectrum``; fall back to ``_SpectrumProxy``.

    becquerel >= 0.7 accepts ``Spectrum(counts, bin_edges_kev=...)`` but
    does not expose a public setter for ``livetime`` or ``start_time``.
    If construction succeeds we patch those attributes directly; if it
    fails for any reason we return a proxy object that carries the same
    fields the pipeline reads.
    """
    try:
        from becquerel import Spectrum
        spec = Spectrum(counts=sd.counts, bin_edges_kev=sd.bin_edges_kev)
        # Patch attributes the pipeline reads via getattr()
        spec.livetime = sd.livetime
        spec.start_time = sd.start_time
        return spec
    except Exception:
        return _SpectrumProxy(sd)


def _external_peaks_to_peaks_df(
    sample: "UniversalSample",
) -> "pd.DataFrame":
    """Convert ``UniversalSample.external_peaks`` to pipeline ``peaks_df``.

    The pipeline expects columns ``Spectrum, PeakEnergy, PeakCounts,
    PeakUnc``.  Lab 7 external_peaks DataFrames have ``energy_keV,
    net_area, net_area_unc``.

    Returns
    -------
    pd.DataFrame
        Concatenated peaks from all spectrum labels, with the columns
        the solver expects.
    """
    rows: List[Dict[str, Any]] = []
    if not sample.external_peaks:
        return pd.DataFrame(columns=["Spectrum", "PeakEnergy", "PeakCounts", "PeakUnc"])

    for spec_label, df in sample.external_peaks.items():
        for _, row in df.iterrows():
            energy = row.get("energy_keV", np.nan)
            counts = row.get("net_area", np.nan)
            unc = row.get("net_area_unc", np.nan)
            if not np.isfinite(energy):
                continue
            # Fallback: if uncertainty is missing, use sqrt(|counts|)
            if not np.isfinite(unc) and np.isfinite(counts):
                unc = np.sqrt(max(abs(counts), 1.0))
            rows.append({
                "Spectrum": spec_label,
                "PeakEnergy": float(energy),
                "PeakCounts": float(counts) if np.isfinite(counts) else np.nan,
                "PeakUnc": float(unc) if np.isfinite(unc) else np.nan,
            })

    return pd.DataFrame(rows, columns=["Spectrum", "PeakEnergy", "PeakCounts", "PeakUnc"])


def to_pipeline_inputs(
    sample: "UniversalSample",
    eff_model: Any,
    config: Optional[Any] = None,
    verbose: int = 1,
) -> Dict[str, Any]:
    """Convert a ``UniversalSample`` into pipeline-ready inputs.

    Returns a dict with keys that map to ``run_full_pipeline()``
    arguments:

    - **spectra_dict** : ``{label: spectrum_object}`` — either
      ``becquerel.Spectrum`` or ``_SpectrumProxy`` (duck-typed with
      ``.livetime``, ``.start_time``, ``.counts``, ``.bin_edges_kev``).
    - **peaks_df** : ``pd.DataFrame`` with columns ``Spectrum,
      PeakEnergy, PeakCounts, PeakUnc``.  Populated from
      ``external_peaks`` when available (Lab 7 path); set to ``None``
      when only raw spectra exist (Lab 11 / .Spe path — the caller
      must run peak extraction separately).
    - **config** : ``NAAConfig`` with timing fields populated from the
      sample's ``TimingInfo``.
    - **eff_func** : the efficiency model passed through (already has
      ``get_eff`` / ``get_eff_error``).
    - **needs_peak_extraction** : ``bool`` — ``True`` when no
      pre-extracted peaks are available and the caller must run
      ``naa_peak_layer.run_peak_extraction()`` before proceeding.

    The caller is responsible for running isotope matching and
    filtering to produce ``hypotheses_df`` before calling
    ``run_full_pipeline()``.

    Parameters
    ----------
    sample : UniversalSample
        Ingested sample data.
    eff_model : EfficiencyModel
        Efficiency calibration model (has ``get_eff`` / ``get_eff_error``).
    config : NAAConfig, optional
        If ``None``, a default ``NAAConfig`` is created and populated
        from ``sample.timing``.  If supplied, timing fields are
        updated only when the config value is still at its default.
    verbose : int
        Verbosity (0 = silent, 1 = summary, 2 = detail).
    """
    # Late import to avoid circular deps at module level
    from naa_config import NAAConfig

    # ── 1. Config with timing ──────────────────────────────────────
    if config is None:
        config = NAAConfig()

    timing = sample.timing
    if timing is not None:
        # Populate irradiation metadata from resolved timing.
        # Only overwrite fields that are still at their default (None/0).
        if config.flux_thermal is None and timing.flux_thermal is not None:
            config.flux_thermal = timing.flux_thermal
        if config.flux_fast is None and timing.flux_fast is not None:
            config.flux_fast = timing.flux_fast
        # irr_start / irr_stop: set as ISO strings if timing has absolute mode
        # For relative mode (Lab 11), these stay None — the pipeline will
        # use irradiation/decay durations from solver_cfg instead.
        if timing.mode == "absolute":
            # Not applicable for Lab 7/11 which use relative timing
            pass

    # Sample mass
    if sample.mass_g is not None and (not config.sample_masses or all(m == 0 for m in config.sample_masses)):
        config.sample_masses = [sample.mass_g]

    # Sample metadata
    if not config.sample_id:
        config.sample_id = sample.sample_id
    if not config.sample_ids:
        config.sample_ids = [sample.sample_id]

    # Matrix type
    if config.sample_matrix == "none" and sample.matrix_type not in ("unknown", ""):
        config.sample_matrix = sample.matrix_type

    # ── 2. Spectra dict ───────────────────────────────────────────
    spectra_dict: Dict[str, Any] = {}
    for label, sd in sample.spectra.items():
        spectra_dict[label] = _build_becquerel_spectrum(sd)

    # ── 3. Peaks DataFrame ────────────────────────────────────────
    peaks_df: Optional[pd.DataFrame] = None
    needs_peak_extraction = True

    if sample.external_peaks:
        # Path B: pre-extracted peaks (Lab 7)
        peaks_df = _external_peaks_to_peaks_df(sample)
        needs_peak_extraction = False
        if verbose >= 1:
            n_peaks = len(peaks_df)
            n_spectra = peaks_df["Spectrum"].nunique() if n_peaks > 0 else 0
            print(f"to_pipeline_inputs: {n_peaks} pre-extracted peaks "
                  f"across {n_spectra} spectrum label(s)")
    else:
        # Path A: raw spectra only (Lab 11, .Spe) — peak extraction needed
        if verbose >= 1:
            print(f"to_pipeline_inputs: no pre-extracted peaks — "
                  f"peak extraction must be run separately "
                  f"(use naa_peak_layer.run_peak_extraction)")

    # ── 4. Build result dict ──────────────────────────────────────
    result = {
        "spectra_dict": spectra_dict,
        "peaks_df": peaks_df,
        "config": config,
        "eff_func": eff_model,
        "needs_peak_extraction": needs_peak_extraction,
    }

    if verbose >= 2:
        print(f"  sample_id        : {sample.sample_id}")
        print(f"  source_format    : {sample.source_format}")
        print(f"  spectra_dict keys: {list(spectra_dict.keys())}")
        print(f"  peaks_df shape   : {peaks_df.shape if peaks_df is not None else 'None'}")
        print(f"  config.sample_id : {config.sample_id}")
        if timing:
            print(f"  timing.mode      : {timing.mode}")
            print(f"  irr_duration_s   : {timing.irr_duration_s:.0f}")
            print(f"  decay_time_s     : {timing.decay_time_s:.0f}")
            print(f"  flux_thermal     : {config.flux_thermal}")
            print(f"  flux_fast        : {config.flux_fast}")

    return result


# =====================================================================
#  Module self-test
# =====================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python naa_universal_ingest.py <path>")
        sys.exit(1)

    samples = ingest_auto(sys.argv[1], verbose=2)
    print_ingestion_report(samples)
