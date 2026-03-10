"""
NAA Metadata Discovery — auto-parse sample metadata from spectrum files.

Scans a data directory for .Spe files, extracts sample IDs from filenames,
reads measurement timestamps and livetimes from file headers, groups files
into samples, and maps sample IDs to species/matrix metadata.

Also checks the adaptive prior registry for learned element weights from
past runs on similar samples.

Usage::

    from naa_metadata_discovery import discover_samples

    samples = discover_samples("/path/to/data/")
    # Returns dict of {sample_id: SampleMeta} with everything auto-parsed.

    # Use in pipeline:
    meta = samples["ucb1902"]
    config.sample_matrix = meta.matrix_type
    config.sample_masses = [meta.mass_g]
    spectra_files = meta.spectra_files
"""

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


# =====================================================================
#  Species → matrix type mapping
# =====================================================================
#  Inferred from biological classification. Add entries as needed.

_SHELLFISH_KEYWORDS = {
    "oyster", "oysters", "mussel", "mussels", "clam", "clams",
    "scallop", "scallops", "shrimp", "crab", "lobster", "abalone",
    "crawfish", "crayfish", "prawn", "squid", "octopus",
}

_PLANT_KEYWORDS = {
    "seaweed", "kelp", "algae", "spinach", "rice", "wheat",
    "tobacco", "hay", "lichen", "moss", "leaf", "leaves",
}

_SOIL_KEYWORDS = {
    "soil", "sediment", "mud", "clay", "sand", "rock", "mineral",
    "ore", "ite",  # granite, bauxite, etc.
}


_FISH_KEYWORDS = {
    "fish", "sole", "halibut", "tilapia", "salmon", "swordfish", "tuna",
    "cod", "rockfish", "catfish", "trout", "bass", "perch", "snapper",
    "mahi", "grouper", "anchovy", "sardine", "mackerel", "herring",
    "flounder", "haddock", "pollock", "wahoo", "barramundi", "carp",
    "pike", "walleye", "eel", "monkfish", "lingcod", "sturgeon",
}


_WATER_KEYWORDS = {
    "water", "filtered", "aqueous", "liquid", "rain", "river", "ocean",
}

_AIR_KEYWORDS = {
    "air", "aerosol", "particulate", "atmospheric",
}

_REACTOR_KEYWORDS = {
    "reactor", "fuel", "steel", "concrete", "containment", "nuclear",
}


def classify_matrix_type(species_or_metadata: Union[str, dict]) -> str:
    """Classify matrix type from a species string or metadata dict.

    Accepts either:
      - a species name string (e.g. ``"Salmon"``)
      - a metadata dict (scans all values for keywords)

    Returns one of: ``'fish_tissue'``, ``'shellfish'``, ``'soil_sediment'``,
    ``'plant_tissue'``, ``'water_filtered'``, ``'air_filter'``,
    ``'reactor_material'``, or ``'unknown'``.
    """
    if isinstance(species_or_metadata, dict):
        text = " ".join(str(v) for v in species_or_metadata.values()).lower()
    else:
        text = species_or_metadata.lower()
    words = set(text.split())

    # Order matters: more specific before general
    # Check fish FIRST — "rock cod" is a fish, not soil
    # Use word-boundary matching to avoid "eel" matching "steel"
    if words & _FISH_KEYWORDS or any(
        re.search(r"\b" + re.escape(kw) + r"\b", text) for kw in _FISH_KEYWORDS
    ):
        return "fish_tissue"
    if words & _SHELLFISH_KEYWORDS:
        return "shellfish"
    if words & _PLANT_KEYWORDS:
        return "plant_tissue"
    if words & _SOIL_KEYWORDS:
        return "soil_sediment"
    if words & _WATER_KEYWORDS:
        return "water_filtered"
    if words & _AIR_KEYWORDS:
        return "air_filter"
    if words & _REACTOR_KEYWORDS:
        return "reactor_material"
    return "unknown"


def infer_matrix_type(species: str) -> str:
    """Deprecated alias for :func:`classify_matrix_type`.

    Kept for backward compatibility — new code should use
    ``classify_matrix_type()`` directly.
    """
    return classify_matrix_type(species)


# =====================================================================
#  .Spe file parser
# =====================================================================

def parse_spe_header(filepath: str) -> dict:
    """
    Parse an ORTEC .Spe file header for metadata.

    Returns dict with keys:
        description, detector, software, meas_date, livetime_s, realtime_s
    """
    info = {}
    try:
        with open(filepath, "r", errors="replace") as f:
            lines = []
            for line in f:
                lines.append(line.rstrip("\r\n"))
                if len(lines) > 30:
                    break  # header is always in first ~15 lines

        state = None
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped == "$SPEC_ID:":
                state = "spec_id"
                continue
            if stripped == "$SPEC_REM:":
                state = "spec_rem"
                continue
            if stripped == "$DATE_MEA:":
                state = "date"
                continue
            if stripped == "$MEAS_TIM:":
                state = "meas_tim"
                continue
            if stripped.startswith("$"):
                state = None
                continue

            if state == "spec_id":
                desc = stripped
                if desc and "no sample description" not in desc.lower():
                    info["description"] = desc
                state = None
            elif state == "spec_rem":
                if stripped.startswith("DET#"):
                    info["detector"] = stripped
                elif stripped.startswith("DETDESC#"):
                    info["detector_desc"] = stripped.split("#", 1)[1].strip()
                elif stripped.startswith("AP#"):
                    info["software"] = stripped.split("#", 1)[1].strip()
            elif state == "date":
                try:
                    info["meas_date"] = datetime.strptime(stripped, "%m/%d/%Y %H:%M:%S")
                except ValueError:
                    try:
                        info["meas_date"] = datetime.strptime(stripped, "%m/%d/%y %H:%M:%S")
                    except ValueError:
                        info["meas_date_raw"] = stripped
                state = None
            elif state == "meas_tim":
                parts = stripped.split()
                if len(parts) >= 2:
                    info["livetime_s"] = int(parts[0])
                    info["realtime_s"] = int(parts[1])
                state = None

    except Exception as e:
        logger.warning(f"Failed to parse {filepath}: {e}")
    return info


# Filenames matching these patterns are skipped (backgrounds, calibrations, etc.)
_SKIP_PATTERNS = [
    re.compile(r"background", re.IGNORECASE),
    re.compile(r"calibr", re.IGNORECASE),
    re.compile(r"blank", re.IGNORECASE),
    re.compile(r"^bg[-_]", re.IGNORECASE),
    re.compile(r"^qc[-_]", re.IGNORECASE),
]

# Built-in filename patterns, tried in order (most specific first).
# Each returns named groups: sample_id (required), period (optional).
_BUILTIN_FILENAME_PATTERNS = [
    # 1. UCB format: ucb1902-3hr.Spe
    (r"(?P<sample_id>ucb\d{3,5})[-_](?P<period>\d+\w+)\.(?:Spe|Spc)$", "UCB"),
    # 2. Generic ID-period: FISH01-30min.Spe, S42-3hr.Spe
    (r"(?P<sample_id>[A-Za-z]+[-_]?\d+)[-_](?P<period>\d+(?:min|hr|h|d|s))\.(?:Spe|Spc)$", "ID-period"),
    # 3. Underscore-sep: my_sample_30min.Spe
    (r"(?P<sample_id>.+?)_(?P<period>\d+(?:min|hr|h|d|s))\.(?:Spe|Spc)$", "underscore-sep"),
    # 4. ID only (no period in filename): sample42.Spe
    (r"(?P<sample_id>[A-Za-z0-9][\w-]+)\.(?:Spe|Spc)$", "ID-only"),
]
_COMPILED_BUILTIN = [(re.compile(p, re.IGNORECASE), name) for p, name in _BUILTIN_FILENAME_PATTERNS]


def parse_spe_filename(
    filename: str,
    custom_patterns: Optional[List[Tuple[str, str]]] = None,
) -> Optional[Tuple[str, Optional[str]]]:
    """Parse sample_id and optional counting period from a .Spe filename.

    Tries custom patterns first (if provided), then built-in patterns in
    order.  Returns ``(sample_id, period)`` where *period* may be ``None``
    if the filename has no counting-period suffix.

    Files matching skip patterns (backgrounds, calibrations, blanks) return
    ``None``.  Non-matching non-skip files also return ``None`` but should
    be tracked by the caller.

    Examples::

        "ucb1902-3hr.Spe"   -> ("ucb1902", "3hr")
        "FISH01-30min.Spe"  -> ("fish01", "30min")
        "sample42.Spe"      -> ("sample42", None)
        "Background_Spectrum_12_20_19.Spe" -> None  (skip)
    """
    # Check skip patterns first
    for skip_re in _SKIP_PATTERNS:
        if skip_re.search(filename):
            return None

    # Only process .Spe / .Spc files
    if not re.search(r"\.(Spe|Spc)$", filename, re.IGNORECASE):
        return None

    # Try custom patterns first
    if custom_patterns:
        for pat_str, _name in custom_patterns:
            m = re.match(pat_str, filename, re.IGNORECASE)
            if m:
                sid = m.group("sample_id").lower()
                period = m.group("period").lower() if "period" in m.groupdict() and m.group("period") else None
                return sid, period

    # Try built-in patterns
    for pat_re, _name in _COMPILED_BUILTIN:
        m = pat_re.match(filename)
        if m:
            sid = m.group("sample_id").lower()
            period = m.group("period").lower() if "period" in m.groupdict() and m.group("period") else None
            return sid, period

    return None


# =====================================================================
#  CSV metadata parser — reads lab spreadsheets
# =====================================================================
#
#  Searches for CSV files in the data directory and parent directories.
#  Recognizes common column names from RadWatch lab metadata sheets:
#    - "2019 Fish Metadata" format: Fish Species, Sample Number, NAA Sample Weight, etc.
#    - "Sample Metadata" master registry: S5 (=UCB ID), Type of Sample, etc.
#    - "Fish Sample Weight" format: Fish Sample, UCB###, Wet Mass, etc.
#  All formats are auto-detected by header inspection.

import csv as _csv

# Column name aliases → canonical field names
_COLUMN_ALIASES = {
    # Sample ID
    "sample number": "sample_id",
    "ucb###": "sample_id",
    "s5": "sample_id",
    "lbnl id#": "lbnl_id",
    "sample id": "sample_id",
    # Species / sample type
    "fish species": "species",
    "fish sample": "species",
    "type of sample": "species",
    # Weights
    "naa sample weight (g)": "mass_g",
    "dry weight (g)": "dry_weight_g",
    "wet weight (g)": "wet_weight_g",
    "dry mass (g)": "dry_weight_g",
    "wet mass (g)": "wet_weight_g",
    "weight uncertainties (±g)": "mass_unc_g",
    # Dates
    "purchase date": "purchase_date",
    "cook date": "cook_date",
    "date harvested": "date_harvested",
    "date prepared": "date_prepared",
    "date meausured": "date_measured",
    "date measured": "date_measured",
    "measured date": "date_measured",
    # Location
    "purchase location": "purchase_location",
    "location harvested": "location_harvested",
    "market or source": "market",
    # Irradiation batch
    "irradiation batch": "irradiation_batch",
    "irr batch": "irradiation_batch",
    "batch id": "irradiation_batch",
    "irradiation_batch": "irradiation_batch",
    # Other
    "% volume": "pct_volume",
    "gamma spectra taken?": "has_spectra",
    "set aside weight (g)": "set_aside_g",
    "notes": "notes",
    "geometry": "geometry",
    "live time": "livetime_s",
    "present location": "storage_location",
}


def _normalize_col(name: str) -> str:
    """Map a CSV column header to its canonical field name."""
    key = name.strip().lower()
    return _COLUMN_ALIASES.get(key, key.replace(" ", "_").replace("(", "").replace(")", ""))


def _normalize_sample_id(raw: str) -> str:
    """Normalize sample ID to a canonical lowercase form.

    Handles UCB format (``UCB1901`` -> ``ucb1901``) and generic IDs
    (strips whitespace, lowercases, replaces spaces/special chars with ``_``).
    """
    s = raw.strip()
    if not s:
        return ""
    # Lowercase + collapse whitespace to underscores + strip leading/trailing punctuation
    normed = re.sub(r"\s+", "_", s.lower())
    normed = re.sub(r"^[_\-]+|[_\-]+$", "", normed)
    return normed


def _parse_float(val: str) -> Optional[float]:
    """Try to parse a float from messy spreadsheet data."""
    if not val or val.strip() in ("", "---", "n/a", "N/A", "nan"):
        return None
    try:
        return float(val.strip().replace(",", ""))
    except (ValueError, TypeError):
        return None


def parse_metadata_csv(filepath: str) -> Dict[str, dict]:
    """
    Parse a metadata CSV and return {sample_id: {field: value}}.

    Auto-detects the CSV format by inspecting headers. Handles:
      - "2019 Fish Metadata" (Species + Sample Number + weights)
      - "Sample Metadata" master registry (UCB000+ with Type of Sample)
      - "Fish Sample Weight" (Fish Sample + UCB###)
      - Any CSV with a recognizable sample ID column
    """
    records = {}
    try:
        with open(filepath, newline="", encoding="utf-8-sig") as f:
            reader = _csv.DictReader(f)
            if not reader.fieldnames:
                return {}

            # Map raw headers → canonical names
            col_map = {}
            for raw in reader.fieldnames:
                canonical = _normalize_col(raw)
                col_map[raw] = canonical

            # Find the sample ID column
            id_col = None
            for raw, canonical in col_map.items():
                if canonical == "sample_id":
                    id_col = raw
                    break
            if id_col is None:
                logger.debug(f"No sample ID column in {filepath}")
                return {}

            for row in reader:
                raw_id = (row.get(id_col) or "").strip()
                if not raw_id:
                    continue
                sid = _normalize_sample_id(raw_id)
                if not sid:
                    continue

                record = {}
                for raw_col, canonical in col_map.items():
                    val = (row.get(raw_col) or "").strip()
                    if not val or val in ("---",):
                        continue
                    # Try numeric parse for weight/measurement columns
                    if canonical.endswith("_g") or canonical in ("mass_g", "pct_volume", "livetime_s"):
                        num = _parse_float(val)
                        if num is not None:
                            record[canonical] = num
                            continue
                    record[canonical] = val
                records[sid] = record

    except Exception as e:
        logger.warning(f"Failed to parse CSV {filepath}: {e}")

    return records


def discover_metadata_csvs(
    search_dirs: List[str],
    verbose: bool = True,
) -> Dict[str, dict]:
    """
    Search directories for metadata CSVs and merge all records.

    Later files override earlier ones for the same sample ID.
    """
    all_records: Dict[str, dict] = {}

    csv_files = []
    seen_paths = set()
    for d in search_dirs:
        p = Path(d)
        if p.is_dir():
            for f in sorted(p.glob("*.csv")):
                rp = f.resolve()
                if rp not in seen_paths:
                    csv_files.append(f)
                    seen_paths.add(rp)
            # Also check common subdirectories
            for subdir in ["sample_metadata", "sample metadata examples", "metadata", "meta"]:
                sub = p / subdir
                if sub.is_dir():
                    for f in sorted(sub.glob("*.csv")):
                        rp = f.resolve()
                        if rp not in seen_paths:
                            csv_files.append(f)
                            seen_paths.add(rp)
        elif p.is_file() and p.suffix.lower() == ".csv":
            rp = p.resolve()
            if rp not in seen_paths:
                csv_files.append(p)
                seen_paths.add(rp)

    for csv_path in csv_files:
        records = parse_metadata_csv(str(csv_path))
        if records:
            if verbose:
                print(f"  Parsed {csv_path.name}: {len(records)} samples")
            all_records.update(records)

    return all_records


# =====================================================================
#  Irradiation metadata (from .Spe timestamps)
# =====================================================================
#
#  For known irradiation batches, we store shared parameters.
#  The auto-parser tries to match samples to batches by measurement dates.

# Hardcoded fallback — used only if irradiation_batches.json not found
_FALLBACK_IRRADIATIONS = {
    "ucdavis_triga_201911": {
        "name": "UC Davis TRIGA Nov 2019",
        "irr_start": "2019-11-08 09:14:00",
        "irr_stop":  "2019-11-08 10:14:00",
        "flux_thermal": 2e11,
        "flux_fast": 1e11,
        "facility": "UC Davis TRIGA",
    },
}
_FALLBACK_MAX_DELAY_DAYS = 90
_FALLBACK_CONTAINER = "polyethylene_vial"


def _load_irradiation_batches(data_dir: str) -> Tuple[Dict[str, dict], int, str]:
    """Load irradiation batch definitions from ``irradiation_batches.json``.

    Returns ``(batches_dict, max_delay_days, default_container_type)``.
    Falls back to hardcoded UCB default if JSON not found.
    """
    json_path = Path(data_dir) / "irradiation_batches.json"
    if json_path.is_file():
        try:
            with open(json_path) as f:
                data = json.load(f)
            batches = data.get("batches", {})
            defaults = data.get("defaults", {})
            max_delay = defaults.get("match_max_delay_days", _FALLBACK_MAX_DELAY_DAYS)
            container = defaults.get("container_type", _FALLBACK_CONTAINER)
            logger.debug(f"Loaded {len(batches)} irradiation batch(es) from {json_path.name}")
            return batches, max_delay, container
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to read {json_path}: {e} — using hardcoded fallback")
    return dict(_FALLBACK_IRRADIATIONS), _FALLBACK_MAX_DELAY_DAYS, _FALLBACK_CONTAINER


def _match_irradiation(
    meas_dates: Dict[str, datetime],
    batches: Dict[str, dict],
    max_delay_days: int = _FALLBACK_MAX_DELAY_DAYS,
    batch_id: Optional[str] = None,
) -> Optional[dict]:
    """Match a sample to a known irradiation batch.

    Priority:
    1. If ``batch_id`` is provided (from CSV metadata), do a direct lookup.
    2. Otherwise, fall back to timestamp matching: the earliest measurement
       must fall AFTER the irradiation stop and within
       ``max_delay_days`` of it.
    """
    # Priority 1: direct batch ID lookup
    if batch_id:
        key = batch_id.strip().lower().replace(" ", "_")
        if key in batches:
            return batches[key]

    # Priority 2: timestamp-based matching
    if not meas_dates:
        return None
    earliest = min(meas_dates.values())
    for irr in batches.values():
        irr_stop = datetime.fromisoformat(irr["irr_stop"])
        delay = (earliest - irr_stop).total_seconds() / 86400.0
        if 0 <= delay <= max_delay_days:
            return irr
    return None


# ── Spectrum key mapping ──
# Legacy mapping: preserved for backward compatibility with existing peak caches.
_LEGACY_PERIOD_TO_KEY = {
    "30min": "spec30",
    "3hr":   "spec3h",
    "24hr":  "spec24h",
}


def _period_to_spec_key(period: Optional[str] = None,
                        livetime_s: Optional[int] = None) -> str:
    """Build a pipeline spectrum key from period string or livetime.

    Priority:
    1. Legacy mapping (preserves existing peak cache fingerprints).
    2. Dynamic conversion from period string (``"30min"`` -> ``"spec30m"``).
    3. Derivation from livetime (``1800`` -> ``"spec30m"``).
    4. Fallback: return the period string itself.

    Examples::

        _period_to_spec_key("30min")            -> "spec30"   (legacy)
        _period_to_spec_key("3hr")              -> "spec3h"   (legacy)
        _period_to_spec_key("2hr")              -> "spec2h"   (dynamic)
        _period_to_spec_key("1d")               -> "spec1d"   (dynamic)
        _period_to_spec_key(None, livetime_s=1800)  -> "spec30m"
        _period_to_spec_key(None, livetime_s=10800) -> "spec3h"
    """
    # Try legacy mapping first
    if period and period in _LEGACY_PERIOD_TO_KEY:
        return _LEGACY_PERIOD_TO_KEY[period]

    # Dynamic from period string
    if period:
        m = re.match(r"(\d+)(min|hr|h|d|s)$", period, re.IGNORECASE)
        if m:
            num, unit = m.group(1), m.group(2).lower()
            unit_map = {"min": "m", "hr": "h", "h": "h", "d": "d", "s": "s"}
            return f"spec{num}{unit_map.get(unit, unit)}"
        return period  # unrecognized period format — use as-is

    # Derive from livetime
    if livetime_s is not None:
        _lt_to_key = {
            1800: "spec30m", 3600: "spec1h", 7200: "spec2h",
            10800: "spec3h", 21600: "spec6h", 43200: "spec12h",
            86400: "spec24h", 86400 * 2: "spec2d", 86400 * 7: "spec7d",
        }
        if livetime_s in _lt_to_key:
            return _lt_to_key[livetime_s]
        # Approximate: find closest bracket
        if livetime_s < 300:
            return f"spec{livetime_s}s"
        elif livetime_s < 5400:
            return f"spec{round(livetime_s / 60)}m"
        elif livetime_s < 172800:
            return f"spec{round(livetime_s / 3600)}h"
        else:
            return f"spec{round(livetime_s / 86400)}d"

    return "spec_unknown"


# =====================================================================
#  SampleMeta dataclass
# =====================================================================

@dataclass
class SampleMeta:
    """Discovered metadata for one sample."""
    sample_id: str
    species: str
    mass_g: float
    matrix_type: str
    container_type: str = "unknown"
    sample_index: int = 0

    # Irradiation
    irr_start: str = ""
    irr_stop: str = ""
    flux_thermal: float = 0.0
    flux_fast: float = 0.0
    facility: str = ""

    # Parsed from .Spe files
    spectra_files: Dict[str, str] = field(default_factory=dict)
    meas_dates: Dict[str, datetime] = field(default_factory=dict)
    livetimes: Dict[str, int] = field(default_factory=dict)

    # Adaptive prior weights (populated if registry has past runs)
    adaptive_prior: Optional[Dict[str, float]] = None
    n_similar_runs: int = 0

    # Extra metadata from any source
    extra: Dict[str, Any] = field(default_factory=dict)

    # Warnings collected during discovery (missing mass, unknown matrix, etc.)
    discovery_warnings: List[str] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        """Convert to plain dict for JSON serialization."""
        d = {
            "sample_id": self.sample_id,
            "species": self.species,
            "mass_g": self.mass_g,
            "matrix_type": self.matrix_type,
            "container_type": self.container_type,
            "sample_index": self.sample_index,
            "irr_start": self.irr_start,
            "irr_stop": self.irr_stop,
            "flux_thermal": self.flux_thermal,
            "flux_fast": self.flux_fast,
            "facility": self.facility,
            "spectra_files": self.spectra_files,
            "meas_dates": {k: v.isoformat() for k, v in self.meas_dates.items()},
            "livetimes": self.livetimes,
        }
        if self.adaptive_prior:
            d["adaptive_prior"] = self.adaptive_prior
            d["n_similar_runs"] = self.n_similar_runs
        if self.extra:
            d["extra"] = self.extra
        if self.discovery_warnings:
            d["discovery_warnings"] = list(self.discovery_warnings)
        return d


# =====================================================================
#  Main discovery function
# =====================================================================

def discover_samples(
    data_dir: str,
    sample_ids: Optional[List[str]] = None,
    check_priors: bool = True,
    registry_path: Optional[str] = None,
    cache_path: Optional[str] = None,
    save_cache: bool = True,
    verbose: bool = True,
    filename_patterns: Optional[List[Tuple[str, str]]] = None,
    require_irradiation: bool = True,
) -> Dict[str, SampleMeta]:
    """
    Auto-discover samples from spectrum files in a directory.

    Works with **any** sample naming convention.  Extracts what it can
    from ``.Spe`` headers (measurement time, livetime), references CSV/JSON
    metadata for the rest, and **flags** missing critical info clearly
    instead of silently defaulting.

    Parameters
    ----------
    data_dir : str
        Directory to scan for spectrum files.
    sample_ids : list of str, optional
        Only return these sample IDs.  If None, returns all discovered.
    check_priors : bool
        If True, queries the adaptive prior registry for past runs.
    registry_path : str, optional
        Path to run_registry.jsonl.
    cache_path : str, optional
        Path to the metadata cache JSON.  Default:
        ``data_dir/sample_metadata.json``.
    save_cache : bool
        Auto-save merged metadata to ``cache_path`` after discovery.
    verbose : bool
        Print discovery summary and warnings.
    filename_patterns : list of (regex, name) tuples, optional
        Custom filename patterns to try before built-in ones.  Each regex
        must define a ``sample_id`` named group and optionally ``period``.
    require_irradiation : bool
        If True (default), emit a CRITICAL warning when no irradiation
        data is found for a sample.

    Returns
    -------
    dict[str, SampleMeta]
        Discovered samples keyed by sample_id.
    """
    data_path = Path(data_dir).resolve()
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    # ── Resolve cache path ──
    if cache_path is None:
        cache_path = str(data_path / "sample_metadata.json")

    # ── Load existing cache (supplemental fallback) ──
    cached_meta: Dict[str, dict] = {}
    cache_file = Path(cache_path)
    if cache_file.is_file():
        try:
            with open(cache_file) as f:
                cached_meta = json.load(f)
            if verbose:
                print(f"Loaded metadata cache: {len(cached_meta)} samples "
                      f"from {cache_file.name}")
        except (json.JSONDecodeError, IOError):
            if verbose:
                print(f"  Warning: could not read cache {cache_file.name}")

    # ── Load irradiation batches from JSON ──
    batches, max_delay_days, default_container = _load_irradiation_batches(str(data_path))

    # ── Extract custom patterns from sample_metadata.json if present ──
    custom_patterns = filename_patterns
    if custom_patterns is None:
        disc_cfg = cached_meta.get("_discovery_config", {})
        raw_pats = disc_cfg.get("filename_patterns")
        if raw_pats and isinstance(raw_pats, list):
            custom_patterns = [(p.get("regex", ""), p.get("name", "custom"))
                               for p in raw_pats if isinstance(p, dict)]

    # ── Scan for spectrum files ──
    spe_files = sorted(
        list(data_path.glob("*.Spe")) +
        list(data_path.glob("*.Spc")) +
        list(data_path.glob("*.spe")) +
        list(data_path.glob("*.spc"))
    )

    if verbose:
        print(f"Scanning {data_path}: found {len(spe_files)} spectrum files")

    # ── Group by sample ID (parse header EARLY for livetime-derived keys) ──
    sample_files: Dict[str, Dict[str, Path]] = {}
    sample_headers: Dict[str, Dict[str, dict]] = {}  # sid → {spec_key: header}
    unmatched_files: List[str] = []

    for f in spe_files:
        parsed = parse_spe_filename(f.name, custom_patterns=custom_patterns)
        if parsed is None:
            # Check if it was skipped (background/cal) vs truly unmatched
            is_skip = any(sp.search(f.name) for sp in _SKIP_PATTERNS)
            if not is_skip:
                unmatched_files.append(f.name)
            continue
        sid, period = parsed
        if sample_ids and sid not in sample_ids:
            continue

        # Parse header early to get livetime for spec key derivation
        header = parse_spe_header(str(f))
        livetime = header.get("livetime_s")

        spec_key = _period_to_spec_key(period, livetime_s=livetime)

        if sid not in sample_files:
            sample_files[sid] = {}
            sample_headers[sid] = {}
        sample_files[sid][spec_key] = f
        sample_headers[sid][spec_key] = header

    if unmatched_files and verbose:
        print(f"  Unmatched spectrum files ({len(unmatched_files)}):")
        for uf in unmatched_files[:10]:
            print(f"    - {uf}")
        if len(unmatched_files) > 10:
            print(f"    ... and {len(unmatched_files) - 10} more")

    # ── Discover metadata from CSV files ──
    search_dirs = [
        str(data_path / "sample_metadata"),
    ]
    csv_meta = discover_metadata_csvs(search_dirs, verbose=verbose)
    if csv_meta and verbose:
        print(f"  Total CSV metadata: {len(csv_meta)} samples across all files")

    # ── Build SampleMeta for each ──
    samples: Dict[str, SampleMeta] = {}
    all_warnings: List[str] = []

    for idx, sid in enumerate(sorted(sample_files.keys())):
        files = sample_files[sid]
        headers = sample_headers.get(sid, {})
        warnings_list: List[str] = []

        # Look up CSV metadata for this sample
        csv_info = csv_meta.get(sid, {})
        # Look up cache as fallback
        cache_info = cached_meta.get(sid, {})

        # Species: CSV > cache > sample_id (with warning)
        species = csv_info.get("species") or cache_info.get("species")
        if not species:
            species = sid
            warnings_list.append(
                f"No species/sample description found for '{sid}' — using sample ID as label")

        # Mass: CSV mass_g > CSV dry_weight_g > cache mass_g > 1.0 (with warning)
        mass_g = csv_info.get("mass_g", csv_info.get(
            "dry_weight_g", cache_info.get("mass_g")))
        if mass_g is None:
            mass_g = 1.0
            warnings_list.append(
                f"WARNING: No sample mass found for '{sid}' — defaulting to 1.0 g")
        if isinstance(mass_g, str):
            mass_g = _parse_float(mass_g) or 1.0

        # Matrix type with warning on unknown
        matrix_type = classify_matrix_type(species)
        if matrix_type == "unknown":
            warnings_list.append(
                f"Cannot infer matrix type for '{sid}' (species='{species}') — set to 'unknown'")

        meta = SampleMeta(
            sample_id=sid,
            species=species,
            mass_g=mass_g,
            matrix_type=matrix_type,
            container_type=default_container,
            sample_index=idx,
        )

        # Populate from already-parsed headers
        for spec_key, fpath in sorted(files.items()):
            meta.spectra_files[spec_key] = str(fpath)
            header = headers.get(spec_key, {})
            if "meas_date" in header:
                meta.meas_dates[spec_key] = header["meas_date"]
            if "livetime_s" in header:
                meta.livetimes[spec_key] = header["livetime_s"]

        # Match to irradiation batch (CSV batch ID → timestamp fallback)
        batch_id = csv_info.get("irradiation_batch") or meta.extra.get("irradiation_batch")
        irr = _match_irradiation(meta.meas_dates, batches,
                                 max_delay_days=max_delay_days, batch_id=batch_id)
        if irr:
            meta.irr_start = irr["irr_start"]
            meta.irr_stop = irr["irr_stop"]
            meta.flux_thermal = irr["flux_thermal"]
            meta.flux_fast = irr["flux_fast"]
            meta.facility = irr.get("facility", "")
        elif require_irradiation:
            warnings_list.append(
                f"CRITICAL: No irradiation data found for '{sid}'!\n"
                f"      NAA requires: irr_start, irr_stop, flux_thermal, flux_fast.\n"
                f"      Options:\n"
                f"        1. Add a batch to data/irradiation_batches.json\n"
                f"        2. Add 'irradiation_batch' column to CSV metadata\n"
                f"        3. Set these manually in the notebook config cell")

        # Store extra CSV fields (purchase location, dates, etc.)
        for k, v in csv_info.items():
            if k not in ("species", "mass_g", "sample_id"):
                meta.extra[k] = v

        # Supplement extra fields from cache (don't overwrite fresh data)
        cache_extra = cache_info.get("extra", {})
        for k, v in cache_extra.items():
            if k not in meta.extra:
                meta.extra[k] = v

        meta.discovery_warnings = warnings_list
        all_warnings.extend(warnings_list)
        samples[sid] = meta

    # ── Check adaptive priors ──
    if check_priors:
        _enrich_with_priors(samples, data_path, registry_path, verbose)

    # ── Auto-save cache ──
    if save_cache and cache_path:
        _save_cache(samples, cache_path, cached_meta, verbose)

    # ── Summary ──
    if verbose:
        print(f"\nDiscovered {len(samples)} samples:")
        print(f"  {'ID':10s}  {'Species':22s}  {'Matrix':15s}  {'Mass':>5s}  {'Spectra':>7s}  {'Priors'}")
        print("  " + "-" * 80)
        for sid, m in sorted(samples.items()):
            n_spec = len(m.spectra_files)
            prior_str = (f"{m.n_similar_runs} runs" if m.adaptive_prior
                         else "static only")
            print(f"  {sid:10s}  {m.species:22s}  {m.matrix_type:15s}  "
                  f"{m.mass_g:>5.1f}  {n_spec:>7d}  {prior_str}")

    # ── Warnings summary ──
    if verbose and all_warnings:
        print(f"\n{'=' * 60}")
        print(f"  DISCOVERY WARNINGS ({len(all_warnings)})")
        print(f"{'=' * 60}")
        for w in all_warnings:
            for line in w.split("\n"):
                print(f"  {line}")
        print(f"{'=' * 60}")

    return samples


def _save_cache(
    samples: Dict[str, "SampleMeta"],
    cache_path: str,
    existing_cache: Dict[str, dict],
    verbose: bool,
) -> None:
    """Merge fresh discovery into the cache and write it back.

    Samples found by fresh discovery overwrite their cache entries.
    Samples only in the cache (e.g., from a different data_dir or a
    previous run with more sample_ids) are preserved.
    """
    merged = dict(existing_cache)  # start from old cache
    for sid, meta in samples.items():
        merged[sid] = meta.to_dict()
    out = Path(cache_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(merged, f, indent=2, default=str)
    if verbose:
        print(f"  Cache updated: {len(merged)} samples → {out.name}")


def _enrich_with_priors(
    samples: Dict[str, SampleMeta],
    data_path: Path,
    registry_path: Optional[str],
    verbose: bool,
) -> None:
    """Check the adaptive prior registry for learned weights."""
    try:
        from naa_adaptive_priors import (
            load_registry,
            find_similar_runs,
            build_adaptive_prior,
        )
    except ImportError:
        if verbose:
            print("  (adaptive priors module not available)")
        return

    reg_path = registry_path or str(data_path.parent / "data" / "run_registry.jsonl")
    registry = load_registry(reg_path)
    if not registry:
        if verbose:
            print("  No run registry found — adaptive priors unavailable.")
        return

    if verbose:
        print(f"  Run registry: {len(registry)} past runs")

    for sid, meta in samples.items():
        query = {
            "species": meta.species,
            "matrix_type": meta.matrix_type,
            "sample_mass_g": meta.mass_g,
        }
        similar = find_similar_runs(registry, query, min_similarity=0.10)
        if similar:
            meta.n_similar_runs = len(similar)
            # Build the blended prior
            from naa_adaptive_priors import _compute_empirical_prior
            empirical = _compute_empirical_prior(similar, min_runs_for_element=1)
            if empirical:
                meta.adaptive_prior = empirical
                if verbose:
                    top = sorted(empirical.items(), key=lambda x: -x[1])[:5]
                    print(f"  {sid}: {len(similar)} similar runs, "
                          f"top priors: {dict(top)}")


# =====================================================================
#  Save discovered metadata to JSON
# =====================================================================

def save_discovered_metadata(
    samples: Dict[str, SampleMeta],
    output_path: str,
) -> None:
    """Save discovered metadata to JSON for inspection/editing."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {sid: meta.to_dict() for sid, meta in sorted(samples.items())}
    with open(out, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"Saved metadata for {len(data)} samples → {out}")


# =====================================================================
#  Print summary with adaptive prior element weights
# =====================================================================

def print_prior_report(samples: Dict[str, SampleMeta]) -> None:
    """Show adaptive prior weights per sample (if available)."""
    for sid, meta in sorted(samples.items()):
        print(f"\n{'='*60}")
        print(f"  {sid} — {meta.species} ({meta.matrix_type})")
        print(f"{'='*60}")
        if meta.adaptive_prior:
            print(f"  Adaptive prior from {meta.n_similar_runs} similar runs:")
            print(f"  {'Element':>8s}  {'Weight':>7s}  {'Meaning'}")
            print(f"  {'-'*40}")
            for elem, w in sorted(meta.adaptive_prior.items(),
                                   key=lambda x: -x[1]):
                if w >= 0.70:
                    meaning = "consistently detected"
                elif w >= 0.40:
                    meaning = "sometimes detected"
                elif w >= 0.10:
                    meaning = "rarely detected"
                else:
                    meaning = "almost never seen"
                print(f"  {elem:>8s}  {w:>7.3f}  {meaning}")
        else:
            print("  No adaptive priors — using static CRM prior only.")
            print("  (Run the pipeline and call log_run() to start building history.)")


# =====================================================================
#  CLI entry point
# =====================================================================

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "../data"
    samples = discover_samples(data_dir, verbose=True)
    if "--save" in sys.argv:
        save_discovered_metadata(samples, "../data/sample_metadata.json")
    if "--priors" in sys.argv:
        print_prior_report(samples)
