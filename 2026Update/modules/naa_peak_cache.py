"""
naa_peak_cache.py — Deterministic cache for peak extraction results.

Peak extraction (calibration + peak finding + counting) is the most
expensive step in the NAA pipeline and is fully deterministic: same
spectrum files + same config knobs = same output every time.

This module caches the full peak_tables dict (including becquerel
Spectrum objects, counts, calibration diagnostics) as a pickle file
keyed by a SHA-256 fingerprint of all inputs.

Usage in the notebook::

    from naa_peak_cache import cached_peak_extraction

    peak_tables = cached_peak_extraction(
        spectra_files=spectra_files,
        background_file=background_file,
        config=config,
        cache_dir=str(DATA_DIR / "cache"),
        force=False,         # True → ignore cache, re-run
    )

    # Unpack exactly as before
    pf_counts, pf_uncs = peak_tables["counts"]["PF"]
    spectra_dict = peak_tables["spectra_raw"]

Cache files are stored in ``data/cache/`` as::

    peaks_<fingerprint[:16]>.pkl    — the pickled peak_tables dict
    peaks_<fingerprint[:16]>.json   — human-readable metadata (what was hashed)

To invalidate: delete the .pkl file, or pass ``force=True``, or change
any input file or config parameter — the fingerprint will differ and a
fresh extraction will run automatically.

Author: RadWatch / NAA Pipeline
Date: 2026-02
"""

import hashlib
import copy
import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# =====================================================================
#  Config fields that affect peak extraction output
# =====================================================================
#  If ANY of these change, the cache must be invalidated.
#  Grouped by pipeline stage for clarity.

_FINGERPRINT_CONFIG_FIELDS = [
    # ── Calibration ──
    "cal_source",
    "grid_align",
    "cal_mode",       # deprecated but kept for cache invalidation
    "rebin_mode",     # deprecated but kept for cache invalidation
    "cal_enable",
    "cal_reset_existing",
    "cal_fit_energies",
    "cal_optional_energies",
    "cal_anchor_tol_keV",
    "cal_poly_order",
    "cal_max_poly_order",
    "cal_min_snr",
    "cal_xmin_kev",
    "cal_gain_range",
    "cal_de_max",
    "cal_kernel_center",
    "cal_kernel_width",
    "cal_kernel_fwhm",
    "cal_rebin_factor",
    "cal_fail_policy",
    "cal_gain_consistency_max_spread",
    "bg_zero_pad_warnings",

    # ── Peak finding ──
    "peakfinder_snr",
    "peakfinder_find_raw",
    "lower_energy",
    "upper_energy",
    "delta_e",

    # ── Counting methods ──
    "methods",
    "sideband_sub_type",
    "sideband_verbose",
    "interp_sub_type",
    "interp_poly_degree",
    "interp_verbose",

    # ── Post-processing ──
    "count_round_counts",
    "count_repair_uncs_with_sqrtN",
    "count_drop_nonpositive",
]


# =====================================================================
#  Fingerprint computation
# =====================================================================

def _file_hash(path: str, block_size: int = 65536) -> str:
    """SHA-256 of file contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(block_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _config_snapshot(config) -> Dict[str, Any]:
    """Extract cache-relevant config fields as a serializable dict."""
    snap = {}
    for field in _FINGERPRINT_CONFIG_FIELDS:
        val = getattr(config, field, None)
        # Convert tuples/lists to lists for consistent JSON serialization
        if isinstance(val, (tuple, list)):
            val = list(val)
        snap[field] = val
    return snap


def compute_fingerprint(
    spectra_files: Dict[str, str],
    background_file: str,
    config,
) -> tuple:
    """
    Compute a deterministic SHA-256 fingerprint for a peak extraction run.

    Only file *contents* (SHA-256) and config *values* enter the hash.
    File paths are stored in the metadata JSON for human inspection
    but do NOT affect the fingerprint — avoids Windows path
    normalization issues (backslash, drive letter casing, etc.).

    Returns
    -------
    (fingerprint_hex, metadata_dict)
        fingerprint_hex : str — 64-char hex hash
        metadata_dict   : dict — human-readable record of what was hashed
    """
    config_snap = _config_snapshot(config)

    # ── Build the hash-relevant data (NO paths) ──
    hash_data = {
        "spectra_content": {},
        "background_content": None,
        "config": config_snap,
    }

    # Hash spectrum files by label + content only
    for label in sorted(spectra_files.keys()):
        path = spectra_files[label]
        hash_data["spectra_content"][label] = _file_hash(path)

    # Hash background by content only
    hash_data["background_content"] = _file_hash(background_file)

    # Deterministic JSON → SHA-256
    hash_json = json.dumps(hash_data, sort_keys=True, default=str)
    fingerprint = hashlib.sha256(hash_json.encode()).hexdigest()

    # ── Build human-readable metadata (includes paths, for inspection) ──
    meta = {
        "spectra_files": {},
        "background_file": {
            "path": str(background_file),
            "sha256": hash_data["background_content"],
        },
        "config": config_snap,
    }
    for label in sorted(spectra_files.keys()):
        meta["spectra_files"][label] = {
            "path": str(spectra_files[label]),
            "sha256": hash_data["spectra_content"][label],
        }

    return fingerprint, meta


# =====================================================================
#  Cache I/O
# =====================================================================

def _cache_path(cache_dir: str, fingerprint: str, ext: str = ".pkl") -> Path:
    """Build cache file path from fingerprint."""
    return Path(cache_dir) / f"peaks_{fingerprint[:16]}{ext}"


def save_cache(
    peak_tables: Dict,
    cache_dir: str,
    fingerprint: str,
    metadata: Dict,
) -> Path:
    """
    Pickle peak_tables to cache and write companion metadata JSON.

    Returns the path to the .pkl file.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    pkl_path = _cache_path(cache_dir, fingerprint, ".pkl")
    meta_path = _cache_path(cache_dir, fingerprint, ".json")

    # Save pickle
    t0 = time.time()
    with open(pkl_path, "wb") as f:
        pickle.dump(peak_tables, f, protocol=pickle.HIGHEST_PROTOCOL)
    pkl_time = time.time() - t0
    pkl_size = pkl_path.stat().st_size / (1024 * 1024)

    # Save metadata (human-readable, not needed for loading)
    metadata["_cache"] = {
        "fingerprint": fingerprint,
        "pkl_file": pkl_path.name,
        "pkl_size_mb": round(pkl_size, 2),
        "save_time_s": round(pkl_time, 2),
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info(f"Cache saved: {pkl_path.name} ({pkl_size:.1f} MB, {pkl_time:.1f}s)")
    return pkl_path


def load_cache(cache_dir: str, fingerprint: str) -> Optional[Dict]:
    """
    Load cached peak_tables if the pickle exists and is readable.

    Returns None if cache miss or corruption.
    """
    pkl_path = _cache_path(cache_dir, fingerprint, ".pkl")

    if not pkl_path.exists():
        return None

    try:
        t0 = time.time()
        with open(pkl_path, "rb") as f:
            peak_tables = pickle.load(f)
        load_time = time.time() - t0
        pkl_size = pkl_path.stat().st_size / (1024 * 1024)
        logger.info(
            f"Cache hit: {pkl_path.name} ({pkl_size:.1f} MB, {load_time:.1f}s)"
        )
        return peak_tables
    except Exception as e:
        logger.warning(f"Cache load failed ({pkl_path.name}): {e}")
        return None


# =====================================================================
#  List / clean cache
# =====================================================================

def list_cache(cache_dir: str) -> list:
    """
    List all cached peak extraction runs with metadata.

    Returns list of dicts with fingerprint, size, and metadata summary.
    """
    cache = Path(cache_dir)
    if not cache.exists():
        return []

    entries = []
    for meta_path in sorted(cache.glob("peaks_*.json")):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            pkl_path = meta_path.with_suffix(".pkl")
            cfg = meta.get("config", {})
            entries.append({
                "fingerprint": meta.get("_cache", {}).get("fingerprint", "?")[:16],
                "pkl_exists": pkl_path.exists(),
                "size_mb": meta.get("_cache", {}).get("pkl_size_mb", "?"),
                "spectra": list(meta.get("spectra_files", {}).keys()),
                "cal_source": cfg.get("cal_source", cfg.get("cal_mode", "?")),
                "grid_align": cfg.get("grid_align", "?"),
                "methods": cfg.get("methods", "?"),
            })
        except Exception:
            continue
    return entries


def clear_cache(cache_dir: str) -> int:
    """Delete all cache files. Returns number of files removed."""
    cache = Path(cache_dir)
    if not cache.exists():
        return 0
    n = 0
    for f in cache.glob("peaks_*"):
        f.unlink()
        n += 1
    return n


# =====================================================================
#  Main entry point — drop-in wrapper for run_peak_extraction
# =====================================================================

def cached_peak_extraction(
    spectra_files: Dict[str, str],
    background_file: str,
    config,
    cache_dir: str = "data/cache",
    force: bool = False,
) -> Dict:
    """
    Cache-aware wrapper around ``run_peak_extraction``.

    On first call (or when inputs change): runs the full extraction
    pipeline, saves results to ``cache_dir``, and returns them.

    On subsequent calls with identical inputs: loads from cache
    (~1 second instead of ~30+ seconds).

    Parameters
    ----------
    spectra_files : dict
        {label: filepath} for sample spectra.
    background_file : str
        Path to background .Spe file.
    config : NAAConfig
        Pipeline configuration (cal + counting parameters are hashed).
    cache_dir : str
        Directory for cache files (default: "data/cache").
    force : bool
        If True, ignore existing cache and re-run extraction.

    Returns
    -------
    dict
        Same peak_tables dict as ``run_peak_extraction()`` returns:
        {"combined_peaks", "counts", "spectra_raw", "spectra_sub",
         "bg_aligned", "cal_diagnostics"}
    """
    from naa_peak_layer import run_peak_extraction

    # Snapshot config BEFORE extraction — some calibration routines
    # mutate config fields (e.g., overwriting cal_fit_energies with
    # the actual matched anchors).  We fingerprint the snapshot so
    # the hash is stable across runs.
    config_snapshot_fields = {
        f: copy.deepcopy(getattr(config, f, None))
        for f in _FINGERPRINT_CONFIG_FIELDS
    }

    # Compute fingerprint
    fingerprint, metadata = compute_fingerprint(
        spectra_files, background_file, config,
    )
    short_fp = fingerprint[:16]

    # Try cache
    if not force:
        cached = load_cache(cache_dir, fingerprint)
        if cached is not None:
            # Validate structure
            expected_keys = {"combined_peaks", "counts", "spectra_raw"}
            if expected_keys.issubset(cached.keys()):
                print(f"✓ Loaded from cache (fingerprint: {short_fp})")
                _print_cache_summary(cached)
                return cached
            else:
                print(f"⚠ Cache structure invalid — re-running extraction")
    else:
        print(f"  Cache bypassed (force=True)")

    # Cache miss — run extraction
    print(f"  Cache miss (fingerprint: {short_fp}) — running extraction...")
    t0 = time.time()
    peak_tables = run_peak_extraction(spectra_files, background_file, config)
    extract_time = time.time() - t0

    # Restore config fields that extraction may have mutated
    # (e.g., cal routines overwriting cal_fit_energies with matched anchors)
    for field_name, original_val in config_snapshot_fields.items():
        current_val = getattr(config, field_name, None)
        if current_val != original_val:
            logger.debug(
                f"Config field '{field_name}' was mutated by extraction: "
                f"{original_val!r} → {current_val!r}  (restoring)"
            )
            setattr(config, field_name, original_val)

    # Save to cache
    metadata["_extraction_time_s"] = round(extract_time, 1)
    pkl_path = save_cache(peak_tables, cache_dir, fingerprint, metadata)
    print(f"✓ Cached to {pkl_path.name} (extraction took {extract_time:.1f}s)")

    return peak_tables


def load_or_extract_peaks(
    spectra_files: Dict[str, str],
    background_file: str,
    config,
    cache_dir: str = "data/cache",
    force: bool = False,
) -> Dict:
    """
    One-call wrapper that handles fingerprinting, cache lookup (with subset
    fallback), and fresh extraction as a last resort.

    This replaces the ~15-line boilerplate pattern used in notebooks::

        fp, meta = compute_fingerprint(...)
        peak_tables = load_cache(cache_dir, fp)
        if peak_tables is None:
            # iterate over all cached .pkl files looking for a superset ...
            ...
            if peak_tables is None:
                peak_tables = cached_peak_extraction(...)

    With a single call::

        peak_tables = load_or_extract_peaks(
            spectra_files, background_file, config,
            cache_dir=str(DATA_DIR / 'cache'),
        )

    Lookup order
    ------------
    1. **Exact match** — fingerprint matches a cached .pkl file.
    2. **Subset fallback** — a cached .pkl contains a superset of the
       requested spectra labels (e.g. cache has {PF, DL} and we only
       need {PF}).  The first matching cache file wins.
    3. **Fresh extraction** — calls ``cached_peak_extraction()`` which
       runs the full pipeline and writes a new cache entry.

    Parameters
    ----------
    spectra_files : dict
        ``{label: filepath}`` for sample spectra.
    background_file : str
        Path to background ``.Spe`` file.
    config : NAAConfig
        Pipeline configuration (calibration + counting parameters are
        hashed for fingerprinting).
    cache_dir : str
        Directory for cache files (default: ``"data/cache"``).
    force : bool
        If True, skip cache lookup entirely and run a fresh extraction.

    Returns
    -------
    dict
        Same ``peak_tables`` dict that ``cached_peak_extraction()`` and
        ``run_peak_extraction()`` return:
        ``{"combined_peaks", "counts", "spectra_raw", "spectra_sub",
        "bg_aligned", "cal_diagnostics"}``.
    """
    cache_path = Path(cache_dir)
    needed_specs = set(spectra_files.keys())

    if force:
        print("  Cache bypassed (force=True) — running extraction...")
        return cached_peak_extraction(
            spectra_files=spectra_files,
            background_file=background_file,
            config=config,
            cache_dir=cache_dir,
            force=True,
        )

    # ── 1. Exact fingerprint match ──
    t0 = time.time()
    fp, fp_meta = compute_fingerprint(spectra_files, background_file, config)
    short_fp = fp[:16]

    exact = load_cache(cache_dir, fp)
    if exact is not None:
        expected_keys = {"combined_peaks", "counts", "spectra_raw"}
        if expected_keys.issubset(exact.keys()):
            print(f"✓ Loaded from cache — exact match (fingerprint: {short_fp}, {time.time()-t0:.1f}s)")
            _print_cache_summary(exact)
            return exact

    # ── 2. Subset fallback — scan all cached .pkl files ──
    if cache_path.exists():
        for pkl_path in sorted(cache_path.glob("peaks_*.pkl")):
            candidate_fp = pkl_path.stem.replace("peaks_", "")
            candidate = load_cache(cache_dir, candidate_fp)
            if candidate is not None:
                cached_specs = set(candidate.get("spectra_raw", {}).keys())
                if needed_specs.issubset(cached_specs):
                    print(
                        f"✓ Loaded from alternate cache: {pkl_path.name} "
                        f"({time.time()-t0:.1f}s)"
                    )
                    _print_cache_summary(candidate)
                    return candidate

    # ── 3. Fresh extraction ──
    print(f"  No usable cache found (fingerprint: {short_fp}) — running extraction...")
    return cached_peak_extraction(
        spectra_files=spectra_files,
        background_file=background_file,
        config=config,
        cache_dir=cache_dir,
        force=False,
    )


def _print_cache_summary(peak_tables: Dict) -> None:
    """Print a quick summary of what was loaded from cache."""
    spectra = peak_tables.get("spectra_raw", {})
    counts = peak_tables.get("counts", {})
    methods = list(counts.keys())

    print(f"  Spectra: {list(spectra.keys())}")
    print(f"  Methods: {methods}")
    for method in methods:
        c, u = counts[method]
        n_peaks = sum(len(v) for v in c.values()) if isinstance(c, dict) else 0
        print(f"    {method}: {n_peaks} peak×spectrum entries")
