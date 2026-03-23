"""
Nuclear data loading, caching, and lookup for the NAA pipeline.

This module is the single gateway for all nuclear reference data:
  - Gamma-ray database      (Carsus NNDCReader -> pickle cache)
  - Cross-section LUT       (JAEA scrape via xsec_data -> CSV)
  - Background isotope set  (naa_background -> JSON)
  - Natural abundances       (pyteomics + naa_Isotopic_Abundance objects -> JSON)
  - Detector efficiency      (analysis_methods.Efficiency from JSON)

Design:
  load_nuclear_data(config) -> dict with all of the above.
  Each source follows a "load-or-create" pattern:
    1. Check DATA_DIR for a cached file.
    2. If present -> load and return.
    3. If missing  -> build from source, save to DATA_DIR, return.

  get_cross_section() does an additional live-scrape fallback when
  the LUT doesn't contain a requested isotope.

Data directory:
  Defaults to Path(__file__).parent.parent / "data"
  (i.e. 2026Update/data/ when modules/ lives in 2026Update/modules/)
  Override via config.data_dir.

Reaction string convention (2026 cleanup):
  All reaction strings are stored and compared as pure ASCII:
      "(n,g)"  for neutron capture   (was "(n,gamma)" in ENDF notation)
      "(n,p)"  for neutron-proton
      "(n,a)"  for neutron-alpha
  The normalise_reaction() function handles any legacy Unicode/garbled
  gamma variants that may appear in old CSV caches or external data.

Bugs fixed from previous version:
  - XS LUT column name: real CSV uses 'xs_barns', old code looked for 'value_barn'
  - XS LUT isotope format: real CSV uses 'Na-23', old code normalised to 'Na23'
  - natural_isotope_dict is a SET not a dict: fallback now iterates module objects
  - Abundance key format: now stores Na23, NA23, Na-23 for cross-module compat
  - Added live JAEA scraper fallback in get_cross_section() so missing parents
    don't silently produce NaN (kills scoring S7 and quantification)
  - ENCODING FIX: All gamma Unicode variants normalised to ASCII "(n,g)".
    The Greek gamma char gets double/triple-encoded across editors and OSes,
    producing garbled strings that silently fail string matching.
"""

import json
import pickle
import warnings
import logging
import re
import os
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from naa_utils import (
    parse_isotope,
    normalise_isotope_name,
    isotope_to_upper,
    ensure_dir,
)

logger = logging.getLogger(__name__)


# =====================================================================
#  Singleton store for module-level cached state
# =====================================================================

class NuclearDataCacheStore:
    """Singleton store for cached state in naa_nuclear_data.

    Wraps the live cross-section scrape cache so that tests can call
    ``NuclearDataCacheStore.reset()`` to clear state between runs.
    """

    _instance: Optional["NuclearDataCacheStore"] = None

    def __init__(self):
        self._xs_live_cache: Dict[tuple, Optional[float]] = {}

    @classmethod
    def get(cls) -> "NuclearDataCacheStore":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Call in test teardown to clear all cached data."""
        cls._instance = None

    @property
    def xs_live_cache(self) -> Dict[tuple, Optional[float]]:
        return self._xs_live_cache


# =====================================================================
#  REACTION STRING NORMALISATION
# =====================================================================
#
#  The Greek letter gamma (U+03B3) gets double- and triple-encoded
#  when files pass through different editors, OSes, and copy-paste.
#
#  UTF-8 gamma:       \xce\xb3         (2 bytes) -> displays correctly
#  Double-encoded:    \xc3\x8e\xc2\xb3 (4 bytes) -> garbled
#  Triple-encoded:    6-8 bytes         -> severely garbled
#
#  These are all DIFFERENT Python strings.  Exact matching fails silently.
#
#  Fix: canonical ASCII forms for all internal use.
#  normalise_reaction() catches any legacy variant.
# =====================================================================

# Canonical ASCII reaction strings — use ONLY these in code
RXN_NG = "(n,g)"      # neutron capture  (formerly Unicode gamma)
RXN_NP = "(n,p)"      # neutron-proton
RXN_NA = "(n,a)"      # neutron-alpha

# Regex that matches any Unicode or garbled-gamma byte sequences
_GAMMA_CHARS = re.compile(
    r"[\u03b3\u00ce\u00b3\u00c3\u0178\u00c2\u00c5\u00bd\u00c6\u0092]+"
)


def normalise_reaction(rxn: str) -> str:
    """
    Collapse any encoding variant of (n,gamma) into ASCII '(n,g)'.

    Handles:
      - Correct Unicode gamma (U+03B3)
      - Double-encoded (latin re-interpretation of UTF-8 bytes)
      - Triple-encoded (another round of corruption)
      - Text forms:  (n,gamma), ng, n,g
    Pure ASCII strings like '(n,p)' pass through unchanged.

    Examples
    --------
    >>> normalise_reaction("(n,g)")
    '(n,g)'
    >>> normalise_reaction("(n,p)")
    '(n,p)'
    """
    if not isinstance(rxn, str):
        return str(rxn)
    low = rxn.strip().lower()
    # Fast path: already canonical
    if low in ("(n,g)", "(n,gamma)", "ng", "n,g"):
        return RXN_NG
    if low in ("(n,p)", "np", "n,p"):
        return RXN_NP
    if low in ("(n,a)", "n,a"):
        return RXN_NA
    # Catch any garbled gamma characters
    if _GAMMA_CHARS.search(rxn):
        return RXN_NG
    if "gamma" in low:
        return RXN_NG
    return rxn


def normalise_lut_reactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise the 'reaction' column of an XS LUT DataFrame in-place.

    Converts all encoding variants to ASCII '(n,g)' / '(n,p)'.
    Should be called immediately after loading any LUT from CSV.
    """
    if "reaction" in df.columns:
        df["reaction"] = df["reaction"].apply(normalise_reaction)
    return df


# ─── Default data directory ──────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _resolve_data_dir(config=None) -> Path:
    """Return the data directory, preferring config.data_dir if set."""
    if config is not None and hasattr(config, "data_dir") and config.data_dir:
        return Path(config.data_dir).resolve()
    return DATA_DIR


# =====================================================================
#  Get Nuclear Data
# =====================================================================

def load_nuclear_data(config: "NAAConfig") -> Dict[str, Any]:
    """
    Load and return all nuclear data required by the pipeline.

    Parameters
    ----------
    config : NAAConfig
        Fields used: lower_energy, upper_energy, hl_lower, hl_upper,
        br_cutoff, delta_e, data_dir.

    Returns
    -------
    dict with keys:
        "gamma_db"             -> pd.DataFrame  (filtered gamma lines)
        "gamma_db_full"        -> pd.DataFrame  (unfiltered)
        "xs_lut"               -> pd.DataFrame  (cross-section lookup table)
        "background_isotopes"  -> set[str]       (upper-case names)
        "background_lines"     -> callable       (naa_background.background)
        "natural_abundance"    -> dict           ({name: fraction, ...})
    """
    data_dir = _resolve_data_dir(config)
    data: Dict[str, Any] = {}

    # 1. Gamma-ray database
    full_db = _load_gamma_database(data_dir)
    data["gamma_db_full"] = full_db
    data["gamma_db"] = _filter_gamma_db(
        full_db,
        e_range=(config.lower_energy, config.upper_energy),
        t_range=(config.hl_lower, config.hl_upper),
        i_min=config.br_cutoff,
        tol_e=config.delta_e,
    )

    # 2. Cross-section LUT
    data["xs_lut"] = _load_xs_lut(data_dir)

    # 3. Background isotopes
    data["background_isotopes"] = _load_background_isotopes(data_dir)
    data["background_lines"] = _get_background_line_matcher()

    # 4. Natural abundance
    data["natural_abundance"] = _load_natural_abundance(data_dir)

    logger.info(
        f"Nuclear data loaded: {len(data['gamma_db'])} gamma lines, "
        f"{len(data['xs_lut'])} XS entries, "
        f"{len(data['background_isotopes'])} BG isotopes, "
        f"{len(data['natural_abundance'])} natural abundances."
    )
    return data


# =====================================================================
#  Analysis Methods: load_efficiency Efficiency class
# =====================================================================

def load_efficiency(eff_json_path: str):
    """
    Load a fitted Efficiency object from a calibration JSON.

    Parameters
    ----------
    eff_json_path : str or Path
        Path to the JSON produced by Efficiency.save_fit().

    Returns
    -------
    analysis_methods.Efficiency
    """
    try:
        import analysis_methods as am
    except ImportError:
        raise ImportError(
            "analysis_methods.py not on sys.path. "
            "Ensure the repo root is added before importing."
        )
    eff = am.Efficiency()
    eff.set_parameters(str(eff_json_path))
    # NOTE: plotter_pretty() uses Plotly fig.show() which hangs outside
    # notebooks. Call it explicitly in your notebook if you want the plot:
    #   eff_func.plotter_pretty(ylim=0.04)
    return eff


# =====================================================================
#  GAMMA-RAY DATABASE  (Carsus -> pickle cache)
# =====================================================================

def _load_gamma_database(data_dir: Path) -> pd.DataFrame:
    """
    Load the full NNDC decay-radiation table.

    Strategy:
      1. Pickle cache exists -> load (fastest).
      2. Portable CSV.gz exists -> load and cache as pickle.
      3. Carsus NNDCReader (if installed).
      4. becquerel.tools.nndc.fetch_decay_radiation fallback.
      5. Cache result as both pickle and CSV.gz for next time.
    """
    ensure_dir(data_dir)
    cache_pkl = data_dir / "gamma_db_nndc.pkl"
    cache_csv = data_dir / "gamma_db_nndc.csv.gz"

    # -- try pickle cache (fast path) --
    if cache_pkl.exists():
        try:
            df = pd.read_pickle(cache_pkl)
            logger.info(f"Gamma DB loaded from pickle cache: {len(df)} rows")
            return df
        except Exception as exc:
            logger.warning(f"Pickle cache read failed ({exc}), trying CSV.gz...")

    # -- try portable CSV.gz --
    if cache_csv.exists():
        try:
            df = pd.read_csv(cache_csv, index_col=0, low_memory=False)
            _ensure_gamma_schema(df)
            logger.info(f"Gamma DB loaded from CSV.gz: {len(df)} rows")
            # Re-cache as pickle for faster subsequent loads
            _save_pickle_cache(df, cache_pkl)
            return df
        except Exception as exc:
            logger.warning(f"CSV.gz read failed ({exc}), rebuilding from source...")

    # -- try Carsus --
    df = _try_carsus()

    # -- fallback to becquerel NNDC --
    if df is None or df.empty:
        df = _try_becquerel_nndc()

    # -- ensure schema --
    if df is None or df.empty:
        logger.warning("No gamma-ray database available! Returning empty DF.")
        df = pd.DataFrame(columns=[
            "Element", "A", "Rad Energy", "Rad Intensity",
            "T1/2 (sec)", "Radiation", "Metastable",
        ])
    else:
        _ensure_gamma_schema(df)

    # -- save both cache formats --
    _save_pickle_cache(df, cache_pkl)
    _save_csv_cache(df, cache_csv)

    return df


def _ensure_gamma_schema(df: pd.DataFrame) -> None:
    """Coerce column types in-place for the gamma DB."""
    if "Metastable" not in df.columns:
        df["Metastable"] = False
    for col in ["Rad Energy", "Rad Intensity", "T1/2 (sec)"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "A" in df.columns:
        df["A"] = pd.to_numeric(df["A"], errors="coerce")


def _save_pickle_cache(df: pd.DataFrame, path: Path) -> None:
    """Write pickle cache (fast loads, not portable across versions)."""
    try:
        df.to_pickle(path)
        logger.info(f"Gamma DB pickle cached: {len(df)} rows -> {path}")
    except Exception as exc:
        logger.warning(f"Could not write pickle cache: {exc}")


def _save_csv_cache(df: pd.DataFrame, path: Path) -> None:
    """Write gzipped CSV cache (portable across Python/pandas versions)."""
    try:
        df.to_csv(path, index=True)
        logger.info(f"Gamma DB CSV.gz cached: {len(df)} rows -> {path}")
    except Exception as exc:
        logger.warning(f"Could not write CSV.gz cache: {exc}")


def _try_carsus() -> Optional[pd.DataFrame]:
    """Attempt to load decay data via Carsus NNDCReader."""
    try:
        from carsus.io.nuclear import NNDCReader
        from carsus.io.nuclear.nndc import DECAY_DATA_SOURCE_DIR
        has_local = os.path.isdir(DECAY_DATA_SOURCE_DIR)
        reader = NNDCReader(remote=not has_local)
        df = reader.decay_data.copy()
        logger.info(f"Carsus loaded: {len(df)} rows (local={has_local})")
        return df
    except Exception as exc:
        logger.info(f"Carsus not available: {exc}")
        return None


def _try_becquerel_nndc() -> Optional[pd.DataFrame]:
    """Fallback: use becquerel's NNDC scraper."""
    try:
        from becquerel.tools.nndc import fetch_decay_radiation
        df = fetch_decay_radiation(
            e_range=(0, 4000), t_range=(1, 1e12), i_range=(0.01, None),
        )
        if "Metastable" not in df.columns:
            df["Metastable"] = False
        logger.info(f"becquerel NNDC fallback: {len(df)} rows")
        return df
    except Exception as exc:
        logger.info(f"becquerel NNDC fallback failed: {exc}")
        return None


def _filter_gamma_db(
    df: pd.DataFrame,
    e_range: tuple = (0, 3000),
    t_range: tuple = (60, 5e8),
    i_min: float = 1.0,
    tol_e: float = 0.8,
    tol_511: float = 1.0,
) -> pd.DataFrame:
    """
    Filter the full gamma DB for the analysis energy/half-life window.

    Keeps only discrete gamma transitions ('g'), removes 511 keV,
    deduplicates close lines within each isotope.
    Metastable isomers pass the half-life filter unconditionally.
    """
    if df.empty:
        return df.copy()

    e0, e1 = e_range
    t0, t1 = t_range
    out = df.copy()

    # Energy + intensity filter
    out = out[(out["Rad Energy"] >= e0) & (out["Rad Energy"] <= e1)]
    out = out[out["Rad Intensity"] >= i_min]

    # Radiation type: discrete gammas only
    if "Radiation" in out.columns:
        out = out[out["Radiation"].str.lower().fillna("").eq("g")]

    # Half-life: ground-state only; metastables pass through
    is_meta = out.get("Metastable", pd.Series(False, index=out.index))
    is_meta = is_meta.fillna(False).astype(bool)
    ground = out[~is_meta]
    meta = out[is_meta]
    ground = ground[
        (ground["T1/2 (sec)"] >= t0) & (ground["T1/2 (sec)"] <= t1)
    ]
    out = pd.concat([ground, meta], ignore_index=True)

    # Remove 511 keV annihilation photons
    out = out[(out["Rad Energy"] - 511).abs() > tol_511]

    # Deduplicate close lines within each (Element, A)
    out = out.sort_values(["Element", "A", "Rad Energy"]).reset_index(drop=True)
    deduped = []
    for (elem, mass), grp in out.groupby(["Element", "A"], sort=False):
        grp = grp.sort_values("Rad Energy")
        keep_idx, last_e = [], None
        for idx, e in zip(grp.index, grp["Rad Energy"].values):
            if last_e is None or abs(e - last_e) > tol_e:
                keep_idx.append(idx)
                last_e = e
        deduped.append(out.loc[keep_idx])

    out = pd.concat(deduped, ignore_index=True) if deduped else out.iloc[0:0]

    for col in ["Element", "A", "Rad Energy", "Rad Intensity",
                "T1/2 (sec)", "Metastable"]:
        if col not in out.columns:
            out[col] = np.nan if col != "Metastable" else False

    return out


# =====================================================================
#  NNDC UNCERTAINTY PARSERS
# =====================================================================

# Time-unit multipliers for T1/2 (txt) notation
_HL_UNITS = {
    "S": 1.0, "M": 60.0, "H": 3600.0, "D": 86400.0,
    "Y": 3.15576e7, "MS": 1e-3, "US": 1e-6, "NS": 1e-9,
    "EV": None, "KEV": None, "MEV": None,  # widths, not times
}


def _parse_nndc_last_digit_unc(value: float, unc_str) -> float:
    """
    Parse NNDC "last digit" uncertainty notation.

    Examples:
        value=99.99, unc_str="20" → 0.20
        value=14.956, unc_str="3" → 0.003
        value=100, unc_str="5"    → 5.0

    Returns NaN if unc_str is non-numeric or missing.
    """
    if unc_str is None or (isinstance(unc_str, float) and np.isnan(unc_str)):
        return np.nan
    s = str(unc_str).strip()
    if not s or not s.replace(".", "").isdigit():
        return np.nan
    try:
        unc_digits = float(s)
    except (ValueError, TypeError):
        return np.nan

    # Determine scale from the value's decimal places
    val_str = f"{value:.15g}"
    if "." in val_str:
        n_decimals = len(val_str.split(".")[1].rstrip("0")) or 0
    else:
        n_decimals = 0

    return unc_digits * (10 ** -n_decimals)


def parse_halflife_uncertainty(txt: str) -> Tuple[float, float]:
    """
    Parse NNDC T1/2 (txt) format into (halflife_sec, unc_sec).

    Format: "VALUE UNIT [UNC_DIGITS]"
    Examples:
        "613.9 S 6"   → (613.9, 0.6)  seconds
        "14.956 H 3"  → (53841.6, 10.8)  seconds
        "12.32 Y 2"   → (3.887e8, 6.31e6)  seconds
        "STABLE"       → (inf, 0.0)

    Returns (nan, nan) if unparseable.
    """
    if not isinstance(txt, str):
        return (np.nan, np.nan)

    txt = txt.strip()
    if txt.upper() in ("STABLE", ""):
        return (np.inf, 0.0)

    parts = txt.split()
    if len(parts) < 2:
        return (np.nan, np.nan)

    try:
        value = float(parts[0])
    except (ValueError, TypeError):
        return (np.nan, np.nan)

    unit = parts[1].upper()
    mult = _HL_UNITS.get(unit)
    if mult is None:
        return (np.nan, np.nan)  # width-type or unknown unit

    hl_sec = value * mult

    if len(parts) >= 3:
        unc_val = _parse_nndc_last_digit_unc(value, parts[2])
        unc_sec = unc_val * mult if np.isfinite(unc_val) else np.nan
    else:
        unc_sec = np.nan

    return (hl_sec, unc_sec)


def get_halflife_uncertainty(
    iso: str,
    gamma_db: pd.DataFrame,
    half_life_tol: float = 0.1,
) -> float:
    """
    Get the absolute half-life uncertainty (seconds) for an isotope.

    Looks up T1/2 (txt) in the gamma_db and parses the NNDC notation.
    Returns NaN if not available.
    """
    if "T1/2 (txt)" not in gamma_db.columns:
        return np.nan

    elt, mass, want_meta = parse_isotope(iso)
    if elt is None or mass is None:
        return np.nan

    mask = (
        (gamma_db["Element"].str.lower() == elt.lower())
        & (gamma_db["A"] == mass)
    )
    if "Metastable" in gamma_db.columns:
        mask = mask & (gamma_db["Metastable"] == want_meta)

    sub = gamma_db[mask]
    if sub.empty:
        return np.nan

    # Take the first non-null T1/2 (txt) entry
    txt_vals = sub["T1/2 (txt)"].dropna()
    if txt_vals.empty:
        return np.nan

    _, unc_sec = parse_halflife_uncertainty(str(txt_vals.iloc[0]))
    return unc_sec


# =====================================================================
#  EXPECTED GAMMA LINES (from gamma DB)
# =====================================================================

def fetch_expected_lines(
    iso: str,
    gamma_db: pd.DataFrame,
    hl: Optional[float] = None,
    br_cutoff: float = 1.0,
    energy_range: tuple = (0, 3000),
    half_life_tol: float = 0.1,
    delta_e: float = 0.8,
    return_uncertainties: bool = False,
    _cache: dict = {},
) -> "Tuple[List[float], List[float]] | Tuple[List[float], List[float], List[float]]":
    """
    Return (energies, intensities) for a single isotope from the gamma DB.

    Cached in-memory across calls within the same session.

    Parameters
    ----------
    iso : str      -- e.g. 'Na24', 'Fe59', 'Tc99m'
    gamma_db       -- the gamma-ray database (filtered or full)
    hl : float     -- known half-life for half-life window filtering
    br_cutoff      -- minimum branching ratio (%)
    energy_range   -- (E_min, E_max) keV
    half_life_tol  -- fractional tolerance for half-life matching
    delta_e        -- dedup tolerance in keV
    return_uncertainties : bool
        If True, also return BR uncertainties (absolute %) parsed
        from the Uncertainty.3 column (NNDC last-digit notation).

    Returns
    -------
    (energies, intensities) or (energies, intensities, br_uncs)
        Lists of keV, branching ratios (%), and optionally BR
        uncertainties (absolute %).
    """
    key = (iso, round(hl or 0, 2), br_cutoff,
           energy_range, half_life_tol, delta_e, return_uncertainties)
    if key in _cache:
        return _cache[key]

    elt, mass, want_meta = parse_isotope(iso)
    if elt is None or mass is None:
        empty = ([], [], []) if return_uncertainties else ([], [])
        _cache[key] = empty
        return empty

    mask = (
        (gamma_db["Element"].str.lower() == elt.lower())
        & (gamma_db["A"] == mass)
    )
    if "Metastable" in gamma_db.columns:
        mask = mask & (gamma_db["Metastable"] == want_meta)

    sub = gamma_db[mask].copy()

    # Energy range
    e_lo, e_hi = energy_range
    sub = sub[(sub["Rad Energy"] >= e_lo) & (sub["Rad Energy"] <= e_hi)]

    # BR cutoff
    sub = sub[sub["Rad Intensity"] >= br_cutoff]

    # Half-life window (ground state only)
    if hl is not None and hl > 0 and not want_meta:
        t_lo = hl * (1 - half_life_tol)
        t_hi = hl * (1 + half_life_tol)
        sub = sub[
            (sub["T1/2 (sec)"] >= t_lo) & (sub["T1/2 (sec)"] <= t_hi)
        ]

    # Remove 511 keV
    sub = sub[(sub["Rad Energy"] - 511).abs() > 2.0]

    # Deduplicate close energies
    sub = sub.sort_values("Rad Energy")
    keep_idx, last_e = [], None
    for idx, e in zip(sub.index, sub["Rad Energy"].values):
        if last_e is None or abs(e - last_e) > delta_e:
            keep_idx.append(idx)
            last_e = e
    sub = sub.loc[keep_idx] if keep_idx else sub.iloc[0:0]

    energies = sub["Rad Energy"].tolist()
    intensities = sub["Rad Intensity"].tolist()

    if return_uncertainties:
        # Parse BR uncertainties from Uncertainty.3 (NNDC last-digit)
        # Use .iloc to avoid issues with non-unique index (Isotope index)
        br_uncs = []
        has_unc3 = "Uncertainty.3" in sub.columns
        for i in range(len(sub)):
            br_val = float(sub.iloc[i]["Rad Intensity"])
            unc_raw = sub.iloc[i]["Uncertainty.3"] if has_unc3 else np.nan
            br_uncs.append(_parse_nndc_last_digit_unc(br_val, unc_raw))
        result = (energies, intensities, br_uncs)
    else:
        result = (energies, intensities)

    _cache[key] = result
    return result


# =====================================================================
#  CROSS-SECTION LUT  (JAEA -> CSV cache)
# =====================================================================

# Standard isotopes to pre-fetch when building from scratch
_DEFAULT_ISOTOPES = [
    "Na-23", "Al-27", "Cl-35", "Cl-37", "K-39", "K-41",
    "Mn-55", "Fe-58", "Co-59", "Cu-63", "Cu-65", "Zn-64", "Zn-66",
    "Ga-69", "Ga-71", "As-75", "Br-79", "Br-81", "Se-74", "Se-76",
    "Rb-85", "Rb-87", "Sr-84", "Sr-86", "Sr-88", "Zr-90", "Mo-92",
    "Mo-98", "Mo-100", "Ag-107", "Ag-109", "Cd-114", "In-113",
    "In-115", "Sn-112", "Sb-121", "Sb-123", "I-127", "Cs-133",
    "Ba-130", "Ba-132", "Ba-138", "La-139", "Ce-140", "Sm-152",
    "Sm-154", "Eu-151", "Eu-153", "Gd-160", "Dy-164", "Ho-165",
    "Er-170", "Lu-175", "Hf-180", "Ta-181", "W-186", "Re-187",
    "Ir-191", "Ir-193", "Au-197", "Hg-196", "Hg-202", "Th-232",
    "U-238", "Sc-45", "Ti-50", "V-51", "Cr-50", "Cr-52",
    "Fe-54", "Fe-56", "Fe-57", "Ni-58", "Ni-60", "Ni-62",
    "Ca-44", "Ca-46", "Ca-48",
]
_REACTIONS = [RXN_NG, RXN_NP]          # ["(n,g)", "(n,p)"]
_ENERGIES = ["thermal", "fast"]


def _load_xs_lut(data_dir: Path) -> pd.DataFrame:
    """
    Load the cross-section LUT (CSV preferred, pickle fallback).

    Normalises column names to canonical schema:
      isotope, element, A, reaction, energy, xs_barns

    IMPORTANT: Also normalises the reaction column to ASCII via
    normalise_lut_reactions() so that old CSVs with garbled gamma
    characters are fixed on load.
    """
    ensure_dir(data_dir)
    csv_path = data_dir / "xsec_lut.csv"
    pkl_path = data_dir / "xs_lut.pkl"

    # -- Try CSV --
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            df = _normalise_xs_columns(df)
            df = normalise_lut_reactions(df)  # FIX: clean up garbled gamma
            logger.info(f"XS LUT loaded from CSV: {len(df)} entries")
            return df
        except Exception as exc:
            logger.warning(f"CSV read failed ({exc})")

    # -- Try pickle (legacy format) --
    if pkl_path.exists():
        try:
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, pd.DataFrame):
                df = _normalise_xs_columns(data)
                df = normalise_lut_reactions(df)
                df.to_csv(csv_path, index=False)
                return df
            if isinstance(data, dict):
                df = _dict_to_xs_df(data)
                df = normalise_lut_reactions(df)
                df.to_csv(csv_path, index=False)
                return df
        except Exception as exc:
            logger.warning(f"Pickle read failed ({exc})")

    # -- Build from scratch --
    logger.info("Building XS LUT from JAEA (may take a few minutes)...")
    df = _build_xs_lut(_DEFAULT_ISOTOPES)
    if not df.empty:
        try:
            df.to_csv(csv_path, index=False)
            logger.info(f"XS LUT cached: {len(df)} entries -> {csv_path}")
        except Exception as exc:
            logger.warning(f"Could not cache XS LUT: {exc}")
    return df


def _normalise_xs_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise XS LUT columns to the canonical schema.

    Handles:
      - Old format columns (value_barn -> xs_barns)
      - Missing element/A columns (parsed from isotope string)
      - Case-insensitive column name matching
    """
    df = df.copy()

    # Column renames for backward compat
    rename_map = {}
    if "value_barn" in df.columns and "xs_barns" not in df.columns:
        rename_map["value_barn"] = "xs_barns"
    if "Isotope" in df.columns and "isotope" not in df.columns:
        rename_map["Isotope"] = "isotope"
    df.rename(columns=rename_map, inplace=True)

    # Ensure xs_barns exists
    if "xs_barns" not in df.columns:
        df["xs_barns"] = np.nan

    # Parse element and A from isotope if missing
    if "element" not in df.columns or "A" not in df.columns:
        elts, masses = [], []
        for iso in df.get("isotope", pd.Series(dtype=str)):
            elt, mass, _ = parse_isotope(str(iso))
            elts.append(elt)
            masses.append(mass)
        if "element" not in df.columns:
            df["element"] = elts
        if "A" not in df.columns:
            df["A"] = masses

    # Coerce types
    df["A"] = pd.to_numeric(df["A"], errors="coerce")
    df["xs_barns"] = pd.to_numeric(df["xs_barns"], errors="coerce")

    return df


def _build_xs_lut(isotopes: list) -> pd.DataFrame:
    """Build the LUT by scraping JAEA for each isotope x reaction x energy.

    Post-processing:
      - Computes Q-values for (n,p) and (n,a) reactions via AME2020.
      - Zeros thermal XS for endothermic (Q < 0) threshold reactions.
    """
    from nuclear_data_unified import compute_reaction_qvalue

    rows = []
    total = len(isotopes)
    for i, iso in enumerate(isotopes, 1):
        elt, mass, _ = parse_isotope(iso)
        if elt is None or mass is None:
            continue
        for rxn in _REACTIONS:
            for eng in _ENERGIES:
                xs_val = None
                e_thr = None
                try:
                    result = xsec_data(elt, mass, reaction=rxn,
                                       energy=eng, full=True)
                    xs_val = result.get("xs_barns")
                    e_thr = result.get("e_thr_MeV")
                except Exception:
                    pass
                rows.append({
                    "isotope": f"{elt}-{mass}",
                    "element": elt,
                    "A": int(mass),
                    "reaction": rxn,       # always ASCII "(n,g)" or "(n,p)"
                    "energy": eng,
                    "xs_barns": float(xs_val) if xs_val is not None else None,
                    "e_thr_MeV": e_thr,
                    "source": "JAEA_scrape",
                    "updated_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                })
        if i % 10 == 0:
            logger.info(f"  XS LUT progress: {i}/{total}")

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(
        subset=["isotope", "reaction", "energy"], keep="last"
    )

    # ── Post-processing: Q-values + endothermic cleanup ──
    df["q_value_keV"] = np.nan
    _ELEMENT_Z = _build_element_z_map()

    for idx, row in df.iterrows():
        rxn = row["reaction"]
        if rxn not in ("(n,p)", "(n,a)", "(n,g)"):
            continue
        elt = row["element"]
        a = int(row["A"])
        z = _ELEMENT_Z.get(elt.capitalize())
        if z is None:
            continue
        q = compute_reaction_qvalue(z, a, rxn)
        if q is not None:
            df.at[idx, "q_value_keV"] = q

    # Zero thermal XS for endothermic threshold reactions (Q < 0).
    # In practice this only affects (n,p) and future (n,a) — neutron
    # capture (n,g) is always exothermic so Q>0 filter passes it through.
    endo_mask = (
        (df["q_value_keV"] < 0)
        & (df["energy"] == "thermal")
        & df["xs_barns"].notna()
    )
    n_zeroed = endo_mask.sum()
    if n_zeroed > 0:
        df.loc[endo_mask, "xs_barns"] = np.nan
        logger.info(f"  Zeroed {n_zeroed} endothermic thermal XS entries (Q < 0)")

    return df


def _build_element_z_map() -> Dict[str, int]:
    """Build element symbol -> atomic number mapping from AME2020 data."""
    from nuclear_data_unified import _load_ame2020
    df = _load_ame2020()
    if df.empty:
        return {}
    # Index is (Z, A), get unique Z per element
    z_map = {}
    for (z, a), row in df.iterrows():
        el = row["element"].strip()
        if el and el not in z_map:
            z_map[el] = z
    return z_map


def _dict_to_xs_df(data: dict) -> pd.DataFrame:
    """Convert legacy dict-format LUT to DataFrame."""
    rows = []
    for key, val in data.items():
        if isinstance(key, tuple) and len(key) >= 3:
            iso_str = str(key[0])
            elt, mass, _ = parse_isotope(iso_str)
            rows.append({
                "isotope": f"{elt}-{mass}" if elt else iso_str,
                "element": elt,
                "A": mass,
                "reaction": normalise_reaction(str(key[1])),
                "energy": str(key[2]),
                "xs_barns": float(val) if val is not None else None,
            })
    return pd.DataFrame(rows)


# =====================================================================
#  CROSS-SECTION LOOKUP  (LUT -> live-scrape fallback)
# =====================================================================

# In-memory cache for live-scraped values (avoids repeat JAEA hits)
# Delegated to NuclearDataCacheStore singleton (defined above)


def get_cross_section(
    xs_lut: pd.DataFrame,
    isotope: str,
    reaction: str = "(n,g)",
    energy: str = "thermal",
) -> float:
    """
    Look up a cross-section value.

    Search order:
      1. LUT DataFrame (tries multiple name formats).
      2. In-memory live cache (previous scrapes this session).
      3. Live JAEA scrape via xsec_data().

    Returns np.nan if not found by any method.

    Parameters
    ----------
    xs_lut : pd.DataFrame -- the cached LUT (from nuclear_data["xs_lut"])
    isotope : str          -- e.g. 'Na23', 'Na-23', 'Fe58'
    reaction : str         -- '(n,g)' or '(n,p)'  (legacy gamma variants accepted)
    energy : str           -- 'thermal' or 'fast'
    """
    # Normalise reaction string BEFORE any lookup
    reaction = normalise_reaction(reaction)

    # -- 1. Try LUT --
    if xs_lut is not None and not xs_lut.empty:
        val = _lut_lookup(xs_lut, isotope, reaction, energy)
        if np.isfinite(val):
            return val

        # If the LUT intentionally zeroed this thermal entry
        # (endothermic Q < 0), do NOT fall through to live scrape.
        # Only applies to thermal; fast neutrons CAN cause endothermic
        # rxns. (n,g) is always exothermic so this naturally passes.
        if energy == "thermal" and "q_value_keV" in xs_lut.columns:
            elt_chk, mass_chk, _ = parse_isotope(isotope)
            if elt_chk and mass_chk:
                q_mask = (
                    (xs_lut["element"].str.lower() == elt_chk.lower())
                    & (xs_lut["A"] == mass_chk)
                    & (xs_lut["reaction"] == reaction)
                    & (xs_lut["energy"] == "thermal")
                    & (xs_lut["q_value_keV"] < 0)
                )
                if q_mask.any():
                    return np.nan

    # -- 2. Live scrape fallback --
    elt, mass, _ = parse_isotope(isotope)
    if elt is None or mass is None:
        return np.nan

    cache_key = (elt.lower(), mass, reaction, energy)
    _xs_cache = NuclearDataCacheStore.get().xs_live_cache
    if cache_key in _xs_cache:
        v = _xs_cache[cache_key]
        return float(v) if v is not None else np.nan

    try:
        val = xsec_data(elt, mass, reaction=reaction, energy=energy)
        _xs_cache[cache_key] = val
        if val is not None and np.isfinite(val):
            logger.debug(
                f"  Live XS: {elt}-{mass} {reaction} {energy} = {val:.4g} b"
            )
            return float(val)
    except Exception as exc:
        logger.debug(f"  Live XS scrape failed for {isotope}: {exc}")
        _xs_cache[cache_key] = None

    return np.nan


def _lut_lookup(
    xs_lut: pd.DataFrame,
    isotope: str,
    reaction: str,
    energy: str,
) -> float:
    """
    Search the LUT DataFrame for a cross-section.

    The reaction parameter is expected to already be normalised to ASCII.
    The LUT's reaction column should also be normalised (done at load time).

    Handles both isotope name formats:
      - "Na-23" (hyphenated, from generate_xsec_lut.ipynb)
      - "Na23"  (normalised, from naa_utils)
    Also matches by (element, A) columns when available.
    """
    elt, mass, _ = parse_isotope(isotope)
    if elt is None or mass is None:
        return np.nan

    # Determine which columns exist
    has_elt = "element" in xs_lut.columns
    has_a = "A" in xs_lut.columns
    has_iso = "isotope" in xs_lut.columns
    xs_col = "xs_barns" if "xs_barns" in xs_lut.columns else "value_barn"
    if xs_col not in xs_lut.columns:
        return np.nan

    rxn_col = "reaction" if "reaction" in xs_lut.columns else None
    eng_col = "energy" if "energy" in xs_lut.columns else None
    if rxn_col is None or eng_col is None:
        return np.nan

    # -- Strategy 1: match by element + A (most robust) --
    if has_elt and has_a:
        mask = (
            (xs_lut["element"].str.lower() == elt.lower())
            & (xs_lut["A"] == mass)
            & (xs_lut[rxn_col] == reaction)
            & (xs_lut[eng_col] == energy)
        )
        matches = xs_lut.loc[mask, xs_col]
        if not matches.empty:
            v = matches.iloc[0]
            if pd.notna(v):
                return float(v)

    # -- Strategy 2: match by isotope string variants --
    if has_iso:
        candidates = [
            f"{elt}-{mass}",              # Na-23
            f"{elt}{mass}",               # Na23
            f"{elt.upper()}-{mass}",      # NA-23
            f"{elt.upper()}{mass}",        # NA23
            f"{elt.lower()}-{mass}",      # na-23
        ]
        for cand in candidates:
            mask = (
                (xs_lut["isotope"] == cand)
                & (xs_lut[rxn_col] == reaction)
                & (xs_lut[eng_col] == energy)
            )
            matches = xs_lut.loc[mask, xs_col]
            if not matches.empty:
                v = matches.iloc[0]
                if pd.notna(v):
                    return float(v)

    return np.nan


# =====================================================================
#  JAEA SCRAPER  (From analysis_methods.xsec_data)
#  Gilder rules <3
# =====================================================================

# JAEA's HTML table serves the REAL Unicode gamma: (n,γ) with U+03B3.
# BeautifulSoup extracts it as-is.  So we translate our clean ASCII
# forms to what JAEA actually sends for the row comparison.
_JAEA_RXN_MAP = {
    "(n,g)": "(n,\u03b3)",    # ASCII -> real Unicode gamma for JAEA match
    "(n,p)": "(n,p)",         # pure ASCII, no translation needed
    "(n,a)": "(n,a)",
}


def xsec_data(
    abb: str,
    A_0: int,
    reaction: str = "(n,g)",
    energy: str = "thermal",
    full: bool = False,
) -> "Optional[float] | Optional[dict]":
    """
    Scrape a single cross-section value from the JAEA JENDL-5 database.

    This is the same logic as analysis_methods.xsec_data(), reproduced
    here so naa_nuclear_data has no import-time dependency on that file.

    Callers pass ASCII:  "(n,g)" or "(n,p)"
    Internally maps to JAEA's Unicode gamma for the HTML table match.

    Parameters
    ----------
    abb : str   -- element symbol, e.g. 'Na', 'Fe'
    A_0 : int   -- mass number, e.g. 23, 58
    reaction    -- '(n,g)' or '(n,p)'   (ASCII canonical form)
    energy      -- 'thermal', 'fast', 'resonance_integral',
                  'maxwellian_average', 'g_factor', 'fiss_spec_avg'
    full : bool -- if True, return dict with 'xs_barns' and 'e_thr_MeV'
                   instead of just the float value.

    Returns
    -------
    float (barns) or None if not found / network error.
    If full=True: dict with keys 'xs_barns' (float|None), 'e_thr_MeV' (float|None).
    """
    # Normalise caller input to ASCII, then map to JAEA's Unicode
    reaction = normalise_reaction(reaction)
    jaea_rxn = _JAEA_RXN_MAP.get(reaction, reaction)

    bslink = _jaea_urlcreator(abb, A_0)
    if bslink is None:
        return {"xs_barns": None, "e_thr_MeV": None} if full else None

    table = bslink.table
    if table is None:
        return {"xs_barns": None, "e_thr_MeV": None} if full else None

    # Match reaction in JAEA table rows.
    #   row[1] from JAEA contains "(n,γ)" with real Unicode gamma
    #   jaea_rxn is also "(n,γ)" — direct comparison, proven to work.
    #
    # Threshold reactions may embed the threshold text in cell 1
    # (e.g. "(n,p) ( E-thr = 1.896 MeV )") or in a separate cell 2.
    # We handle both by checking cell 1 with startswith as a fallback,
    # and detecting the threshold cell to compute a column offset.
    table_rows = table.find_all("tr")
    for tr in table_rows:
        td = tr.find_all("td")
        row = [i.text for i in td]
        if len(row) < 2:
            continue

        cell1_clean = row[1].replace(" ", "")
        # Primary match: exact (works for standard rows and threshold
        # rows where cell 1 is just the reaction name).
        # Fallback: startswith (handles pages where the threshold text
        # is appended to cell 1, e.g. "(n,p)(E-thr=1.896MeV)").
        if cell1_clean != jaea_rxn:
            if not cell1_clean.startswith(jaea_rxn + "("):
                continue

        # Threshold reactions (n,p), (n,a), etc. may have an extra
        # <td> at index 2 containing "( E-thr = X MeV )" which shifts
        # all data columns by +1.  Standard (n,g) and exothermic
        # reactions have the thermal XS directly at index 2.
        offset = 0
        e_thr = None
        has_thr_cell = False
        if len(row) > 2 and "E-thr" in row[2]:
            has_thr_cell = True
            offset = 1
            m = re.search(r'([\d.]+)\s*(MeV|keV)', row[2])
            if m:
                e_thr = float(m.group(1))
                if m.group(2) == "keV":
                    e_thr *= 1e-3  # convert to MeV
        # Also check cell 1 for inline threshold text
        if e_thr is None and "E-thr" in row[1]:
            m = re.search(r'([\d.]+)\s*(MeV|keV)', row[1])
            if m:
                e_thr = float(m.group(1))
                if m.group(2) == "keV":
                    e_thr *= 1e-3

        # Column indices for the JAEA JENDL-5 table layout.
        # Standard 8-cell row (exothermic, e.g. (n,g)):
        #   [MT, reaction, thermal, maxwellian, g_factor,
        #    res_integral, 14-MeV, fiss_spec_avg]
        # Truncated 5-cell threshold row (endothermic, e.g. (n,p)):
        #   [MT, reaction, E-thr, 14-MeV, fiss_spec_avg]
        #   Only fast and fiss_spec_avg are reported; thermal is
        #   physically meaningless for threshold reactions.
        if has_thr_cell and len(row) <= 5:
            # Truncated threshold row: no thermal/maxwell/g/RI columns
            col_map = {
                "fast": 3,               # 14-MeV column
                "fiss_spec_avg": 4,
            }
        else:
            col_map = {
                "thermal": 2 + offset,
                "maxwellian_average": 3 + offset,
                "g_factor": 4 + offset,
                "resonance_integral": 5 + offset,
                "fast": 6 + offset,          # 14-MeV column
                "fiss_spec_avg": 7 + offset,
            }
        col_idx = col_map.get(energy)
        if col_idx is None:
            return {"xs_barns": None, "e_thr_MeV": e_thr} if full else None

        try:
            x_sec = row[col_idx]
        except IndexError:
            return {"xs_barns": None, "e_thr_MeV": e_thr} if full else None

        xs_val = _parse_jaea_value(x_sec)
        if full:
            return {"xs_barns": xs_val, "e_thr_MeV": e_thr}
        return xs_val

    return {"xs_barns": None, "e_thr_MeV": None} if full else None


def _jaea_urlcreator(abb: str, A_0: int):
    """Create and fetch the JAEA JENDL-5 page for an isotope."""
    try:
        import urllib.request
        from bs4 import BeautifulSoup
    except ImportError:
        logger.warning("urllib/bs4 not available for JAEA scraping")
        return None

    A_num = str(int(A_0)).zfill(3)
    url = (
        "http://wwwndc.jaea.go.jp/cgi-bin/Tab80WWW.cgi?/data"
        f"/JENDL/JENDL-5-prc/intern/{abb.capitalize()}{A_num}.intern"
    )
    try:
        import warnings as _w
        html = urllib.request.urlopen(url, timeout=15)
        with _w.catch_warnings():
            _w.filterwarnings("ignore", message=".*strip_cdata.*", category=DeprecationWarning)
            return BeautifulSoup(html, "lxml")
    except Exception as e:
        logger.debug(f"JAEA fetch failed for {abb.capitalize()}{A_num}: {e}")
        return None


def _parse_jaea_value(x_sec_str: str) -> Optional[float]:
    """
    Parse a JAEA cross-section string like '13.3 (b)' or '5.21 (mb)'.

    Handles unit suffixes: (kb), (b), (mb), (ub)/(mu b), (nb).
    """
    parts = x_sec_str.strip().split()
    if len(parts) < 1:
        return None
    try:
        x_val = float(parts[0])
    except ValueError:
        return None

    if len(parts) < 2:
        return x_val  # assume barns

    unit = parts[1].strip()
    unit_multipliers = {
        "(kb)": 1e3,
        "(b)": 1.0,
        "(mb)": 1e-3,
        "(ub)": 1e-6,      # ASCII micro
        "(nb)": 1e-9,
    }
    # Also handle the actual mu character (in case JAEA sends it)
    if "b)" in unit and unit not in unit_multipliers:
        # Catch any micro-barn variant
        if "u" in unit.lower() or "\u00b5" in unit or "\u03bc" in unit:
            return x_val * 1e-6
    return x_val * unit_multipliers.get(unit, 1.0)

# =====================================================================
#  XS COVERAGE -- Batch check + scrape for scored isotopes
# =====================================================================

def ensure_xs_coverage(
    scored_df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    config: "NAAConfig",
    reactions: tuple = (RXN_NG,),
    energies: tuple = ("thermal",),
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Ensure the XS LUT has cross-sections for all NG parents in scored_df.

    For each unique NGParent in scored_df:
      1. Check if it already exists in xs_lut (fast bisect-style lookup)
      2. If missing: try JAEA live scrape
      3. Append newly scraped values to xs_lut DataFrame
      4. Save updated LUT back to CSV cache

    This should be called AFTER scoring but BEFORE calculate_concentrations()
    so that quantification has the best possible XS coverage.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Output of score_isotopes(). Must have 'NGParent' column.
    nuclear_data : dict
        The nuclear_data dict from load_nuclear_data().
        Will be MODIFIED in-place: nuclear_data["xs_lut"] gets expanded.
    config : NAAConfig
        For data_dir (where to save updated CSV).
    reactions : tuple
        Reaction types to ensure coverage for.  Use ASCII: ("(n,g)",)
    energies : tuple
        Energy regimes to ensure coverage for.
    verbose : bool
        Print progress summary.

    Returns
    -------
    dict
        The same nuclear_data dict (modified in-place), for chaining.
    """
    xs_lut = nuclear_data.get("xs_lut", pd.DataFrame())

    # Normalise reactions in case caller used legacy strings
    reactions = tuple(normalise_reaction(r) for r in reactions)

    # -- Collect unique parent isotopes that need XS --
    parents_needed: Set[str] = set()

    if "NGParent" in scored_df.columns:
        for p in scored_df["NGParent"].dropna().unique():
            parents_needed.add(str(p).strip())

    if "NPParent" in scored_df.columns:
        for p in scored_df["NPParent"].dropna().unique():
            parents_needed.add(str(p).strip())

    if not parents_needed:
        if verbose:
            print("  No parent isotopes to check XS for.")
        return nuclear_data

    # -- Check which parents are missing specific (reaction, energy) combos --
    coverage_set = _get_lut_coverage_set(xs_lut)

    missing = []
    already_covered = 0

    for parent in sorted(parents_needed):
        elt, mass, _ = parse_isotope(parent)
        if elt is None:
            continue
        iso_key = f"{elt.lower()}-{mass}"

        for rxn in reactions:
            for eng in energies:
                if (iso_key, rxn, eng) in coverage_set:
                    already_covered += 1
                else:
                    missing.append((parent, elt, mass, rxn, eng))

    total_needed = len(parents_needed) * len(reactions) * len(energies)

    if verbose:
        print(f"  XS coverage check: {len(parents_needed)} parents x "
              f"{len(reactions)} reactions x {len(energies)} energies "
              f"= {total_needed} lookups needed")
        print(f"  Already in LUT: {already_covered}  |  Missing: {len(missing)}")
        print(f"  (NaN entries < {_NOT_FOUND_TTL_DAYS} days old count as covered)")

    if not missing:
        if verbose:
            print("  All parent XS already in LUT")
        return nuclear_data

    # -- Scrape missing (isotope, reaction, energy) combos from JAEA --
    if verbose:
        print(f"  Scraping {len(missing)} missing combos from JAEA...")

    new_rows = []
    successes = 0
    failures = 0

    for parent_name, elt, mass, rxn, eng in missing:
        xs_val = None
        try:
            xs_val = xsec_data(elt, mass, reaction=rxn, energy=eng)
        except Exception as exc:
            logger.debug(f"  JAEA scrape failed for {elt}-{mass} {rxn} {eng}: {exc}")

        new_rows.append({
            "isotope": f"{elt}-{mass}",
            "element": elt,
            "A": int(mass),
            "reaction": rxn,         # already normalised ASCII
            "energy": eng,
            "xs_barns": float(xs_val) if xs_val is not None else None,
            "source": "JAEA_scrape" if (xs_val is not None and np.isfinite(xs_val))
                      else "JAEA_not_found",
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })

        if xs_val is not None and np.isfinite(xs_val):
            successes += 1
            if verbose:
                print(f"    {elt}-{mass} {rxn} {eng} = {xs_val:.4g} b")
        else:
            failures += 1
            if verbose:
                print(f"    {elt}-{mass} {rxn} {eng} = not found")

    # -- Append to LUT --
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        if not xs_lut.empty:
            xs_lut = pd.concat([xs_lut, new_df], ignore_index=True)
            # Deduplicate: keep latest entry per (isotope, reaction, energy)
            xs_lut = xs_lut.drop_duplicates(
                subset=["isotope", "reaction", "energy"], keep="last"
            )
        else:
            xs_lut = new_df

        nuclear_data["xs_lut"] = xs_lut

        # -- Persist to CSV --
        save_xs_lut_updates(xs_lut, config)

    if verbose:
        print(f"  XS scrape complete: {successes} found, {failures} not found")
        print(f"  LUT now has {len(xs_lut)} entries")

    return nuclear_data


def save_xs_lut_updates(
    xs_lut: pd.DataFrame,
    config: "NAAConfig",
) -> None:
    """
    Save the updated XS LUT back to the CSV cache.

    This is called automatically by ensure_xs_coverage() but can also
    be called manually after any LUT modifications.
    """
    data_dir = _resolve_data_dir(config)
    csv_path = data_dir / "xsec_lut.csv"

    try:
        xs_lut.to_csv(csv_path, index=False)
        logger.info(f"XS LUT saved: {len(xs_lut)} entries -> {csv_path}")
    except Exception as exc:
        logger.warning(f"Could not save XS LUT: {exc}")


# Default TTL for "not found" cache entries (days)
_NOT_FOUND_TTL_DAYS = 90


def _get_lut_coverage_set(
    xs_lut: pd.DataFrame,
    not_found_ttl_days: int = _NOT_FOUND_TTL_DAYS,
) -> Set[tuple]:
    """
    Build a fast-lookup set of (isotope_key, reaction, energy) tuples
    that are "covered" in the LUT -- meaning we don't need to re-scrape.

    A row counts as covered if:
      - xs_barns has a real value (always covered, real data doesn't expire)
      - xs_barns is NaN BUT updated_at exists AND is within the TTL window

    VECTORIZED: uses pandas ops instead of iterrows() for 10-50x speedup.
    """
    if xs_lut.empty:
        return set()

    required_cols = {"reaction", "energy"}
    if not required_cols.issubset(xs_lut.columns):
        return set()

    xs_col = "xs_barns" if "xs_barns" in xs_lut.columns else "value_barn"
    has_xs = xs_col in xs_lut.columns
    has_timestamp = "updated_at" in xs_lut.columns

    # ── Step 1: Build covered mask vectorised ──
    if has_xs:
        is_real = xs_lut[xs_col].notna()

        if has_timestamp:
            now = datetime.now(timezone.utc)
            ts_col = pd.to_datetime(xs_lut["updated_at"], errors="coerce", utc=True)
            age_days = (now - ts_col).dt.total_seconds() / 86400.0
            is_recent_nan = (
                xs_lut[xs_col].isna()
                & ts_col.notna()
                & (age_days <= not_found_ttl_days)
            )
            covered_mask = is_real | is_recent_nan
        else:
            covered_mask = is_real
    else:
        covered_mask = pd.Series(True, index=xs_lut.index)

    covered = xs_lut[covered_mask]
    if covered.empty:
        return set()

    # ── Step 2: Extract reaction/energy as arrays ──
    rxn_arr = covered["reaction"].astype(str).str.strip().values
    eng_arr = covered["energy"].astype(str).str.strip().values

    keys: Set[tuple] = set()

    # ── Step 3: Build isotope keys from 'isotope' column ──
    if "isotope" in covered.columns:
        iso_raw = covered["isotope"].fillna("")
        iso_lower = iso_raw.astype(str).str.strip().str.lower().values
        iso_nodash = pd.Series(iso_lower).str.replace("-", "", regex=False).values

        for i in range(len(covered)):
            if iso_lower[i] and iso_lower[i] != "nan":
                keys.add((iso_lower[i], rxn_arr[i], eng_arr[i]))
                keys.add((iso_nodash[i], rxn_arr[i], eng_arr[i]))

    # ── Step 4: Build isotope keys from 'element' + 'A' columns ──
    if "element" in covered.columns and "A" in covered.columns:
        has_both = covered["element"].notna() & covered["A"].notna()
        if has_both.any():
            sub = covered[has_both]
            elt_arr = sub["element"].astype(str).str.strip().str.lower().values
            mass_arr = sub["A"].astype(int).astype(str).values
            sub_rxn = sub["reaction"].astype(str).str.strip().values
            sub_eng = sub["energy"].astype(str).str.strip().values

            for i in range(len(sub)):
                r, e = sub_rxn[i], sub_eng[i]
                keys.add((f"{elt_arr[i]}-{mass_arr[i]}", r, e))
                keys.add((f"{elt_arr[i]}{mass_arr[i]}", r, e))

    return keys


# Backward-compat wrapper — used by print_xs_coverage_report()
def _get_lut_isotope_set(xs_lut: pd.DataFrame) -> Set[str]:
    """Legacy: flat set of isotope name variants (no reaction/energy)."""
    if xs_lut.empty:
        return set()
    keys = set()
    if "isotope" in xs_lut.columns:
        for iso in xs_lut["isotope"].dropna().unique():
            iso_str = str(iso).strip()
            keys.add(iso_str)
            keys.add(iso_str.lower())
            keys.add(iso_str.upper())
            keys.add(iso_str.replace("-", ""))
            keys.add(iso_str.replace("-", "").lower())
    if "element" in xs_lut.columns and "A" in xs_lut.columns:
        pairs = xs_lut[["element", "A"]].dropna().drop_duplicates()
        for elt, mass in zip(pairs["element"].astype(str), pairs["A"].astype(int)):
            elt = elt.strip()
            keys.add(f"{elt}-{mass}")
            keys.add(f"{elt}{mass}")
            keys.add(f"{elt.lower()}-{mass}")
            keys.add(f"{elt.upper()}-{mass}")
    return keys



# =====================================================================
#  BACKGROUND ISOTOPES
# =====================================================================

def _load_background_isotopes(data_dir: Path) -> Set[str]:
    """Load the set of background isotope names (upper-case, no delimiters).

    Source: nuclear_data_unified (decay chain LUT with BFS-derived background tags).
    """
    from nuclear_data_unified import get_background_set
    bg = get_background_set()
    logger.info(f"Background isotopes from unified LUT: {len(bg)}")
    return bg


def _get_background_line_matcher():
    """Return the background() function from naa_background."""
    for import_path in [
        lambda: __import__("naa_background").background,
        lambda: __import__("NAA.naa_background", fromlist=["background"]).background,
    ]:
        try:
            return import_path()
        except (ImportError, AttributeError):
            continue

    def _noop(energy, deltae=1):
        return [], [], []
    return _noop


def is_background(iso_name: str, bg_set: Set[str]) -> bool:
    """Check whether an isotope name belongs to the background set."""
    norm = re.sub(r"[^A-Za-z0-9]", "", str(iso_name)).upper()
    return norm in bg_set


# =====================================================================
#  NATURAL ABUNDANCE
# =====================================================================

def _load_natural_abundance(data_dir: Path) -> Dict[str, float]:
    """
    Load natural isotopic abundances as {name: fraction}.

    Keys are stored in MULTIPLE formats for cross-module compatibility:
      "Na23"  -> 1.0   (normalised -- used by get_natural_abundance)
      "NA23"  -> 1.0   (uppercase  -- used by legacy nid checks)
      "Na-23" -> 1.0   (hyphenated -- matches XS LUT isotope names)

    Source: nuclear_data_unified (IAEA decay chain LUT).
    """
    from nuclear_data_unified import get_abundance_dict
    abund = get_abundance_dict()
    logger.info(f"Abundances from unified LUT: "
                f"{len(set(abund.values()))} unique isotopes")
    return abund


def get_natural_abundance(
    iso_name: str,
    abund_dict: Dict[str, float],
) -> float:
    """
    Look up the natural abundance (fraction, 0-1) for an isotope.

    Tries multiple name formats.  Metastable isotopes return 0.0.
    Unknown isotopes return np.nan.
    """
    elt, mass, is_meta = parse_isotope(iso_name)
    if elt is None or mass is None:
        return np.nan
    if is_meta:
        return 0.0

    # Try multiple key formats
    for key in [
        f"{elt}{mass}",            # Na23
        f"{elt.upper()}{mass}",    # NA23
        f"{elt}-{mass}",           # Na-23
        str(iso_name).strip(),     # raw input
    ]:
        if key in abund_dict:
            return abund_dict[key]

    return np.nan


#############################
# Helper
#############################

def print_xs_coverage_report(
    scored_df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
) -> None:
    """
    Print a diagnostic report of XS coverage for scored isotopes.

    Shows which parents have XS in the LUT, which are missing,
    and the impact on quantification.
    """
    xs_lut = nuclear_data.get("xs_lut", pd.DataFrame())
    in_lut = _get_lut_isotope_set(xs_lut)

    print("=" * 60)
    print("  CROSS-SECTION COVERAGE REPORT")
    print("=" * 60)

    if "NGParent" not in scored_df.columns:
        print("  No NGParent column in scored_df")
        return

    parents = scored_df["NGParent"].dropna().unique()
    found, missing_list = 0, []

    for p in sorted(parents):
        elt, mass, _ = parse_isotope(str(p))
        if elt is None:
            continue
        keys = [f"{elt}-{mass}", f"{elt}{mass}", f"{elt.lower()}-{mass}"]
        if any(k in in_lut for k in keys):
            found += 1
        else:
            missing_list.append(f"{elt}-{mass}")

    print(f"  Total unique NG parents: {len(parents)}")
    print(f"  In LUT: {found}")
    print(f"  Missing: {len(missing_list)}")

    if missing_list:
        print(f"\n  Missing isotopes ({len(missing_list)}):")
        for iso in missing_list[:30]:
            print(f"    {iso}")
        if len(missing_list) > 30:
            print(f"    ... and {len(missing_list) - 30} more")

    # Check pre-computed columns
    if "NGParent_XSth" in scored_df.columns:
        n_has = scored_df["NGParent_XSth"].apply(
            lambda x: isinstance(x, (int, float)) and np.isfinite(x) and x > 0
        ).sum()
        print(f"\n  Pre-computed NGParent_XSth: {n_has}/{len(scored_df)} rows have values")

    if "NPParent_XSth" in scored_df.columns:
        n_has = scored_df["NPParent_XSth"].apply(
            lambda x: isinstance(x, (int, float)) and np.isfinite(x) and x > 0
        ).sum()
        print(f"  Pre-computed NPParent_XSth: {n_has}/{len(scored_df)} rows have values")

    print("=" * 60)