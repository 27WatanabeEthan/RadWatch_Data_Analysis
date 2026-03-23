"""
nuclear_data_unified.py
───────────────────────────────────────────────────────────
Unified nuclear data accessor for the NAA pipeline.

Consolidates five former data sources into ONE module:
  1. decay_chain_lut.json  — IAEA ground-state decay graph (3386 nuclides)
  2. decay_lut.py          — 120 hand-curated NAA metastable entries (embedded)
  3. metastableLUT.json    — superseded (was already unused)
  4. background_isotopes.json — now derived from chain (U/Th/U235 + Cs137/K40)
  5. natural_abundance.json   — now in chain LUT (IAEA abundance field)

Architecture:
  load_unified_nuclear_data() -> UnifiedNuclearData
    Loads the chain LUT once, merges metastable overlay, builds indices.

  All consumers import from HERE instead of the old scattered sources:
    - naa_scoring.py      (S10 metastable feeding)
    - naa_iterative_solver.py (metastable parent detection)
    - naa_nuclear_data.py (abundance, background lookups)
    - naa_quantification.py (abundance for concentration calc)

Sources:
  Ground-state data: IAEA LiveChart API (ENSDF)
  Metastable data:   NNDC / NuDat 3.0, IAEA NDS, Firestone TOI 8th ed.
"""

from __future__ import annotations
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# =====================================================================
#  §0  AME2020 MASS EXCESS DATA
# =====================================================================
# Source: Wang et al., Chinese Physics C45 030003 (2021)
# Parsed from mass.mas20.txt (fixed-width Fortran format)

ME_NEUTRON = 8071.3171   # keV (AME2020, n)
ME_PROTON  = 7288.9706   # keV (AME2020, H-1)
ME_ALPHA   = 2424.9156   # keV (AME2020, He-4)


# =====================================================================
#  Singleton store for all module-level cached state
# =====================================================================

class NuclearDataStore:
    """Singleton store for cached nuclear data in this module.

    Replaces bare module-level ``_AME_CACHE`` and ``_INSTANCE`` globals
    with a class that exposes a ``reset()`` classmethod so tests can
    clear cached state between runs.
    """

    _instance: Optional["NuclearDataStore"] = None

    def __init__(self):
        self._ame_cache: Optional[pd.DataFrame] = None
        self._unified_instance: Optional["UnifiedNuclearData"] = None

    @classmethod
    def get(cls) -> "NuclearDataStore":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Call in test teardown to clear all cached data."""
        cls._instance = None

    def ame_data(self, data_dir: Path = None) -> pd.DataFrame:
        """Load AME2020 mass excess table. Cached after first call."""
        if self._ame_cache is not None:
            return self._ame_cache

        if data_dir is None:
            data_dir = _DATA_DIR
        csv_path = Path(data_dir) / "ame2020_mass_excess.csv"
        if not csv_path.exists():
            logger.warning(f"AME2020 mass excess file not found: {csv_path}")
            self._ame_cache = pd.DataFrame()
            return self._ame_cache

        df = pd.read_csv(csv_path)
        df = df.set_index(["Z", "A"])
        self._ame_cache = df
        logger.info(f"Loaded AME2020 mass excess: {len(df)} nuclides")
        return self._ame_cache


def _load_ame2020(data_dir: Path = None) -> pd.DataFrame:
    """Load AME2020 mass excess table. Cached after first call."""
    return NuclearDataStore.get().ame_data(data_dir)


def get_mass_excess(Z: int, A: int) -> Optional[float]:
    """Get mass excess in keV for nuclide (Z, A). Returns None if not found."""
    df = _load_ame2020()
    if df.empty:
        return None
    try:
        return float(df.loc[(Z, A), "mass_excess_keV"])
    except KeyError:
        return None


def compute_reaction_qvalue(
    target_Z: int,
    target_A: int,
    reaction: str = "(n,p)",
) -> Optional[float]:
    """Compute Q-value (keV) for neutron-induced reaction on target.

    Q > 0: exothermic (proceeds at thermal energies)
    Q < 0: endothermic (threshold reaction, E_thr ≈ -Q × (A+1)/A)

    Supported reactions:
        (n,g): Q = ME(Z,A) + ME(n) - ME(Z, A+1)
        (n,p): Q = ME(Z,A) + ME(n) - ME(Z-1, A) - ME(p)
        (n,a): Q = ME(Z,A) + ME(n) - ME(Z-2, A-3) - ME(alpha)
    """
    me_target = get_mass_excess(target_Z, target_A)
    if me_target is None:
        return None

    rxn = reaction.strip().lower()
    if rxn == "(n,g)":
        me_product = get_mass_excess(target_Z, target_A + 1)
        if me_product is None:
            return None
        return me_target + ME_NEUTRON - me_product

    elif rxn == "(n,p)":
        me_product = get_mass_excess(target_Z - 1, target_A)
        if me_product is None:
            return None
        return me_target + ME_NEUTRON - me_product - ME_PROTON

    elif rxn == "(n,a)":
        me_product = get_mass_excess(target_Z - 2, target_A - 3)
        if me_product is None:
            return None
        return me_target + ME_NEUTRON - me_product - ME_ALPHA

    else:
        logger.debug(f"Q-value not implemented for reaction: {reaction}")
        return None


# =====================================================================
#  §1  NAA METASTABLE OVERLAY (from former decay_lut.py)
# =====================================================================
# These 120 entries are hand-curated for NAA relevance.
# They describe IT (isomeric transition), beta-minus, EC, and beta-plus
# decays involving metastable states produced during neutron activation.
# The IAEA ground_states endpoint does NOT include metastable states,
# so these must be maintained separately.
#
# Format: parent -> {daughter, mode, hl_parent_s, hl_daughter_s}
#   mode: "IT", "b-", "EC", "b+"
#   hl_daughter_s: None means daughter is stable

_SEC = 1.0
_MIN = 60.0
_HR  = 3600.0
_DAY = 86400.0
_YR  = 3.156e7

_NAA_METASTABLE_LUT: Dict[str, dict] = {
    # ── Z=11-20: Light elements ──
    "Na24m":  {"daughter": "Na24",  "mode": "IT",  "hl_parent": 20.2e-3,       "hl_daughter": 14.997 * _HR},
    "Al28":   {"daughter": "Si28",  "mode": "b-",  "hl_parent": 2.245 * _MIN,  "hl_daughter": None},
    "Cl38m":  {"daughter": "Cl38",  "mode": "IT",  "hl_parent": 715e-3,        "hl_daughter": 37.24 * _MIN},
    "K42":    {"daughter": "Ca42",  "mode": "b-",  "hl_parent": 12.355 * _HR,  "hl_daughter": None},
    "Ca49":   {"daughter": "Sc49",  "mode": "b-",  "hl_parent": 8.718 * _MIN,  "hl_daughter": 57.2 * _MIN},
    # ── Z=21-30: First transition metals ──
    "Sc44m":  {"daughter": "Sc44",  "mode": "IT",  "hl_parent": 58.61 * _HR,   "hl_daughter": 3.97 * _HR},
    "Sc46m":  {"daughter": "Sc46",  "mode": "IT",  "hl_parent": 18.75,         "hl_daughter": 83.79 * _DAY},
    "Sc48":   {"daughter": "Ti48",  "mode": "b-",  "hl_parent": 43.67 * _HR,   "hl_daughter": None},
    "V52":    {"daughter": "Cr52",  "mode": "b-",  "hl_parent": 3.743 * _MIN,  "hl_daughter": None},
    "Cr51":   {"daughter": "V51",   "mode": "EC",  "hl_parent": 27.703 * _DAY, "hl_daughter": None},
    "Mn54":   {"daughter": "Cr54",  "mode": "EC",  "hl_parent": 312.2 * _DAY,  "hl_daughter": None},
    "Mn56":   {"daughter": "Fe56",  "mode": "b-",  "hl_parent": 2.5789 * _HR,  "hl_daughter": None},
    "Fe59":   {"daughter": "Co59",  "mode": "b-",  "hl_parent": 44.495 * _DAY, "hl_daughter": None},
    "Co58m":  {"daughter": "Co58",  "mode": "IT",  "hl_parent": 9.04 * _HR,    "hl_daughter": 70.86 * _DAY},
    "Co60m":  {"daughter": "Co60",  "mode": "IT",  "hl_parent": 10.467 * _MIN, "hl_daughter": 1925.28 * _DAY},
    "Co62m":  {"daughter": "Co62",  "mode": "IT",  "hl_parent": 13.91 * _MIN,  "hl_daughter": 1.50 * _MIN},
    "Ni65":   {"daughter": "Cu65",  "mode": "b-",  "hl_parent": 2.5172 * _HR,  "hl_daughter": None},
    "Cu64":   {"daughter": "Zn64",  "mode": "b+",  "hl_parent": 12.701 * _HR,  "hl_daughter": None},
    "Cu66":   {"daughter": "Zn66",  "mode": "b-",  "hl_parent": 5.120 * _MIN,  "hl_daughter": None},
    "Zn69m":  {"daughter": "Zn69",  "mode": "IT",  "hl_parent": 13.76 * _HR,   "hl_daughter": 56.4 * _MIN},
    "Zn71m":  {"daughter": "Zn71",  "mode": "IT",  "hl_parent": 3.96 * _HR,    "hl_daughter": 2.45 * _MIN},
    # ── Z=31-36: Ga through Kr ──
    "Ga72":   {"daughter": "Ge72",  "mode": "b-",  "hl_parent": 14.10 * _HR,   "hl_daughter": None},
    "As76":   {"daughter": "Se76",  "mode": "b-",  "hl_parent": 1.0942 * _DAY, "hl_daughter": None},
    "Se75":   {"daughter": "As75",  "mode": "EC",  "hl_parent": 119.78 * _DAY, "hl_daughter": None},
    "Se77m":  {"daughter": "Se77",  "mode": "IT",  "hl_parent": 17.36,         "hl_daughter": None},
    "Se81m":  {"daughter": "Se81",  "mode": "IT",  "hl_parent": 57.28 * _MIN,  "hl_daughter": 18.45 * _MIN},
    "Br80m":  {"daughter": "Br80",  "mode": "IT",  "hl_parent": 4.4205 * _HR,  "hl_daughter": 17.68 * _MIN},
    "Br82m":  {"daughter": "Br82",  "mode": "IT",  "hl_parent": 6.13 * _MIN,   "hl_daughter": 35.282 * _HR},
    "Br83":   {"daughter": "Kr83m", "mode": "b-",  "hl_parent": 2.40 * _HR,    "hl_daughter": 1.83 * _HR},
    "Kr79m":  {"daughter": "Kr79",  "mode": "IT",  "hl_parent": 50.0,          "hl_daughter": 35.04 * _HR},
    "Kr85m":  {"daughter": "Kr85",  "mode": "IT",  "hl_parent": 4.480 * _HR,   "hl_daughter": 10.739 * _YR},
    # ── Z=37-48: Rb through Cd ──
    "Rb86m":  {"daughter": "Rb86",  "mode": "IT",  "hl_parent": 1.017 * _MIN,  "hl_daughter": 18.642 * _DAY},
    "Sr85m":  {"daughter": "Sr85",  "mode": "IT",  "hl_parent": 67.63 * _MIN,  "hl_daughter": 64.849 * _DAY},
    "Sr87m":  {"daughter": "Sr87",  "mode": "IT",  "hl_parent": 2.815 * _HR,   "hl_daughter": None},
    "Y90m":   {"daughter": "Y90",   "mode": "IT",  "hl_parent": 3.19 * _HR,    "hl_daughter": 64.053 * _HR},
    "Y91m":   {"daughter": "Y91",   "mode": "IT",  "hl_parent": 49.71 * _MIN,  "hl_daughter": 58.51 * _DAY},
    "Zr95":   {"daughter": "Nb95",  "mode": "b-",  "hl_parent": 64.032 * _DAY, "hl_daughter": 34.991 * _DAY},
    "Zr97m":  {"daughter": "Zr97",  "mode": "IT",  "hl_parent": 0.1,           "hl_daughter": 16.744 * _HR},
    "Nb95m":  {"daughter": "Nb95",  "mode": "IT",  "hl_parent": 3.61 * _DAY,   "hl_daughter": 34.991 * _DAY},
    "Nb95":   {"daughter": "Mo95",  "mode": "b-",  "hl_parent": 34.991 * _DAY, "hl_daughter": None},
    "Nb96":   {"daughter": "Mo96",  "mode": "b-",  "hl_parent": 23.35 * _HR,   "hl_daughter": None},
    "Mo99":   {"daughter": "Tc99m", "mode": "b-",  "hl_parent": 65.924 * _HR,  "hl_daughter": 6.0058 * _HR},
    "Tc99m":  {"daughter": "Tc99",  "mode": "IT",  "hl_parent": 6.0058 * _HR,  "hl_daughter": 2.111e5 * _YR},
    "Tc99":   {"daughter": "Ru99",  "mode": "b-",  "hl_parent": 2.111e5 * _YR, "hl_daughter": None},
    "Rh104m": {"daughter": "Rh104", "mode": "IT",  "hl_parent": 4.34 * _MIN,   "hl_daughter": 42.3},
    "Pd109":  {"daughter": "Ag109m","mode": "b-",  "hl_parent": 13.7012 * _HR, "hl_daughter": 39.6},
    "Pd109m": {"daughter": "Pd109", "mode": "IT",  "hl_parent": 4.696 * _MIN,  "hl_daughter": 13.7012 * _HR},
    "Ag108m": {"daughter": "Ag108", "mode": "IT",  "hl_parent": 418.0 * _YR,   "hl_daughter": 2.37 * _MIN},
    "Ag110m": {"daughter": "Ag110", "mode": "IT",  "hl_parent": 249.76 * _DAY, "hl_daughter": 24.6},
    "Cd111m": {"daughter": "Cd111", "mode": "IT",  "hl_parent": 48.54 * _MIN,  "hl_daughter": None},
    "Cd115m": {"daughter": "Cd115", "mode": "IT",  "hl_parent": 44.56 * _DAY,  "hl_daughter": 53.46 * _HR},
    # ── Z=49-56: In through Ba ──
    "In114m": {"daughter": "In114", "mode": "IT",  "hl_parent": 49.51 * _DAY,  "hl_daughter": 71.9},
    "In115m": {"daughter": "In115", "mode": "IT",  "hl_parent": 4.486 * _HR,   "hl_daughter": 4.41e14 * _YR},
    "In116m": {"daughter": "In116", "mode": "IT",  "hl_parent": 54.29 * _MIN,  "hl_daughter": 14.1},
    "Sn117m": {"daughter": "Sn117", "mode": "IT",  "hl_parent": 14.0 * _DAY,   "hl_daughter": None},
    "Sn119m": {"daughter": "Sn119", "mode": "IT",  "hl_parent": 293.1 * _DAY,  "hl_daughter": None},
    "Sn123m": {"daughter": "Sn123", "mode": "IT",  "hl_parent": 40.06 * _MIN,  "hl_daughter": 129.2 * _DAY},
    "Sn125":  {"daughter": "Sb125", "mode": "b-",  "hl_parent": 9.64 * _DAY,   "hl_daughter": 2.7586 * _YR},
    "Sn127":  {"daughter": "Sb127", "mode": "b-",  "hl_parent": 2.10 * _HR,    "hl_daughter": 3.85 * _DAY},
    "Sb122m": {"daughter": "Sb122", "mode": "IT",  "hl_parent": 4.191 * _MIN,  "hl_daughter": 2.7238 * _DAY},
    "Sb124m": {"daughter": "Sb124", "mode": "IT",  "hl_parent": 93.0,          "hl_daughter": 60.20 * _DAY},
    "Sb125":  {"daughter": "Te125m","mode": "b-",  "hl_parent": 2.7586 * _YR,  "hl_daughter": 57.40 * _DAY},
    "Sb126m": {"daughter": "Sb126", "mode": "IT",  "hl_parent": 19.15 * _MIN,  "hl_daughter": 12.35 * _DAY},
    "Sb127":  {"daughter": "Te127m","mode": "b-",  "hl_parent": 3.85 * _DAY,   "hl_daughter": 106.1 * _DAY},
    "Te123m": {"daughter": "Te123", "mode": "IT",  "hl_parent": 119.2 * _DAY,  "hl_daughter": None},
    "Te125m": {"daughter": "Te125", "mode": "IT",  "hl_parent": 57.40 * _DAY,  "hl_daughter": None},
    "Te127m": {"daughter": "Te127", "mode": "IT",  "hl_parent": 106.1 * _DAY,  "hl_daughter": 9.35 * _HR},
    "Te129m": {"daughter": "Te129", "mode": "IT",  "hl_parent": 33.6 * _DAY,   "hl_daughter": 69.6 * _MIN},
    "I128":   {"daughter": "Xe128", "mode": "b-",  "hl_parent": 24.99 * _MIN,  "hl_daughter": None},
    "Xe125m": {"daughter": "Xe125", "mode": "IT",  "hl_parent": 56.9,          "hl_daughter": 16.9 * _HR},
    "Xe129m": {"daughter": "Xe129", "mode": "IT",  "hl_parent": 8.88 * _DAY,   "hl_daughter": None},
    "Xe131m": {"daughter": "Xe131", "mode": "IT",  "hl_parent": 11.84 * _DAY,  "hl_daughter": None},
    "Xe133m": {"daughter": "Xe133", "mode": "IT",  "hl_parent": 2.19 * _DAY,   "hl_daughter": 5.2475 * _DAY},
    "Cs134m": {"daughter": "Cs134", "mode": "IT",  "hl_parent": 2.912 * _HR,   "hl_daughter": 2.0652 * _YR},
    "Cs136":  {"daughter": "Ba136", "mode": "b-",  "hl_parent": 13.16 * _DAY,  "hl_daughter": None},
    "Ba131m": {"daughter": "Ba131", "mode": "IT",  "hl_parent": 14.6 * _MIN,   "hl_daughter": 11.50 * _DAY},
    "Ba131":  {"daughter": "Cs131", "mode": "EC",  "hl_parent": 11.50 * _DAY,  "hl_daughter": 9.689 * _DAY},
    "Ba139":  {"daughter": "La139", "mode": "b-",  "hl_parent": 83.06 * _MIN,  "hl_daughter": None},
    # ── Z=57-71: Lanthanides ──
    "La140":  {"daughter": "Ce140", "mode": "b-",  "hl_parent": 1.6781 * _DAY, "hl_daughter": None},
    "Ce139m": {"daughter": "Ce139", "mode": "IT",  "hl_parent": 54.8,          "hl_daughter": 137.641 * _DAY},
    "Ce141":  {"daughter": "Pr141", "mode": "b-",  "hl_parent": 32.508 * _DAY, "hl_daughter": None},
    "Nd149":  {"daughter": "Pm149", "mode": "b-",  "hl_parent": 1.728 * _HR,   "hl_daughter": 53.08 * _HR},
    "Sm153m": {"daughter": "Sm153", "mode": "IT",  "hl_parent": 10.6e-3,       "hl_daughter": 46.284 * _HR},
    "Eu152m": {"daughter": "Eu152", "mode": "IT",  "hl_parent": 9.3116 * _HR,  "hl_daughter": 13.517 * _YR},
    "Eu154m": {"daughter": "Eu154", "mode": "IT",  "hl_parent": 46.3 * _MIN,   "hl_daughter": 8.593 * _YR},
    "Gd153m": {"daughter": "Gd153", "mode": "IT",  "hl_parent": 0.1,           "hl_daughter": 240.4 * _DAY},
    "Gd159":  {"daughter": "Tb159", "mode": "b-",  "hl_parent": 18.479 * _HR,  "hl_daughter": None},
    "Tb160m": {"daughter": "Tb160", "mode": "IT",  "hl_parent": 0.1,           "hl_daughter": 72.3 * _DAY},
    "Dy165m": {"daughter": "Dy165", "mode": "IT",  "hl_parent": 1.257 * _MIN,  "hl_daughter": 2.334 * _HR},
    "Dy166m": {"daughter": "Dy166", "mode": "IT",  "hl_parent": 0.1,           "hl_daughter": 81.6 * _HR},
    "Ho166m": {"daughter": "Ho166", "mode": "IT",  "hl_parent": 1.20e3 * _YR,  "hl_daughter": 26.824 * _HR},
    "Er171":  {"daughter": "Tm171", "mode": "b-",  "hl_parent": 7.516 * _HR,   "hl_daughter": 1.92 * _YR},
    "Tm170":  {"daughter": "Yb170", "mode": "b-",  "hl_parent": 128.6 * _DAY,  "hl_daughter": None},
    "Lu177m": {"daughter": "Lu177", "mode": "IT",  "hl_parent": 160.4 * _DAY,  "hl_daughter": 6.6475 * _DAY},
    # ── Z=72-79: Hf through Au ──
    "Hf179m": {"daughter": "Hf179", "mode": "IT",  "hl_parent": 18.67,         "hl_daughter": None},
    "Hf180m": {"daughter": "Hf180", "mode": "IT",  "hl_parent": 5.5 * _HR,     "hl_daughter": None},
    "Hf181":  {"daughter": "Ta181", "mode": "b-",  "hl_parent": 42.39 * _DAY,  "hl_daughter": None},
    "Ta182m": {"daughter": "Ta182", "mode": "IT",  "hl_parent": 283e-3,        "hl_daughter": 114.43 * _DAY},
    "W187m":  {"daughter": "W187",  "mode": "IT",  "hl_parent": 0.1,           "hl_daughter": 24.000 * _HR},
    "W187":   {"daughter": "Re187", "mode": "b-",  "hl_parent": 24.000 * _HR,  "hl_daughter": 4.12e10 * _YR},
    "W188":   {"daughter": "Re188m","mode": "b-",  "hl_parent": 69.78 * _DAY,  "hl_daughter": 18.6 * _MIN},
    "Re188m": {"daughter": "Re188", "mode": "IT",  "hl_parent": 18.6 * _MIN,   "hl_daughter": 17.003 * _HR},
    "Re189":  {"daughter": "Os189", "mode": "b-",  "hl_parent": 24.3 * _HR,    "hl_daughter": None},
    "Os191m": {"daughter": "Os191", "mode": "IT",  "hl_parent": 13.10 * _HR,   "hl_daughter": 15.4 * _DAY},
    "Os193":  {"daughter": "Ir193m","mode": "b-",  "hl_parent": 30.11 * _HR,   "hl_daughter": 10.53 * _DAY},
    "Ir192m": {"daughter": "Ir192", "mode": "IT",  "hl_parent": 1.45 * _MIN,   "hl_daughter": 73.829 * _DAY},
    "Ir192":  {"daughter": "Pt192", "mode": "b-",  "hl_parent": 73.829 * _DAY, "hl_daughter": None},
    "Ir194m": {"daughter": "Ir194", "mode": "IT",  "hl_parent": 171.0 * _DAY,  "hl_daughter": 19.28 * _HR},
    "Pt197m": {"daughter": "Pt197", "mode": "IT",  "hl_parent": 95.41 * _MIN,  "hl_daughter": 19.8915 * _HR},
    "Pt199m": {"daughter": "Pt199", "mode": "IT",  "hl_parent": 13.6,          "hl_daughter": 30.80 * _MIN},
    "Pt199":  {"daughter": "Au199", "mode": "b-",  "hl_parent": 30.80 * _MIN,  "hl_daughter": 3.139 * _DAY},
    "Au198m": {"daughter": "Au198", "mode": "IT",  "hl_parent": 2.272 * _DAY,  "hl_daughter": 2.6941 * _DAY},
    "Au198":  {"daughter": "Hg198", "mode": "b-",  "hl_parent": 2.6941 * _DAY, "hl_daughter": None},
    "Au200m": {"daughter": "Au200", "mode": "IT",  "hl_parent": 18.7 * _HR,    "hl_daughter": 48.4 * _MIN},
    # ── Z=80-92: Hg through U ──
    "Hg197m": {"daughter": "Hg197", "mode": "IT",  "hl_parent": 23.8 * _HR,    "hl_daughter": 64.14 * _HR},
    "Hg203":  {"daughter": "Tl203", "mode": "b-",  "hl_parent": 46.595 * _DAY, "hl_daughter": None},
    "Pb197m": {"daughter": "Pb197", "mode": "IT",  "hl_parent": 43.0 * _MIN,   "hl_daughter": 8.1 * _MIN},
    "Pa234m": {"daughter": "Pa234", "mode": "IT",  "hl_parent": 1.159 * _MIN,  "hl_daughter": 6.70 * _HR},
    "U235m":  {"daughter": "U235",  "mode": "IT",  "hl_parent": 26.0 * _MIN,   "hl_daughter": 7.04e8 * _YR},
    "U239":   {"daughter": "Np239", "mode": "b-",  "hl_parent": 23.45 * _MIN,  "hl_daughter": 2.356 * _DAY},
}


# =====================================================================
#  §2  UNIFIED NUCLEAR DATA CLASS
# =====================================================================

class UnifiedNuclearData:
    """
    Single-load accessor for all nuclear data needs.

    Attributes
    ----------
    chain : dict
        Full IAEA decay chain LUT (3386+ nuclides).
    metastable : dict
        NAA-specific metastable overlay (120 entries).
    _reverse_meta : dict
        Daughter -> parent reverse index for metastable LUT.
    _abundance_index : dict
        Multi-key abundance lookup (Na23, NA23, Na-23 formats).
    _background_set : set
        Normalized uppercase isotope names flagged as background.
    """

    def __init__(self, chain: dict, metastable: dict):
        self.chain = chain
        self.metastable = metastable

        # Build reverse metastable index: daughter -> parent
        self._reverse_meta = {
            v["daughter"]: k for k, v in metastable.items()
        }

        # Build multi-format abundance index
        self._abundance_index: Dict[str, float] = {}
        for iso_id, entry in chain.items():
            abund = entry.get("abundance")
            if abund is not None and abund > 0:
                elt = entry.get("symbol", "")
                a = entry.get("a", 0)
                if elt and a:
                    cap = elt.capitalize()
                    self._abundance_index[f"{cap}{a}"] = abund       # Na23
                    self._abundance_index[f"{cap.upper()}{a}"] = abund  # NA23
                    self._abundance_index[f"{cap}-{a}"] = abund      # Na-23

        # Build background set (upper-case no delimiters)
        self._background_set: Set[str] = set()
        for iso_id, entry in chain.items():
            if entry.get("background"):
                norm = re.sub(r"[^A-Za-z0-9]", "", iso_id).upper()
                self._background_set.add(norm)
        # Ensure metastable background members are tagged too (Pa234m etc.)
        for key in metastable:
            norm = re.sub(r"[^A-Za-z0-9]", "", key).upper()
            # Check if the ground state is background
            gs_norm = norm.rstrip("M")
            if gs_norm in self._background_set:
                self._background_set.add(norm)

    # ─── Decay LUT accessors (drop-in replacements for decay_lut.py) ───

    def get_decay_parent(self, isotope: str) -> Optional[str]:
        """Get the parent that decays INTO this isotope, or None."""
        key = _normalise_key(isotope)
        return self._reverse_meta.get(key)

    def get_decay_daughter(self, isotope: str) -> Optional[str]:
        """Get the daughter this isotope decays INTO, or None."""
        key = _normalise_key(isotope)
        entry = self.metastable.get(key)
        return entry["daughter"] if entry else None

    def get_decay_mode(self, isotope: str) -> Optional[str]:
        """Get the decay mode ('IT', 'b-', 'EC', 'b+') or None."""
        key = _normalise_key(isotope)
        entry = self.metastable.get(key)
        return entry["mode"] if entry else None

    def get_half_life(self, isotope: str) -> Optional[float]:
        """Get the half-life (seconds) from the metastable LUT, or None."""
        key = _normalise_key(isotope)
        entry = self.metastable.get(key)
        if entry and entry.get("hl_parent") is not None:
            return entry["hl_parent"]
        # Check if it's a daughter
        parent_key = self._reverse_meta.get(key)
        if parent_key and parent_key in self.metastable:
            return self.metastable[parent_key].get("hl_daughter")
        # Fall back to chain LUT
        if key in self.chain:
            return self.chain[key].get("half_life_s")
        return None

    def get_it_pair(self, isotope: str) -> Optional[Tuple[str, str, float, float]]:
        """
        If isotope is part of an isomeric transition pair, return
        (metastable, ground, hl_meta, hl_ground).
        Works whether you pass the metastable or the ground state name.
        """
        key = _normalise_key(isotope)

        # Check if this IS the metastable parent
        entry = self.metastable.get(key)
        if entry and entry["mode"] == "IT":
            return (key, entry["daughter"],
                    entry.get("hl_parent"), entry.get("hl_daughter"))

        # Check if this is the ground-state daughter of an IT
        parent_key = self._reverse_meta.get(key)
        if parent_key and parent_key in self.metastable:
            pentry = self.metastable[parent_key]
            if pentry["mode"] == "IT":
                return (parent_key, key,
                        pentry.get("hl_parent"), pentry.get("hl_daughter"))

        return None

    def is_metastable(self, isotope: str) -> bool:
        """Check if isotope name ends with 'm' (metastable convention)."""
        key = _normalise_key(isotope)
        return key.endswith("m") and len(key) > 1

    def list_it_pairs(self) -> List[Tuple[str, str, Optional[float], Optional[float]]]:
        """Return all IT pairs as (meta, ground, hl_meta, hl_ground)."""
        pairs = []
        for key, entry in self.metastable.items():
            if entry["mode"] == "IT":
                pairs.append((key, entry["daughter"],
                              entry.get("hl_parent"), entry.get("hl_daughter")))
        return sorted(pairs, key=lambda x: x[0])

    # ─── Natural abundance accessors (replaces natural_abundance.json) ───

    def get_natural_abundance(self, iso_name: str) -> float:
        """
        Look up the natural abundance (fraction, 0-1) for an isotope.
        Returns 0.0 for metastable isotopes.
        Returns float('nan') for unknown isotopes.
        """
        import math
        elt, mass, is_meta = _parse_isotope(iso_name)
        if elt is None or mass is None:
            return float("nan")
        if is_meta:
            return 0.0

        for key in [
            f"{elt}{mass}",            # Na23
            f"{elt.upper()}{mass}",    # NA23
            f"{elt}-{mass}",           # Na-23
            str(iso_name).strip(),
        ]:
            if key in self._abundance_index:
                return self._abundance_index[key]

        return float("nan")

    def get_abundance_dict(self) -> Dict[str, float]:
        """Return the full multi-key abundance dictionary (for legacy compatibility)."""
        return dict(self._abundance_index)

    # ─── Background isotope accessors (replaces background_isotopes.json) ───

    def get_background_set(self) -> Set[str]:
        """Return the set of upper-case background isotope names."""
        return set(self._background_set)

    def is_background(self, iso_name: str) -> bool:
        """Check whether an isotope belongs to the background set."""
        norm = re.sub(r"[^A-Za-z0-9]", "", str(iso_name)).upper()
        return norm in self._background_set

    # ─── Chain traversal (from generate_decay_chain_lut.py) ───

    def get_decay_chain(self, isotope_id: str, max_depth: int = 50) -> List[dict]:
        """Traverse the dominant decay chain to stability."""
        chain = []
        visited = set()
        current = isotope_id

        for _ in range(max_depth):
            if current in visited or current not in self.chain:
                break
            visited.add(current)
            entry = self.chain[current]
            if entry.get("stable") or not entry.get("daughters"):
                break
            daughters = [d for d in entry["daughters"] if d.get("daughter")]
            if not daughters:
                break
            best = max(daughters, key=lambda d: d.get("branching_pct", 0))
            chain.append({
                "parent": current,
                "daughter": best["daughter"],
                "mode": best["mode"],
                "branching_pct": best["branching_pct"],
                "half_life_s": entry.get("half_life_s"),
            })
            current = best["daughter"]
        return chain

    def get_all_parents(self, isotope_id: str, max_depth: int = 20) -> List[str]:
        """Find all ancestors of an isotope."""
        parents = []
        visited = set()
        queue = [isotope_id]
        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            if current in self.chain:
                for p in self.chain[current].get("parents", []):
                    if p not in visited:
                        parents.append(p)
                        queue.append(p)
            if len(visited) > max_depth:
                break
        return parents

    def get_all_daughters(self, isotope_id: str, max_depth: int = 20) -> List[str]:
        """Find all descendants of an isotope."""
        daughters = []
        visited = set()
        queue = [isotope_id]
        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            if current in self.chain:
                for d in self.chain[current].get("daughters", []):
                    d_id = d.get("daughter")
                    if d_id and d_id not in visited:
                        daughters.append(d_id)
                        queue.append(d_id)
            if len(visited) > max_depth:
                break
        return daughters

    # ─── Diagnostics ───

    def print_summary(self) -> None:
        """Print a summary of all loaded nuclear data."""
        print(f"Unified Nuclear Data Summary")
        print(f"  Chain LUT:     {len(self.chain)} nuclides "
              f"({sum(1 for e in self.chain.values() if e.get('stable'))} stable)")
        print(f"  Metastable:    {len(self.metastable)} NAA entries "
              f"({sum(1 for e in self.metastable.values() if e['mode'] == 'IT')} IT pairs)")
        print(f"  Abundances:    {len(set(self._abundance_index.values()))} unique isotopes")
        print(f"  Background:    {len(self._background_set)} isotopes tagged")


# =====================================================================
#  §3  KEY NORMALISATION + PARSING HELPERS
# =====================================================================

def _normalise_key(isotope: str) -> str:
    """Normalise an isotope string to LUT key format: 'El123m' or 'El123'."""
    if not isinstance(isotope, str):
        return ""
    s = isotope.strip().replace("-", "").replace(" ", "")
    if not s:
        return ""
    i = 0
    while i < len(s) and s[i].isalpha():
        i += 1
    elt = s[:i].capitalize()
    rest = s[i:].lower()  # digits + optional 'm'
    return elt + rest


def _parse_isotope(name: str) -> Tuple[Optional[str], Optional[int], bool]:
    """
    Parse isotope name -> (element, mass_number, is_metastable).
    Returns (None, None, False) on failure.
    """
    if not name:
        return None, None, False
    s = str(name).strip().replace("-", "").replace(" ", "")
    m = re.match(r"([A-Za-z]+)(\d+)(m?)$", s)
    if not m:
        return None, None, False
    elt = m.group(1).capitalize()
    mass = int(m.group(2))
    is_meta = bool(m.group(3))
    return elt, mass, is_meta


# =====================================================================
#  §4  LOAD FUNCTION
# =====================================================================

def load_unified_nuclear_data(
    chain_path: str = None,
    force_reload: bool = False,
) -> UnifiedNuclearData:
    """
    Load (or return cached) unified nuclear data.

    Parameters
    ----------
    chain_path : str, optional
        Path to decay_chain_lut.json. Defaults to data/decay_chain_lut.json.
    force_reload : bool
        Force re-loading even if already cached.

    Returns
    -------
    UnifiedNuclearData
        Singleton accessor for all nuclear data.
    """
    store = NuclearDataStore.get()
    if store._unified_instance is not None and not force_reload:
        return store._unified_instance

    if chain_path is None:
        chain_path = _DATA_DIR / "decay_chain_lut.json"

    p = Path(chain_path)
    if p.exists():
        with open(p) as f:
            chain = json.load(f)
        logger.info(f"Loaded decay chain LUT: {len(chain)} nuclides from {p.name}")
    else:
        logger.warning(f"Decay chain LUT not found at {p}. "
                       "Run: python generate_decay_chain_lut.py --output-dir ../data/")
        chain = {}

    store._unified_instance = UnifiedNuclearData(chain, _NAA_METASTABLE_LUT)
    return store._unified_instance


# =====================================================================
#  §5  MODULE-LEVEL CONVENIENCE FUNCTIONS
# =====================================================================
# These provide a flat API compatible with the old decay_lut.py imports:
#   from nuclear_data_unified import get_decay_parent, get_decay_mode, ...

def _get() -> UnifiedNuclearData:
    """Get or load the singleton."""
    store = NuclearDataStore.get()
    if store._unified_instance is None:
        return load_unified_nuclear_data()
    return store._unified_instance


def get_decay_parent(isotope: str) -> Optional[str]:
    return _get().get_decay_parent(isotope)

def get_decay_daughter(isotope: str) -> Optional[str]:
    return _get().get_decay_daughter(isotope)

def get_decay_mode(isotope: str) -> Optional[str]:
    return _get().get_decay_mode(isotope)

def get_it_pair(isotope: str) -> Optional[Tuple[str, str, float, float]]:
    return _get().get_it_pair(isotope)

def get_half_life(isotope: str) -> Optional[float]:
    return _get().get_half_life(isotope)

def is_metastable(isotope: str) -> bool:
    return _get().is_metastable(isotope)

def list_it_pairs() -> List[Tuple[str, str, Optional[float], Optional[float]]]:
    return _get().list_it_pairs()

def get_natural_abundance(iso_name: str, abund_dict: Dict[str, float] = None) -> float:
    """
    Abundance lookup compatible with old naa_nuclear_data signature.
    If abund_dict is provided, searches there first (legacy compat).
    """
    if abund_dict:
        elt, mass, is_meta = _parse_isotope(iso_name)
        if is_meta:
            return 0.0
        if elt and mass:
            for key in [f"{elt}{mass}", f"{elt.upper()}{mass}", f"{elt}-{mass}", str(iso_name).strip()]:
                if key in abund_dict:
                    return abund_dict[key]
    return _get().get_natural_abundance(iso_name)

def is_background(iso_name: str, bg_set: Set[str] = None) -> bool:
    """
    Background check compatible with old naa_nuclear_data signature.
    If bg_set is provided, checks there (legacy compat).
    """
    if bg_set is not None:
        norm = re.sub(r"[^A-Za-z0-9]", "", str(iso_name)).upper()
        return norm in bg_set
    return _get().is_background(iso_name)

def get_background_set() -> Set[str]:
    return _get().get_background_set()

def get_abundance_dict() -> Dict[str, float]:
    return _get().get_abundance_dict()


# -- Background isotope classification --
_FALLOUT = {"Cs-137", "Cs137", "CS137", "Cs-134", "Cs134", "CS134",
            "Sr-90", "Sr90", "SR90", "I-131", "I131", "I131",
            "Ru-106", "Ru106", "RU106", "Ce-144", "Ce144", "CE144"}
_COSMOGENIC = {"Be-7", "Be7", "BE7", "Na-22", "Na22", "NA22",
               "H-3", "H3", "H3", "C-14", "C14", "C14"}


def classify_bg_category(isotope: str) -> str:
    """Classify an isotope into background category.

    Returns one of: 'fallout', 'cosmogenic', 'natural', 'activation'.
    """
    norm = re.sub(r"[^A-Za-z0-9]", "", str(isotope)).upper()
    iso_s = str(isotope).strip()
    # Check fallout
    if iso_s in _FALLOUT or norm in {re.sub(r"[^A-Za-z0-9]", "", s).upper() for s in _FALLOUT}:
        return "fallout"
    # Check cosmogenic
    if iso_s in _COSMOGENIC or norm in {re.sub(r"[^A-Za-z0-9]", "", s).upper() for s in _COSMOGENIC}:
        return "cosmogenic"
    # Check natural background (Th/U chains + K-40)
    if is_background(iso_s):
        return "natural"
    return "activation"


# ── Auto-populated background gamma lines ─────────────────────────

def get_bg_gamma_lines(
    gamma_db,
    intensity_cutoff: float = 1.0,
) -> np.ndarray:
    """Auto-extract background gamma lines from gamma_db for all BG-flagged isotopes.

    Uses the decay_chain_lut 'background' flag (54 isotopes from U-238/Th-232/
    U-235 chains + K-40, Cs-137) plus the gamma_db energies and intensities.

    Returns sorted array of energies (keV) for lines with intensity >= cutoff %.
    Always includes 511.0 keV (annihilation) as a universal instrumental BG line.

    Parameters
    ----------
    gamma_db : pd.DataFrame
        Full NNDC gamma-ray database with columns:
        Element, A, Rad Energy, Rad Intensity, Radiation, [Metastable].
    intensity_cutoff : float
        Minimum gamma intensity (%) to include a line (default 1.0).

    Returns
    -------
    np.ndarray
        Sorted 1-D array of background gamma energies in keV.
    """
    try:
        import pandas as pd
    except ImportError:
        return np.array([])

    if gamma_db is None or not isinstance(gamma_db, pd.DataFrame) or gamma_db.empty:
        return np.array([])

    bg_set = get_background_set()
    if not bg_set:
        return np.array([511.0])

    # Build lookup keys from gamma_db: "EL" + "A" → normalised key
    energies = set()
    for _, row in gamma_db.iterrows():
        # Filter to discrete gammas only
        rad_type = str(row.get("Radiation", "")).strip().lower()
        if rad_type and rad_type != "g":
            continue
        intensity = float(row.get("Rad Intensity", 0.0))
        if not np.isfinite(intensity) or intensity < intensity_cutoff:
            continue

        # Build normalised isotope key to compare with bg_set
        el = str(row.get("Element", "")).strip().capitalize()
        a = row.get("A", None)
        if not el or a is None:
            continue
        try:
            a_int = int(float(a))
        except (ValueError, TypeError):
            continue

        # Check ground state and metastable variants
        key_gs = f"{el.upper()}{a_int}"
        key_m = f"{el.upper()}{a_int}M"
        if key_gs not in bg_set and key_m not in bg_set:
            continue

        e_kev = float(row.get("Rad Energy", np.nan))
        if np.isfinite(e_kev) and e_kev > 0:
            energies.add(round(e_kev, 1))

    # Always include annihilation radiation
    energies.add(511.0)

    result = np.array(sorted(energies), dtype=float)
    logger.info(f"Auto-populated {len(result)} BG gamma lines "
                f"from {len(bg_set)} background isotopes "
                f"(intensity >= {intensity_cutoff}%)")
    return result


# Expose the raw metastable LUT for backward compatibility
DECAY_LUT = _NAA_METASTABLE_LUT
