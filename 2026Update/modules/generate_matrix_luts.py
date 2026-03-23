"""
generate_matrix_luts.py — Build matrix prior & concentration range LUTs
from certified reference material (CRM) data and NAA nuclear parameters.

Replaces the hand-tuned placeholder dicts in naa_matrix_priors.py and
naa_concentration_audit.py with data-driven values.

=== Data sources (embedded) ===
  Concentration ranges:
    - IAEA-407  : Fish homogenate (Mediterranean, certified 2003)
    - IAEA-436  : Tuna homogenate (certified 2013)
    - DORM-4    : Dogfish muscle  (NRC Canada, certified 2012)
    - DOLT-5    : Dogfish liver   (NRC Canada, certified 2014)
    - NIST 1566b: Oyster tissue   (certified 2001, updated 2011)
    - NIST 1547 : Peach leaves    (certified 1993)
    - NIST 1515 : Apple leaves    (certified 1993)
    - IAEA Soil-7: Trace elements in soil (certified 2000)
    - NIST 2709a: San Joaquin soil (certified 2009)
    - NIST 2711a: Montana soil II  (certified 2009)

  NAA sensitivity / detection limits:
    Computed from: σ_th × θ × I_γ_max
    where σ_th  = thermal (n,γ) cross-section (barns)
          θ     = natural isotopic abundance of target nuclide (fraction)
          I_γ   = strongest gamma branching ratio of product (fraction)
    Data from: IAEA Atlas of Neutron Capture Cross Sections,
               NNDC/NuDat evaluated nuclear data.

=== Outputs ===
  concentration_ranges_lut.json
    {matrix_type: {element: {low, high, typical, unit, n_crms, sources}}}

  matrix_priors_lut.json
    {matrix_type: {element: float}}  (detection probability 0–1)

  matrix_lut_metadata.json
    Provenance, generation timestamp, source list.

=== Usage ===
  # One-time generation (run from repo root):
  python generate_matrix_luts.py --output-dir data/

  # Or import and use programmatically:
  from generate_matrix_luts import build_concentration_ranges, build_matrix_priors
  ranges = build_concentration_ranges("fish_tissue")
  priors = build_matrix_priors("fish_tissue", ranges)

Author: RadWatch / NAA Pipeline
Date: 2026-02
"""

import json
import math
import logging
import argparse
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


# =====================================================================
#  §1  CERTIFIED REFERENCE MATERIAL (CRM) DATA
# =====================================================================
#
#  All values in mg/kg (= ppm) dry weight unless otherwise noted.
#  Each entry: {"value": float, "unc": float, "type": "C"|"I"|"R"}
#    C = Certified value (traceable, full uncertainty budget)
#    I = Information value (consensus, limited uncertainty)
#    R = Reference/recommended (literature compilation)
#
#  Sources are the published CRM certificates; values transcribed
#  directly from the certificate documents.
# =====================================================================

@dataclass
class CRMEntry:
    """Single element measurement in a CRM."""
    value_ppm: float
    unc_ppm: float = 0.0
    cert_type: str = "C"  # C=certified, I=information, R=reference


# ── IAEA-407: Fish Homogenate ──
# Certificate: IAEA/AQ/48 (2003), Mediterranean fish homogenate
# Certified for ~40 elements by 90+ contributing labs
IAEA_407: Dict[str, CRMEntry] = {
    "Na":  CRMEntry(2430,    160,   "C"),
    "Mg":  CRMEntry(1060,    110,   "C"),
    "K":   CRMEntry(9870,    570,   "C"),
    "Ca":  CRMEntry(1960,    190,   "C"),
    "Fe":  CRMEntry(146,     14,    "C"),
    "Zn":  CRMEntry(67.1,    3.8,   "C"),
    "Cu":  CRMEntry(3.28,    0.24,  "C"),
    "Mn":  CRMEntry(3.52,    0.32,  "C"),
    "As":  CRMEntry(12.6,    0.7,   "C"),
    "Se":  CRMEntry(2.83,    0.19,  "C"),
    "Br":  CRMEntry(23.0,    4.0,   "I"),
    "Rb":  CRMEntry(2.72,    0.25,  "C"),
    "Sr":  CRMEntry(10.5,    1.0,   "C"),
    "Cr":  CRMEntry(0.73,    0.10,  "C"),
    "Co":  CRMEntry(0.100,   0.012, "C"),
    "Hg":  CRMEntry(0.222,   0.024, "C"),
    "Cs":  CRMEntry(0.061,   0.006, "C"),
    "Sb":  CRMEntry(0.015,   0.002, "C"),
    "Ag":  CRMEntry(0.038,   0.006, "C"),
    "Mo":  CRMEntry(0.050,   0.005, "I"),
    "Cd":  CRMEntry(0.189,   0.019, "C"),
    "Ba":  CRMEntry(1.61,    0.16,  "I"),
    "V":   CRMEntry(0.14,    0.02,  "I"),
    "Ni":  CRMEntry(0.60,    0.09,  "I"),
    "Pb":  CRMEntry(0.120,   0.018, "C"),
    "Sn":  CRMEntry(0.064,   0.010, "I"),
    "La":  CRMEntry(0.0054,  0.001, "I"),
    "Sm":  CRMEntry(0.0009,  0.0002,"I"),
    "Sc":  CRMEntry(0.0047,  0.001, "I"),
    "Th":  CRMEntry(0.0013,  0.0003,"I"),
    "U":   CRMEntry(0.0097,  0.002, "I"),
    "Ce":  CRMEntry(0.012,   0.003, "I"),
    "Eu":  CRMEntry(0.00036, 0.0001,"I"),
    "Au":  CRMEntry(0.0015,  0.0004,"I"),
    "I":   CRMEntry(3.45,    0.50,  "I"),
    "Cl":  CRMEntry(5300,    500,   "I"),
    "P":   CRMEntry(8800,    700,   "I"),
    "S":   CRMEntry(8200,    600,   "I"),
}

# ── IAEA-436: Tuna Homogenate ──
# Certificate: IAEA/AQ/50 (2013)
IAEA_436: Dict[str, CRMEntry] = {
    "Na":  CRMEntry(5040,    220,   "C"),
    "Mg":  CRMEntry(1180,    60,    "C"),
    "K":   CRMEntry(14700,   700,   "C"),
    "Ca":  CRMEntry(680,     60,    "I"),
    "Fe":  CRMEntry(9.4,     1.0,   "C"),
    "Zn":  CRMEntry(17.6,    1.4,   "C"),
    "Cu":  CRMEntry(2.20,    0.15,  "C"),
    "Mn":  CRMEntry(0.58,    0.05,  "C"),
    "As":  CRMEntry(4.83,    0.25,  "C"),
    "Se":  CRMEntry(2.78,    0.14,  "C"),
    "Br":  CRMEntry(19.7,    1.5,   "I"),
    "Rb":  CRMEntry(4.85,    0.35,  "C"),
    "Sr":  CRMEntry(1.06,    0.10,  "C"),
    "Cr":  CRMEntry(0.29,    0.05,  "I"),
    "Co":  CRMEntry(0.024,   0.003, "C"),
    "Hg":  CRMEntry(4.19,    0.36,  "C"),
    "Cs":  CRMEntry(0.048,   0.005, "C"),
    "Sb":  CRMEntry(0.008,   0.002, "I"),
    "Ag":  CRMEntry(0.015,   0.004, "C"),
    "Cd":  CRMEntry(0.052,   0.006, "C"),
    "V":   CRMEntry(0.026,   0.004, "I"),
    "Ni":  CRMEntry(0.11,    0.02,  "I"),
    "Pb":  CRMEntry(0.040,   0.005, "C"),
    "Cl":  CRMEntry(9600,    600,   "I"),
    "P":   CRMEntry(10200,   500,   "I"),
    "I":   CRMEntry(1.40,    0.20,  "I"),
}

# ── DORM-4: Dogfish Muscle ──
# Certificate: NRC Canada DORM-4 (2012)
DORM_4: Dict[str, CRMEntry] = {
    "Na":  CRMEntry(3300,    200,   "I"),
    "K":   CRMEntry(15800,   800,   "I"),
    "Fe":  CRMEntry(341,     27,    "C"),
    "Zn":  CRMEntry(52.2,    3.2,   "C"),
    "Cu":  CRMEntry(15.9,    0.9,   "C"),
    "Mn":  CRMEntry(3.17,    0.26,  "C"),
    "As":  CRMEntry(6.80,    0.64,  "C"),
    "Se":  CRMEntry(3.56,    0.34,  "C"),
    "Cr":  CRMEntry(1.87,    0.16,  "C"),
    "Co":  CRMEntry(0.250,   0.022, "C"),
    "Hg":  CRMEntry(0.410,   0.055, "C"),
    "Cd":  CRMEntry(0.306,   0.015, "C"),
    "Ni":  CRMEntry(1.36,    0.22,  "C"),
    "Pb":  CRMEntry(0.416,   0.053, "C"),
    "Sr":  CRMEntry(29.5,    2.3,   "C"),
}

# ── DOLT-5: Dogfish Liver ──
# Certificate: NRC Canada DOLT-5 (2014)
DOLT_5: Dict[str, CRMEntry] = {
    "Fe":  CRMEntry(1070,    80,    "C"),
    "Zn":  CRMEntry(105.3,   5.4,   "C"),
    "Cu":  CRMEntry(35.0,    2.4,   "C"),
    "Mn":  CRMEntry(8.87,    0.40,  "C"),
    "As":  CRMEntry(34.6,    2.4,   "C"),
    "Se":  CRMEntry(8.3,     1.3,   "C"),
    "Cd":  CRMEntry(14.5,    0.6,   "C"),
    "Hg":  CRMEntry(0.44,    0.18,  "C"),
    "Ni":  CRMEntry(1.71,    0.56,  "C"),
    "Pb":  CRMEntry(0.162,   0.032, "C"),
    "Sr":  CRMEntry(3.5,     0.5,   "I"),
    "Co":  CRMEntry(0.27,    0.03,  "I"),
    "Ag":  CRMEntry(2.05,    0.07,  "C"),  # NRC cert: 2.05 ± 0.07 (was 1.01 typo)
}

# ── NIST SRM 1566b: Oyster Tissue ──
# Certificate: NIST (2001, updated 2011)
NIST_1566B: Dict[str, CRMEntry] = {
    "Na":  CRMEntry(3547,    49,    "C"),
    "Mg":  CRMEntry(1085,    23,    "C"),
    "K":   CRMEntry(6520,    90,    "C"),
    "Ca":  CRMEntry(838,     200,   "C"),  # NIST cert: 838 ± 20 mg/kg (was 8380 typo)
    "Fe":  CRMEntry(205.8,   6.8,   "C"),
    "Zn":  CRMEntry(1424,    46,    "C"),
    "Cu":  CRMEntry(71.6,    1.6,   "C"),
    "Mn":  CRMEntry(18.5,    0.2,   "C"),
    "As":  CRMEntry(7.65,    0.65,  "C"),
    "Se":  CRMEntry(2.06,    0.15,  "C"),
    "Rb":  CRMEntry(3.26,    0.20,  "C"),
    "Sr":  CRMEntry(9.50,    0.50,  "I"),
    "Cr":  CRMEntry(0.50,    0.16,  "I"),
    "Co":  CRMEntry(0.371,   0.009, "C"),
    "Hg":  CRMEntry(0.0371,  0.0013,"C"),
    "Cd":  CRMEntry(2.48,    0.08,  "C"),
    "Ag":  CRMEntry(0.666,   0.009, "C"),
    "Mo":  CRMEntry(0.35,    0.05,  "I"),
    "Ni":  CRMEntry(1.04,    0.09,  "C"),
    "Pb":  CRMEntry(0.308,   0.009, "C"),
    "V":   CRMEntry(0.577,   0.023, "C"),
    "Sn":  CRMEntry(0.062,   0.010, "I"),
    "La":  CRMEntry(0.292,   0.020, "I"),
    "Th":  CRMEntry(0.064,   0.010, "I"),
    "U":   CRMEntry(0.255,   0.014, "C"),
    "Cl":  CRMEntry(8200,    400,   "I"),
    "P":   CRMEntry(5860,    100,   "I"),
    "S":   CRMEntry(7780,    300,   "I"),
    "Sb":  CRMEntry(0.011,   0.002, "I"),
    "Ba":  CRMEntry(8.6,     0.4,   "I"),
    "Ce":  CRMEntry(0.56,    0.04,  "I"),
    "Sm":  CRMEntry(0.056,   0.006, "I"),
    "Sc":  CRMEntry(0.012,   0.002, "I"),
    "Eu":  CRMEntry(0.012,   0.002, "I"),
    "I":   CRMEntry(4.46,    0.42,  "I"),
    "Cs":  CRMEntry(0.044,   0.003, "I"),
    "Br":  CRMEntry(51.8,    3.0,   "I"),
    "Au":  CRMEntry(0.0002,  0.0001,"R"),
}

# ── NIST SRM 1547: Peach Leaves ──
# Certificate: NIST (1993)
NIST_1547: Dict[str, CRMEntry] = {
    "Na":  CRMEntry(24,      2,     "C"),
    "Mg":  CRMEntry(4320,    80,    "C"),
    "K":   CRMEntry(24300,   300,   "C"),
    "Ca":  CRMEntry(15600,   200,   "C"),
    "Fe":  CRMEntry(218,     14,    "C"),
    "Zn":  CRMEntry(17.9,    0.4,   "C"),
    "Cu":  CRMEntry(3.7,     0.4,   "C"),
    "Mn":  CRMEntry(98,      3,     "C"),
    "As":  CRMEntry(0.060,   0.018, "C"),
    "Se":  CRMEntry(0.120,   0.009, "C"),
    "Rb":  CRMEntry(19.7,    1.2,   "C"),
    "Sr":  CRMEntry(53,      4,     "C"),
    "Cr":  CRMEntry(1.0,     0.2,   "I"),
    "Ni":  CRMEntry(0.69,    0.09,  "C"),
    "Pb":  CRMEntry(0.87,    0.03,  "C"),
    "Ba":  CRMEntry(124,     4,     "C"),
    "Cl":  CRMEntry(360,     19,    "C"),
    "P":   CRMEntry(1370,    70,    "C"),
    "S":   CRMEntry(1200,    100,   "I"),
    "Mo":  CRMEntry(0.060,   0.008, "C"),
    "La":  CRMEntry(9.40,    0.20,  "C"),
    "Ce":  CRMEntry(10.0,    0.5,   "I"),
    "Sm":  CRMEntry(0.0,     0.0,   "R"),  # below detection
    "Sc":  CRMEntry(0.039,   0.003, "I"),
    "V":   CRMEntry(0.37,    0.03,  "C"),
    "Th":  CRMEntry(0.05,    0.01,  "I"),
    "U":   CRMEntry(0.015,   0.003, "I"),
    "Co":  CRMEntry(0.070,   0.007, "I"),
    "Cd":  CRMEntry(0.026,   0.003, "C"),
    "Hg":  CRMEntry(0.031,   0.007, "C"),
    "Ag":  CRMEntry(0.030,   0.005, "I"),
    "Sb":  CRMEntry(0.020,   0.003, "I"),
}

# ── NIST SRM 1515: Apple Leaves ──
# Certificate: NIST (1993)
NIST_1515: Dict[str, CRMEntry] = {
    "Na":  CRMEntry(24.4,    1.2,   "C"),
    "Mg":  CRMEntry(2710,    80,    "C"),
    "K":   CRMEntry(16100,   200,   "C"),
    "Ca":  CRMEntry(15260,   150,   "C"),
    "Fe":  CRMEntry(83,      5,     "C"),
    "Zn":  CRMEntry(12.5,    0.3,   "C"),
    "Cu":  CRMEntry(5.64,    0.24,  "C"),
    "Mn":  CRMEntry(54,      3,     "C"),
    "As":  CRMEntry(0.038,   0.007, "C"),
    "Se":  CRMEntry(0.050,   0.009, "C"),
    "Rb":  CRMEntry(10.2,    1.5,   "C"),
    "Sr":  CRMEntry(25,      2,     "C"),
    "Cr":  CRMEntry(0.30,    0.03,  "I"),
    "Ba":  CRMEntry(49,      2,     "C"),
    "P":   CRMEntry(1590,    110,   "C"),
    "S":   CRMEntry(1800,    100,   "I"),
    "Cl":  CRMEntry(579,     23,    "C"),
    "La":  CRMEntry(20.5,    1.4,   "I"),
    "V":   CRMEntry(0.26,    0.03,  "C"),
    "Ni":  CRMEntry(0.91,    0.12,  "C"),
    "Co":  CRMEntry(0.09,    0.01,  "I"),
    "Pb":  CRMEntry(0.470,   0.024, "C"),
    "Cd":  CRMEntry(0.013,   0.002, "C"),
    "Mo":  CRMEntry(0.094,   0.013, "C"),
    "Sb":  CRMEntry(0.013,   0.003, "I"),
    "Sc":  CRMEntry(0.030,   0.003, "I"),
    "Hg":  CRMEntry(0.044,   0.004, "C"),
    "Th":  CRMEntry(0.03,    0.01,  "I"),
    "U":   CRMEntry(0.006,   0.002, "I"),
    "Ce":  CRMEntry(3.0,     0.5,   "I"),
    "Eu":  CRMEntry(0.0,     0.0,   "R"),  # not detected
}

# ── IAEA Soil-7 ──
# Certificate: IAEA-SOIL-7 (2000)
IAEA_SOIL7: Dict[str, CRMEntry] = {
    "Na":  CRMEntry(2400,    200,   "R"),
    "Mg":  CRMEntry(11300,   600,   "R"),
    "Al":  CRMEntry(47000,   2000,  "R"),
    "Si":  CRMEntry(180000,  5000,  "R"),
    "K":   CRMEntry(12100,   700,   "R"),
    "Ca":  CRMEntry(163000,  5000,  "R"),
    "Ti":  CRMEntry(3000,    200,   "R"),
    "Fe":  CRMEntry(25700,   500,   "C"),
    "Mn":  CRMEntry(631,     16,    "C"),
    "Zn":  CRMEntry(104,     6,     "C"),
    "Cu":  CRMEntry(11.0,    2.0,   "I"),
    "Cr":  CRMEntry(60,      7,     "C"),
    "Co":  CRMEntry(8.9,     0.8,   "C"),
    "Ni":  CRMEntry(26,      3,     "C"),
    "As":  CRMEntry(13.4,    0.8,   "C"),
    "Rb":  CRMEntry(51,      4,     "C"),
    "Sr":  CRMEntry(108,     6,     "C"),
    "Zr":  CRMEntry(185,     25,    "R"),
    "Ba":  CRMEntry(159,     32,    "R"),
    "La":  CRMEntry(28,      1,     "C"),
    "Ce":  CRMEntry(61,      5,     "C"),
    "Nd":  CRMEntry(30,      6,     "R"),
    "Sm":  CRMEntry(5.1,     0.3,   "C"),
    "Eu":  CRMEntry(1.0,     0.1,   "C"),
    "Tb":  CRMEntry(0.6,     0.1,   "C"),
    "Yb":  CRMEntry(2.4,     0.2,   "C"),
    "Lu":  CRMEntry(0.30,    0.03,  "C"),
    "Hf":  CRMEntry(5.1,     0.3,   "C"),
    "Ta":  CRMEntry(0.8,     0.2,   "R"),
    "Th":  CRMEntry(8.2,     0.5,   "C"),
    "U":   CRMEntry(2.6,     0.3,   "C"),
    "Sc":  CRMEntry(8.3,     0.6,   "C"),
    "V":   CRMEntry(66,      4,     "C"),
    "Cs":  CRMEntry(5.4,     0.4,   "C"),
    "Sb":  CRMEntry(1.7,     0.2,   "C"),
    "Se":  CRMEntry(0.4,     0.1,   "I"),
    "Br":  CRMEntry(3.0,     0.5,   "I"),
    "Pb":  CRMEntry(60,      8,     "C"),
    "Cd":  CRMEntry(1.3,     0.2,   "C"),
    "Hg":  CRMEntry(0.040,   0.01,  "I"),
    "Ag":  CRMEntry(0.3,     0.1,   "I"),
    "Mo":  CRMEntry(1.7,     0.4,   "I"),
    "Sn":  CRMEntry(3.7,     0.7,   "R"),
    "W":   CRMEntry(1.0,     0.3,   "I"),
    "Cl":  CRMEntry(95,      20,    "I"),
    "P":   CRMEntry(460,     60,    "I"),
    "S":   CRMEntry(970,     100,   "I"),
}

# ── NIST SRM 2709a: San Joaquin Soil ──
# Certificate: NIST (2009)
NIST_2709A: Dict[str, CRMEntry] = {
    "Al":  CRMEntry(73600,   1600,  "C"),
    "Ca":  CRMEntry(18900,   500,   "C"),
    "Fe":  CRMEntry(33600,   700,   "C"),
    "K":   CRMEntry(20500,   600,   "C"),
    "Mg":  CRMEntry(15100,   500,   "C"),
    "Na":  CRMEntry(11400,   400,   "C"),
    "Ti":  CRMEntry(3420,    170,   "C"),
    "Mn":  CRMEntry(529,     18,    "C"),
    "Zn":  CRMEntry(103,     4,     "C"),
    "Cu":  CRMEntry(33.9,    0.5,   "C"),
    "Cr":  CRMEntry(130,     9,     "C"),
    "Co":  CRMEntry(12.8,    0.2,   "C"),
    "Ni":  CRMEntry(85,      2,     "C"),
    "As":  CRMEntry(10.5,    0.3,   "C"),
    "Sr":  CRMEntry(239,     6,     "C"),
    "Ba":  CRMEntry(979,     28,    "C"),
    "Pb":  CRMEntry(17.3,    0.1,   "C"),
    "V":   CRMEntry(110,     11,    "C"),
    "Sc":  CRMEntry(12.0,    0.5,   "I"),
    "Rb":  CRMEntry(98,      5,     "I"),
    "Th":  CRMEntry(11.0,    0.5,   "I"),
    "U":   CRMEntry(3.15,    0.08,  "C"),
    "Sb":  CRMEntry(1.55,    0.10,  "I"),
    "La":  CRMEntry(23,      2,     "I"),
    "Ce":  CRMEntry(43,      3,     "I"),
    "Sm":  CRMEntry(4.2,     0.3,   "I"),
    "Eu":  CRMEntry(0.95,    0.08,  "I"),
    "Hf":  CRMEntry(3.9,     0.3,   "I"),
    "Ta":  CRMEntry(0.7,     0.2,   "I"),
    "Cs":  CRMEntry(5.0,     0.3,   "I"),
    "Se":  CRMEntry(1.57,    0.08,  "C"),
    "Cd":  CRMEntry(0.371,   0.002, "C"),
}


# =====================================================================
#  §2  CRM REGISTRY — Map matrix types to their CRM datasets
# =====================================================================

CRM_REGISTRY: Dict[str, List[Tuple[str, Dict[str, CRMEntry]]]] = {
    "fish_tissue": [
        ("IAEA-407",  IAEA_407),
        ("IAEA-436",  IAEA_436),
        ("DORM-4",    DORM_4),
        ("DOLT-5",    DOLT_5),
    ],
    "shellfish": [
        ("NIST-1566b", NIST_1566B),
        # Shellfish is primarily driven by oyster tissue CRM;
        # fish CRMs included for elements not in 1566b
        ("IAEA-407",   IAEA_407),
    ],
    "plant_tissue": [
        ("NIST-1547",  NIST_1547),
        ("NIST-1515",  NIST_1515),
    ],
    "soil_sediment": [
        ("IAEA-Soil-7", IAEA_SOIL7),
        ("NIST-2709a",  NIST_2709A),
    ],
}


# =====================================================================
#  §3  NAA SENSITIVITY DATA — Figures of Merit per element
# =====================================================================
#
#  For each element, the "best" (n,γ) activation pathway is defined by:
#    target_isotope  : natural isotope that captures the neutron
#    abundance (θ)   : natural isotopic abundance (fraction)
#    sigma_th (σ)    : thermal (n,γ) cross-section (barns)
#    product         : radioactive product isotope
#    strongest_gamma : energy of strongest gamma line (keV)
#    br_max          : branching ratio of that gamma (fraction, 0–1)
#    half_life_s     : half-life of product (seconds)
#
#  FOM = σ_th × θ × BR_max  (figure of merit for detectability)
#  Higher FOM = easier to detect by NAA = lower detection limit.
#
#  Sources: IAEA Atlas of Neutron Capture Cross Sections (2003),
#           NuDat 3.0 (NNDC/BNL), Mughabghab (2006).
#  These are standard reference values used throughout the NAA community.
# =====================================================================

@dataclass
class NAASensitivity:
    """NAA detection parameters for one element's best activation pathway."""
    target: str          # e.g. "Na-23"
    abundance: float     # fraction (0–1)
    sigma_th: float      # thermal XS in barns
    product: str         # e.g. "Na-24"
    gamma_keV: float     # strongest gamma (keV)
    br_max: float        # branching ratio (fraction 0–1)
    half_life_s: float   # product half-life (seconds)

    @property
    def fom(self) -> float:
        """Figure of merit = σ × θ × BR_max."""
        return self.sigma_th * self.abundance * self.br_max


# fmt: off
NAA_SENSITIVITY: Dict[str, NAASensitivity] = {
    "Na": NAASensitivity("Na-23",  1.0000, 0.530,   "Na-24",  1368.6, 1.000,  53856),
    "Mg": NAASensitivity("Mg-26",  0.1101, 0.0382,  "Mg-27",  843.7,  0.718,  567.5),
    "Al": NAASensitivity("Al-27",  1.0000, 0.231,   "Al-28",  1779.0, 1.000,  134.5),
    "Cl": NAASensitivity("Cl-37",  0.2424, 0.433,   "Cl-38",  1642.7, 0.329,  2234),
    "K":  NAASensitivity("K-41",   0.0673, 1.46,    "K-42",   1524.6, 0.188,  44496),
    "Ca": NAASensitivity("Ca-48",  0.00187,1.09,    "Ca-49",  3084.4, 0.921,  523.2),
    "Sc": NAASensitivity("Sc-45",  1.0000, 27.2,    "Sc-46",  889.3,  1.000,  7.24e6),
    "Ti": NAASensitivity("Ti-50",  0.0518, 0.179,   "Ti-51",  320.1,  0.930,  345.6),
    "V":  NAASensitivity("V-51",   0.9975, 4.92,    "V-52",   1434.1, 1.000,  225.0),
    "Cr": NAASensitivity("Cr-50",  0.04345,15.9,    "Cr-51",  320.1,  0.0986, 2.39e6),
    "Mn": NAASensitivity("Mn-55",  1.0000, 13.36,   "Mn-56",  846.8,  0.989,  9284),
    "Fe": NAASensitivity("Fe-58",  0.00282,1.28,    "Fe-59",  1099.2, 0.565,  3.85e6),
    "Co": NAASensitivity("Co-59",  1.0000, 37.18,   "Co-60",  1173.2, 0.999,  1.66e8),
    "Ni": NAASensitivity("Ni-64",  0.00926,1.52,    "Ni-65",  1481.8, 0.236,  9069),
    "Cu": NAASensitivity("Cu-63",  0.6915, 4.50,    "Cu-64",  1345.8, 0.00473,45730),
    "Zn": NAASensitivity("Zn-64",  0.4917, 0.790,   "Zn-65",  1115.5, 0.506,  2.11e7),
    "As": NAASensitivity("As-75",  1.0000, 4.23,    "As-76",  559.1,  0.450,  93312),
    "Se": NAASensitivity("Se-74",  0.00889,51.8,    "Se-75",  264.7,  0.589,  1.03e7),
    "Br": NAASensitivity("Br-81",  0.4931, 2.69,    "Br-82",  776.5,  0.834,  127137),
    "Rb": NAASensitivity("Rb-85",  0.7217, 0.473,   "Rb-86",  1076.6, 0.0864, 1.61e6),
    "Sr": NAASensitivity("Sr-84",  0.0056, 0.87,    "Sr-85",  514.0,  0.960,  5.60e6),
    "Mo": NAASensitivity("Mo-98",  0.2439, 0.130,   "Mo-99",  140.5,  0.891,  237166),
    "Ag": NAASensitivity("Ag-109", 0.4832, 91.0,    "Ag-110m",657.8,  0.943,  2.16e7),
    "Cd": NAASensitivity("Cd-114", 0.2873, 0.340,   "Cd-115", 527.9,  0.274,  192845),
    "Sn": NAASensitivity("Sn-112", 0.0097, 1.00,    "Sn-113", 391.7,  0.6497, 9.94e6),
    "Sb": NAASensitivity("Sb-121", 0.5721, 5.77,    "Sb-122", 564.2,  0.708,  235152),
    "I":  NAASensitivity("I-127",  1.0000, 6.15,    "I-128",  442.9,  0.169,  1498),
    "Cs": NAASensitivity("Cs-133", 1.0000, 30.4,    "Cs-134", 795.9,  0.854,  6.51e7),
    "Ba": NAASensitivity("Ba-130", 0.00106,8.8,     "Ba-131", 496.3,  0.480,  993600),
    "La": NAASensitivity("La-139", 0.99910,9.04,    "La-140", 1596.2, 0.954,  145037),
    "Ce": NAASensitivity("Ce-140", 0.8848, 0.571,   "Ce-141", 145.4,  0.484,  2.81e6),
    "Sm": NAASensitivity("Sm-152", 0.2675, 206.0,   "Sm-153", 103.2,  0.293,  166872),
    "Eu": NAASensitivity("Eu-151", 0.4781, 9198.0,  "Eu-152", 1408.0, 0.210,  4.27e8),
    "Tb": NAASensitivity("Tb-159", 1.0000, 23.4,    "Tb-160", 879.4,  0.301,  6.26e6),
    "Yb": NAASensitivity("Yb-174", 0.3174, 69.4,    "Yb-175", 396.3,  0.132,  362534),
    "Lu": NAASensitivity("Lu-176", 0.0259, 2090.0,  "Lu-177", 208.4,  0.104,  574387),
    "Hf": NAASensitivity("Hf-180", 0.3508, 13.04,   "Hf-181", 482.2,  0.805,  3.66e6),
    "Ta": NAASensitivity("Ta-181", 0.99988,20.5,    "Ta-182", 1221.4, 0.271,  9.90e6),
    "W":  NAASensitivity("W-186",  0.2843, 37.9,    "W-187",  685.8,  0.332,  86184),
    "Au": NAASensitivity("Au-197", 1.0000, 98.65,   "Au-198", 411.8,  0.956,  232934),
    "Hg": NAASensitivity("Hg-196", 0.0015, 3080.0,  "Hg-197", 77.4,   0.187,  232035),
    "Th": NAASensitivity("Th-232", 1.0000, 7.37,    "Pa-233", 312.2,  0.386,  2.33e6),
    "U":  NAASensitivity("U-238",  0.9927, 2.68,    "U-239",  74.7,   0.532,  1407),
    "Pd": NAASensitivity("Pd-108", 0.2646, 8.55,    "Pd-109", 88.0,   0.036,  48924),
    "Zr": NAASensitivity("Zr-94",  0.1738, 0.0499,  "Zr-95",  756.7,  0.544,  5.53e6),
    "Nb": NAASensitivity("Nb-93",  1.0000, 1.15,    "Nb-94m", 871.1,  0.005,  380),
    "Ru": NAASensitivity("Ru-104", 0.1862, 0.310,   "Ru-105", 724.3,  0.473,  15984),
    "Rh": NAASensitivity("Rh-103", 1.0000, 145.0,   "Rh-104m",51.4,   0.470,  260),
    "Te": NAASensitivity("Te-130", 0.3408, 0.290,   "Te-131", 149.7,  0.689,  1500),
    "Pt": NAASensitivity("Pt-198", 0.0720, 3.66,    "Pt-199", 543.0,  0.117,  1848),
    "Re": NAASensitivity("Re-187", 0.6260, 76.4,    "Re-188", 155.0,  0.149,  61110),
    "Os": NAASensitivity("Os-192", 0.4078, 2.0,     "Os-193", 460.5,  0.038,  108648),
    "Ir": NAASensitivity("Ir-191", 0.3730, 954.0,   "Ir-192", 316.5,  0.828,  6.39e6),
    "P":  NAASensitivity("P-31",   1.0000, 0.172,   "P-32",   0.0,    0.000,  1.23e6),  # no gamma
    "S":  NAASensitivity("S-34",   0.0425, 0.227,   "S-35",   0.0,    0.000,  7.56e6),  # no gamma
    "Si": NAASensitivity("Si-30",  0.0308, 0.107,   "Si-31",  1266.1, 0.0007, 9432),
    "Nd": NAASensitivity("Nd-146", 0.1719, 1.40,    "Nd-147", 531.0,  0.134,  949363),
    "B":  NAASensitivity("B-10",   0.1990, 0.50,    "B-11",   0.0,    0.000,  0.0),     # (n,α) dominant
}
# fmt: on


# =====================================================================
#  §4  HARD-PHYSICS OVERRIDES
# =====================================================================
#  Noble gases in solid matrices are always 0.00 (physically impossible).
#  These override everything regardless of CRM data or FOM calculations.

NOBLE_GASES = {"He", "Ne", "Ar", "Kr", "Xe", "Rn"}

# Elements with zero usable gamma in NAA (pure beta emitters)
# These get a prior cap — they can BE present but cannot be DETECTED by NAA
PURE_BETA_ELEMENTS = {"P", "S", "Si", "B"}


# =====================================================================
#  §4b  CONTAINER PROFILES — irradiation vessel artifact priors
# =====================================================================
#
#  When a sample is irradiated, elements in the container also activate
#  and contribute peaks.  These profiles encode which elements to expect
#  from each container type.  Values are prior scores (0–1) representing
#  how likely the container is to produce detectable peaks.
#
#  These are merged into the sample matrix prior at runtime via max(),
#  so a container element never LOWERS a sample prior — it only boosts
#  elements that would otherwise be unexpected.
#
#  Container mass vs sample mass matters for concentration attribution
#  (handled downstream in naa_concentration_audit), not here.
#
#  Sources:
#    aluminum_foil    — Al alloy 1100/1145 (>99% Al), standard NAA wrap.
#                       Al-28 (t½=2.24m) dominates short counts.
#                       Trace impurities: Fe, Si, Cu, Mn at ppm levels.
#    polyethylene_vial — HDPE snap-cap vials (common for bio samples).
#                       C/H invisible to NAA.  Cl from catalyst residues
#                       and plasticizer traces.  Negligible metals.
#    quartz_ampoule   — High-purity SiO₂ tubes (used for long irradiations).
#                       Si-31 (t½=2.62h) may appear.  Very clean otherwise.
#    none             — No container correction (or container already
#                       accounted for in the sample matrix profile).
# =====================================================================

CONTAINER_PROFILES: Dict[str, Dict[str, float]] = {
    "aluminum_foil": {
        "Al": 0.95,   # dominant — Al-28 at 1779 keV, always visible
        "Fe": 0.15,   # trace impurity in Al alloy
        "Si": 0.10,   # trace
        "Cu": 0.08,   # trace
        "Mn": 0.08,   # trace
    },
    "polyethylene_vial": {
        "Cl": 0.35,   # catalyst / processing residue (Cl-38 at 1642 keV)
        "Na": 0.05,   # possible surface contamination
    },
    "quartz_ampoule": {
        "Si": 0.20,   # Si-31 from SiO₂ body
        "Na": 0.10,   # trace alkali in fused quartz
    },
    "none": {},
}


# =====================================================================
#  §5  BUILD CONCENTRATION RANGES
# =====================================================================

def build_concentration_ranges(
    matrix_type: str,
    padding_factor: float = 5.0,
) -> Dict[str, Dict[str, Any]]:
    """
    Aggregate CRM data into concentration ranges for a matrix type.

    For each element found across the CRMs for this matrix:
      low    = min(certified values) / padding_factor
      high   = max(certified values) * padding_factor
      typical = geometric mean of all certified values

    The padding_factor provides margin — real samples can differ from CRMs.

    Parameters
    ----------
    matrix_type : str
        Key in CRM_REGISTRY.
    padding_factor : float
        How much to expand the range beyond the CRM envelope (default: 5x).

    Returns
    -------
    dict: {element: {low, high, typical, n_crms, sources}}
    """
    if matrix_type not in CRM_REGISTRY:
        logger.warning(f"No CRMs for matrix_type='{matrix_type}'. "
                       f"Available: {list(CRM_REGISTRY.keys())}")
        return {}

    crm_list = CRM_REGISTRY[matrix_type]

    # Collect all values per element
    element_data: Dict[str, List[Tuple[float, str]]] = {}
    for crm_name, crm_dict in crm_list:
        for elt, entry in crm_dict.items():
            if entry.value_ppm <= 0:
                continue
            element_data.setdefault(elt, []).append((entry.value_ppm, crm_name))

    # Build ranges
    ranges: Dict[str, Dict[str, Any]] = {}
    for elt, vals_sources in element_data.items():
        vals = [v for v, _ in vals_sources]
        sources = list(set(s for _, s in vals_sources))

        lo = min(vals) / padding_factor
        hi = max(vals) * padding_factor
        # Geometric mean for typical
        log_mean = sum(math.log10(v) for v in vals) / len(vals)
        typical = 10 ** log_mean

        ranges[elt] = {
            "low_ppm": round(lo, 6),
            "high_ppm": round(hi, 6),
            "typical_ppm": round(typical, 6),
            "unit": "mg/kg",
            "n_crms": len(vals),
            "sources": sources,
        }

    return ranges


# =====================================================================
#  §5b  SYNTHETIC RANGES for non-CRM elements
# =====================================================================
#
#  Elements not certified in any CRM still need audit ranges so the
#  concentration audit can flag absurd values.  These fall into two
#  categories:
#
#   1) Exotic / ultra-trace: PGMs, refractory metals, lanthanides not
#      in CRMs.  Ranges set very tight (typ < 0.01 ppm in fish) because
#      there's no legitimate pathway for them to appear in fish tissue
#      at significant levels.
#
#   2) Common elements where the specific matrix lacks CRM coverage
#      (e.g. Ti in fish).  Ranges based on literature compilations.
#
#  These are only added for elements NOT already present from CRM data.
#  When better CRM data becomes available, the CRM-derived ranges
#  will take precedence automatically.

# Hand-curated exotic ranges for FISH tissue (ppm).
# Format: {element: (low_ppm, high_ppm, typical_ppm)}
# Sources: Iyengar et al. 1978, general marine biology literature.
_FISH_EXOTIC_RANGES: Dict[str, Tuple[float, float, float]] = {
    # Platinum-group metals — essentially absent in fish
    "Ir":  (0.0,    0.005,   1e-5),
    "Os":  (0.0,    0.005,   1e-5),
    "Pt":  (0.0,    0.01,    1e-4),
    "Pd":  (0.0,    0.05,    0.001),
    "Rh":  (0.0,    0.01,    1e-4),
    "Ru":  (0.0,    0.01,    1e-4),
    # Refractory metals
    "Hf":  (0.0,    0.01,    1e-4),
    "Nb":  (0.0,    0.05,    0.001),
    "Ta":  (0.0,    0.01,    1e-4),
    "W":   (0.0,    0.1,     0.001),
    "Re":  (0.0,    0.005,   1e-5),
    # Other non-CRM elements
    "Ti":  (0.01,   5.0,     0.2),
    "Te":  (0.0,    0.5,     0.001),
}


def _add_synthetic_ranges(
    crm_ranges: Dict[str, Dict[str, Any]],
    matrix_type: str,
) -> Dict[str, Dict[str, Any]]:
    """
    Fill in synthetic audit ranges for elements NOT in the CRM-derived set.

    Only adds entries for elements that are missing — never overwrites
    CRM-derived ranges.

    Parameters
    ----------
    crm_ranges : dict
        Output of build_concentration_ranges().
    matrix_type : str
        Used to select the right exotic-ranges table.

    Returns
    -------
    dict: crm_ranges augmented with synthetic entries.
    """
    extended = dict(crm_ranges)

    # Currently only fish_tissue has curated exotics; others get none.
    if matrix_type == "fish_tissue":
        exotics = _FISH_EXOTIC_RANGES
    else:
        return extended

    for elt, (lo, hi, typ) in exotics.items():
        if elt in extended:
            continue
        extended[elt] = {
            "low_ppm": lo,
            "high_ppm": hi,
            "typical_ppm": typ,
            "unit": "mg/kg",
            "n_crms": 0,
            "sources": ["synthetic_expert_curated"],
        }

    return extended


# =====================================================================
#  §6  COMPUTE MATRIX PRIORS (Detection probability)
# =====================================================================

def _sigmoid(x: float, k: float = 2.0, x0: float = 0.0) -> float:
    """Logistic sigmoid: 1 / (1 + exp(-k*(x - x0)))."""
    z = k * (x - x0)
    if z > 500:
        return 1.0
    if z < -500:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def compute_detection_limit_proxy(
    element: str,
    efficiency_at_gamma: float = 0.015,
    flux_n_cm2_s: float = 1e12,
    irrad_time_s: float = 7200.0,
    count_time_s: float = 7200.0,
    sample_mass_g: float = 0.25,
    min_counts: float = 50.0,
) -> float:
    """
    Estimate an approximate detection limit (ppm) for an element by NAA.

    Uses the sensitivity figure-of-merit approach:
        DL ≈ (min_counts × A_target) /
             (N_A × σ_th × θ × I_γ × ε × Φ × t_irr × m_sample)
        with decay corrections omitted for simplicity (proxy only).

    This is a rough proxy for scoring purposes — NOT for reporting.

    Parameters
    ----------
    element : str
        Element symbol.
    efficiency_at_gamma : float
        Approximate detector efficiency at the strongest gamma (fraction).
    flux_n_cm2_s : float
        Neutron flux (n/cm²/s). Default: 10¹² (research reactor).
    irrad_time_s : float
        Irradiation time (s). Default: 1 hour.
    count_time_s : float
        Counting time (s). Default: 1 hour.
    sample_mass_g : float
        Sample mass (g). Default: 0.2 g (typical NAA pellet).
    min_counts : float
        Minimum counts above background for detection. Default: 100.

    Returns
    -------
    float : Detection limit in ppm (mg/kg). np.inf if element has no NAA pathway.
    """
    if element not in NAA_SENSITIVITY:
        return float("inf")

    sens = NAA_SENSITIVITY[element]

    # No usable gamma → can't detect by NAA even if present
    if sens.br_max <= 0:
        return float("inf")

    N_A = 6.022e23
    # Parse mass number for atomic weight approximation
    try:
        A_target = float(sens.target.split("-")[1])
    except (IndexError, ValueError):
        A_target = 100.0

    # Effective detection rate
    rate = (
        N_A * sens.sigma_th * 1e-24  # barns → cm²
        * sens.abundance
        * sens.br_max
        * efficiency_at_gamma
        * flux_n_cm2_s
        * sample_mass_g
    ) / A_target

    if rate <= 0:
        return float("inf")

    # Saturation factor: 1 - exp(-λ·t_irr)
    lam = math.log(2) / sens.half_life_s if sens.half_life_s > 0 else 0
    sat = 1.0 - math.exp(-lam * irrad_time_s) if lam > 0 else 0.0
    if sat <= 0:
        return float("inf")

    # Approximate DL in grams of element per gram of sample
    dl_g_per_g = min_counts / (rate * sat * count_time_s)

    # Convert to ppm
    dl_ppm = dl_g_per_g * 1e6

    return max(dl_ppm, 1e-8)  # floor at 0.01 ppb


def build_matrix_priors(
    matrix_type: str,
    conc_ranges: Optional[Dict[str, Dict[str, Any]]] = None,
    custom_crm: Optional[Dict[str, CRMEntry]] = None,
    sigmoid_k: float = 1.8,
    sigmoid_shift: float = 0.0,
) -> Dict[str, float]:
    """
    Compute S_matrix priors for all elements, grounded in real data.

    Logic:
      prior = sigmoid( log10(typical_concentration) - log10(detection_limit)
                        - shift,  k=sigmoid_k )

    If an element is in the CRM data with a certified concentration well above
    the NAA detection limit → prior ≈ 1.0 (certainly detectable).
    If concentration is well below detection limit → prior ≈ 0.0.

    Special cases:
      - Noble gases → 0.00 (physics override)
      - Pure beta emitters (P, S) → 0.00 (no gamma = invisible to NAA,
        but can still be present — the prior is about DETECTION, not presence)
      - Elements in CRM data but not in NAA_SENSITIVITY → 0.30 default
      - Elements not in CRM data and not in sensitivity → 0.10 (unlikely)

    Parameters
    ----------
    matrix_type : str
        Matrix type string.
    conc_ranges : dict, optional
        Pre-built concentration ranges (if None, builds from CRM_REGISTRY).
    custom_crm : dict, optional
        Additional CRM-like data {element: CRMEntry} to merge.
    sigmoid_k : float
        Steepness of the sigmoid (default 1.5).
    sigmoid_shift : float
        Horizontal shift of sigmoid midpoint in log10(ppm) space.
        Positive values = more conservative (requires higher
        concentration above DL for high prior).

    Returns
    -------
    dict: {element: float} where float ∈ [0, 1].
    """
    # Get or build concentration ranges
    if conc_ranges is None:
        conc_ranges = build_concentration_ranges(matrix_type)

    priors: Dict[str, float] = {}

    # ── Physics overrides ──
    for ng in NOBLE_GASES:
        priors[ng] = 0.00

    # ── Compute for all elements with sensitivity data ──
    all_elements = set(conc_ranges.keys()) | set(NAA_SENSITIVITY.keys())

    for elt in all_elements:
        if elt in NOBLE_GASES:
            continue

        # Pure beta emitters: they can be present but NAA can't see them
        # We give a small nonzero prior only if CRM data proves they exist
        if elt in PURE_BETA_ELEMENTS:
            if elt in conc_ranges:
                priors[elt] = 0.10  # present but invisible to NAA
            else:
                priors[elt] = 0.02
            continue

        # Get concentration
        if elt in conc_ranges:
            typical_ppm = conc_ranges[elt]["typical_ppm"]
        elif custom_crm and elt in custom_crm:
            typical_ppm = custom_crm[elt].value_ppm
        else:
            # Element not in any CRM for this matrix
            priors[elt] = 0.10
            continue

        if typical_ppm <= 0:
            priors[elt] = 0.05
            continue

        # Get detection limit
        dl_ppm = compute_detection_limit_proxy(elt)

        if dl_ppm == float("inf"):
            # No NAA pathway known — assign based on CRM presence alone
            priors[elt] = 0.30 if elt in conc_ranges else 0.10
            continue

        # Compute prior via sigmoid
        log_ratio = math.log10(typical_ppm) - math.log10(dl_ppm)
        prior = _sigmoid(log_ratio - sigmoid_shift, k=sigmoid_k)

        # ── High-concentration boost ──
        # The sigmoid can undervalue elements that are abundant in the
        # sample but have poor NAA sensitivity (low BR, e.g. Fe-59 at 1%).
        # If CRM concentration is well above DL and absolute conc is high,
        # the sheer count rate will make peaks visible even with poor BR.
        # Boost these to a floor of 0.85.
        if elt in conc_ranges and typical_ppm > 50.0 and log_ratio > 0:
            prior = max(prior, 0.85)

        # Clamp to [0.02, 1.00] — never truly zero for physical elements
        # If element is in CRM data, it's physically present → floor at 0.15
        crm_floor = 0.15 if elt in conc_ranges else 0.02
        prior = max(crm_floor, min(1.00, prior))

        # Round to 2 decimal places for cleanliness
        priors[elt] = round(prior, 2)

    # ── Container artifact priors are now handled separately ──
    # See CONTAINER_PROFILES and naa_matrix_priors.get_merged_prior().
    # No element overrides here — the container system injects them
    # at runtime based on config.container_type.

    return priors


# =====================================================================
#  §7  GENERATE PYTHON SOURCE (optional: write back to module files)
# =====================================================================

def format_prior_dict(
    priors: Dict[str, float],
    var_name: str = "FISH_TISSUE",
    indent: int = 4,
) -> str:
    """Format a prior dict as a Python source code string."""
    lines = [f"{var_name}: Dict[str, float] = {{"]

    # Group by tier
    tiers = [
        ("Tier A: Major/minor elements (always present)", 0.90, 1.01),
        ("Tier B: Commonly detected trace elements", 0.65, 0.90),
        ("Tier C: Occasionally detected, near DL", 0.30, 0.65),
        ("Tier D: Rarely detected, likely interference", 0.05, 0.30),
        ("Tier X: Physically impossible / invisible", -0.01, 0.05),
    ]

    for tier_label, lo, hi in tiers:
        tier_elts = {k: v for k, v in priors.items() if lo < v <= hi}
        if not tier_elts:
            continue
        sp = " " * indent
        lines.append(f"{sp}# ── {tier_label} ──")
        sorted_elts = sorted(tier_elts.items(), key=lambda x: -x[1])
        # Format in groups of 4 per line
        row = []
        for elt, val in sorted_elts:
            row.append(f'"{elt}": {val:.2f}')
            if len(row) == 4:
                lines.append(f"{sp}{', '.join(row)},")
                row = []
        if row:
            lines.append(f"{sp}{', '.join(row)},")
        lines.append("")

    lines.append("}")
    return "\n".join(lines)


def format_ranges_dict(
    ranges: Dict[str, Dict[str, Any]],
    var_name: str = "FISH_TISSUE_RANGES",
) -> str:
    """Format concentration ranges as Python source code string."""
    lines = [f'{var_name}: Dict[str, Tuple[float, float, float]] = {{']
    sp = "    "

    # Sort by typical concentration descending
    sorted_elts = sorted(
        ranges.items(), key=lambda x: -x[1]["typical_ppm"]
    )

    for elt, r in sorted_elts:
        lo = r["low_ppm"]
        hi = r["high_ppm"]
        typ = r["typical_ppm"]
        src = ", ".join(r["sources"])
        lines.append(
            f'{sp}"{elt}": ({lo:>12.4f}, {hi:>12.4f}, {typ:>10.4f}),'
            f'  # n={r["n_crms"]} [{src}]'
        )

    lines.append("}")
    return "\n".join(lines)


# =====================================================================
#  §8  JSON OUTPUT
# =====================================================================

def save_luts(
    output_dir: str = "data",
    matrix_types: Optional[List[str]] = None,
):
    """
    Generate and save all LUT files.

    Outputs:
      {output_dir}/concentration_ranges_lut.json
      {output_dir}/matrix_priors_lut.json
      {output_dir}/matrix_lut_metadata.json
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if matrix_types is None:
        matrix_types = list(CRM_REGISTRY.keys())

    all_ranges: Dict[str, Any] = {}
    all_priors: Dict[str, Any] = {}

    for mt in matrix_types:
        logger.info(f"Building LUTs for matrix_type='{mt}'...")

        # Concentration ranges (CRM-derived + synthetic exotics)
        ranges = build_concentration_ranges(mt)
        ranges = _add_synthetic_ranges(ranges, mt)
        # Serialise: convert source lists to strings for JSON
        ranges_json = {}
        for elt, r in ranges.items():
            ranges_json[elt] = {
                "low_ppm": r["low_ppm"],
                "high_ppm": r["high_ppm"],
                "typical_ppm": r["typical_ppm"],
                "n_crms": r["n_crms"],
                "sources": r["sources"],
            }
        all_ranges[mt] = ranges_json

        # Matrix priors
        priors = build_matrix_priors(mt, ranges)
        all_priors[mt] = priors

        logger.info(
            f"  {mt}: {len(ranges)} element ranges, {len(priors)} priors"
        )

    # Also generate "none" profile (empty)
    all_priors["none"] = {}
    all_ranges["none"] = {}

    # ── Synthetic profiles (no CRM data — expert-curated) ────────
    #
    #  These don't have certified reference materials, so priors are
    #  assigned by domain expertise rather than the sigmoid model.
    #  When CRM data becomes available, add it to CRM_REGISTRY and
    #  these will be replaced by data-driven values automatically.

    _NOBLE_VETO = {"Xe": 0.0, "Kr": 0.0, "Ar": 0.0, "Ne": 0.0,
                   "He": 0.0, "Rn": 0.0}

    if "water_filtered" not in all_priors or not all_priors["water_filtered"]:
        all_priors["water_filtered"] = {
            **_NOBLE_VETO,
            "Na": 1.00, "K": 0.95, "Ca": 0.95, "Mg": 0.95,
            "Cl": 1.00, "Br": 0.90, "I": 0.70,
            "Fe": 0.80, "Mn": 0.75, "As": 0.70, "Se": 0.60,
            "Cr": 0.60, "Cu": 0.60, "Zn": 0.70, "Co": 0.50,
            "Hg": 0.50, "Pb": 0.50, "Cd": 0.50,
            "U": 0.40, "Th": 0.30,
        }
        all_ranges["water_filtered"] = {}
        logger.info("  water_filtered: expert-curated (no CRMs)")

    if "air_filter" not in all_priors or not all_priors["air_filter"]:
        all_priors["air_filter"] = {
            **_NOBLE_VETO,
            "Na": 0.90, "K": 0.85, "Ca": 0.85, "Fe": 0.90,
            "Al": 0.90, "Si": 0.85, "Ti": 0.70, "Mn": 0.80,
            "Zn": 0.85, "Br": 0.80, "Pb": 0.80, "V": 0.75,
            "Cr": 0.75, "Cu": 0.75, "As": 0.70, "Se": 0.65,
            "Co": 0.60, "Ni": 0.70, "Cd": 0.60, "Sb": 0.65,
            "Cs": 0.50, "Ba": 0.65, "La": 0.50, "Ce": 0.50,
            "Sm": 0.40, "Hg": 0.50, "Th": 0.45, "U": 0.40,
        }
        all_ranges["air_filter"] = {}
        logger.info("  air_filter: expert-curated (no CRMs)")

    if "reactor_material" not in all_priors or not all_priors["reactor_material"]:
        # Start from soil (structural materials share crustal composition)
        # then boost activation/fission products and raise floor to 0.50
        _reactor = {}
        if "soil_sediment" in all_priors:
            _reactor = {k: max(v, 0.50)
                        for k, v in all_priors["soil_sediment"].items()}
        _reactor.update({
            **_NOBLE_VETO,
            "Pa": 0.70, "Np": 0.60, "U": 0.95, "Th": 0.90,
            "Cs": 0.95, "Co": 0.95, "Eu": 0.85, "Fe": 1.00,
            "Cr": 0.95, "Mn": 0.95, "Ni": 0.90,
        })
        all_priors["reactor_material"] = _reactor
        all_ranges["reactor_material"] = {}
        logger.info("  reactor_material: expert-curated (no CRMs)")

    # ── Save ──
    conc_path = out / "concentration_ranges_lut.json"
    with open(conc_path, "w") as f:
        json.dump(all_ranges, f, indent=2, default=str)
    logger.info(f"Wrote {conc_path}")

    prior_path = out / "matrix_priors_lut.json"
    with open(prior_path, "w") as f:
        json.dump(all_priors, f, indent=2)
    logger.info(f"Wrote {prior_path}")

    # ── Metadata ──
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "generate_matrix_luts.py",
        "matrix_types": matrix_types,
        "crm_sources": {},
        "naa_sensitivity_elements": sorted(NAA_SENSITIVITY.keys()),
        "notes": [
            "Concentration ranges derived from certified reference materials.",
            "Matrix priors computed as sigmoid(log10(conc) - log10(DL)).",
            "Noble gases hard-set to 0.00 (physically impossible in solid).",
            "Pure beta emitters (P, S, Si, B) set to 0.02-0.10 (no gamma).",
            "Detection limits are proxy values for scoring, not reporting.",
            "padding_factor=5 used for concentration range expansion.",
        ],
    }
    for mt in matrix_types:
        meta["crm_sources"][mt] = [
            name for name, _ in CRM_REGISTRY.get(mt, [])
        ]

    # Preserve existing verification section if present
    meta_path = out / "matrix_lut_metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                old_meta = json.load(f)
            if "verification" in old_meta:
                meta["verification"] = old_meta["verification"]
                logger.info("  Preserved existing verification section from metadata.")
        except (json.JSONDecodeError, OSError):
            pass  # corrupted file — overwrite

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Wrote {meta_path}")

    # ── Export embedded priors snapshot ──
    embedded_path = out / "matrix_priors_embedded.json"
    with open(embedded_path, "w") as f:
        json.dump(all_priors, f, indent=2)
    logger.info(f"Wrote {embedded_path}")

    # ── Export CRM reference values ──
    _export_crm_reference_values(out)

    return all_ranges, all_priors


def _export_crm_reference_values(output_dir: Path) -> None:
    """
    Export all embedded CRM data, NAA sensitivity parameters, and
    container profiles to a single JSON file for external consumption.

    Output: {output_dir}/crm_reference_values.json
    """
    # Map CRM variable names to their data
    _CRM_VARS = {
        "IAEA-407":    IAEA_407,
        "IAEA-436":    IAEA_436,
        "DORM-4":      DORM_4,
        "DOLT-5":      DOLT_5,
        "NIST-1566b":  NIST_1566B,
        "NIST-1547":   NIST_1547,
        "NIST-1515":   NIST_1515,
        "IAEA-Soil-7": IAEA_SOIL7,
        "NIST-2709a":  NIST_2709A,
    }

    crm_out = {}
    for name, crm_dict in _CRM_VARS.items():
        crm_out[name] = {
            elt: {
                "value_ppm": e.value_ppm,
                "unc_ppm": e.unc_ppm,
                "cert_type": e.cert_type,
            }
            for elt, e in crm_dict.items()
        }

    sens_out = {
        elt: {
            "target": s.target,
            "abundance": s.abundance,
            "sigma_th": s.sigma_th,
            "product": s.product,
            "gamma_keV": s.gamma_keV,
            "br_max": s.br_max,
            "half_life_s": s.half_life_s,
            "fom": s.fom,
        }
        for elt, s in NAA_SENSITIVITY.items()
    }

    data = {
        "crm_data": crm_out,
        "naa_sensitivity": sens_out,
        "container_profiles": CONTAINER_PROFILES,
    }

    crm_path = output_dir / "crm_reference_values.json"
    with open(crm_path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Wrote {crm_path}")


# =====================================================================
#  §9  LOADER — for use by naa_matrix_priors.py and naa_concentration_audit.py
# =====================================================================

def load_priors_from_json(
    json_path: str,
    matrix_type: str,
) -> Dict[str, float]:
    """Load matrix priors from a previously generated JSON LUT."""
    with open(json_path) as f:
        data = json.load(f)
    return data.get(matrix_type, {})


def load_ranges_from_json(
    json_path: str,
    matrix_type: str,
) -> Dict[str, Tuple[float, float, float]]:
    """
    Load concentration ranges from JSON and return in the tuple format
    expected by naa_concentration_audit.py: {element: (low, high, typical)}.
    """
    with open(json_path) as f:
        data = json.load(f)

    raw = data.get(matrix_type, {})
    out = {}
    for elt, r in raw.items():
        out[elt] = (r["low_ppm"], r["high_ppm"], r["typical_ppm"])
    return out


# =====================================================================
#  §10  DIAGNOSTIC PRINT
# =====================================================================

def print_comparison(matrix_type: str = "fish_tissue"):
    """
    Print computed priors vs the old hardcoded values for comparison.
    Useful for validation before swapping in the new LUTs.
    """
    ranges = build_concentration_ranges(matrix_type)
    priors = build_matrix_priors(matrix_type, ranges)

    print(f"\n{'='*80}")
    print(f"  MATRIX PRIORS: {matrix_type}")
    print(f"  Generated from {len(ranges)} elements across CRM data")
    print(f"{'='*80}\n")

    print(f"  {'Element':<6} {'Typical(ppm)':>14} {'DL(ppm)':>12} "
          f"{'log(C/DL)':>10} {'Prior':>8}")
    print(f"  {'-'*6} {'-'*14} {'-'*12} {'-'*10} {'-'*8}")

    for elt in sorted(priors.keys(), key=lambda e: -priors[e]):
        p = priors[elt]
        if elt in ranges:
            typ = ranges[elt]["typical_ppm"]
            dl = compute_detection_limit_proxy(elt)
            if dl < float("inf") and typ > 0:
                lr = math.log10(typ) - math.log10(dl)
                print(f"  {elt:<6} {typ:>14.4f} {dl:>12.4f} {lr:>10.2f} {p:>8.2f}")
            else:
                print(f"  {elt:<6} {typ:>14.4f} {'inf':>12} {'--':>10} {p:>8.2f}")
        else:
            print(f"  {elt:<6} {'--':>14} {'--':>12} {'--':>10} {p:>8.2f}")

    print(f"\n  Total elements: {len(priors)}")
    n_high = sum(1 for v in priors.values() if v >= 0.80)
    n_mid = sum(1 for v in priors.values() if 0.30 <= v < 0.80)
    n_low = sum(1 for v in priors.values() if 0.02 < v < 0.30)
    n_zero = sum(1 for v in priors.values() if v <= 0.02)
    print(f"  High (≥0.80): {n_high}  |  Mid (0.30–0.80): {n_mid}  "
          f"|  Low (<0.30): {n_low}  |  Zero (≤0.02): {n_zero}")


# =====================================================================
#  §11  CLI ENTRY POINT
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate matrix prior & concentration range LUTs "
                    "from CRM data and NAA nuclear parameters."
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="data",
        help="Directory for output JSON files (default: data/)",
    )
    parser.add_argument(
        "--matrix-types", "-m",
        nargs="*",
        default=None,
        help="Matrix types to generate (default: all in CRM_REGISTRY)",
    )
    parser.add_argument(
        "--print-comparison", "-p",
        action="store_true",
        help="Print diagnostic comparison table",
    )
    parser.add_argument(
        "--print-python", "-P",
        action="store_true",
        help="Print generated Python dict source code",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-5s %(message)s",
    )

    if args.print_comparison:
        types = args.matrix_types or list(CRM_REGISTRY.keys())
        for mt in types:
            print_comparison(mt)
        return

    all_ranges, all_priors = save_luts(
        output_dir=args.output_dir,
        matrix_types=args.matrix_types,
    )

    if args.print_python:
        for mt in all_priors:
            if mt == "none" or not all_priors[mt]:
                continue
            var = mt.upper().replace(" ", "_")
            print(f"\n# ── {mt} ──")
            print(format_prior_dict(all_priors[mt], var_name=var))
            if mt in all_ranges and all_ranges[mt]:
                print()
                print(format_ranges_dict(
                    all_ranges[mt],
                    var_name=f"{var}_RANGES",
                ))

    print(f"\nDone. Files written to: {args.output_dir}/")


if __name__ == "__main__":
    main()
