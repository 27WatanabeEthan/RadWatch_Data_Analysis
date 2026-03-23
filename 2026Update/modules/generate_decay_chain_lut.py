"""
Generate a comprehensive decay chain LUT from IAEA LiveChart API.

Fetches ground-state decay data for ALL nuclides from the IAEA Nuclear
Data Services API (ENSDF-backed) and builds a directed graph of
parent → daughter relationships with decay modes and branching ratios.

Output files:
  decay_chain_lut.json — full decay chain graph
    {isotope_id: {
        "z": int, "n": int, "symbol": str,
        "half_life_s": float, "half_life_str": str,
        "jp": str,  # spin-parity
        "abundance": float or null,  # natural isotopic abundance (fraction, 0-1)
        "background": bool,  # member of U-238/Th-232/U-235 chain or Cs-137/K-40
        "daughters": [
            {"daughter": str, "mode": str, "branching_pct": float},
            ...
        ],
        "parents": [str, ...],  # back-references (computed)
    }}

Data source:
  IAEA LiveChart API — https://www-nds.iaea.org/relnsd/vcharthtml/api_v0_guide.html
  Backed by ENSDF (Evaluated Nuclear Structure Data File).

Usage:
  python generate_decay_chain_lut.py --output-dir ../data/
  python generate_decay_chain_lut.py --output-dir ../data/ --naa-only
"""

import argparse
import csv
import io
import json
import logging
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

# IAEA API base URL
IAEA_API = "https://nds.iaea.org/relnsd/v1/data?"

# User agent (API sometimes returns 403 without it)
_USER_AGENT = "NAA-Pipeline/1.0 (decay chain LUT generator)"

# Half-life unit conversions to seconds
_HL_UNITS = {
    "s":   1.0,
    "ms":  1e-3,
    "us":  1e-6,
    "ns":  1e-9,
    "ps":  1e-12,
    "fs":  1e-15,
    "as":  1e-18,
    "m":   60.0,
    "min": 60.0,
    "h":   3600.0,
    "d":   86400.0,
    "y":   365.25 * 86400.0,
    "ky":  365.25 * 86400.0 * 1e3,
    "my":  365.25 * 86400.0 * 1e6,
    "gy":  365.25 * 86400.0 * 1e9,
    "ty":  365.25 * 86400.0 * 1e12,
    "py":  365.25 * 86400.0 * 1e15,
    "ey":  365.25 * 86400.0 * 1e18,
}

# Decay mode normalization
_DECAY_MODE_MAP = {
    "A":  "alpha",
    "B-": "beta_minus",
    "B+": "beta_plus",
    "EC": "electron_capture",
    "IT": "isomeric_transition",
    "SF": "spontaneous_fission",
    "P":  "proton_emission",
    "N":  "neutron_emission",
    "2B-": "double_beta_minus",
    "2P":  "double_proton",
    "2N":  "double_neutron",
    "2A":  "double_alpha",
    "B-N": "beta_delayed_neutron",
    "B-2N": "beta_delayed_2neutron",
    "B+P": "beta_delayed_proton",
    "B+2P": "beta_delayed_2proton",
    "B+A": "beta_delayed_alpha",
    "B-A": "beta_delayed_alpha",
    "ECA": "ec_delayed_alpha",
    "ECP": "ec_delayed_proton",
    "14C": "cluster_14C",
    "20Ne": "cluster_20Ne",
    "24Ne": "cluster_24Ne",
    "28Mg": "cluster_28Mg",
}

# NAA-relevant isotopes (subset for --naa-only mode)
# Z range 1-98, half-life 1s to 1e10 years, has gamma emission
_NAA_Z_RANGE = (1, 98)
_NAA_HL_RANGE = (1.0, 1e10 * 365.25 * 86400)  # 1s to 10 Gy

# Background chain progenitors — daughters of these are tagged as background.
# U-238 series, Th-232 series, U-235 series, plus anthropogenic Cs-137.
_BACKGROUND_PROGENITORS = {"U238", "Th232", "U235"}
_BACKGROUND_EXTRA = {"K40", "Cs137"}  # not chain-derived but always background


# =====================================================================
#  §1  IAEA API FETCH
# =====================================================================

def _fetch_iaea_csv(query: str, retries: int = 3) -> str:
    """Fetch CSV data from IAEA LiveChart API."""
    url = IAEA_API + query
    logger.info(f"Fetching: {url}")

    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": _USER_AGENT})
            with urlopen(req, timeout=120) as resp:
                return resp.read().decode("utf-8")
        except HTTPError as e:
            if e.code == 403 and attempt < retries - 1:
                logger.warning(f"  HTTP 403, retrying in 5s... ({attempt+1}/{retries})")
                time.sleep(5)
            else:
                raise
        except URLError as e:
            if attempt < retries - 1:
                logger.warning(f"  Connection error, retrying in 5s... ({attempt+1}/{retries})")
                time.sleep(5)
            else:
                raise

    return ""


def fetch_ground_states() -> list:
    """
    Fetch ground-state data for ALL nuclides from IAEA.

    Returns list of dicts with keys from the CSV columns.
    """
    csv_text = _fetch_iaea_csv("fields=ground_states&nuclides=all")
    reader = csv.DictReader(io.StringIO(csv_text))
    rows = list(reader)
    logger.info(f"  Fetched {len(rows)} ground-state records.")
    return rows


# =====================================================================
#  §2  PARSING
# =====================================================================

def _parse_half_life(hl_str: str, unit_str: str) -> float:
    """Parse half-life string + unit to seconds. Returns inf for stable."""
    if not hl_str or hl_str.strip().upper() in ("STABLE", ""):
        return float("inf")
    try:
        val = float(hl_str.strip().replace(">", "").replace("<", "")
                    .replace("~", "").strip())
    except ValueError:
        return float("nan")
    unit = unit_str.strip().lower() if unit_str else "s"
    factor = _HL_UNITS.get(unit, 1.0)
    return val * factor


def _make_isotope_id(z: int, n: int, symbol: str = "") -> str:
    """
    Build a canonical isotope ID like 'Na24' or 'U235'.

    Falls back to 'Z{z}A{z+n}' if symbol is missing.
    """
    a = z + n
    if symbol:
        # Clean symbol: capitalize first letter only
        sym = symbol.strip().capitalize()
        return f"{sym}{a}"
    return f"Z{z}A{a}"


def _parse_decay_mode(raw: str) -> str:
    """Normalize decay mode string."""
    if not raw:
        return ""
    mode = raw.strip().upper()
    # Remove uncertainty markers
    mode = mode.replace("?", "").replace("%", "").strip()
    return _DECAY_MODE_MAP.get(mode, mode.lower())


def _daughter_from_mode(z: int, n: int, mode_raw: str) -> Optional[Tuple[int, int]]:
    """
    Compute daughter (Z, N) from parent (Z, N) and decay mode.

    Returns None for spontaneous fission or unrecognized modes.
    """
    mode = mode_raw.strip().upper().replace("?", "")

    # Alpha: Z-2, N-2
    if mode == "A":
        return (z - 2, n - 2)
    # Beta minus: Z+1, N-1
    if mode in ("B-",):
        return (z + 1, n - 1)
    # Beta plus / EC: Z-1, N+1
    if mode in ("B+", "EC", "B+/EC", "EC/B+"):
        return (z - 1, n + 1)
    # Isomeric transition: same Z, N (stays in same nuclide)
    if mode == "IT":
        return (z, n)
    # Proton emission: Z-1, N
    if mode == "P":
        return (z - 1, n)
    # Neutron emission: Z, N-1
    if mode == "N":
        return (z, n - 1)
    # Double beta minus
    if mode == "2B-":
        return (z + 2, n - 2)
    # Beta-delayed neutron
    if mode in ("B-N",):
        return (z + 1, n - 2)
    if mode in ("B-2N",):
        return (z + 1, n - 3)
    # Beta-delayed proton
    if mode in ("B+P", "ECP"):
        return (z - 2, n + 1)
    # Beta-delayed alpha
    if mode in ("B+A", "B-A", "ECA"):
        # B+A: first EC/B+ (Z-1, N+1), then alpha (Z-3, N-1)
        return (z - 3, n - 1) if mode in ("B+A", "ECA") else (z - 1, n - 3)
    # Spontaneous fission — no single daughter
    if mode == "SF":
        return None
    # Cluster emission
    if mode == "14C":
        return (z - 6, n - 8)
    if mode in ("20NE",):
        return (z - 10, n - 10)
    if mode in ("24NE",):
        return (z - 10, n - 14)
    if mode in ("28MG",):
        return (z - 12, n - 16)
    # Double alpha
    if mode == "2A":
        return (z - 4, n - 4)

    return None


# =====================================================================
#  §3  BUILD LUT
# =====================================================================

# Element symbols by Z (1-118)
_ELEMENT_SYMBOLS = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]


def build_decay_chain_lut(
    ground_states: list,
    naa_only: bool = False,
) -> Dict[str, dict]:
    """
    Build the decay chain LUT from IAEA ground-state records.

    Parameters
    ----------
    ground_states : list[dict]
        CSV rows from IAEA API.
    naa_only : bool
        If True, filter to NAA-relevant nuclides (Z=1-98, t½=1s-10Gy).

    Returns
    -------
    dict
        {isotope_id: {z, n, symbol, half_life_s, daughters, ...}}
    """
    lut = {}

    # ── Pass 1: Parse all nuclides ──
    for row in ground_states:
        try:
            z = int(row.get("z", 0))
            n = int(row.get("n", 0))
        except (ValueError, TypeError):
            continue

        if z == 0 and n == 0:
            continue

        symbol = row.get("symbol", "").strip()
        if not symbol and 0 < z < len(_ELEMENT_SYMBOLS):
            symbol = _ELEMENT_SYMBOLS[z]

        iso_id = _make_isotope_id(z, n, symbol)

        # Half-life
        hl_str = row.get("half_life", "") or row.get("half_life_sec", "")
        hl_unit = row.get("unit_hl", "") or "s"
        hl_s = _parse_half_life(hl_str, hl_unit)

        # NAA filter
        if naa_only:
            if z < _NAA_Z_RANGE[0] or z > _NAA_Z_RANGE[1]:
                continue
            if hl_s != float("inf") and (hl_s < _NAA_HL_RANGE[0] or hl_s > _NAA_HL_RANGE[1]):
                continue

        jp = row.get("jp", "").strip()
        hl_display = f"{hl_str} {hl_unit}".strip() if hl_str else "stable"

        # Natural isotopic abundance (fraction, 0-1)
        abund_str = row.get("abundance", "").strip()
        abundance = None
        if abund_str:
            try:
                abundance = float(abund_str.replace(">", "").replace("<", "")
                                  .replace("~", "").strip()) / 100.0
            except ValueError:
                abundance = None

        # Decay modes (up to 3 from IAEA ground_states)
        daughters = []
        for i in range(1, 4):
            mode_raw = row.get(f"decay_{i}", "").strip()
            br_str = row.get(f"decay_{i}_%", "").strip()

            if not mode_raw:
                continue

            # Parse branching ratio
            br_pct = 100.0
            if br_str:
                try:
                    br_pct = float(br_str.replace(">", "").replace("<", "")
                                  .replace("~", "").replace("?", "").strip())
                except ValueError:
                    br_pct = 100.0 if i == 1 else 0.0

            # Compute daughter
            d_zn = _daughter_from_mode(z, n, mode_raw)
            if d_zn is None:
                # Spontaneous fission or unrecognized — record mode but no daughter
                daughters.append({
                    "daughter": None,
                    "mode": _parse_decay_mode(mode_raw),
                    "mode_raw": mode_raw,
                    "branching_pct": br_pct,
                })
                continue

            dz, dn = d_zn
            d_sym = _ELEMENT_SYMBOLS[dz] if 0 < dz < len(_ELEMENT_SYMBOLS) else ""
            d_id = _make_isotope_id(dz, dn, d_sym)

            daughters.append({
                "daughter": d_id,
                "mode": _parse_decay_mode(mode_raw),
                "mode_raw": mode_raw,
                "branching_pct": br_pct,
            })

        entry = {
            "z": z,
            "n": n,
            "a": z + n,
            "symbol": symbol,
            "half_life_s": hl_s if hl_s != float("inf") else None,
            "half_life_str": hl_display,
            "jp": jp,
            "abundance": abundance,
            "stable": hl_s == float("inf"),
            "background": False,  # filled in pass 3
            "daughters": daughters,
            "parents": [],  # filled in pass 2
        }

        lut[iso_id] = entry

    # ── Pass 2: Back-fill parent references ──
    for iso_id, entry in lut.items():
        for d in entry["daughters"]:
            d_id = d.get("daughter")
            if d_id and d_id in lut:
                if iso_id not in lut[d_id]["parents"]:
                    lut[d_id]["parents"].append(iso_id)

    # ── Pass 3: Tag background isotopes ──
    # Walk decay chains from U-238, Th-232, U-235 progenitors
    # and tag every descendant as background.
    bg_count = 0
    for prog in _BACKGROUND_PROGENITORS:
        if prog in lut:
            lut[prog]["background"] = True
            bg_count += 1
            # BFS through all daughters
            queue = [prog]
            visited = {prog}
            while queue:
                current = queue.pop(0)
                if current not in lut:
                    continue
                for d in lut[current]["daughters"]:
                    d_id = d.get("daughter")
                    if d_id and d_id in lut and d_id not in visited:
                        visited.add(d_id)
                        lut[d_id]["background"] = True
                        bg_count += 1
                        queue.append(d_id)
    # Tag extra backgrounds (K-40, Cs-137)
    for extra in _BACKGROUND_EXTRA:
        if extra in lut and not lut[extra]["background"]:
            lut[extra]["background"] = True
            bg_count += 1
    logger.info(f"  Tagged {bg_count} nuclides as background.")

    # ── Stats ──
    n_total = len(lut)
    n_stable = sum(1 for e in lut.values() if e["stable"])
    n_radioactive = n_total - n_stable
    n_edges = sum(len(e["daughters"]) for e in lut.values())
    n_with_abund = sum(1 for e in lut.values() if e.get("abundance") is not None)
    logger.info(f"  Built LUT: {n_total} nuclides ({n_stable} stable, "
                f"{n_radioactive} radioactive), {n_edges} decay edges.")
    logger.info(f"  {n_with_abund} nuclides have natural abundance data.")

    return lut


# =====================================================================
#  §4  CHAIN TRAVERSAL UTILITIES
# =====================================================================

def get_decay_chain(
    lut: dict,
    isotope_id: str,
    max_depth: int = 50,
) -> List[dict]:
    """
    Traverse the full decay chain from a starting isotope to stability.

    Returns a list of steps:
      [{parent, daughter, mode, branching_pct, half_life_s}, ...]

    Follows the dominant (highest branching ratio) path at each fork.
    """
    chain = []
    visited = set()
    current = isotope_id

    for _ in range(max_depth):
        if current in visited or current not in lut:
            break
        visited.add(current)

        entry = lut[current]
        if entry["stable"] or not entry["daughters"]:
            break

        # Follow dominant decay mode
        daughters = [d for d in entry["daughters"] if d.get("daughter")]
        if not daughters:
            break
        best = max(daughters, key=lambda d: d.get("branching_pct", 0))
        chain.append({
            "parent": current,
            "daughter": best["daughter"],
            "mode": best["mode"],
            "branching_pct": best["branching_pct"],
            "half_life_s": entry["half_life_s"],
        })
        current = best["daughter"]

    return chain


def get_all_parents(
    lut: dict,
    isotope_id: str,
    max_depth: int = 20,
) -> List[str]:
    """Find all ancestors of an isotope (recursive parent traversal)."""
    parents = []
    visited = set()
    queue = [isotope_id]

    while queue:
        current = queue.pop(0)
        if current in visited:
            continue
        visited.add(current)
        if current in lut:
            for p in lut[current]["parents"]:
                if p not in visited:
                    parents.append(p)
                    queue.append(p)
        if len(visited) > max_depth:
            break

    return parents


def get_all_daughters(
    lut: dict,
    isotope_id: str,
    max_depth: int = 20,
) -> List[str]:
    """Find all descendants of an isotope."""
    daughters = []
    visited = set()
    queue = [isotope_id]

    while queue:
        current = queue.pop(0)
        if current in visited:
            continue
        visited.add(current)
        if current in lut:
            for d in lut[current]["daughters"]:
                d_id = d.get("daughter")
                if d_id and d_id not in visited:
                    daughters.append(d_id)
                    queue.append(d_id)
        if len(visited) > max_depth:
            break

    return daughters


def print_decay_chain(lut: dict, isotope_id: str) -> None:
    """Pretty-print the dominant decay chain from an isotope."""
    chain = get_decay_chain(lut, isotope_id)
    if not chain:
        entry = lut.get(isotope_id, {})
        if entry.get("stable"):
            print(f"{isotope_id} is stable.")
        else:
            print(f"{isotope_id} not found in LUT.")
        return

    print(f"Decay chain from {isotope_id}:")
    for step in chain:
        hl = step["half_life_s"]
        if hl is None:
            hl_str = "stable"
        elif hl < 60:
            hl_str = f"{hl:.2g}s"
        elif hl < 3600:
            hl_str = f"{hl/60:.1f}m"
        elif hl < 86400:
            hl_str = f"{hl/3600:.1f}h"
        elif hl < 365.25 * 86400:
            hl_str = f"{hl/86400:.1f}d"
        else:
            hl_str = f"{hl/(365.25*86400):.2g}y"
        print(f"  {step['parent']:>8s} --({step['mode']}, "
              f"{step['branching_pct']:.1f}%)--> {step['daughter']:>8s}  "
              f"[t½={hl_str}]")

    final = chain[-1]["daughter"]
    if final in lut and lut[final]["stable"]:
        print(f"  {final:>8s} (stable)")


# =====================================================================
#  §5  SAVE / LOAD
# =====================================================================

def save_lut(lut: dict, output_dir: str = "../data/") -> Path:
    """Save decay chain LUT to JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    path = out / "decay_chain_lut.json"

    # Convert inf/nan for JSON serialization
    def _clean(obj):
        if isinstance(obj, float):
            if obj != obj:  # nan
                return None
            if obj == float("inf") or obj == float("-inf"):
                return None
        return obj

    clean_lut = {}
    for iso_id, entry in lut.items():
        clean_entry = {}
        for k, v in entry.items():
            if isinstance(v, list):
                clean_entry[k] = [
                    {kk: _clean(vv) for kk, vv in item.items()}
                    if isinstance(item, dict) else item
                    for item in v
                ]
            else:
                clean_entry[k] = _clean(v)
        clean_lut[iso_id] = clean_entry

    with open(path, "w") as f:
        json.dump(clean_lut, f, indent=1, default=str)

    # Metadata
    meta_path = out / "decay_chain_metadata.json"

    # Preserve existing verification section if present
    old_verification = None
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                old_meta = json.load(f)
            if "verification" in old_meta:
                old_verification = old_meta["verification"]
        except (json.JSONDecodeError, OSError):
            pass

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "generate_decay_chain_lut.py",
        "data_source": "IAEA LiveChart API (ENSDF)",
        "api_url": "https://nds.iaea.org/relnsd/v1/data?fields=ground_states&nuclides=all",
        "n_nuclides": len(lut),
        "n_stable": sum(1 for e in lut.values() if e.get("stable")),
        "n_radioactive": sum(1 for e in lut.values() if not e.get("stable")),
        "n_decay_edges": sum(len(e.get("daughters", [])) for e in lut.values()),
        "n_with_abundance": sum(1 for e in lut.values() if e.get("abundance") is not None),
        "n_background": sum(1 for e in lut.values() if e.get("background")),
        "background_chains": sorted(_BACKGROUND_PROGENITORS | _BACKGROUND_EXTRA),
        "replaces": [
            "decay_lut.py (120 hardcoded IT/beta entries)",
            "metastableLUT.json (47 entries, was already unused)",
            "background_isotopes.json (24 background names)",
            "natural_abundance.json (~410 isotopic abundances)",
        ],
        "verification": old_verification or {
            "status": "unverified",
            "verified_by": "",
            "verified_date": "",
            "notes": "",
        },
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Saved: {path} ({path.stat().st_size / 1024:.0f} KB)")
    logger.info(f"Saved: {meta_path}")
    return path


def load_decay_chain_lut(path: str = None) -> dict:
    """Load decay chain LUT from JSON."""
    if path is None:
        path = _DATA_DIR / "decay_chain_lut.json"
    p = Path(path)
    if not p.exists():
        logger.warning(f"Decay chain LUT not found at {p}. "
                       "Run generate_decay_chain_lut.py to create it.")
        return {}
    with open(p) as f:
        return json.load(f)


_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# =====================================================================
#  §6  CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate decay chain LUT from IAEA LiveChart API"
    )
    parser.add_argument("--output-dir", default="../data/",
                        help="Directory for output JSON files")
    parser.add_argument("--naa-only", action="store_true",
                        help="Filter to NAA-relevant nuclides only")
    parser.add_argument("--test-chain", type=str, default=None,
                        help="After building, print decay chain for this isotope")
    args = parser.parse_args()

    logger.info("Fetching ground-state data from IAEA LiveChart API...")
    logger.info("(This may take 30-60 seconds for ~3400 nuclides)")
    gs = fetch_ground_states()

    logger.info("Building decay chain LUT...")
    lut = build_decay_chain_lut(gs, naa_only=args.naa_only)

    path = save_lut(lut, args.output_dir)

    if args.test_chain:
        print()
        print_decay_chain(lut, args.test_chain)


if __name__ == "__main__":
    main()
