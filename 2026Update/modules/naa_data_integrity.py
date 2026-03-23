"""
naa_data_integrity.py — Data dependency audit and auto-generation router
=========================================================================

Checks all JSON/LUT files the V20 pipeline depends on, categorises each as:

  GENERATABLE   — can be rebuilt by running a generator script.
                  If missing and auto_generate=True, triggers generation.
  SHIPPED       — lab-specific or curated data that must ship with the
                  package.  If missing, emits a WARNING (cannot regenerate).
  AUTO_CREATED  — created automatically on first pipeline run (caches,
                  registries).  Informational only.
  DEPRECATED    — still on disk but no longer consumed by V19 code.

Usage
-----
    from naa_data_integrity import check_data_integrity

    report = check_data_integrity()          # audit + auto-generate
    report = check_data_integrity(auto_generate=False)  # audit only

Called automatically at the top of ``run_full_pipeline()`` so the user
never hits a cryptic FileNotFoundError mid-solve.
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_MODULES_DIR = Path(__file__).resolve().parent


# =====================================================================
#  Categories
# =====================================================================

class FileCategory(Enum):
    GENERATABLE = "generatable"
    SHIPPED = "shipped"
    AUTO_CREATED = "auto_created"
    DEPRECATED = "deprecated"


# =====================================================================
#  Registry of known data files
# =====================================================================

@dataclass
class DataFile:
    """Descriptor for a single data dependency."""
    filename: str
    category: FileCategory
    description: str
    generator: Optional[str] = None        # module to import + function
    needs_network: bool = False
    critical: bool = False                  # pipeline will crash if missing
    superseded_by: Optional[str] = None    # for deprecated files


_KNOWN_FILES: List[DataFile] = [
    # ── GENERATABLE ──────────────────────────────────────────────
    DataFile(
        filename="decay_chain_lut.json",
        category=FileCategory.GENERATABLE,
        description="IAEA decay chain graph (~3400 nuclides). "
                    "Required by nuclear_data_unified.py for abundance, "
                    "background classification, and decay lookups.",
        generator="generate_decay_chain_lut",
        needs_network=True,
        critical=True,
    ),
    DataFile(
        filename="decay_chain_metadata.json",
        category=FileCategory.GENERATABLE,
        description="Provenance metadata for decay_chain_lut.json. "
                    "Generated alongside the main LUT.",
        generator="generate_decay_chain_lut",
        needs_network=True,
        critical=False,
    ),
    DataFile(
        filename="concentration_ranges_lut.json",
        category=FileCategory.GENERATABLE,
        description="Literature concentration ranges per matrix type, "
                    "built from embedded CRM data (IAEA-407, DORM-4, etc.). "
                    "Used by naa_concentration_audit.py.",
        generator="generate_matrix_luts",
        needs_network=False,
        critical=True,
    ),
    DataFile(
        filename="matrix_priors_lut.json",
        category=FileCategory.GENERATABLE,
        description="S_matrix prior probabilities per matrix type. "
                    "Used by naa_matrix_priors.py — pipeline CRASHES "
                    "with FileNotFoundError if missing.",
        generator="generate_matrix_luts",
        needs_network=False,
        critical=True,
    ),
    DataFile(
        filename="matrix_lut_metadata.json",
        category=FileCategory.GENERATABLE,
        description="Provenance metadata for matrix LUTs. "
                    "Generated alongside concentration/prior LUTs.",
        generator="generate_matrix_luts",
        needs_network=False,
        critical=False,
    ),

    # ── SHIPPED (must be distributed, cannot regenerate) ─────────
    DataFile(
        filename="2019_NAA_eff_calibration_parameters.json",
        category=FileCategory.SHIPPED,
        description="Detector efficiency calibration (polynomial coefficients, "
                    "covariance matrix). Lab-specific — measured at UC Davis TRIGA. "
                    "Cannot be regenerated from code.",
        critical=True,
    ),
    DataFile(
        filename="sample_metadata.json",
        category=FileCategory.SHIPPED,
        description="Curated sample metadata (species, mass, irradiation params). "
                    "Can be rebuilt via naa_metadata_discovery but requires "
                    "original spectra files + user input.",
        critical=False,
    ),

    # ── AUTO-CREATED (generated on first pipeline run) ───────────
    DataFile(
        filename="gamma_db_nndc.csv.gz",
        category=FileCategory.SHIPPED,
        description="NNDC gamma emission database (portable, gzipped CSV). "
                    "Pickle cache auto-generated on first load.",
        needs_network=False,
        critical=True,
    ),
    DataFile(
        filename="xsec_lut.csv",
        category=FileCategory.AUTO_CREATED,
        description="Thermal neutron cross-section LUT scraped from JAEA. "
                    "Auto-built on first run (takes a few minutes).",
        needs_network=True,
        critical=False,
    ),
    DataFile(
        filename="run_registry.jsonl",
        category=FileCategory.AUTO_CREATED,
        description="Append-only log of pipeline runs for adaptive priors. "
                    "Created on first log_run() call.",
        critical=False,
    ),

    # ── DEPRECATED (superseded by decay_chain_lut.json) ──────────
    DataFile(
        filename="background_isotopes.json",
        category=FileCategory.DEPRECATED,
        description="List of 24 background isotope names.",
        superseded_by="decay_chain_lut.json (background=true flag)",
        critical=False,
    ),
    DataFile(
        filename="natural_abundance.json",
        category=FileCategory.DEPRECATED,
        description="~410 isotopic abundances.",
        superseded_by="decay_chain_lut.json (abundance field)",
        critical=False,
    ),
]


# =====================================================================
#  Result container
# =====================================================================

@dataclass
class IntegrityReport:
    """Result of a data integrity check."""
    data_dir: Path
    present: List[str] = field(default_factory=list)
    missing_generated: List[str] = field(default_factory=list)
    missing_shipped: List[str] = field(default_factory=list)
    deprecated_present: List[str] = field(default_factory=list)
    auto_created_missing: List[str] = field(default_factory=list)
    generation_attempted: Dict[str, bool] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True if no critical files are missing after generation attempts."""
        critical_names = {f.filename for f in _KNOWN_FILES if f.critical}
        still_missing = set(self.missing_generated) | set(self.missing_shipped)
        return not (still_missing & critical_names)

    def summary(self) -> str:
        lines = []
        lines.append("=" * 62)
        lines.append("  NAA Data Integrity Report")
        lines.append("=" * 62)
        lines.append(f"  Data directory: {self.data_dir}")
        lines.append("")

        if self.present:
            lines.append(f"  PRESENT ({len(self.present)} files):")
            for f in self.present:
                lines.append(f"    [OK]  {f}")
            lines.append("")

        if self.missing_shipped:
            lines.append(f"  MISSING SHIPPED LUTs ({len(self.missing_shipped)}):")
            for f in self.missing_shipped:
                desc = _get_desc(f)
                lines.append(f"    [!!]  {f}")
                lines.append(f"          {desc}")
            lines.append("")
            lines.append("  WARNING: Shipped LUTs cannot be auto-generated.")
            lines.append("  These must be provided manually or restored from backup.")
            lines.append("")

        if self.generation_attempted:
            lines.append("  GENERATION RESULTS:")
            for f, ok in self.generation_attempted.items():
                tag = "OK" if ok else "FAIL"
                lines.append(f"    [{tag}]  {f}")
            lines.append("")

        if self.missing_generated:
            lines.append(f"  STILL MISSING after generation ({len(self.missing_generated)}):")
            for f in self.missing_generated:
                lines.append(f"    [!!]  {f}")
            lines.append("")

        if self.auto_created_missing:
            lines.append(f"  AUTO-CREATED (will appear on first run):")
            for f in self.auto_created_missing:
                lines.append(f"    [--]  {f}")
            lines.append("")

        if self.deprecated_present:
            lines.append(f"  DEPRECATED (still on disk, not used by V20):")
            for f in self.deprecated_present:
                sup = _get_superseded(f)
                lines.append(f"    [~~]  {f}  ->  {sup}")
            lines.append("")

        if self.errors:
            lines.append("  ERRORS:")
            for e in self.errors:
                lines.append(f"    {e}")
            lines.append("")

        status = "PASS" if self.ok else "FAIL"
        lines.append(f"  Overall: {status}")
        lines.append("=" * 62)
        return "\n".join(lines)


def _get_desc(filename: str) -> str:
    for f in _KNOWN_FILES:
        if f.filename == filename:
            return f.description
    return ""


def _get_superseded(filename: str) -> str:
    for f in _KNOWN_FILES:
        if f.filename == filename and f.superseded_by:
            return f.superseded_by
    return "(unknown)"


# =====================================================================
#  Generators — route to the right build function
# =====================================================================

def _generate_decay_chain(data_dir: Path) -> bool:
    """Generate decay_chain_lut.json + metadata from IAEA API."""
    try:
        # Add modules dir to path so we can import the generator
        if str(_MODULES_DIR) not in sys.path:
            sys.path.insert(0, str(_MODULES_DIR))

        from generate_decay_chain_lut import (
            fetch_ground_states,
            build_decay_chain_lut,
            save_lut,
        )

        logger.info("Fetching ground states from IAEA API (30-60 sec)...")
        print("  [integrity] Fetching decay data from IAEA API... "
              "(this takes 30-60 seconds on first run)")
        gs = fetch_ground_states()
        if not gs:
            logger.error("IAEA API returned no data.")
            return False

        logger.info(f"Building decay chain LUT from {len(gs)} records...")
        lut = build_decay_chain_lut(gs, naa_only=False)

        logger.info(f"Saving {len(lut)} nuclides to {data_dir}/...")
        save_lut(lut, output_dir=str(data_dir))

        print(f"  [integrity] Generated decay_chain_lut.json "
              f"({len(lut)} nuclides)")
        return True
    except Exception as exc:
        logger.error(f"Decay chain generation failed: {exc}")
        return False


def _generate_matrix_luts(data_dir: Path) -> bool:
    """Generate concentration_ranges_lut.json + matrix_priors_lut.json."""
    try:
        if str(_MODULES_DIR) not in sys.path:
            sys.path.insert(0, str(_MODULES_DIR))

        from generate_matrix_luts import save_luts

        logger.info("Generating matrix LUTs from embedded CRM data...")
        print("  [integrity] Generating matrix LUTs from CRM data...")
        save_luts(output_dir=str(data_dir))

        print("  [integrity] Generated concentration_ranges_lut.json "
              "+ matrix_priors_lut.json")
        return True
    except Exception as exc:
        logger.error(f"Matrix LUT generation failed: {exc}")
        return False


# Map generator module name → function
_GENERATORS = {
    "generate_decay_chain_lut": _generate_decay_chain,
    "generate_matrix_luts": _generate_matrix_luts,
}


# =====================================================================
#  Main audit function
# =====================================================================

def check_data_integrity(
    data_dir: Optional[Path] = None,
    auto_generate: bool = True,
    verbose: bool = True,
) -> IntegrityReport:
    """
    Audit all data dependencies and optionally auto-generate missing files.

    Parameters
    ----------
    data_dir : Path, optional
        Data directory to check. Defaults to ``<project>/data/``.
    auto_generate : bool
        If True, attempt to regenerate missing GENERATABLE files.
    verbose : bool
        If True, print the summary report to stdout.

    Returns
    -------
    IntegrityReport
        Structured result with present/missing/generated file lists.
    """
    if data_dir is None:
        data_dir = _DATA_DIR
    data_dir = Path(data_dir)

    report = IntegrityReport(data_dir=data_dir)

    # ── Phase 1: inventory ───────────────────────────────────────
    generators_needed = set()

    for df in _KNOWN_FILES:
        path = data_dir / df.filename
        exists = path.exists()

        if df.category == FileCategory.DEPRECATED:
            if exists:
                report.deprecated_present.append(df.filename)
            continue

        if df.category == FileCategory.AUTO_CREATED:
            if exists:
                report.present.append(df.filename)
            else:
                report.auto_created_missing.append(df.filename)
            continue

        if exists:
            report.present.append(df.filename)
        elif df.category == FileCategory.GENERATABLE:
            if df.generator:
                generators_needed.add(df.generator)
            report.missing_generated.append(df.filename)
        elif df.category == FileCategory.SHIPPED:
            report.missing_shipped.append(df.filename)

    # ── Phase 2: auto-generate ───────────────────────────────────
    if auto_generate and generators_needed:
        for gen_name in sorted(generators_needed):
            gen_fn = _GENERATORS.get(gen_name)
            if gen_fn is None:
                report.errors.append(
                    f"No generator function registered for '{gen_name}'"
                )
                continue
            try:
                ok = gen_fn(data_dir)
            except Exception as exc:
                ok = False
                report.errors.append(f"{gen_name}: {exc}")

            # Record which files this generator was responsible for
            for df in _KNOWN_FILES:
                if df.generator == gen_name and df.filename in report.missing_generated:
                    report.generation_attempted[df.filename] = ok

        # ── Phase 3: re-check after generation ───────────────────
        still_missing = []
        for fn in list(report.missing_generated):
            if (data_dir / fn).exists():
                report.present.append(fn)
            else:
                still_missing.append(fn)
        report.missing_generated = still_missing

    # ── Phase 4: warn for missing shipped LUTs ───────────────────
    if report.missing_shipped:
        for fn in report.missing_shipped:
            desc = _get_desc(fn)
            warnings.warn(
                f"Dependent shipped LUT missing: {fn}\n  {desc}\n"
                f"  This file must be provided manually — it cannot be "
                f"auto-generated.",
                UserWarning,
                stacklevel=2,
            )

    # ── Report ───────────────────────────────────────────────────
    if verbose:
        print(report.summary())

    return report


# =====================================================================
#  CLI
# =====================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Audit NAA pipeline data dependencies"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Data directory (default: auto-detect from module location)"
    )
    parser.add_argument(
        "--no-generate", action="store_true",
        help="Audit only — do not auto-generate missing files"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress summary output"
    )
    args = parser.parse_args()

    dd = Path(args.data_dir) if args.data_dir else None
    report = check_data_integrity(
        data_dir=dd,
        auto_generate=not args.no_generate,
        verbose=not args.quiet,
    )

    sys.exit(0 if report.ok else 1)
