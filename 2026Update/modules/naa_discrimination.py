"""
Evidence discrimination analysis (v0.9.8).

Post-solver analysis that classifies isotope hypotheses based on the
QUALITY of evidence (does the data discriminate?), not just the
QUANTITY (is the blended score high?).

Three evidence classes:
  SUPPORTED   — data discriminates in favor of this isotope
  AMBIGUOUS   — data is consistent but not discriminatory
  UNSUPPORTED — data does not support this isotope

Key metrics:
  - Peak exclusivity: fraction of counts from uncontested peaks
  - Competition groups: isotopes sharing the same peaks
  - Pathway certainty: (n,γ) thermal > (n,p) fast
  - BG overlap: peaks that are both background AND activation candidates

Output:
  format_discrimination_table() — three-section HTML output (Workstream 0)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Known BG gamma lines that could also be activation products ──
BG_ACTIVATION_OVERLAPS = {
    # energy_keV: (bg_source, activation_product, second_line_keV, second_line_BR)
    1460.82: ("K-40", "K-42", 312.6, 0.0032),
    661.66:  ("Cs-137", None, None, None),      # Cs-137 is BG only in most contexts
    511.00:  ("Annihilation", None, None, None),  # ubiquitous, not discriminatory
    1368.63: ("cosmogenic/BG", "Na-24", 2754.03, 0.9986),
}

# Pathway certainty mapping — matches both raw strings and enum representations
PATHWAY_CERTAINTY = {
    "activated_ng": "HIGH",
    "activated_np": "LOW",
    "metastable":   "MEDIUM",
    "background":   "LOW",
    "decay_chain":  "MEDIUM",
    "escape":       "LOW",
    "summing":      "LOW",
    "unknown":      "UNCERTAIN",
    # Enum string representations (HypothesisClass.__str__)
    "HypothesisClass.ACTIVATED_NG": "HIGH",
    "HypothesisClass.ACTIVATED_NP": "LOW",
    "HypothesisClass.METASTABLE":   "MEDIUM",
    "HypothesisClass.BACKGROUND":   "LOW",
    "HypothesisClass.DECAY_CHAIN":  "MEDIUM",
    "HypothesisClass.ESCAPE":       "LOW",
    "HypothesisClass.SUMMING":      "LOW",
    "HypothesisClass.UNKNOWN":      "UNCERTAIN",
    # ParentType column values
    "n,gamma": "HIGH",
    "n,p":     "LOW",
}


@dataclass
class PeakOwnership:
    """Ownership breakdown for a single peak."""
    energy_keV: float
    spectrum: str
    total_counts: float
    owners: Dict[str, float]     # {isotope: fraction}
    dominant: str                 # isotope with highest fraction
    dominant_frac: float
    is_bg_overlap: bool          # peak near a known BG line
    bg_source: Optional[str]     # which BG line, if any
    n_competitors: int


@dataclass
class HypothesisEvidence:
    """Evidence summary for one hypothesis (isotope × spectrum)."""
    isotope: str
    spectrum: str
    row_id: int
    confidence: float
    hypothesis_class: str        # activated_ng, activated_np, metastable, etc.

    # Exclusivity
    exclusivity: float           # 0-1: fraction of counts from exclusive peaks
    n_exclusive_peaks: int       # peaks where this isotope owns >50%
    n_shared_peaks: int          # peaks shared with competitors
    total_assigned: float        # total counts assigned

    # Competition
    competitors: List[str]       # other isotopes sharing peaks
    n_competitors: int

    # Pathway
    pathway_certainty: str       # HIGH / MEDIUM / LOW / UNCERTAIN

    # BG overlap
    has_bg_overlap: bool         # any peak is a known BG line
    bg_overlap_lines: List[str]  # which BG lines

    # Cross-spectrum
    n_spectra_detected: int      # how many spectra have this isotope active

    # Classification (filled by classify_evidence)
    evidence_class: str = ""     # SUPPORTED / AMBIGUOUS / UNSUPPORTED
    evidence_reason: str = ""


def compute_peak_ownership(edges_df: pd.DataFrame) -> List[PeakOwnership]:
    """
    Compute per-peak ownership fractions from the converged edge table.

    For each peak (identified by energy × spectrum), computes what fraction
    of counts each hypothesis owns.
    """
    if edges_df is None or edges_df.empty:
        return []

    # Identify peak columns
    e_col = "PeakEnergy" if "PeakEnergy" in edges_df.columns else "DetE"
    s_col = "Spectrum" if "Spectrum" in edges_df.columns else None
    c_col = "c_assigned" if "c_assigned" in edges_df.columns else None
    i_col = "Isotope" if "Isotope" in edges_df.columns else None
    pc_col = "PeakCounts" if "PeakCounts" in edges_df.columns else None

    if c_col is None or i_col is None or e_col is None:
        return []

    # Handle missing spectrum column
    if s_col is None or s_col not in edges_df.columns:
        edges_df = edges_df.copy()
        edges_df["Spectrum"] = "unknown"
        s_col = "Spectrum"

    results = []

    # Group by peak (energy × spectrum)
    # Round energy to 0.5 keV bins to group edges at the same peak
    df = edges_df.copy()
    df["_peak_key"] = (df[e_col] * 2).round() / 2  # 0.5 keV bins

    for (peak_e, spec), grp in df.groupby(["_peak_key", s_col]):
        total = float(grp[pc_col].iloc[0]) if pc_col else float(grp[c_col].sum())
        if total <= 0:
            continue

        # Ownership by isotope
        owners = {}
        for iso, iso_grp in grp.groupby(i_col):
            assigned = float(iso_grp[c_col].sum())
            if assigned > 0:
                owners[str(iso)] = assigned / total if total > 0 else 0

        if not owners:
            continue

        dominant = max(owners, key=owners.get)
        dominant_frac = owners[dominant]

        # Check BG overlap
        is_bg = False
        bg_src = None
        for bg_e, (src, _, _, _) in BG_ACTIVATION_OVERLAPS.items():
            if abs(float(peak_e) - bg_e) < 3.0:  # within 3 keV
                is_bg = True
                bg_src = src
                break

        results.append(PeakOwnership(
            energy_keV=float(peak_e),
            spectrum=str(spec),
            total_counts=total,
            owners=owners,
            dominant=dominant,
            dominant_frac=dominant_frac,
            is_bg_overlap=is_bg,
            bg_source=bg_src,
            n_competitors=len(owners),
        ))

    return results


def compute_hypothesis_evidence(
    scored_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    peak_ownership: List[PeakOwnership],
) -> List[HypothesisEvidence]:
    """
    Compute evidence metrics for each hypothesis in scored_df.
    """
    if scored_df is None or scored_df.empty:
        return []

    # Build ownership lookup: (peak_e_bin, spectrum) -> PeakOwnership
    ownership_lookup = {}
    for po in peak_ownership:
        key = (round(po.energy_keV * 2) / 2, po.spectrum)
        ownership_lookup[key] = po

    # Count spectra per isotope
    iso_spectrum_counts = {}
    if "Isotope" in scored_df.columns and "Spectrum" in scored_df.columns:
        for iso, grp in scored_df.groupby("Isotope"):
            iso_spectrum_counts[str(iso)] = grp["Spectrum"].nunique()

    results = []

    # Edge data per hypothesis
    e_col = "PeakEnergy" if "PeakEnergy" in edges_df.columns else "DetE"
    c_col = "c_assigned" if "c_assigned" in edges_df.columns else None
    rid_col = "RowID" if "RowID" in edges_df.columns else None

    for _, row in scored_df.iterrows():
        iso = str(row.get("Isotope", ""))
        spec = str(row.get("Spectrum", ""))
        rid = row.get("RowID", -1)
        conf = float(row.get("Confidence", 0))
        hyp_class = str(row.get("HypothesisClass",
                        row.get("ParentType", "unknown")))

        # Get edges for this hypothesis
        if rid_col and c_col:
            mask = edges_df[rid_col] == rid
            hyp_edges = edges_df[mask]
        else:
            hyp_edges = pd.DataFrame()

        # Compute exclusivity
        exclusive_counts = 0.0
        shared_counts = 0.0
        n_exclusive = 0
        n_shared = 0
        competitors = set()
        bg_overlaps = []

        if not hyp_edges.empty and c_col:
            for _, edge in hyp_edges.iterrows():
                peak_e = float(edge[e_col])
                assigned = float(edge[c_col])
                if assigned <= 0:
                    continue

                peak_key = (round(peak_e * 2) / 2, spec)
                po = ownership_lookup.get(peak_key)

                if po is None:
                    # No ownership data — treat as shared
                    shared_counts += assigned
                    n_shared += 1
                    continue

                # Is this isotope the dominant owner?
                if po.dominant == iso and po.dominant_frac > 0.5:
                    exclusive_counts += assigned
                    n_exclusive += 1
                else:
                    shared_counts += assigned
                    n_shared += 1

                # Track competitors — only if they own a significant fraction
                # of this peak (>10%). Trivial overlap (1% ownership) is not
                # real competition — the dominant isotope clearly wins.
                # v1.0: this prevents one giant ambiguous set from forming
                # when 100+ isotopes each claim <1% of shared peaks.
                for comp_iso, comp_frac in po.owners.items():
                    if comp_iso != iso and comp_iso != "__BG__" and comp_frac > 0.10:
                        competitors.add(comp_iso)

                # Track BG overlaps
                if po.is_bg_overlap:
                    bg_overlaps.append(po.bg_source)

        total_assigned = exclusive_counts + shared_counts
        exclusivity = exclusive_counts / total_assigned if total_assigned > 0 else 0.0

        pathway_cert = PATHWAY_CERTAINTY.get(hyp_class, "UNCERTAIN")

        results.append(HypothesisEvidence(
            isotope=iso,
            spectrum=spec,
            row_id=int(rid),
            confidence=conf,
            hypothesis_class=hyp_class,
            exclusivity=exclusivity,
            n_exclusive_peaks=n_exclusive,
            n_shared_peaks=n_shared,
            total_assigned=total_assigned,
            competitors=sorted(competitors),
            n_competitors=len(competitors),
            pathway_certainty=pathway_cert,
            has_bg_overlap=bool(bg_overlaps),
            bg_overlap_lines=bg_overlaps,
            n_spectra_detected=iso_spectrum_counts.get(iso, 1),
        ))

    return results


def build_ambiguous_sets(
    evidence_list: List[HypothesisEvidence],
    peak_ownership: List["PeakOwnership"],
    min_confidence: float = 0.10,
    min_shared_fraction: float = 0.15,
) -> List[Set[str]]:
    """
    Group isotopes that compete for the same peaks into ambiguous sets.

    v1.0: Only connects isotopes that DIRECTLY share a peak where BOTH
    own > min_shared_fraction. This prevents transitive chaining
    ("A shares peak 1 with B, B shares peak 2 with C" → {A,B,C})
    from creating one giant ambiguous set.

    The key insight: two isotopes are in genuine competition only if
    they both have significant ownership of the SAME peak. Sharing
    through a third party is not direct competition.
    """
    # Build direct competition edges from peak ownership data
    # For each peak, find pairs of isotopes that BOTH own >min_shared_fraction
    direct_edges: Set[tuple] = set()
    active_isos = {ev.isotope for ev in evidence_list if ev.confidence >= min_confidence}

    for po in peak_ownership:
        # Get significant owners at this peak (excluding BG)
        sig_owners = [
            (iso, frac) for iso, frac in po.owners.items()
            if iso != "__BG__" and frac >= min_shared_fraction and iso in active_isos
        ]
        # Create edges between all pairs of significant owners
        for i in range(len(sig_owners)):
            for j in range(i + 1, len(sig_owners)):
                a, b = sig_owners[i][0], sig_owners[j][0]
                edge = (min(a, b), max(a, b))
                direct_edges.add(edge)

    if not direct_edges:
        return []

    # Union-find on direct edges only
    all_isos = set()
    for a, b in direct_edges:
        all_isos.add(a)
        all_isos.add(b)

    parent = {iso: iso for iso in all_isos}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in direct_edges:
        union(a, b)

    # Collect components
    components: Dict[str, Set[str]] = {}
    for iso in all_isos:
        root = find(iso)
        if root not in components:
            components[root] = set()
        components[root].add(iso)

    # Return only sets with >1 member
    return [s for s in components.values() if len(s) > 1]


def classify_evidence(
    evidence_list: List[HypothesisEvidence],
    ambiguous_sets: List[Set[str]],
    exclusivity_threshold: float = 0.25,
    confidence_floor: float = 0.10,
    br_match_floor: float = 0.30,
) -> List[HypothesisEvidence]:
    """
    Classify each hypothesis as SUPPORTED / AMBIGUOUS / UNSUPPORTED.

    Modifies evidence_list in place (sets evidence_class and evidence_reason).
    """
    # Build lookup: isotope -> which ambiguous set(s)
    iso_to_set = {}
    for s in ambiguous_sets:
        for iso in s:
            if iso not in iso_to_set:
                iso_to_set[iso] = set()
            iso_to_set[iso] |= s

    for ev in evidence_list:
        reasons = []

        # ── UNSUPPORTED checks ──
        if ev.confidence < confidence_floor:
            ev.evidence_class = "UNSUPPORTED"
            ev.evidence_reason = f"confidence {ev.confidence:.3f} < {confidence_floor}"
            continue

        if ev.total_assigned <= 0:
            ev.evidence_class = "UNSUPPORTED"
            ev.evidence_reason = "zero counts assigned"
            continue

        # ── AMBIGUOUS checks ──
        is_ambiguous = False

        if ev.exclusivity < exclusivity_threshold:
            is_ambiguous = True
            reasons.append(f"low exclusivity ({ev.exclusivity:.2f} < {exclusivity_threshold})")

        if ev.pathway_certainty == "LOW":
            is_ambiguous = True
            # (n,p) isotopes get a specific reason: fast flux is uncertain
            if ev.hypothesis_class in ("activated_np", "n,p",
                                       "HypothesisClass.ACTIVATED_NP"):
                reasons.append(
                    "fast flux uncertain -- detection only, no concentration"
                )
            else:
                reasons.append(
                    f"low pathway certainty ({ev.hypothesis_class})"
                )

        if ev.pathway_certainty == "UNCERTAIN":
            is_ambiguous = True
            reasons.append("uncertain pathway")

        if ev.has_bg_overlap and ev.exclusivity < 0.5:
            is_ambiguous = True
            reasons.append(f"BG overlap ({', '.join(ev.bg_overlap_lines)})")

        if ev.isotope in iso_to_set:
            competitors_in_set = iso_to_set[ev.isotope] - {ev.isotope}
            if competitors_in_set:
                is_ambiguous = True
                reasons.append(f"peak competition with {sorted(competitors_in_set)}")

        if is_ambiguous:
            ev.evidence_class = "AMBIGUOUS"
            ev.evidence_reason = "; ".join(reasons)
            continue

        # ── SUPPORTED ──
        ev.evidence_class = "SUPPORTED"
        support_reasons = []
        if ev.exclusivity >= exclusivity_threshold:
            support_reasons.append(f"exclusivity={ev.exclusivity:.2f}")
        if ev.n_exclusive_peaks >= 1:
            support_reasons.append(f"{ev.n_exclusive_peaks} exclusive peak(s)")
        if ev.pathway_certainty == "HIGH":
            support_reasons.append("(n,γ) thermal pathway")
        if ev.n_spectra_detected >= 2:
            support_reasons.append(f"detected in {ev.n_spectra_detected} spectra")
        ev.evidence_reason = "; ".join(support_reasons) if support_reasons else "passes all gates"

    return evidence_list


def discrimination_summary(
    evidence_list: List[HypothesisEvidence],
    ambiguous_sets: List[Set[str]],
    verbose: bool = True,
) -> Dict:
    """
    Print and return a summary of the discrimination analysis.
    """
    supported = [e for e in evidence_list if e.evidence_class == "SUPPORTED"]
    ambiguous = [e for e in evidence_list if e.evidence_class == "AMBIGUOUS"]
    unsupported = [e for e in evidence_list if e.evidence_class == "UNSUPPORTED"]

    # Identify (n,p) isotopes — concentration not quantifiable
    np_isotopes = sorted(set(
        e.isotope for e in evidence_list
        if e.hypothesis_class in ("activated_np", "n,p",
                                   "HypothesisClass.ACTIVATED_NP")
        and e.evidence_class != "UNSUPPORTED"
    ))

    summary = {
        "n_supported": len(supported),
        "n_ambiguous": len(ambiguous),
        "n_unsupported": len(unsupported),
        "n_ambiguous_sets": len(ambiguous_sets),
        "supported_isotopes": sorted(set(e.isotope for e in supported)),
        "ambiguous_isotopes": sorted(set(e.isotope for e in ambiguous)),
        "unsupported_isotopes": sorted(set(e.isotope for e in unsupported)),
        "ambiguous_sets": [sorted(s) for s in ambiguous_sets],
        "np_isotopes": np_isotopes,
    }

    if verbose:
        print("\n" + "=" * 70)
        print("  EVIDENCE DISCRIMINATION ANALYSIS")
        print("=" * 70)

        if supported:
            print(f"\n  SUPPORTED ({len(supported)} hypothesis rows, "
                  f"{len(summary['supported_isotopes'])} isotopes):")
            for e in sorted(supported, key=lambda x: -x.confidence):
                print(f"    {e.isotope:10s} [{e.spectrum:8s}] conf={e.confidence:.3f}  "
                      f"excl={e.exclusivity:.2f}  "
                      f"peaks={e.n_exclusive_peaks}excl/{e.n_shared_peaks}shared  "
                      f"pathway={e.pathway_certainty}")
                print(f"      {e.evidence_reason}")

        if ambiguous:
            print(f"\n  AMBIGUOUS ({len(ambiguous)} hypothesis rows, "
                  f"{len(summary['ambiguous_isotopes'])} isotopes):")
            for e in sorted(ambiguous, key=lambda x: -x.confidence):
                print(f"    {e.isotope:10s} [{e.spectrum:8s}] conf={e.confidence:.3f}  "
                      f"excl={e.exclusivity:.2f}  "
                      f"competitors={e.competitors[:3]}")
                print(f"      {e.evidence_reason}")

        if ambiguous_sets:
            print(f"\n  AMBIGUOUS SETS ({len(ambiguous_sets)}):")
            for i, s in enumerate(ambiguous_sets, 1):
                print(f"    Set {i}: {sorted(s)}")

        if np_isotopes:
            print(f"\n  (n,p) ISOTOPES ({len(np_isotopes)}):")
            print("    Concentration not quantifiable -- fast neutron flux uncertain")
            for iso in np_isotopes:
                print(f"    {iso}")

        if unsupported:
            print(f"\n  UNSUPPORTED ({len(unsupported)} hypothesis rows, "
                  f"{len(summary['unsupported_isotopes'])} isotopes):")
            # Just list isotopes, not full details
            for iso in sorted(summary['unsupported_isotopes']):
                reasons = [e.evidence_reason for e in unsupported if e.isotope == iso]
                print(f"    {iso:10s}: {reasons[0]}")

        print("=" * 70)

    return summary


def compute_timing_exclusion(
    scored_df: pd.DataFrame,
    config: Optional["NAAConfig"] = None,
    spectra_dict: Optional[Dict] = None,
    max_halflives: float = 10.0,
) -> pd.DataFrame:
    """
    Add a ``timing_excluded`` column to scored_df.

    For each (isotope, spectrum) pair, computes the number of half-lives
    elapsed between irradiation midpoint and measurement midpoint.
    Rows exceeding ``max_halflives`` are flagged True.

    This lets downstream consumers (discrimination, quantification) know
    which spectra should be ignored for a given isotope without
    re-computing the timing gate.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Must have Isotope, Spectrum, HalfLife columns.
    config : NAAConfig, optional
        Provides irr_start, irr_stop.
    spectra_dict : dict, optional
        {spec_label: SpectrumObject} with .start_time for midpoint.
    max_halflives : float
        Threshold above which the spectrum is excluded (default 10.0).

    Returns
    -------
    pd.DataFrame
        Copy of scored_df with ``timing_excluded`` and ``n_halflives``
        columns added.
    """
    df = scored_df.copy()
    df["timing_excluded"] = False
    df["n_halflives"] = np.nan

    if config is None or spectra_dict is None:
        return df

    # Parse irradiation times
    irr_start_str = getattr(config, "irr_start", None)
    irr_stop_str = getattr(config, "irr_stop", None)
    if not irr_start_str or not irr_stop_str:
        return df

    try:
        from naa_utils import parse_time
        irr_start = parse_time(irr_start_str)
        irr_stop = parse_time(irr_stop_str)
        irr_mid = irr_start + (irr_stop - irr_start) / 2
    except Exception:
        return df

    # Build measurement midpoints
    meas_mids = {}
    for label, spec_obj in spectra_dict.items():
        st = getattr(spec_obj, "start_time", None)
        lt = getattr(spec_obj, "livetime", None)
        if st is not None:
            try:
                from datetime import timedelta
                from naa_utils import parse_time as _pt
                t_start = _pt(st) if isinstance(st, str) else st
                if t_start is not None:
                    lt_s = float(lt) if lt is not None else 0.0
                    meas_mids[label] = t_start + timedelta(seconds=lt_s / 2)
            except Exception:
                pass

    if not meas_mids:
        return df

    if "HalfLife" not in df.columns or "Spectrum" not in df.columns:
        return df

    for idx, row in df.iterrows():
        hl = float(row.get("HalfLife", 0))
        spec = str(row.get("Spectrum", ""))
        if hl <= 0 or not np.isfinite(hl) or spec not in meas_mids:
            continue
        t_decay = (meas_mids[spec] - irr_mid).total_seconds()
        n_hl = t_decay / hl
        df.at[idx, "n_halflives"] = round(n_hl, 2)
        if n_hl > max_halflives:
            df.at[idx, "timing_excluded"] = True

    n_excluded = int(df["timing_excluded"].sum())
    if n_excluded > 0:
        logger.info(f"  Timing exclusion: {n_excluded} (isotope, spectrum) "
                     f"pairs flagged (>{max_halflives:.0f} half-lives)")

    return df


def run_discrimination_analysis(
    scored_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    verbose: bool = True,
    config: Optional["NAAConfig"] = None,
    spectra_dict: Optional[Dict] = None,
    max_halflives: float = 10.0,
) -> Tuple[List[HypothesisEvidence], List[Set[str]], Dict]:
    """
    Full discrimination analysis pipeline.

    Call this after EM convergence + tiered classification.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Final scored hypotheses.
    edges_df : pd.DataFrame
        EM edge table with c_assigned.
    verbose : bool
        Print summary.
    config : NAAConfig, optional
        For timing exclusion gate (irr_start, irr_stop).
    spectra_dict : dict, optional
        For timing exclusion gate (measurement midpoints).
    max_halflives : float
        Timing exclusion threshold (default 10.0).

    Returns
    -------
    evidence_list : list of HypothesisEvidence
    ambiguous_sets : list of set
    summary : dict
    """
    # Phase A: peak ownership
    peak_own = compute_peak_ownership(edges_df)

    # Phase A+: hypothesis evidence
    evidence = compute_hypothesis_evidence(scored_df, edges_df, peak_own)

    # Phase B: competition groups (uses peak ownership for direct competition)
    amb_sets = build_ambiguous_sets(evidence, peak_own)

    # Phase C: classify
    evidence = classify_evidence(evidence, amb_sets)

    # Phase D: timing exclusion annotation
    scored_with_timing = compute_timing_exclusion(
        scored_df, config=config, spectra_dict=spectra_dict,
        max_halflives=max_halflives,
    )
    n_timing_excluded = int(scored_with_timing["timing_excluded"].sum())
    if verbose and n_timing_excluded > 0:
        excl_pairs = scored_with_timing[scored_with_timing["timing_excluded"]]
        print(f"\n  TIMING EXCLUDED ({n_timing_excluded} hypothesis rows):")
        for _, row in excl_pairs.iterrows():
            print(f"    {row.get('Isotope','?'):10s} [{row.get('Spectrum','?'):8s}] "
                  f"n_hl={row.get('n_halflives', '?')}")

    # Summary
    summary = discrimination_summary(evidence, amb_sets, verbose=verbose)
    summary["timing_excluded_count"] = n_timing_excluded

    return evidence, amb_sets, summary


# ═════════════════════════════════════════════════════════════════
#  THREE-SECTION OUTPUT (Workstream 0 — Output Canonization)
# ═════════════════════════════════════════════════════════════════

# Why three sections?
# -------------------
# The old pipeline dumped a flat table sorted by confidence. This forced
# the analyst to mentally triage 60+ rows: "is this real?".  The three-
# section layout makes the answer immediate:
#   SUPPORTED   → report it
#   AMBIGUOUS   → investigate further (here's what competes)
#   UNSUPPORTED → ignore (collapsed by default)
#
# Each section uses different columns because different information
# matters at each confidence level:
#   SUPPORTED needs: concentration, uncertainty, literature comparison
#   AMBIGUOUS needs: who competes, which peaks are shared, pathway type
#   UNSUPPORTED needs: just a count + expandable list

# Pathway display labels — map internal codes to human-readable strings
_PATHWAY_DISPLAY = {
    "activated_ng": "(n,\u03b3) thermal",
    "activated_np": "(n,p) fast",
    "metastable":   "metastable",
    "background":   "background",
    "decay_chain":  "decay chain",
    "escape":       "escape",
    "summing":      "summing",
    "unknown":      "unknown",
    "n,gamma":      "(n,\u03b3) thermal",
    "n,p":          "(n,p) fast",
    "HypothesisClass.ACTIVATED_NG": "(n,\u03b3) thermal",
    "HypothesisClass.ACTIVATED_NP": "(n,p) fast",
    "HypothesisClass.METASTABLE":   "metastable",
    "HypothesisClass.BACKGROUND":   "background",
    "HypothesisClass.DECAY_CHAIN":  "decay chain",
    "HypothesisClass.ESCAPE":       "escape",
    "HypothesisClass.SUMMING":      "summing",
    "HypothesisClass.UNKNOWN":      "unknown",
}


def _fmt_ppm_safe(val: float) -> str:
    """Concentration formatter with graceful fallback.

    Tries to import fmt_ppm from naa_plotting (auto-scaling formatter).
    Falls back to a simple implementation if the import fails, so that
    this module stays importable even without the full plotting stack.
    """
    if not np.isfinite(val):
        return "\u2014"  # em-dash
    try:
        from naa_plotting import fmt_ppm
        return fmt_ppm(val)
    except ImportError:
        abs_val = abs(val)
        if abs_val >= 1:
            return f"{val:.0f}"
        elif abs_val >= 0.01:
            return f"{val:.2f}"
        elif abs_val >= 0.001:
            return f"{val:.3f}"
        else:
            return f"{val:.1e}"


def _load_lut_safe(matrix: str) -> dict:
    """Load literature concentration LUT with graceful fallback.

    Uses naa_plotting.load_concentration_lut() if available, otherwise
    tries to load the JSON directly.
    """
    try:
        from naa_plotting import load_concentration_lut
        return load_concentration_lut(matrix)
    except ImportError:
        from pathlib import Path
        import json
        lut_path = Path(__file__).parent.parent / "data" / "concentration_ranges_lut.json"
        if lut_path.exists():
            with open(lut_path) as f:
                data = json.load(f)
            return data.get(matrix, {})
        return {}


def _parse_element(isotope: str) -> str:
    """Extract element symbol from isotope name (e.g. 'Na-24' -> 'Na')."""
    try:
        from naa_utils import parse_isotope
        elt, _, _ = parse_isotope(isotope)
        return elt or isotope
    except ImportError:
        import re as _re
        m = _re.match(r"([A-Za-z]+)", isotope.replace("-", ""))
        return m.group(1).capitalize() if m else isotope


def _get_concentration_str(element: str, agg_df, concentration_df) -> str:
    """Build a formatted concentration +/- uncertainty string.

    Mirrors the logic in naa_plotting.format_results_table() but
    returns just the string, not a table row.
    """
    # Prefer aggregated concentrations (cross-spectrum best estimate)
    if agg_df is not None and not agg_df.empty and "Element" in agg_df.columns:
        match = agg_df[agg_df["Element"] == element]
        if len(match) > 0:
            row = match.iloc[0]
            c = float(row.get("AvgConcentration_ppm",
                              row.get("Concentration_ppm", np.nan)))
            u = float(row.get("AvgConcentrationUnc_ppm",
                              row.get("ConcentrationUnc_ppm", np.nan)))
            if np.isfinite(c) and c > 0:
                rel_unc = (u / c) if (np.isfinite(u) and u > 0) else 0.0
                if rel_unc > 1.0:
                    # Uncertainty exceeds value — flag but still show
                    return f"~{_fmt_ppm_safe(c)} (unc > value)"
                elif np.isfinite(u) and u > 0:
                    return f"{_fmt_ppm_safe(c)} \u00b1 {_fmt_ppm_safe(u)}"
                else:
                    return _fmt_ppm_safe(c)

    # Fall back to per-spectrum median
    if (concentration_df is not None and not concentration_df.empty
            and "Element" in concentration_df.columns):
        cdf_e = concentration_df[concentration_df["Element"] == element]
        if len(cdf_e) > 0 and "Concentration_ppm" in cdf_e.columns:
            c = float(cdf_e["Concentration_ppm"].median())
            if np.isfinite(c) and c > 0:
                return f"~{_fmt_ppm_safe(c)}"

    return "\u2014"  # em-dash for missing data


def _get_lit_range_str(element: str, lut: dict) -> str:
    """Format literature range string for an element."""
    if element not in lut:
        return "\u2014"
    lo = lut[element].get("low_ppm", np.nan)
    hi = lut[element].get("high_ppm", np.nan)
    if np.isfinite(lo) and np.isfinite(hi):
        return f"{_fmt_ppm_safe(lo)}\u2013{_fmt_ppm_safe(hi)}"
    return "\u2014"


def _evidence_summary_str(ev: HypothesisEvidence) -> str:
    """Build a concise evidence summary string for the SUPPORTED section.

    Format: "N exclusive peaks, M spectra, (n,gamma) thermal"
    This tells the analyst the three things that matter for a confirmed
    detection: how many uncontested peaks, cross-spectrum replication,
    and the reaction pathway.
    """
    parts = []
    if ev.n_exclusive_peaks > 0:
        parts.append(f"{ev.n_exclusive_peaks} exclusive peak"
                     + ("s" if ev.n_exclusive_peaks != 1 else ""))
    if ev.n_shared_peaks > 0:
        parts.append(f"{ev.n_shared_peaks} shared")
    parts.append(f"{ev.n_spectra_detected} spectr"
                 + ("a" if ev.n_spectra_detected != 1 else "um"))
    pathway_label = _PATHWAY_DISPLAY.get(ev.hypothesis_class,
                                          ev.hypothesis_class)
    parts.append(pathway_label)
    return ", ".join(parts)


def _shared_peaks_for_set(
    amb_set: Set[str],
    evidence_list: List[HypothesisEvidence],
    edges_df: pd.DataFrame,
) -> List[float]:
    """Find peak energies shared by members of an ambiguous set.

    Returns sorted list of energies (keV) where 2+ members of the set
    have edges — the contested peaks that create the ambiguity.
    """
    if edges_df is None or edges_df.empty:
        return []

    e_col = "PeakEnergy" if "PeakEnergy" in edges_df.columns else "DetE"
    i_col = "Isotope" if "Isotope" in edges_df.columns else None
    if i_col is None:
        return []

    # Get edges belonging to set members
    set_edges = edges_df[edges_df[i_col].isin(amb_set)].copy()
    if set_edges.empty:
        return []

    # Bin to 0.5 keV and find peaks claimed by 2+ isotopes
    set_edges["_peak_bin"] = (set_edges[e_col] * 2).round() / 2
    peak_iso_counts = set_edges.groupby("_peak_bin")[i_col].nunique()
    shared = peak_iso_counts[peak_iso_counts >= 2].index.tolist()
    return sorted(shared)


# ── Shared CSS for all three sections ──
# Semi-transparent backgrounds for light+dark theme compatibility
# (matches the convention in naa_plotting.format_results_table).
_CSS = """
<style>
.disc-table { border-collapse: collapse; width: 100%; font-size: 13px;
              font-family: 'Segoe UI', system-ui, sans-serif; margin-bottom: 1em; }
.disc-table th { background: rgba(100,100,100,0.15); padding: 6px 10px;
                 text-align: left; border-bottom: 2px solid rgba(100,100,100,0.3);
                 font-weight: 600; }
.disc-table td { padding: 5px 10px; border-bottom: 1px solid rgba(100,100,100,0.12); }
.disc-table tr:hover td { background: rgba(100,100,100,0.06); }
.disc-section-hdr { font-size: 15px; font-weight: 700; margin: 0.8em 0 0.3em 0; }
.disc-supported-hdr { color: #1b7a3d; }
.disc-ambiguous-hdr { color: #a0600a; }
.disc-unsupported-hdr { color: #7a1b1b; }
.disc-set-hdr { font-size: 13px; font-weight: 600; color: #6a5000;
                margin: 0.5em 0 0.2em 0; padding: 3px 8px;
                background: rgba(243,156,18,0.10); border-radius: 3px;
                display: inline-block; }
.disc-np-note { font-size: 11px; color: #888; font-style: italic; }
.disc-badge { display: inline-block; padding: 1px 6px; border-radius: 3px;
              font-size: 11px; font-weight: 600; }
.disc-badge-high { background: rgba(39,174,96,0.20); color: #1b7a3d; }
.disc-badge-medium { background: rgba(243,156,18,0.20); color: #a0600a; }
.disc-badge-low { background: rgba(231,76,60,0.20); color: #a03020; }
.disc-badge-uncertain { background: rgba(100,100,100,0.15); color: #666; }
.disc-unsup-list { font-size: 12px; color: #888; margin-top: 0.3em; }
</style>
"""

_CERTAINTY_BADGE = {
    "HIGH":      '<span class="disc-badge disc-badge-high">HIGH</span>',
    "MEDIUM":    '<span class="disc-badge disc-badge-medium">MEDIUM</span>',
    "LOW":       '<span class="disc-badge disc-badge-low">LOW</span>',
    "UNCERTAIN": '<span class="disc-badge disc-badge-uncertain">UNCERTAIN</span>',
}


def _build_supported_section(
    supported: Dict[str, HypothesisEvidence],
    concentration_df,
    agg_df,
    lut: dict,
    edges_df: pd.DataFrame,
) -> str:
    """Build the SUPPORTED section HTML.

    One row per element (not isotope), sorted by concentration descending.
    Columns chosen to answer the analyst's three questions:
      1. What did we detect?  (Element, Isotope)
      2. How much?            (Concentration +/- Unc, Lit. Range)
      3. Why do we believe it?(Evidence Summary — peaks, spectra, pathway)
    """
    if not supported:
        return (_CSS
                + '<p class="disc-section-hdr disc-supported-hdr">'
                + 'SUPPORTED &mdash; 0 isotopes</p>'
                + '<p style="color:#888; font-size:13px;">'
                + 'No isotopes met the SUPPORTED threshold.</p>')

    # Group isotopes by element so we show one row per element
    elem_groups: Dict[str, List[HypothesisEvidence]] = {}
    for iso, ev in supported.items():
        elem = _parse_element(iso)
        elem_groups.setdefault(elem, []).append(ev)

    rows = []
    for elem, ev_list in elem_groups.items():
        # Sort isotopes within element by confidence (best first)
        ev_list.sort(key=lambda e: -e.confidence)
        isotope_str = ", ".join(e.isotope for e in ev_list)
        conc_str = _get_concentration_str(elem, agg_df, concentration_df)
        lit_str = _get_lit_range_str(elem, lut)
        # Combine evidence summaries (one per isotope in this element)
        evidence_parts = [_evidence_summary_str(e) for e in ev_list]
        evidence_str = "; ".join(evidence_parts)

        # For sorting: parse numeric concentration (higher first)
        _sort_val = 0.0
        if agg_df is not None and not agg_df.empty and "Element" in agg_df.columns:
            match = agg_df[agg_df["Element"] == elem]
            if len(match) > 0:
                _sort_val = float(match.iloc[0].get(
                    "AvgConcentration_ppm",
                    match.iloc[0].get("Concentration_ppm", 0)
                ))
                if not np.isfinite(_sort_val):
                    _sort_val = 0.0

        rows.append((elem, isotope_str, conc_str, lit_str, evidence_str,
                      _sort_val))

    # Sort by concentration descending (most abundant first)
    rows.sort(key=lambda r: -r[5])

    n_isos = len(supported)
    n_elems = len(elem_groups)
    # v1.0: note that concentrations are per sample mass (which may be dry weight)
    header = (f'<p class="disc-section-hdr disc-supported-hdr">'
              f'SUPPORTED &mdash; {n_isos} isotope'
              f'{"s" if n_isos != 1 else ""} '
              f'({n_elems} element{"s" if n_elems != 1 else ""})</p>'
              f'<p style="color:#888; font-size:11px; margin:-8px 0 4px 0;">'
              f'Concentrations are per sample mass (may be dry weight &mdash; '
              f'literature ranges are typically for wet tissue, ~5&times; lower).</p>')

    table_rows = []
    for elem, isotope_str, conc_str, lit_str, evidence_str, _ in rows:
        table_rows.append(
            f"<tr><td><b>{elem}</b></td><td>{isotope_str}</td>"
            f"<td>{conc_str}</td><td>{lit_str}</td>"
            f"<td>{evidence_str}</td></tr>"
        )

    table = (
        '<table class="disc-table">'
        "<thead><tr>"
        "<th>Element</th><th>Isotope(s)</th>"
        "<th>Concentration (ppm)</th><th>Lit. Range (ppm)</th>"
        "<th>Evidence Summary</th>"
        "</tr></thead><tbody>"
        + "\n".join(table_rows)
        + "</tbody></table>"
    )

    return _CSS + header + table


def _build_ambiguous_section(
    ambiguous: Dict[str, HypothesisEvidence],
    ambiguous_sets: List[Set[str]],
    evidence_list: List[HypothesisEvidence],
    edges_df: pd.DataFrame,
    concentration_df,
    agg_df,
    lut: dict,
) -> str:
    """Build the AMBIGUOUS section HTML.

    Grouped by competition set because ambiguity is relational: knowing
    that Mn-56 is ambiguous only helps if you also see that Fe-59
    contests the same 846 keV peak.  Grouping by competition set makes
    the trade-off visible.

    Within each set, isotopes are ranked by:
      1. Pathway certainty  (HIGH > MEDIUM > LOW > UNCERTAIN)
      2. Exclusivity         (higher = more uncontested peaks)
      3. Confidence           (tie-breaker)
    This ranking suggests which isotope in the set is most likely real.
    """
    if not ambiguous:
        return ('<p class="disc-section-hdr disc-ambiguous-hdr">'
                'AMBIGUOUS &mdash; 0 isotopes</p>'
                '<p style="color:#888; font-size:13px;">'
                'No ambiguous competition sets detected.</p>')

    n_amb = len(ambiguous)

    # Build a lookup of which set each isotope belongs to
    iso_to_set_idx: Dict[str, int] = {}
    for idx, s in enumerate(ambiguous_sets):
        for iso in s:
            if iso in ambiguous:
                iso_to_set_idx[iso] = idx

    # Collect isotopes NOT in any ambiguous set (individually ambiguous,
    # e.g. sole pathway-certainty=LOW with no competition)
    orphan_isos = [iso for iso in ambiguous if iso not in iso_to_set_idx]

    n_sets = len(ambiguous_sets)
    header = (f'<p class="disc-section-hdr disc-ambiguous-hdr">'
              f'AMBIGUOUS &mdash; {n_amb} isotope'
              f'{"s" if n_amb != 1 else ""} '
              f'in {n_sets} competition set'
              f'{"s" if n_sets != 1 else ""}'
              f'</p>')

    # Certainty sort key (lower = better)
    _cert_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "UNCERTAIN": 3}

    sections = []

    for set_idx, amb_set in enumerate(ambiguous_sets):
        # Only include members that are actually AMBIGUOUS
        # (some set members may be SUPPORTED or UNSUPPORTED)
        members_in_section = [iso for iso in amb_set if iso in ambiguous]
        if not members_in_section:
            continue

        # Find shared peak energies for the set header
        shared_peaks = _shared_peaks_for_set(amb_set, evidence_list,
                                              edges_df)
        peak_str = ", ".join(f"{e:.1f}" for e in shared_peaks[:6])
        if len(shared_peaks) > 6:
            peak_str += f" (+{len(shared_peaks) - 6} more)"

        set_label = (
            f'<div class="disc-set-hdr">'
            f'Competition Set {set_idx + 1}: {len(amb_set)} isotopes'
        )
        if peak_str:
            set_label += f' &mdash; shared peaks: {peak_str} keV'
        set_label += '</div>'

        # Sort members by certainty, exclusivity, confidence
        def _sort_key(iso):
            ev = ambiguous[iso]
            return (
                _cert_order.get(ev.pathway_certainty, 3),
                -ev.exclusivity,
                -ev.confidence,
            )
        members_in_section.sort(key=_sort_key)

        # Build table for this set
        table_rows = []
        for iso in members_in_section:
            ev = ambiguous[iso]
            elem = _parse_element(iso)
            conc_str = _get_concentration_str(elem, agg_df,
                                               concentration_df)
            pathway_label = _PATHWAY_DISPLAY.get(ev.hypothesis_class,
                                                  ev.hypothesis_class)
            cert_badge = _CERTAINTY_BADGE.get(ev.pathway_certainty,
                                               ev.pathway_certainty)
            excl_pct = f"{ev.exclusivity * 100:.0f}%"

            # (n,p) isotopes get a cautionary note because fast-neutron
            # flux is rarely well-characterized in TRIGA/reactor NAA
            np_note = ""
            if ev.hypothesis_class in ("activated_np", "n,p",
                                       "HypothesisClass.ACTIVATED_NP"):
                np_note = ('<br><span class="disc-np-note">'
                           'fast flux uncertain \u2014 detection only'
                           '</span>')

            table_rows.append(
                f"<tr><td><b>{elem}</b></td><td>{iso}</td>"
                f"<td>{conc_str}</td><td>{pathway_label}{np_note}</td>"
                f"<td>{cert_badge}</td><td>{excl_pct}</td>"
                f"<td>{ev.confidence:.3f}</td></tr>"
            )

        table = (
            '<table class="disc-table">'
            "<thead><tr>"
            "<th>Element</th><th>Isotope</th>"
            "<th>Cond. Conc. (ppm)</th><th>Pathway</th>"
            "<th>Certainty</th><th>Exclusivity</th>"
            "<th>Confidence</th>"
            "</tr></thead><tbody>"
            + "\n".join(table_rows)
            + "</tbody></table>"
        )

        sections.append(set_label + table)

    # Orphan isotopes: ambiguous but not in a named competition set.
    # These are typically sole (n,p) or background-pathway hypotheses
    # with no direct competition — still ambiguous due to low certainty.
    if orphan_isos:
        orphan_isos.sort(key=lambda iso: (
            _cert_order.get(ambiguous[iso].pathway_certainty, 3),
            -ambiguous[iso].confidence,
        ))

        orphan_label = (
            '<div class="disc-set-hdr">'
            f'Individually ambiguous: {len(orphan_isos)} isotope'
            f'{"s" if len(orphan_isos) != 1 else ""}'
            ' (no direct peak competition)</div>'
        )

        table_rows = []
        for iso in orphan_isos:
            ev = ambiguous[iso]
            elem = _parse_element(iso)
            conc_str = _get_concentration_str(elem, agg_df,
                                               concentration_df)
            pathway_label = _PATHWAY_DISPLAY.get(ev.hypothesis_class,
                                                  ev.hypothesis_class)
            cert_badge = _CERTAINTY_BADGE.get(ev.pathway_certainty,
                                               ev.pathway_certainty)
            reason_short = ev.evidence_reason[:80]

            np_note = ""
            if ev.hypothesis_class in ("activated_np", "n,p",
                                       "HypothesisClass.ACTIVATED_NP"):
                np_note = ('<br><span class="disc-np-note">'
                           'fast flux uncertain \u2014 detection only'
                           '</span>')

            table_rows.append(
                f"<tr><td><b>{elem}</b></td><td>{iso}</td>"
                f"<td>{conc_str}</td><td>{pathway_label}{np_note}</td>"
                f"<td>{cert_badge}</td>"
                f"<td>{reason_short}</td></tr>"
            )

        table = (
            '<table class="disc-table">'
            "<thead><tr>"
            "<th>Element</th><th>Isotope</th>"
            "<th>Cond. Conc. (ppm)</th><th>Pathway</th>"
            "<th>Certainty</th><th>Reason</th>"
            "</tr></thead><tbody>"
            + "\n".join(table_rows)
            + "</tbody></table>"
        )

        sections.append(orphan_label + table)

    return header + "\n".join(sections)


def _build_unsupported_section(unsupported_isos: List[str]) -> str:
    """Build the UNSUPPORTED section HTML.

    Why just a count + collapsed list: 30+ non-detections aren't useful
    to inspect individually.  The count itself IS useful (it tells the
    analyst how aggressive the pruning was), and the expandable list is
    there for completeness if someone needs to check whether a specific
    isotope was considered.
    """
    n = len(unsupported_isos)
    if n == 0:
        return ('<p class="disc-section-hdr disc-unsupported-hdr">'
                'UNSUPPORTED &mdash; 0 isotopes</p>')

    header = (f'<p class="disc-section-hdr disc-unsupported-hdr">'
              f'UNSUPPORTED &mdash; {n} isotope'
              f'{"s" if n != 1 else ""} not detected</p>')

    # Use a <details> element for collapse/expand — native HTML, no JS
    iso_list = ", ".join(unsupported_isos)
    details = (
        f'<details><summary style="cursor:pointer; color:#888; '
        f'font-size:12px;">'
        f'Show {n} unsupported isotope'
        f'{"s" if n != 1 else ""}...</summary>'
        f'<p class="disc-unsup-list">{iso_list}</p>'
        f'</details>'
    )

    return header + details


def format_discrimination_table(
    scored_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    concentration_df: pd.DataFrame = None,
    agg_df: pd.DataFrame = None,
    matrix: str = "fish_tissue",
    show: bool = True,
) -> str:
    """
    Three-section HTML output for the discrimination analysis.

    This is the canonical output for Workstream 0 (Output Canonization).
    It replaces the old flat scored_df table with a structured,
    analyst-friendly view organized by evidence quality.

    Sections
    --------
    1. SUPPORTED: isotopes the data discriminates in favor of.
       Shows concentration, uncertainty, evidence summary.
    2. AMBIGUOUS: isotopes that compete for the same peaks.
       Grouped by competition set; ranked by pathway certainty and
       exclusivity within each set.
    3. UNSUPPORTED: isotopes that didn't survive.
       Just a count plus a collapsed list of names.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Final scored hypotheses (must have Isotope, Confidence columns).
    edges_df : pd.DataFrame
        Converged edge table (PeakEnergy/DetE, c_assigned, RowID,
        Isotope).
    concentration_df : pd.DataFrame, optional
        Per-spectrum concentrations from calculate_concentrations().
    agg_df : pd.DataFrame, optional
        Aggregated concentrations from aggregate_concentrations().
    matrix : str
        Matrix type for literature range LUT lookup
        (default: "fish_tissue").
    show : bool
        If True and running in IPython/Jupyter, display the HTML
        directly.  If False, just return the HTML string.

    Returns
    -------
    str
        HTML string containing all three styled sections.
    """
    # ── Run the discrimination analysis ──
    evidence_list, ambiguous_sets, summary = run_discrimination_analysis(
        scored_df, edges_df, verbose=False
    )

    lut = _load_lut_safe(matrix)

    # ── Deduplicate evidence to isotope level ──
    # The solver produces per-(isotope, spectrum) rows, but for the
    # output table we want one row per isotope.  Pick the best evidence
    # row per isotope (highest confidence) for display purposes.
    best_evidence: Dict[str, HypothesisEvidence] = {}
    for ev in evidence_list:
        if (ev.isotope not in best_evidence
                or ev.confidence > best_evidence[ev.isotope].confidence):
            best_evidence[ev.isotope] = ev

    # Partition into the three classes
    supported = {iso: ev for iso, ev in best_evidence.items()
                 if ev.evidence_class == "SUPPORTED"}
    ambiguous = {iso: ev for iso, ev in best_evidence.items()
                 if ev.evidence_class == "AMBIGUOUS"}
    unsupported_isos = sorted(
        iso for iso, ev in best_evidence.items()
        if ev.evidence_class == "UNSUPPORTED"
    )

    html_parts = []

    # ════════════════════════════════════════════════════════
    #  SECTION 1: SUPPORTED
    # ════════════════════════════════════════════════════════
    # Why these columns: an analyst looking at confirmed detections
    # needs to know WHAT (element/isotope), HOW MUCH (conc +/- unc),
    # and WHY we believe it (evidence summary).
    # Literature range is included for immediate sanity-checking.
    html_parts.append(_build_supported_section(
        supported, concentration_df, agg_df, lut, edges_df
    ))

    # ════════════════════════════════════════════════════════
    #  SECTION 2: AMBIGUOUS
    # ════════════════════════════════════════════════════════
    # Why grouped by set: ambiguity is relational. Saying "Mn-56 is
    # ambiguous" is useless without knowing it competes with Fe-59 at
    # 846 keV.  Grouping by competition set makes the trade-off
    # visible.
    html_parts.append(_build_ambiguous_section(
        ambiguous, ambiguous_sets, evidence_list, edges_df,
        concentration_df, agg_df, lut
    ))

    # ════════════════════════════════════════════════════════
    #  SECTION 3: UNSUPPORTED
    # ════════════════════════════════════════════════════════
    # Why collapsed: the analyst doesn't need to inspect 30+ non-
    # detections one by one.  A count + expandable list is enough.
    html_parts.append(_build_unsupported_section(unsupported_isos))

    # ── Combine ──
    full_html = "\n".join(html_parts)

    # ── Display in notebook if requested ──
    if show:
        try:
            from IPython.display import display, HTML
            display(HTML(full_html))
        except ImportError:
            # Not in a notebook — print a text summary instead
            n_sup = len(supported)
            n_amb = len(ambiguous)
            n_uns = len(unsupported_isos)
            print(f"[Discrimination] SUPPORTED: {n_sup}  "
                  f"AMBIGUOUS: {n_amb}  UNSUPPORTED: {n_uns}")

    return full_html
