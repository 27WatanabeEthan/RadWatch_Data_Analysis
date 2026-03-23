"""
Adaptive prior learning system for NAA matrix priors.

Architecture:
  1. RunRegistry    — append-only log linking sample metadata → detection outcomes
  2. MetadataIngest — reads external metadata (CSV/JSON/Google Sheets export)
  3. SimilarityEngine — finds past runs similar to the current sample
  4. PriorBuilder   — computes empirical priors from similar runs
  5. Blender        — merges empirical + static CRM priors

Data flow:
  [Google Sheet / CSV / lab notebook]
         ↓  ingest_metadata()
  [sample_metadata.json]  ←──── schema-free: any fields you want
         ↓
  Pipeline runs on spectra
         ↓  log_run()
  [run_registry.jsonl]  ←──── one line per run: metadata + detection outcomes
         ↓
  Next pipeline starts
         ↓  build_adaptive_prior()
  Query registry for similar samples (by ANY metadata field)
         ↓
  Blend static CRM sigmoid + empirical detection rates
         ↓
  Feed into S_matrix scoring

Design principles:
  - SCHEMA-FREE metadata: the registry stores whatever key-value pairs
    you give it.  Today: {species, location, prep_method}.  Tomorrow:
    {water_temp, depth, season, collector}.  The system doesn't care.
  - Similarity is computed over ALL populated metadata fields.
    More fields in common = stronger match.
  - Append-only: nothing is ever deleted or overwritten.
  - No training step: priors computed on-the-fly at query time.
  - Blending weight shifts from static→empirical as evidence grows:
    w_empirical = 1 - exp(-n_similar / tau)
"""

import json
import logging
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# =====================================================================
#  §1  PATHS & DEFAULTS
# =====================================================================

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_DEFAULT_REGISTRY = _DATA_DIR / "run_registry.jsonl"
_DEFAULT_SAMPLE_META = _DATA_DIR / "sample_metadata.json"

# Metadata fields that are free-text (tokenized for keyword similarity)
_TEXT_FIELDS = {"sample_description", "species", "location", "notes",
                "prep_method", "collector", "project", "sample_info"}

# Metadata fields that are categorical (exact match)
_CATEGORICAL_FIELDS = {"matrix_type", "container_type", "tissue_type",
                       "environment", "country", "lab"}

# Metadata fields that are numeric (proximity matching)
_NUMERIC_FIELDS = {"sample_mass_g", "water_temp_c", "depth_m",
                   "salinity_ppt", "latitude", "longitude"}


# =====================================================================
#  §2  METADATA INGEST — bring in external data
# =====================================================================

def ingest_metadata_csv(
    csv_path: str,
    output_path: Optional[str] = None,
    sample_id_column: str = "sample_id",
) -> Dict[str, dict]:
    """
    Ingest sample metadata from a CSV (e.g., Google Sheets export).

    The CSV can have ANY columns.  Each row becomes one sample record
    keyed by sample_id.  All columns are preserved as-is.

    Parameters
    ----------
    csv_path : str
        Path to CSV file.
    output_path : str, optional
        Where to save the JSON.  Default: data/sample_metadata.json
    sample_id_column : str
        Column to use as the unique sample identifier.

    Returns
    -------
    dict
        {sample_id: {field: value, ...}} for all samples.

    Example CSV:
        sample_id, species, location, prep_method, mass_g, notes
        FISH-001, yellowfin tuna, Monterey Bay, freeze-dried, 1.023, Nov 2024 catch
        FISH-002, pacific oyster, Tomales Bay, wet tissue, 0.856, farm-raised
    """
    import csv

    out = Path(output_path) if output_path else _DEFAULT_SAMPLE_META
    records = {}

    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row.get(sample_id_column, "").strip()
            if not sid:
                continue
            # Store all fields, stripping whitespace
            record = {}
            for k, v in row.items():
                k = k.strip().lower().replace(" ", "_")
                v = v.strip() if isinstance(v, str) else v
                # Try to parse numeric values
                if v and k not in _TEXT_FIELDS:
                    try:
                        v = float(v)
                    except (ValueError, TypeError):
                        pass
                record[k] = v
            records[sid] = record

    # Merge with existing metadata (don't overwrite)
    existing = _load_sample_metadata(str(out))
    existing.update(records)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(existing, f, indent=2, default=str)

    logger.info(f"Ingested {len(records)} samples from {csv_path} → {out}")
    return existing


def ingest_metadata_dict(
    sample_id: str,
    metadata: Dict[str, Any],
    output_path: Optional[str] = None,
) -> None:
    """
    Add or update metadata for one sample programmatically.

    Call this from a notebook cell:
        ingest_metadata_dict("FISH-001", {
            "species": "yellowfin tuna",
            "location": "Monterey Bay",
            "tissue_type": "fillet",
            "prep_method": "freeze-dried",
            "collection_date": "2024-11-15",
            "water_temp_c": 14.2,
            "notes": "Commercial catch, whole fish"
        })
    """
    out = Path(output_path) if output_path else _DEFAULT_SAMPLE_META
    existing = _load_sample_metadata(str(out))
    existing[sample_id] = metadata

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(existing, f, indent=2, default=str)
    logger.info(f"Stored metadata for sample '{sample_id}'")


def _load_sample_metadata(path: str = None) -> Dict[str, dict]:
    """Load the sample metadata store."""
    p = Path(path) if path else _DEFAULT_SAMPLE_META
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def get_sample_metadata(
    sample_id: str,
    metadata_path: Optional[str] = None,
) -> dict:
    """Look up metadata for a sample by ID."""
    store = _load_sample_metadata(metadata_path)
    return store.get(sample_id, {})


# =====================================================================
#  §3  RUN REGISTRY — append-only log
# =====================================================================

def log_run(
    scored_df,
    concentration_df=None,
    agg_df=None,
    config=None,
    sample_id: str = "",
    sample_metadata: Optional[Dict[str, Any]] = None,
    registry_path: Optional[str] = None,
    min_confidence: float = 0.30,
    converged: bool = True,
    verbose: bool = False,
) -> dict:
    """
    Append one quality-gated run record to the adaptive prior registry.

    Each record captures:
    - Sample metadata (species, matrix, mass, etc.) — used for similarity
    - Per-element detection outcomes — used to build empirical priors
    - A run-level quality FOM — used to downweight poor-quality runs

    Quality gating ensures that bad data doesn't pollute priors:
    - Elements below ``min_confidence`` are logged as not-detected
    - Each detected element gets a ``quality_weight = conf^1.5``
      (0.40 conf → 0.25 weight;  0.90 conf → 0.85 weight)
    - A run-level ``run_quality`` score summarises overall data quality

    Parameters
    ----------
    scored_df : pd.DataFrame
        Final scored hypotheses.
    concentration_df, agg_df : pd.DataFrame, optional
        Concentration outputs.
    config : NAAConfig, optional
    sample_id : str
        Links to sample_metadata.json for full metadata lookup.
    sample_metadata : dict, optional
        Direct metadata dict.  If provided, overrides sample_id lookup.
        Can contain ANY fields — all are stored and used for similarity.
    registry_path : str, optional
    min_confidence : float
        Minimum confidence for an element to count as "detected" in the
        prior.  Default 0.30 (tier 3 floor).  Higher values (e.g. 0.50)
        make the prior more conservative.
    converged : bool
        Whether the EM solver converged.  Non-converged runs get a 50%
        quality penalty.
    verbose : bool
        Print a summary of what was logged.

    Returns
    -------
    dict  — the record that was appended.
    """
    import pandas as pd

    path = Path(registry_path) if registry_path else _DEFAULT_REGISTRY
    path.parent.mkdir(parents=True, exist_ok=True)

    # ── Resolve metadata ──
    meta = dict(sample_metadata or {})
    if sample_id and not meta:
        meta = get_sample_metadata(sample_id)
    if not meta:
        meta = {}

    # Always inject config-level fields
    if config:
        meta.setdefault("matrix_type",
                        getattr(config, "sample_matrix", "unknown"))
        meta.setdefault("container_type",
                        getattr(config, "container_type", "none"))
        info_list = getattr(config, "sample_info", []) or []
        idx = getattr(config, "sample_index", 0) or 0
        if idx < len(info_list):
            meta.setdefault("sample_info", str(info_list[idx]))
        masses = getattr(config, "sample_masses", []) or []
        if idx < len(masses):
            try:
                meta.setdefault("sample_mass_g", float(masses[idx]))
            except (ValueError, TypeError):
                pass

    # ── Build per-element detection summary (quality-gated) ──
    element_detections = _extract_element_detections(
        scored_df, agg_df, min_confidence=min_confidence,
    )

    n_detected = sum(1 for d in element_detections.values() if d["detected"])

    # ── Run-level quality FOM ──
    # Two factors: mean detection confidence and EM convergence.
    # Number of elements detected is an outcome, not a quality indicator —
    # a clean sample with 2 detectable elements at high confidence is a
    # perfect run. Dedup by sample_id in find_similar_runs() prevents
    # repeated runs from inflating priors.
    quality_weights = [
        d["quality_weight"] for d in element_detections.values()
        if d["detected"]
    ]
    mean_qw = float(np.mean(quality_weights)) if quality_weights else 0.0
    convergence_factor = 1.0 if converged else 0.5
    run_quality = round(float(mean_qw * convergence_factor), 4)

    # ── Build keywords from ALL text fields in metadata ──
    all_text = " ".join(
        str(meta.get(f, "")) for f in _TEXT_FIELDS if meta.get(f)
    )
    keywords = _extract_keywords(all_text)

    # ── Record ──
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample_id": sample_id,
        "metadata": meta,
        "keywords": keywords,
        "n_hypotheses": len(scored_df) if scored_df is not None else 0,
        "n_elements_detected": n_detected,
        "n_elements_total": len(element_detections),
        "run_quality": run_quality,
        "converged": converged,
        "min_confidence_gate": min_confidence,
        "elements": element_detections,
    }

    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")

    n_runs = sum(1 for _ in open(path))

    if verbose:
        print(f"Logged run → registry ({n_runs} total)")
        print(f"  Sample: {sample_id}, Quality FOM: {run_quality:.3f}")
        print(f"  {n_detected} elements detected (conf >= {min_confidence})")
        for elem, d in sorted(element_detections.items(),
                               key=lambda x: -x[1].get("quality_weight", 0)):
            if d["detected"]:
                print(f"    {elem:<4s}  conf={d['max_confidence']:.3f}  "
                      f"qw={d['quality_weight']:.3f}  "
                      f"tier={d['best_tier']}")

    logger.info(
        f"Logged run to registry ({n_runs} total). "
        f"{n_detected} elements, run_quality={run_quality:.3f}"
    )
    return record


def _extract_element_detections(
    scored_df,
    agg_df=None,
    min_confidence: float = 0.0,
) -> dict:
    """Extract per-element detection summary from scored_df.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Final scored hypotheses (all tiers).
    agg_df : pd.DataFrame, optional
        Aggregated concentrations by element.
    min_confidence : float
        Minimum confidence to include an element in the record.  Elements
        whose *best* isotope is below this floor are still logged but with
        ``detected=False`` and a ``quality_weight`` of 0.  This prevents
        low-confidence garbage from inflating empirical priors.

    Returns
    -------
    dict[str, dict]  — keyed by element symbol.
    """
    if scored_df is None or scored_df.empty:
        return {}

    df = scored_df.copy()
    if "Element" not in df.columns:
        from naa_utils import parse_isotope
        df["Element"] = df["Isotope"].apply(
            lambda x: parse_isotope(str(x))[0] or "?"
        )

    detections = {}
    for elem, grp in df.groupby("Element"):
        if elem in ("?", "", "__BG__"):
            continue
        best_tier = int(grp["TierNumeric"].min()) if "TierNumeric" in grp.columns else 4
        mean_conf = float(grp["Confidence"].mean())
        max_conf = float(grp["Confidence"].max())
        n_spectra = int(grp["Spectrum"].nunique()) if "Spectrum" in grp.columns else 1

        s_scores = {}
        for col in grp.columns:
            if col.startswith("S") and "_" in col and not col.startswith("Spectrum"):
                vals = grp[col].dropna()
                if len(vals) > 0:
                    s_scores[col] = round(float(vals.mean()), 4)

        # Quality gate: element is "detected" only if it reaches tier 1-2
        # AND its confidence exceeds the floor.
        detected = best_tier <= 2 and max_conf >= min_confidence

        # quality_weight: how much this detection should influence future
        # priors.  Scales from 0 (garbage) to 1 (rock-solid).
        # Formula: confidence^1.5 gives diminishing returns so a 0.40
        # detection contributes ~0.25 weight while a 0.90 contributes ~0.85.
        quality_weight = float(np.clip(max_conf, 0, 1)) ** 1.5 if detected else 0.0

        det = {
            "best_tier": best_tier,
            "mean_confidence": round(mean_conf, 4),
            "max_confidence": round(max_conf, 4),
            "n_spectra": n_spectra,
            "detected": detected,
            "quality_weight": round(quality_weight, 4),
            "s_scores": s_scores,
        }

        if agg_df is not None and "Element" in agg_df.columns:
            amatch = agg_df[agg_df["Element"] == elem]
            if not amatch.empty:
                for col_name in ["AvgConcentration_ppm", "Concentration_ppm"]:
                    if col_name in amatch.columns:
                        c = float(amatch.iloc[0][col_name])
                        if np.isfinite(c) and c > 0:
                            det["concentration_ppm"] = round(c, 4)
                        break
                for col_name in ["AvgConcentrationUnc_ppm", "ConcentrationUnc_ppm"]:
                    if col_name in amatch.columns:
                        u = float(amatch.iloc[0][col_name])
                        if np.isfinite(u) and u > 0:
                            det["concentration_unc_ppm"] = round(u, 4)
                        break

        detections[elem] = det
    return detections


def load_registry(registry_path: Optional[str] = None) -> List[dict]:
    """Load all run records from the registry."""
    path = Path(registry_path) if registry_path else _DEFAULT_REGISTRY
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def reset_registry(
    registry_path: Optional[str] = None,
    keep_sample_ids: Optional[Sequence[str]] = None,
    keep_matrix_types: Optional[Sequence[str]] = None,
    min_quality: Optional[float] = None,
    backup: bool = True,
    verbose: bool = True,
) -> int:
    """
    Reset (clear or filter) the adaptive prior registry.

    Use this to start fresh or to keep only CRM-verified / high-quality runs.

    Parameters
    ----------
    registry_path : str, optional
        Path to registry file.  Default: data/run_registry.jsonl
    keep_sample_ids : sequence of str, optional
        If provided, only keep records matching these sample IDs.
        Pass an empty list to clear everything.
    keep_matrix_types : sequence of str, optional
        If provided, only keep records with these matrix types.
    min_quality : float, optional
        If provided, only keep records with run_quality >= this threshold.
    backup : bool
        If True, save backup of current registry before modifying.
    verbose : bool
        Print summary of what was kept/removed.

    Returns
    -------
    int : number of records remaining after reset.

    Examples
    --------
    # Clear everything — fresh start:
    reset_registry(keep_sample_ids=[])

    # Keep only CRM-verified runs:
    reset_registry(keep_sample_ids=["CRM-DORM4", "CRM-TORT3", "CRM-DOLT5"])

    # Keep only high-quality fish_tissue runs:
    reset_registry(keep_matrix_types=["fish_tissue"], min_quality=0.50)
    """
    path = Path(registry_path) if registry_path else _DEFAULT_REGISTRY
    if not path.exists():
        if verbose:
            print("Registry does not exist. Nothing to reset.")
        return 0

    records = load_registry(str(path))
    n_before = len(records)

    if backup and n_before > 0:
        backup_path = path.with_suffix(f".jsonl.bak.{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        import shutil
        shutil.copy2(path, backup_path)
        if verbose:
            print(f"Backed up {n_before} records → {backup_path.name}")

    # Filter
    kept = records
    if keep_sample_ids is not None:
        sid_set = set(keep_sample_ids)
        kept = [r for r in kept if r.get("sample_id", "") in sid_set]
    if keep_matrix_types is not None:
        mt_set = set(keep_matrix_types)
        kept = [r for r in kept
                if r.get("metadata", {}).get("matrix_type", "") in mt_set]
    if min_quality is not None:
        kept = [r for r in kept if r.get("run_quality", 0) >= min_quality]

    # Rewrite
    with open(path, "w") as f:
        for rec in kept:
            f.write(json.dumps(rec, default=str) + "\n")

    n_after = len(kept)
    if verbose:
        print(f"Registry reset: {n_before} → {n_after} records "
              f"({n_before - n_after} removed)")
        if kept:
            sids = set(r.get("sample_id", "?") for r in kept)
            print(f"  Remaining sample IDs: {', '.join(sorted(sids))}")

    logger.info(f"Registry reset: {n_before} → {n_after} records")
    return n_after


# =====================================================================
#  §4  SIMILARITY ENGINE — schema-free multi-field matching
# =====================================================================

_STOP_WORDS = {
    "a", "an", "the", "of", "from", "in", "at", "on", "for", "and",
    "or", "to", "with", "is", "was", "sample", "specimen", "unknown",
    "none", "na", "nan",
}


def _extract_keywords(text: str) -> List[str]:
    """Extract keywords from free text, lowercased, stop-words removed."""
    if not text:
        return []
    words = re.findall(r'[a-z0-9]+', text.lower())
    return [w for w in words if w not in _STOP_WORDS and len(w) > 1]


def compute_similarity(
    query_meta: Dict[str, Any],
    run_record: dict,
) -> float:
    """
    Compute similarity between a query sample and a registry record.

    Uses all available metadata fields.  The more fields that match,
    the higher the similarity.  Different field types use different
    matching strategies:

      - Text fields: keyword Jaccard similarity
      - Categorical fields: exact match (1.0 or 0.0)
      - Numeric fields: Gaussian proximity exp(-(Δ/σ)²)
      - Unknown fields: treated as text if string, categorical otherwise

    Returns
    -------
    float
        Similarity score in [0, 1].  0 = completely different, 1 = identical.
    """
    run_meta = run_record.get("metadata", {})
    if not run_meta and not query_meta:
        return 0.0

    scores = []
    weights = []

    # Collect all fields from both sides
    all_fields = set(query_meta.keys()) | set(run_meta.keys())

    for field in all_fields:
        q_val = query_meta.get(field)
        r_val = run_meta.get(field)

        if q_val is None or r_val is None:
            continue  # can't compare missing fields

        if field in _TEXT_FIELDS or (isinstance(q_val, str) and len(str(q_val)) > 20):
            # Text similarity via keywords
            q_kw = _extract_keywords(str(q_val))
            r_kw = _extract_keywords(str(r_val))
            sim = _keyword_jaccard(q_kw, r_kw)
            w = 1.5 if field in ("species", "sample_description") else 1.0
        elif field in _CATEGORICAL_FIELDS:
            # Exact match
            sim = 1.0 if str(q_val).lower().strip() == str(r_val).lower().strip() else 0.0
            w = 2.0 if field == "matrix_type" else 1.0
        elif field in _NUMERIC_FIELDS or isinstance(q_val, (int, float)):
            # Numeric proximity
            try:
                qn, rn = float(q_val), float(r_val)
                sigma = _numeric_sigma(field, qn)
                sim = np.exp(-((qn - rn) / sigma) ** 2) if sigma > 0 else (1.0 if qn == rn else 0.0)
                w = 0.5  # numeric fields are less discriminating
            except (ValueError, TypeError):
                continue
        else:
            # Unknown field type — try categorical
            sim = 1.0 if str(q_val).lower().strip() == str(r_val).lower().strip() else 0.0
            w = 0.5

        scores.append(sim * w)
        weights.append(w)

    if not weights:
        # No comparable fields — fall back to keyword comparison
        q_kw = run_record.get("keywords", [])
        query_text = " ".join(str(v) for v in query_meta.values() if v)
        m_kw = _extract_keywords(query_text)
        return _keyword_jaccard(m_kw, q_kw)

    return sum(scores) / sum(weights)


def _keyword_jaccard(kw_a: List[str], kw_b: List[str]) -> float:
    """Jaccard similarity between keyword lists."""
    if not kw_a or not kw_b:
        return 0.0
    sa, sb = set(kw_a), set(kw_b)
    return len(sa & sb) / len(sa | sb)


def _numeric_sigma(field: str, value: float) -> float:
    """
    Return a reasonable scale for numeric proximity matching.
    These define "how different is different" for each field.
    """
    sigmas = {
        "sample_mass_g": 0.5,        # 0.5 g difference is significant
        "water_temp_c": 5.0,         # 5°C
        "depth_m": 50.0,             # 50 m
        "salinity_ppt": 5.0,         # 5 ppt
        "latitude": 2.0,             # 2 degrees
        "longitude": 2.0,            # 2 degrees
    }
    return sigmas.get(field, abs(value) * 0.2 + 1.0)


def find_similar_runs(
    registry: List[dict],
    query_meta: Dict[str, Any],
    min_similarity: float = 0.10,
    top_k: Optional[int] = None,
) -> List[Tuple[dict, float]]:
    """
    Find registry runs similar to query metadata, ranked by similarity.

    Deduplicates by sample_id, keeping only the highest-quality run per
    sample to prevent repeated runs of the same sample from inflating priors.

    Returns
    -------
    list of (run_record, similarity_score), sorted descending.
    """
    scored = []
    for run in registry:
        sim = compute_similarity(query_meta, run)
        if sim >= min_similarity:
            scored.append((run, sim))

    # Deduplicate: keep best run_quality per sample_id
    best_per_sample = {}
    for run, sim in scored:
        sid = run.get("sample_id", "")
        if not sid:
            sid = f"_anon_{id(run)}"
        run_q = run.get("run_quality", 0.0)
        prev_run, prev_sim, prev_q = best_per_sample.get(sid, (None, 0, -1))
        if run_q > prev_q:
            best_per_sample[sid] = (run, sim, run_q)
    scored = [(run, sim) for run, sim, _ in best_per_sample.values()]

    scored.sort(key=lambda x: x[1], reverse=True)

    if top_k is not None:
        scored = scored[:top_k]

    return scored


# =====================================================================
#  §5  PRIOR BUILDER — empirical detection rates
# =====================================================================

def _compute_empirical_prior(
    similar_runs: List[Tuple[dict, float]],
    min_runs_for_element: int = 2,
) -> Dict[str, float]:
    """
    Compute empirical element priors from similar runs.

    For each element, the prior combines detection rate with confidence
    quality, weighted by both run similarity AND run quality:

    .. math::

        w_{run} = similarity \\times run\\_quality

        det\\_rate = \\frac{\\sum_{detected} w_{run}}{\\sum_{all} w_{run}}

        avg\\_qw = \\frac{\\sum_{detected} quality\\_weight \\times w_{run}}
                        {\\sum_{detected} w_{run}}

        prior = det\\_rate \\times (0.3 + 0.7 \\times avg\\_qw)

    This means:
    - Runs with ``run_quality=0.1`` (bad data) barely influence the prior
    - Runs with ``run_quality=0.9`` (strong detections) dominate
    - Elements detected at 0.90 confidence contribute ~5x more than
      elements detected at 0.40 confidence (via quality_weight = conf^1.5)

    Parameters
    ----------
    similar_runs : list of (record, similarity_score)
    min_runs_for_element : int
        Need this many runs with the element before trusting the rate.
    """
    if not similar_runs:
        return {}

    elem_stats = defaultdict(lambda: {
        "total_w": 0.0, "detected_w": 0.0, "qw_sum": 0.0,
        "n_runs": 0, "n_detected": 0, "concs": [],
    })

    for run, sim in similar_runs:
        # Scale similarity by run quality — bad runs contribute less
        run_q = run.get("run_quality", 0.5)  # default 0.5 for old records
        w = sim * max(run_q, 0.01)  # floor to avoid divide-by-zero

        for elem, det in run.get("elements", {}).items():
            s = elem_stats[elem]
            s["total_w"] += w
            s["n_runs"] += 1
            if det.get("detected", False):
                s["detected_w"] += w
                s["n_detected"] += 1
                # Use quality_weight if available, else fall back to conf^1.5
                qw = det.get("quality_weight",
                             max(det.get("max_confidence", 0), 0) ** 1.5)
                s["qw_sum"] += qw * w
            c = det.get("concentration_ppm")
            if c and c > 0:
                s["concs"].append(c)

    priors = {}
    for elem, s in elem_stats.items():
        if s["n_runs"] < min_runs_for_element:
            continue
        det_rate = s["detected_w"] / s["total_w"] if s["total_w"] > 0 else 0
        avg_qw = s["qw_sum"] / s["detected_w"] if s["detected_w"] > 0 else 0
        # 0.3 base ensures even low-confidence detections contribute
        # something; the 0.7*avg_qw rewards high-confidence detections.
        prior = det_rate * (0.3 + 0.7 * avg_qw)
        priors[elem] = round(float(np.clip(prior, 0.01, 1.0)), 4)

    return priors


# =====================================================================
#  §6  BLENDER — merge static CRM + empirical
# =====================================================================

def build_adaptive_prior(
    config=None,
    sample_id: str = "",
    sample_metadata: Optional[Dict[str, Any]] = None,
    registry_path: Optional[str] = None,
    metadata_path: Optional[str] = None,
    tau: float = 10.0,
    min_runs_for_element: int = 2,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Build a blended prior: static CRM sigmoid + empirical from registry.

    Blending:
      w_emp = 1 - exp(-n_effective / tau)
      prior[elem] = (1 - w_emp) * static[elem] + w_emp * empirical[elem]

    For novel samples with no registry history, returns static prior.

    Parameters
    ----------
    config : NAAConfig, optional
    sample_id : str
        Looks up metadata from sample_metadata.json.
    sample_metadata : dict, optional
        Direct metadata (overrides sample_id lookup).  Can have ANY fields.
    registry_path, metadata_path : str, optional
    tau : float
        Runs before empirical dominates (~63% weight at tau runs).
    min_runs_for_element : int
    verbose : bool
    """
    from naa_matrix_priors import get_merged_prior

    # ── Static prior ──
    static_prior = get_merged_prior(config) if config is not None else {}

    # ── Resolve query metadata ──
    query_meta = dict(sample_metadata or {})
    if sample_id and not query_meta:
        query_meta = get_sample_metadata(sample_id, metadata_path)
    # Inject config fields
    if config:
        query_meta.setdefault("matrix_type",
                              getattr(config, "sample_matrix", "unknown"))
        query_meta.setdefault("container_type",
                              getattr(config, "container_type", "none"))
        info_list = getattr(config, "sample_info", []) or []
        idx = getattr(config, "sample_index", 0) or 0
        if idx < len(info_list):
            query_meta.setdefault("sample_info", str(info_list[idx]))

    # ── Load registry ──
    registry = load_registry(registry_path)
    if not registry:
        if verbose:
            print("  Adaptive priors: no run history. Using static CRM prior.")
        return static_prior

    # ── Find similar runs ──
    similar = find_similar_runs(registry, query_meta)

    # Effective sample size (weighted by similarity)
    n_effective = sum(sim for _, sim in similar)

    if not similar:
        if verbose:
            print("  Adaptive priors: no similar runs. Using static CRM prior.")
        return static_prior

    # ── Empirical prior ──
    empirical = _compute_empirical_prior(similar, min_runs_for_element)

    # ── Blend ──
    w_emp = 1.0 - np.exp(-n_effective / tau)
    w_static = 1.0 - w_emp

    blended = {}
    all_elements = set(static_prior.keys()) | set(empirical.keys())
    for elem in all_elements:
        s = static_prior.get(elem, 0.30)
        e = empirical.get(elem, s)
        blended[elem] = round(float(w_static * s + w_emp * e), 4)

    if verbose:
        print(f"  Adaptive priors: {len(similar)} similar runs found "
              f"(n_eff={n_effective:.1f})")
        print(f"  Blend: {w_emp:.0%} empirical / {w_static:.0%} static "
              f"(tau={tau})")
        diffs = []
        for elem in sorted(empirical.keys()):
            s = static_prior.get(elem, 0.30)
            e = empirical[elem]
            if abs(e - s) > 0.10:
                diffs.append((elem, s, e, blended[elem]))
        if diffs:
            print(f"  Elements shifted by empirical data (|delta| > 0.10):")
            for elem, s, e, b in sorted(diffs, key=lambda x: abs(x[2]-x[1]),
                                         reverse=True)[:10]:
                print(f"    {elem:4s}  static={s:.2f} → empirical={e:.2f} "
                      f"→ blended={b:.2f}")

    return blended


# =====================================================================
#  §6b  AUTO MATRIX CLASSIFICATION
# =====================================================================

def classify_matrix_type(metadata: dict) -> str:
    """Auto-determine matrix type from sample metadata keywords.

    Delegates to :func:`naa_metadata_discovery.classify_matrix_type` which
    is the single canonical implementation.  Falls back to a local
    keyword scan only if the import fails (e.g. circular import edge case).

    Parameters
    ----------
    metadata : dict
        Sample metadata (any schema — species, description, location, etc.).

    Returns
    -------
    str : one of 'shellfish', 'fish_tissue', 'soil_sediment', 'plant_tissue',
          'water_filtered', 'air_filter', 'reactor_material', or 'unknown'.
    """
    try:
        from naa_metadata_discovery import classify_matrix_type as _classify
        return _classify(metadata)
    except ImportError:
        pass
    # Minimal local fallback (should rarely run)
    text = " ".join(str(v) for v in metadata.values()).lower()
    words = set(text.split())
    profiles = [
        ({"oyster", "mussel", "clam", "shrimp", "crab", "lobster", "shellfish"}, "shellfish"),
        ({"fish", "sole", "salmon", "tuna", "cod", "bass", "trout", "fillet"}, "fish_tissue"),
        ({"soil", "sediment", "clay", "sand", "rock", "mineral", "dust"}, "soil_sediment"),
        ({"plant", "leaf", "root", "grass", "algae", "seaweed", "vegetation", "wood"}, "plant_tissue"),
        ({"water", "filtered", "aqueous", "liquid", "rain", "river", "ocean"}, "water_filtered"),
        ({"air", "aerosol", "particulate", "atmospheric"}, "air_filter"),
        ({"reactor", "fuel", "steel", "concrete", "containment", "nuclear"}, "reactor_material"),
    ]
    for kw_set, matrix in profiles:
        if words & kw_set:
            return matrix
    return "unknown"


# =====================================================================
#  §7  ANALYTICS — inspect the registry
# =====================================================================

def print_registry_summary(
    registry_path: Optional[str] = None,
    matrix_type: Optional[str] = None,
) -> None:
    """Print summary: runs per matrix, detection rates, top elements."""
    registry = load_registry(registry_path)
    if not registry:
        print("Registry empty. Run log_run() after a pipeline completes.")
        return

    print(f"Run Registry: {len(registry)} total runs")
    print("=" * 60)

    by_matrix = defaultdict(list)
    for r in registry:
        mt = r.get("metadata", {}).get("matrix_type",
             r.get("matrix_type", "unknown"))
        by_matrix[mt].append(r)

    print(f"\n{'Matrix':20s}  {'Runs':>5s}  {'Avg Det.':>9s}  {'Unique Elem':>12s}")
    print("-" * 50)
    for mt in sorted(by_matrix.keys()):
        runs = by_matrix[mt]
        avg_det = np.mean([r.get("n_elements_detected", 0) for r in runs])
        all_elems = set()
        for r in runs:
            all_elems.update(
                e for e, d in r.get("elements", {}).items() if d.get("detected")
            )
        print(f"{mt:20s}  {len(runs):>5d}  {avg_det:>9.1f}  {len(all_elems):>12d}")

    # Element detection rates (filtered by matrix_type if given)
    runs = by_matrix.get(matrix_type, registry) if matrix_type else registry
    label = f"'{matrix_type}'" if matrix_type else "all"

    elem_counts = defaultdict(lambda: {"n": 0, "det": 0, "confs": []})
    for r in runs:
        for elem, det in r.get("elements", {}).items():
            s = elem_counts[elem]
            s["n"] += 1
            if det.get("detected"):
                s["det"] += 1
                s["confs"].append(det.get("max_confidence", 0))

    if elem_counts:
        print(f"\nDetection Rates ({label}, {len(runs)} runs):")
        print(f"{'Elem':>6s}  {'Rate':>6s}  {'Conf':>6s}  {'N':>4s}")
        print("-" * 28)
        for elem, s in sorted(elem_counts.items(),
                               key=lambda x: x[1]["det"]/max(x[1]["n"],1),
                               reverse=True)[:25]:
            rate = s["det"] / s["n"] if s["n"] > 0 else 0
            conf = np.mean(s["confs"]) if s["confs"] else 0
            print(f"{elem:>6s}  {rate:>5.0%}  {conf:>6.3f}  {s['n']:>4d}")


def print_element_history(
    element: str,
    registry_path: Optional[str] = None,
) -> None:
    """Show every detection of an element across all runs."""
    registry = load_registry(registry_path)
    if not registry:
        print("Registry empty.")
        return

    print(f"History for {element}")
    print("=" * 75)
    print(f"{'Date':10s}  {'Matrix':15s}  {'Tier':>4s}  {'Conf':>5s}  "
          f"{'ppm':>9s}  {'Sample'}")
    print("-" * 75)

    for r in registry:
        det = r.get("elements", {}).get(element)
        if det is None:
            continue
        date = r.get("timestamp", "?")[:10]
        meta = r.get("metadata", {})
        matrix = str(meta.get("matrix_type", "?"))[:15]
        tier = det.get("best_tier", "?")
        conf = det.get("max_confidence", 0)
        conc = det.get("concentration_ppm")
        conc_s = f"{conc:.2g}" if conc else "-"
        desc = str(meta.get("species", meta.get("sample_info", "")))[:25]
        mark = "*" if det.get("detected") else " "
        print(f"{date:10s}  {matrix:15s}  {tier:>4}  {conf:>5.3f}  "
              f"{conc_s:>9s}  {mark} {desc}")


def print_metadata_fields(registry_path: Optional[str] = None) -> None:
    """Show all metadata fields seen across the registry, with fill rates."""
    registry = load_registry(registry_path)
    if not registry:
        print("Registry empty.")
        return

    field_counts = defaultdict(int)
    for r in registry:
        for k in r.get("metadata", {}).keys():
            field_counts[k] += 1

    n = len(registry)
    print(f"Metadata Fields ({n} runs)")
    print("=" * 45)
    print(f"{'Field':25s}  {'Filled':>6s}  {'Rate':>5s}")
    print("-" * 40)
    for field, count in sorted(field_counts.items(),
                                key=lambda x: x[1], reverse=True):
        print(f"{field:25s}  {count:>6d}  {count/n:>5.0%}")
