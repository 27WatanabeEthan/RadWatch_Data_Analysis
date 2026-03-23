"""
Mapping detected energies to isotope candidates and attaching expected lines.

This module implements the conversion from sets of detected peak energies
(contained in peak tables) into candidate isotopes.  Each detected energy
is compared against a gamma‐ray database to identify possible isotope
origins.  The resulting candidate table includes a list of detected peaks
and a list of expected peaks for each candidate, along with annotations
indicating whether a peak may be an escape peak or belongs to a background
isotope.  Cross‐domain duplication of expected peaks is removed to avoid
double counting.

Key functions:
  - _map_peaks_to_isotopes(): match detected peaks to gamma-ray database
  - _annotate_counts(): attach count data to candidate peaks
  - _group_and_attach_expected(): group by isotope and attach expected lines
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import logging

from naa_nuclear_data import (
    fetch_expected_lines,
    is_background,
    get_halflife_uncertainty,
)
from naa_utils import (
    parse_isotope,
    normalise_isotope_name,
    dict_to_dataframe,
    safe_divide,
)

logger = logging.getLogger(__name__)


# =====================================================================
#  ISOTOPALYZER
# =====================================================================

def build_isotope_candidates(
    peak_tables: Dict[str, Any],
    nuclear_data: Dict[str, Any],
    config: "NAAConfig",
    escape_dict: Optional[Dict[str, dict]] = None,
) -> pd.DataFrame:
    """
    Construct candidate isotope table from peak tables and nuclear data.

    This is the main orchestrator for the isotope identification layer.

    Parameters
    ----------
    peak_tables : dict
        Output of ``run_peak_extraction()``.  Expected keys:
          - "combined_peaks" : {spec_label: {"sub_peaks":[], "raw_only":[], "all_peaks":[]}}
          - "counts"         : {method: ({spec: {domain: counts}}, {spec: {domain: uncs}})}
          - "spectra_dict"   : {spec_label: Spectrum}
          - "sub_spectra_dict" : {spec_label: Spectrum}
    nuclear_data : dict
        Output of ``load_nuclear_data()``.  Expected keys:
          - "gamma_db"            : pd.DataFrame
          - "background_isotopes" : set
    config : NAAConfig
        Analysis configuration.
    escape_dict : dict, optional
        Output of ``find_escape_peaks()``.  Structure:
          {spec_label: {energy_keV: {"EscapeType": "single"|"double", ...}}}
        When provided, each candidate row gets an EscapeFlags column
        (list parallel to DetectedEnergies: 0=none, 1=SE, 2=DE).

    Returns
    -------
    pd.DataFrame
        Grouped isotope candidate table with columns:
          Spectrum, Isotope, PeakDomain, DetectedEnergies, Counts,
          Uncertainties, BranchingRatios, HalfLife,
          ExpectedEnergies, ExpectedBranchingRatios,
          IsBackground, EscapeFlags
    """
    combined_peaks = peak_tables["combined_peaks"]
    counts_data    = peak_tables["counts"]
    gamma_db       = nuclear_data["gamma_db"]
    bg_set         = nuclear_data.get("background_isotopes", set())

    # 1. Map energies → isotope matches (with escape flags)
    logger.info("Step 1/4: Mapping peaks to isotopes...")
    raw_matches = _map_peaks_to_isotopes(
        combined_peaks, gamma_db, config
    )

    # 2. Flatten to DataFrame
    logger.info("Step 2/4: Building isotope DataFrame...")
    isotopes_df = dict_to_dataframe(raw_matches)

    if isotopes_df.empty:
        logger.warning("No isotope matches found!")
        return _empty_candidate_df()

    # 3. Annotate counts from peak_tables
    logger.info("Step 3/4: Annotating counts...")
    method = config.methods[0] if config.methods else "PF"
    isotopes_df = _annotate_counts(
        isotopes_df, counts_data, combined_peaks, method=method
    )

    if isotopes_df.empty:
        logger.warning("No valid counts after annotation!")
        return _empty_candidate_df()

    # 4. Group by (Spectrum, Isotope, Domain), attach expected lines
    logger.info("Step 4/4: Grouping and attaching expected lines...")
    grouped = _group_and_attach_expected(
        isotopes_df, nuclear_data, config, bg_set,
        escape_dict=escape_dict,
    )

    #5. Deduplicate across raw and sub peak domains
    grouped = deduplicate_expected_cross_domains(grouped, delta_e=config.delta_e)


    n_iso = grouped["Isotope"].nunique() if not grouped.empty else 0
    n_spec = grouped["Spectrum"].nunique() if not grouped.empty else 0
    logger.info(
        f"Isotope layer complete: {len(grouped)} candidate rows "
        f"({n_iso} unique isotopes across {n_spec} spectra)"
    )

    return grouped


# =====================================================================
#  STEP 1: Map peaks → isotopes
# =====================================================================

def _map_peaks_to_isotopes(
    combined_dict: dict,
    decay_df: pd.DataFrame,
    config: "NAAConfig",
) -> Dict[str, list]:
    """
    Provenance-aware mapping of detected energies to isotope candidates.

    For each peak, assigns PeakDomain = 'sub' or 'raw' based on
    whether the energy was found in the subtracted spectrum.

    Checks for single-escape (E_parent - 511 keV) and double-escape
    (E_parent - 1022 keV) candidates within the same domain.

    Returns
    -------
    dict : {spectrum_label: [row_dict, ...]}
    """
    delta_e = config.delta_e
    energy_range = (config.lower_energy, config.upper_energy)

    if decay_df is None or decay_df.empty:
        return {label: [] for label in combined_dict}

    result = {}

    for label, energy_sets in combined_dict.items():
        # Build (energy, domain) pairs
        energies_with_dom = _domainize(energy_sets, delta_e)

        # Filter to energy range
        emin, emax = energy_range
        energies_with_dom = [
            (E, d) for (E, d) in energies_with_dom
            if emin <= E <= emax
        ]

        rows = []
        for E, domain in sorted(energies_with_dom, key=lambda t: t[0]):
            # Skip annihilation peak
            if np.isclose(E, 511.0, atol=delta_e):
                continue

            # Escape flags (only within same domain)
            same_dom_Es = [e for (e, d) in energies_with_dom if d == domain]
            is_se = any(
                (G > 1022.0) and np.isclose(G - E, 511.0, atol=delta_e)
                for G in same_dom_Es if G > E
            )
            is_de = any(
                (G > 1022.0) and np.isclose(G - E, 1022.0, atol=delta_e)
                for G in same_dom_Es if G > E
            )

            # Find isotope matches in gamma DB
            iso_data = decay_df[
                decay_df["Rad Energy"].between(E - delta_e, E + delta_e)
            ]

            if iso_data.empty:
                rows.append({
                    "Spectrum": label,
                    "Energy (keV)": E,
                    "PeakDomain": domain,
                    "IsSingleEscapeCandidate": is_se,
                    "IsDoubleEscapeCandidate": is_de,
                    "Isotope": "NoMatchFound",
                    "Metastable": False,
                    "Branching Ratio (%)": None,
                    "Half-Life (s)": None,
                })
                continue

            for _, r in iso_data.iterrows():
                symbol = r.get("Element")
                A = int(r.get("A")) if pd.notna(r.get("A")) else None
                meta = bool(r.get("Metastable", False))
                iso_nm = (
                    f"{symbol}{A}{'m' if meta else ''}"
                    if (symbol is not None and A is not None)
                    else None
                )

                try:
                    br = float(r.get("Rad Intensity", np.nan))
                except (ValueError, TypeError):
                    br = np.nan
                try:
                    hl = float(r.get("T1/2 (sec)", np.nan))
                except (ValueError, TypeError):
                    hl = np.nan

                rows.append({
                    "Spectrum": label,
                    "Energy (keV)": E,
                    "PeakDomain": domain,
                    "IsSingleEscapeCandidate": is_se,
                    "IsDoubleEscapeCandidate": is_de,
                    "Isotope": iso_nm or "NoMatchFound",
                    "Metastable": meta,
                    "Branching Ratio (%)": br,
                    "Half-Life (s)": hl,
                })

        result[label] = rows

    total_matches = sum(len(v) for v in result.values())
    logger.info(f"  Mapped {total_matches} total peak↔isotope matches")
    return result


def _domainize(energy_sets, delta_e: float) -> List[Tuple[float, str]]:
    """
    Convert combined_peaks entry → [(energy, domain), ...].

    If energy_sets is a dict with sub_peaks/all_peaks keys, assigns
    'sub' domain to energies matching a sub_peak within delta_e,
    'raw' to everything else.

    If energy_sets is a flat list, assigns 'sub' to all.
    """
    if isinstance(energy_sets, dict):
        sub_peaks = energy_sets.get("sub_peaks", [])
        all_peaks = energy_sets.get("all_peaks", [])
        subs = list(sub_peaks)
        return [
            (
                E,
                "sub" if any(abs(E - s) <= delta_e for s in subs) else "raw",
            )
            for E in all_peaks
        ]
    else:
        return [(E, "sub") for E in energy_sets]


# =====================================================================
#  STEP 2: Annotate counts
# =====================================================================

def _annotate_counts(
    isotopes_df: pd.DataFrame,
    counts_data: dict,
    energy_sets_dict: dict,
    method: str = "PF",
) -> pd.DataFrame:
    """
    Annotate counts/uncertainties onto isotope rows.

    Supports nested combined_counts structures with domains
    ('sub_peaks', 'raw_only', 'all_peaks').

    Parameters
    ----------
    isotopes_df : pd.DataFrame
        Raw isotope match table with 'Energy (keV)', 'Spectrum', 'PeakDomain'.
    counts_data : dict
        {method: (counts_dict, uncs_dict)} where each is
        {spec: {domain: array} or array}.
    energy_sets_dict : dict
        Combined peaks: {spec: {"sub_peaks":[], "raw_only":[], "all_peaks":[]}}.
    method : str
        Counting method key.

    Returns
    -------
    pd.DataFrame
        Input with 'Counts' and 'Uncertainty' columns appended.
        Rows with non-finite uncertainty are dropped.
    """
    if method not in counts_data:
        # Try case-insensitive
        method_key = None
        for k in counts_data:
            if k.upper() == method.upper():
                method_key = k
                break
        if method_key is None:
            logger.warning(
                f"Counting method '{method}' not found in counts_data. "
                f"Available: {list(counts_data.keys())}"
            )
            isotopes_df["Counts"] = np.nan
            isotopes_df["Uncertainty"] = np.nan
            return isotopes_df[np.isfinite(isotopes_df["Uncertainty"])]
        method = method_key

    counts_dict, uncs_dict = counts_data[method]

    def _nearest_index(spec, E, domain="all_peaks"):
        """Find index of nearest energy in the domain's energy list."""
        sets = energy_sets_dict.get(spec, {})
        if isinstance(sets, dict):
            arr = np.array(sets.get(domain, sets.get("all_peaks", [])))
        else:
            arr = np.array(sets)
        if arr.size == 0:
            return None
        return int(np.argmin(np.abs(arr - E)))

    def _get(row, which):
        """Look up count or uncertainty for a row."""
        spec = row["Spectrum"]
        domain = row.get("PeakDomain", "all_peaks")

        # Handle annotated spectrum names like 'Sample [sub]'
        if spec.endswith("]") and "[" in spec:
            spec = spec.split(" [")[0]

        if spec not in counts_dict:
            return np.nan

        c_entry = counts_dict[spec]
        u_entry = uncs_dict[spec]

        # Domain-aware lookup
        if isinstance(c_entry, dict):
            c_vec = c_entry.get(domain, c_entry.get("all_peaks", []))
            u_vec = u_entry.get(domain, u_entry.get("all_peaks", []))
        else:
            c_vec = c_entry
            u_vec = u_entry

        idx = _nearest_index(spec, row["Energy (keV)"], domain)
        if idx is None or idx >= len(c_vec):
            return np.nan

        return u_vec[idx] if which == "unc" else c_vec[idx]

    out = isotopes_df.copy()
    out["Counts"] = out.apply(lambda r: _get(r, "cnt"), axis=1)
    out["Uncertainty"] = out.apply(lambda r: _get(r, "unc"), axis=1)

    # Drop rows with invalid uncertainty (can't do physics without it)
    out = out[np.isfinite(out["Uncertainty"])]

    logger.info(
        f"  Annotated counts: {len(out)} rows with valid uncertainties "
        f"(dropped {len(isotopes_df) - len(out)})"
    )
    return out


# =====================================================================
#  STEP 3: Group + attach expected lines
# =====================================================================

def _group_and_attach_expected(
    isotopes_df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    config: "NAAConfig",
    bg_set: set = None,
    escape_dict: Optional[Dict[str, dict]] = None,
) -> pd.DataFrame:
    """
    Group isotopes by half-life and attach expected gamma lines.

    Keeps PeakDomain ('sub'/'raw') separate and removes 511 keV
    annihilation lines from both detected and expected energy lists.

    Parameters
    ----------
    isotopes_df : pd.DataFrame
        Annotated isotope table from _annotate_counts().
    nuclear_data : dict
        Must contain 'gamma_db' key.
    config : NAAConfig
    bg_set : set, optional
        Set of background isotope names (normalised upper-case).
    escape_dict : dict, optional
        From find_escape_peaks(): {spec: {E: {"EscapeType":...}}}

    Returns
    -------
    pd.DataFrame
        Grouped candidate table.
    """
    gamma_db = nuclear_data["gamma_db"]
    delta_e = config.delta_e
    br_cutoff = config.br_cutoff
    half_life_tol = config.hl_tolerance
    energy_range = (config.lower_energy, config.upper_energy)
    bg_set = bg_set or set()

    # Filter out NoMatchFound
    df = isotopes_df.query("Isotope != 'NoMatchFound'")

    if df.empty:
        return _empty_candidate_df()

    # ── Cluster by half-life within each (Spectrum, Isotope, Domain) ──
    agg_rows = []
    for (spec, iso, dom), grp in df.groupby(
        ["Spectrum", "Isotope", "PeakDomain"], sort=False
    ):
        clusters = _cluster_by_hl(grp, half_life_tol)

        # Disambiguate metastable states when multiple HL clusters exist
        cluster_names = _disambiguate_metastable(iso, clusters, gamma_db)

        for cl, cl_name in zip(clusters, cluster_names):
            # Drop 511 keV annihilation line
            cl = cl[~np.isclose(cl["Energy (keV)"], 511.0, atol=delta_e)]
            if cl.empty:
                continue

            # Deduplicate detected energies (by exact energy value)
            E_list = cl["Energy (keV)"].tolist()
            C_list = cl["Counts"].tolist()
            U_list = cl["Uncertainty"].tolist()
            BR_list = cl["Branching Ratio (%)"].tolist()

            seen = {}
            for E, C, U, BR in zip(E_list, C_list, U_list, BR_list):
                if E not in seen:
                    seen[E] = (C, U, BR)

            # One-library-line-one-peak: if multiple detected peaks matched
            # the same expected line, keep only the closest.  This prevents
            # e.g. a 1455 keV AND a 1469 keV peak both claiming K-40's
            # single 1460.8 keV gamma line.
            det_items = list(seen.items())  # [(E, (C, U, BR)), ...]
            if len(det_items) > 1:
                # Fetch expected lines for this isotope to check overlap
                _exp_es, _exp_brs, _ = fetch_expected_lines(
                    iso=cl_name,
                    gamma_db=gamma_db,
                    hl=cl["Half-Life (s)"].dropna().iloc[0] if cl["Half-Life (s)"].dropna().any() else None,
                    br_cutoff=br_cutoff,
                    energy_range=energy_range,
                    half_life_tol=half_life_tol,
                    delta_e=delta_e,
                    return_uncertainties=True,
                )
                if _exp_es:
                    _exp_arr = np.array(_exp_es, dtype=float)
                    # For each expected line, find which detected peaks
                    # are within delta_e and keep only the closest
                    _claimed_det = set()  # detected energies already assigned
                    _keep_det = set()     # detected energies to keep
                    for _eE in _exp_arr:
                        # Find all detected peaks matching this expected line
                        candidates_for_line = [
                            (abs(dE - _eE), dE) for dE, _ in det_items
                            if abs(dE - _eE) <= delta_e and dE not in _claimed_det
                        ]
                        if candidates_for_line:
                            candidates_for_line.sort()  # closest first
                            best_dE = candidates_for_line[0][1]
                            _keep_det.add(best_dE)
                            _claimed_det.add(best_dE)
                    # Also keep any detected peaks that didn't match any
                    # expected line (they may have matched via loose tolerance
                    # in _map_peaks_to_isotopes)
                    for dE, _ in det_items:
                        if dE not in _claimed_det:
                            # Check if it's within delta_e of ANY expected line
                            if any(abs(dE - eE) <= delta_e for eE in _exp_arr):
                                pass  # skip — it lost the closest-match contest
                            else:
                                _keep_det.add(dE)
                    det_items = [(dE, v) for dE, v in det_items if dE in _keep_det]

            det_E = [dE for dE, _ in det_items]
            det_counts = [v[0] for _, v in det_items]
            det_unc = [v[1] for _, v in det_items]
            det_brs = [v[2] for _, v in det_items]

            agg_rows.append({
                "Spectrum": spec,
                "Isotope": cl_name,
                "PeakDomain": dom,
                "DetectedEnergies": det_E,
                "Counts": det_counts,
                "Uncertainties": det_unc,
                "BranchingRatios": det_brs,
                "HalfLife": (
                    cl["Half-Life (s)"].dropna().iloc[0]
                    if cl["Half-Life (s)"].dropna().any()
                    else None
                ),
            })

    if not agg_rows:
        return _empty_candidate_df()

    df_agg = pd.DataFrame(agg_rows)

    # ── Attach expected γ lines + uncertainties ─────────────────────
    rows = []
    for _, row in df_agg.iterrows():
        es, brs, br_uncs = fetch_expected_lines(
            iso=row["Isotope"],
            gamma_db=gamma_db,
            hl=row["HalfLife"],
            br_cutoff=br_cutoff,
            energy_range=energy_range,
            half_life_tol=half_life_tol,
            delta_e=delta_e,
            return_uncertainties=True,
        )

        # Drop 511 keV from expected
        mask = [not np.isclose(e, 511.0, atol=delta_e) for e in es]
        es = [e for e, keep in zip(es, mask) if keep]
        brs = [b for b, keep in zip(brs, mask) if keep]
        br_uncs = [u for u, keep in zip(br_uncs, mask) if keep]

        # Half-life uncertainty from NNDC T1/2 (txt)
        hl_unc_s = get_halflife_uncertainty(
            row["Isotope"], gamma_db,
            half_life_tol=half_life_tol,
        )

        row_dict = row.to_dict()
        row_dict.update({
            "ExpectedEnergies": es,
            "ExpectedBranchingRatios": brs,
            "ExpectedBranchingRatioUncs": br_uncs,
            "HalfLifeUnc_s": hl_unc_s,
            "IsBackground": is_background(row["Isotope"], bg_set),
        })
        rows.append(row_dict)

    result = pd.DataFrame(rows)

    # ── Attach escape flags (post-grouping) ──────────────────────
    #  EscapeFlags:     list parallel to DetectedEnergies (0/1/2)
    #  EscapeQualities: list parallel to DetectedEnergies (0.0-1.0)
    #    q = 1.0 for non-escape lines, Gaussian q for escape matches
    if escape_dict:
        def _build_flags(row):
            emap = escape_dict.get(row["Spectrum"], {})
            det_E = row.get("DetectedEnergies", []) or []
            flags = []
            for E in det_E:
                hit = None
                for esc_e, info in emap.items():
                    if abs(E - esc_e) <= delta_e:
                        hit = info
                        break
                if hit is None:
                    flags.append(0)
                elif hit["EscapeType"] == "single":
                    flags.append(1)
                else:
                    flags.append(2)
            return flags

        def _build_escape_q(row):
            emap = escape_dict.get(row["Spectrum"], {})
            det_E = row.get("DetectedEnergies", []) or []
            quals = []
            for E in det_E:
                q = 1.0  # non-escape: full quality
                for esc_e, info in emap.items():
                    if abs(E - esc_e) <= delta_e:
                        q = float(info.get("Quality_q", 1.0))
                        break
                quals.append(q)
            return quals

        result["EscapeFlags"] = result.apply(_build_flags, axis=1)
        result["EscapeQualities"] = result.apply(_build_escape_q, axis=1)
    else:
        result["EscapeFlags"] = result["DetectedEnergies"].apply(
            lambda es: [0] * len(es) if es else []
        )
        result["EscapeQualities"] = result["DetectedEnergies"].apply(
            lambda es: [1.0] * len(es) if es else []
        )

    # Sort for readability
    sort_cols = [c for c in ["Spectrum", "Isotope", "PeakDomain"]
                 if c in result.columns]
    if sort_cols:
        result = result.sort_values(sort_cols).reset_index(drop=True)

    return result


def _cluster_by_hl(
    subdf: pd.DataFrame,
    half_life_tol: float,
) -> List[pd.DataFrame]:
    """
    Cluster rows by half-life within fractional tolerance.

    Rows with missing half-life are placed in a separate cluster.
    """
    valid = subdf.dropna(subset=["Half-Life (s)"]).sort_values("Half-Life (s)")
    missing = subdf[subdf["Half-Life (s)"].isna()]

    clusters = []
    if not valid.empty:
        ref = valid.iloc[0]["Half-Life (s)"]
        buf = [valid.iloc[0]]
        for _, r in valid.iloc[1:].iterrows():
            hl = r["Half-Life (s)"]
            if ref > 0 and abs(hl - ref) / ref <= half_life_tol:
                buf.append(r)
            else:
                clusters.append(pd.DataFrame(buf))
                buf = [r]
                ref = hl
        clusters.append(pd.DataFrame(buf))

    if not missing.empty:
        clusters.append(missing)

    return clusters


def _disambiguate_metastable(
    iso_name: str,
    clusters: List[pd.DataFrame],
    gamma_db: pd.DataFrame,
) -> List[str]:
    """
    When clustering produces N>1 half-life groups for the same isotope
    name, figure out which cluster is the metastable state.

    Strategy:
      1. If only 1 cluster, return original name.
      2. Check gamma DB for entries with Metastable=True for same Z+A.
         Match each cluster's HL to the known metastable HL (within 2×).
      3. If no Metastable entries in DB, heuristic: shorter-lived = metastable
         (correct for ~80% of NAA-relevant isomers).
      4. Log all disambiguation decisions for transparency.

    Returns list of names, one per cluster (e.g. ["Sb124", "Sb124m"]).
    """
    if len(clusters) <= 1:
        return [iso_name] * len(clusters)

    from naa_utils import parse_isotope
    elt, mass, already_meta = parse_isotope(iso_name)
    if already_meta or elt is None or mass is None:
        return [iso_name] * len(clusters)

    # Get representative HL for each cluster
    cluster_hls = []
    for cl in clusters:
        hl_vals = cl["Half-Life (s)"].dropna()
        cluster_hls.append(float(hl_vals.iloc[0]) if len(hl_vals) > 0 else None)

    # Strategy 0 (V23): Check curated NAA metastable LUT first
    meta_key = f"{elt}{mass}m"
    try:
        from nuclear_data_unified import DECAY_LUT as _META_LUT
        if meta_key in _META_LUT:
            meta_info = _META_LUT[meta_key]
            meta_hl = meta_info.get("hl_parent")
            if meta_hl is not None and meta_hl > 0:
                names = [iso_name] * len(clusters)
                for i, hl in enumerate(cluster_hls):
                    if hl is not None and hl > 0:
                        ratio = hl / meta_hl
                        if 0.5 < ratio < 2.0:
                            names[i] = meta_key
                            logger.info(
                                f"Metastable disambiguation (registry): "
                                f"{iso_name} cluster t½={hl:.1f}s matches "
                                f"{meta_key} t½={meta_hl:.1f}s from curated LUT"
                            )
                return names
    except (ImportError, Exception):
        pass  # fall through to gamma DB / heuristic

    # Strategy 1: Check gamma DB for known metastable entries
    meta_mask = (
        (gamma_db["Element"].str.lower() == elt.lower())
        & (gamma_db["A"] == mass)
    )
    if "Metastable" in gamma_db.columns:
        meta_rows = gamma_db[meta_mask & (gamma_db["Metastable"] == True)]
    else:
        meta_rows = pd.DataFrame()

    names = [iso_name] * len(clusters)

    if not meta_rows.empty:
        # Known metastable HL from DB
        meta_hl = float(meta_rows["T1/2 (sec)"].dropna().median())
        for i, hl in enumerate(cluster_hls):
            if hl is not None and meta_hl > 0 and hl > 0:
                ratio = hl / meta_hl
                if 0.5 < ratio < 2.0:  # within 2× of known metastable HL
                    names[i] = f"{elt}{mass}m"
                    logger.info(
                        f"Metastable disambiguation: {iso_name} cluster "
                        f"t½={hl:.1f}s matches known {elt}{mass}m "
                        f"t½={meta_hl:.1f}s → renamed to {elt}{mass}m"
                    )
    else:
        # V0.9.6: Check NNDC Metastable column directly.
        # The gamma DB has a boolean 'Metastable' column for 517 confirmed
        # isomeric states. Use that instead of guessing from half-life ratios.
        _nndc_meta_mask = (
            (gamma_db["Element"].str.lower() == elt.lower())
            & (gamma_db["A"] == mass)
        )
        if "Metastable" in gamma_db.columns:
            _has_nndc_meta = gamma_db.loc[_nndc_meta_mask & (gamma_db["Metastable"] == True)]
        else:
            _has_nndc_meta = pd.DataFrame()

        if not _has_nndc_meta.empty:
            # NNDC confirms a metastable state exists — match by half-life
            _nndc_meta_hl = float(_has_nndc_meta["T1/2 (sec)"].dropna().median())
            for i, hl in enumerate(cluster_hls):
                if hl is not None and _nndc_meta_hl > 0 and hl > 0:
                    ratio = hl / _nndc_meta_hl
                    if 0.5 < ratio < 2.0:
                        names[i] = f"{elt}{mass}m"
                        logger.info(
                            f"Metastable disambiguation (NNDC Metastable=True): "
                            f"{iso_name} cluster t½={hl:.1f}s matches "
                            f"{elt}{mass}m t½={_nndc_meta_hl:.1f}s"
                        )
        else:
            # No confirmation from any source — do NOT create "m" variant.
            # Log for transparency but keep all clusters as ground state.
            valid_hls = [(i, hl) for i, hl in enumerate(cluster_hls) if hl and hl > 0]
            if len(valid_hls) >= 2:
                valid_hls.sort(key=lambda x: x[1])
                shortest_hl = valid_hls[0][1]
                longest_hl = valid_hls[-1][1]
                ratio = longest_hl / shortest_hl if shortest_hl > 0 else 1.0
                logger.info(
                    f"Metastable disambiguation: {iso_name} has "
                    f"{len(clusters)} HL clusters (ratio={ratio:.0f}×) but no "
                    f"NNDC/LUT confirmation — keeping as {iso_name} (ground state)."
                )

    return names


# =====================================================================
#  Helpers
# =====================================================================

def _empty_candidate_df() -> pd.DataFrame:
    """Return an empty DataFrame with the expected candidate schema."""
    return pd.DataFrame(columns=[
        "Spectrum", "Isotope", "PeakDomain",
        "DetectedEnergies", "Counts", "Uncertainties",
        "BranchingRatios", "HalfLife",
        "ExpectedEnergies", "ExpectedBranchingRatios",
        "ExpectedBranchingRatioUncs", "HalfLifeUnc_s",
        "IsBackground", "EscapeFlags",
    ])

def deduplicate_expected_cross_domains(
    df: pd.DataFrame,
    delta_e: float = 1.0,
) -> pd.DataFrame:
    """
    For isotopes present in both 'sub' and 'raw' domains within the same Spectrum,
    remove expected lines (and their branching ratios) that correspond to detected
    lines in the opposite domain.

    This prevents double counting the same gamma evidence across domains.
    """
    if df is None or df.empty:
        return df

    required = {
        "Spectrum", "Isotope", "PeakDomain",
        "DetectedEnergies", "ExpectedEnergies", "ExpectedBranchingRatios",
    }
    if not required.issubset(set(df.columns)):
        # If schema isn't present, do nothing rather than crashing the pipeline.
        return df

    out = df.copy()

    def _as_float_list(x) -> List[float]:
        if x is None:
            return []
        if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
            vals = list(x)
        else:
            vals = [x]
        cleaned = []
        for v in vals:
            try:
                fv = float(v)
                if np.isfinite(fv):
                    cleaned.append(fv)
            except Exception:
                continue
        return cleaned

    def _filter_expected(exp_E, exp_BR, other_detected):
        exp_E = _as_float_list(exp_E)
        exp_BR = _as_float_list(exp_BR)

        if len(exp_E) != len(exp_BR):
            # Keep only aligned pairs (truncate to shortest) rather than guessing.
            n = min(len(exp_E), len(exp_BR))
            exp_E = exp_E[:n]
            exp_BR = exp_BR[:n]

        other = _as_float_list(other_detected)
        if not exp_E or not other:
            return exp_E, exp_BR

        keep_mask = []
        for e in exp_E:
            hit_other = any(abs(e - od) <= delta_e for od in other)
            keep_mask.append(not hit_other)

        exp_E_f = [e for e, k in zip(exp_E, keep_mask) if k]
        exp_BR_f = [b for b, k in zip(exp_BR, keep_mask) if k]
        return exp_E_f, exp_BR_f

    # Group by Spectrum+Isotope, reconcile only when both domains exist.
    for (spec, iso), grp in out.groupby(["Spectrum", "Isotope"], sort=False):
        domains = set(grp["PeakDomain"].astype(str).tolist())
        if not ({"raw", "sub"} <= domains):
            continue

        sub_idx = grp.index[grp["PeakDomain"] == "sub"].tolist()
        raw_idx = grp.index[grp["PeakDomain"] == "raw"].tolist()
        if not sub_idx or not raw_idx:
            continue

        # Union of detected energies per domain (handles multiple rows/domain safely)
        sub_detected = []
        for i in sub_idx:
            sub_detected.extend(_as_float_list(out.at[i, "DetectedEnergies"]))
        raw_detected = []
        for i in raw_idx:
            raw_detected.extend(_as_float_list(out.at[i, "DetectedEnergies"]))

        # Filter expected lists for each row using opposite-domain detected union
        for i in sub_idx:
            expE, expBR = _filter_expected(
                out.at[i, "ExpectedEnergies"],
                out.at[i, "ExpectedBranchingRatios"],
                raw_detected,
            )
            out.at[i, "ExpectedEnergies"] = expE
            out.at[i, "ExpectedBranchingRatios"] = expBR

        for i in raw_idx:
            expE, expBR = _filter_expected(
                out.at[i, "ExpectedEnergies"],
                out.at[i, "ExpectedBranchingRatios"],
                sub_detected,
            )
            out.at[i, "ExpectedEnergies"] = expE
            out.at[i, "ExpectedBranchingRatios"] = expBR

    return out


# =====================================================================
#  Extended Line Search (Two-Pass Matching)
# =====================================================================

def extended_line_search(
    candidates_df: pd.DataFrame,
    peak_tables: dict,
    config: "NAAConfig",
    delta_e_ext: float = 6.0,
    sigma_match: float = 2.0,
    min_anchors: int = 1,
    method: str = "PF",
) -> Tuple[pd.DataFrame, List[dict]]:
    """
    Two-pass evidence-based line matching.

    Pass 1 already happened in build_isotope_candidates() at tight delta_e.
    Pass 2 (this function): for isotopes with >= min_anchors detected lines,
    search wider (delta_e_ext) for remaining expected lines.

    Each extended match gets a quality factor:
        q = exp(-0.5 * (offset / sigma_match)^2)
    where offset = |E_detected - E_expected|.

    Parameters
    ----------
    candidates_df : pd.DataFrame
        Output of build_isotope_candidates(). Must have:
        DetectedEnergies, Counts, Uncertainties, BranchingRatios,
        ExpectedEnergies, ExpectedBranchingRatios, EscapeFlags,
        Spectrum, Isotope.
    peak_tables : dict
        Raw peak_tables from run_peak_extraction().
    config : NAAConfig
        Pipeline config (for delta_e — the tight tolerance used in Pass 1).
    delta_e_ext : float
        Extended matching tolerance in keV (default: 6.0).
    sigma_match : float
        Gaussian width for match quality (default: 2.0 keV).
    min_anchors : int
        Minimum number of Pass 1 (tight) matches required before
        extending (default: 1).
    method : str
        Counting method key in peak_tables["counts"].

    Returns
    -------
    (augmented_df, search_log)
        augmented_df: copy of candidates with extended matches added.
            New column: MatchQualities (list parallel to DetectedEnergies)
                1.0 for anchor matches, 0 < q < 1 for extended.
        search_log: list of dicts documenting each extended match.
    """
    if candidates_df is None or candidates_df.empty:
        return candidates_df, []

    delta_e_tight = float(getattr(config, 'delta_e', 1.0) or 1.0)

    # ── Build peak lookup per spectrum: E → (counts, unc) ──
    combined = peak_tables.get("combined_peaks", {})
    counts_data = peak_tables.get("counts", {})
    if method in counts_data:
        cd = counts_data[method]
    else:
        # Case-insensitive fallback
        cd = None
        for k in counts_data:
            if k.upper() == method.upper():
                cd = counts_data[k]
                break
    if cd is None:
        logger.warning("extended_line_search: no counts data found")
        return candidates_df, []

    counts_dict, uncs_dict = cd

    peak_lookup = {}  # {spec: [(E, C, U), ...]}
    for spec in combined:
        energies = combined[spec].get("all_peaks", [])
        if isinstance(energies, np.ndarray):
            energies = energies.tolist()

        spec_counts = counts_dict.get(spec, {})
        spec_uncs = uncs_dict.get(spec, {})

        if isinstance(spec_counts, dict):
            c_arr = np.asarray(spec_counts.get("all_peaks", []), dtype=float)
        else:
            c_arr = np.asarray(spec_counts, dtype=float)

        if isinstance(spec_uncs, dict):
            u_arr = np.asarray(spec_uncs.get("all_peaks", []), dtype=float)
        else:
            u_arr = np.asarray(spec_uncs, dtype=float)

        n = min(len(energies), len(c_arr), len(u_arr))
        peak_lookup[spec] = [
            (float(energies[i]), float(c_arr[i]), float(u_arr[i]))
            for i in range(n)
        ]

    # ── Process each candidate row ──
    df = candidates_df.copy()
    search_log = []

    # Compute real Gaussian q-factors for anchor lines (Pass 1).
    # Previously all anchors got blanket q=1.0 regardless of offset.
    # Now uses q = exp(-0.5*(|dE|/σ_anchor)²) with σ_anchor = delta_e_tight.
    # Wider than sigma_match (2.0 keV) because anchors are already within
    # the matching window — we just want a gradient, not a harsh penalty.
    # At boundary (|dE|=delta_e): q≈0.61.  At |dE|=0: q=1.0.
    _sigma_anchor = max(delta_e_tight, sigma_match)
    if "MatchQualities" not in df.columns:
        _anchor_qs = []
        for _, _row in df.iterrows():
            _det = list(_row.get("DetectedEnergies") or [])
            _exp = list(_row.get("ExpectedEnergies") or [])
            if not _det or not _exp:
                _anchor_qs.append([])
                continue
            _det_arr = np.array(_det, dtype=float)
            _exp_arr = np.array(_exp, dtype=float)
            _qs = []
            for _d in _det_arr:
                _off = float(np.min(np.abs(_d - _exp_arr)))
                _qs.append(float(np.exp(-0.5 * (_off / _sigma_anchor) ** 2)))
            _anchor_qs.append(_qs)
        df["MatchQualities"] = _anchor_qs

    for idx in df.index:
        spec = str(df.at[idx, "Spectrum"])
        iso = str(df.at[idx, "Isotope"])

        det_E = list(df.at[idx, "DetectedEnergies"] or [])
        exp_E = list(df.at[idx, "ExpectedEnergies"] or [])
        exp_BR = list(df.at[idx, "ExpectedBranchingRatios"] or [])
        counts_list = list(df.at[idx, "Counts"] or [])
        uncs_list = list(df.at[idx, "Uncertainties"] or [])
        brs_list = list(df.at[idx, "BranchingRatios"] or [])
        esc_list = list(df.at[idx, "EscapeFlags"] or [])
        q_list = list(df.at[idx, "MatchQualities"] or [])

        # Require minimum anchors
        n_anchors = len(det_E)
        if n_anchors < min_anchors:
            continue

        if spec not in peak_lookup:
            continue

        peaks = peak_lookup[spec]

        # Find expected lines NOT matched at tight tolerance
        unmatched_exp = []
        for i, (eE, eBR) in enumerate(zip(exp_E, exp_BR)):
            matched = any(abs(eE - dE) <= delta_e_tight for dE in det_E)
            if not matched:
                unmatched_exp.append((i, float(eE), float(eBR)))

        if not unmatched_exp:
            continue

        # Search wider for each unmatched expected line
        extended_added = False
        for exp_idx, eE, eBR in unmatched_exp:
            best_peak = None
            best_dist = delta_e_ext + 1

            for pE, pC, pU in peaks:
                dist = abs(eE - pE)
                if dist <= delta_e_ext and dist > delta_e_tight and dist < best_dist:
                    # Don't grab peaks already in this candidate's det list
                    already_claimed = any(abs(pE - dE) <= 0.5 for dE in det_E)
                    if not already_claimed:
                        best_dist = dist
                        best_peak = (pE, pC, pU)

            if best_peak is not None:
                pE, pC, pU = best_peak
                q = float(np.exp(-0.5 * (best_dist / sigma_match) ** 2))

                det_E.append(pE)
                counts_list.append(pC)
                uncs_list.append(pU)
                brs_list.append(eBR)
                esc_list.append(0)  # unknown escape status for extended
                q_list.append(q)
                extended_added = True

                search_log.append({
                    "Spectrum": spec,
                    "Isotope": iso,
                    "E_expected": eE,
                    "E_detected": pE,
                    "Offset_keV": pE - eE,
                    "Quality_q": q,
                    "Counts": pC,
                    "Uncertainty": pU,
                    "BR_pct": eBR,
                    "SNR": pC / pU if pU > 0 else 0.0,
                })

        if extended_added:
            df.at[idx, "DetectedEnergies"] = det_E
            df.at[idx, "Counts"] = counts_list
            df.at[idx, "Uncertainties"] = uncs_list
            df.at[idx, "BranchingRatios"] = brs_list
            df.at[idx, "EscapeFlags"] = esc_list
            df.at[idx, "MatchQualities"] = q_list

    n_ext = len(search_log)
    n_iso = len(set((r["Spectrum"], r["Isotope"]) for r in search_log))
    logger.info(
        f"Extended line search: {n_ext} lines recovered "
        f"across {n_iso} (spectrum, isotope) pairs"
    )

    return df, search_log
