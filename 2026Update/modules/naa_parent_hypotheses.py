"""
naa_parent_hypotheses.py
========================
Parent Hypothesis Expansion -- XS attachment + pathway expansion + rate metric.

Takes bucket filter traceable_ground survivors and produces one row per viable
production pathway.  Nothing is dropped.  ParentRateProxy is a metric
column that scoring can weight however it wants.

What it does
------------
  Step A: Attach cross-sections
          NGParent_XSth, NGParent_XSfast, NPParent_XSth, NPParent_XSfast
          are looked up from nuclear_data["xs_lut"] for every parent.
          Calls ensure_xs_coverage() first so missing parents are scraped
          from JAEA and cached.

  Step B: Expand hypotheses
          Each (Spectrum, Isotope) becomes one row per viable pathway:
            - (n,gamma) row if NGParent has abundance > 0
            - (n,p) row    if NPParent has abundance > 0
            - metastable row for metastable isotopes
            - unknown row   if no parent data exists
          A single isotope with both pathways gets TWO rows.

  Step C: Compute ParentRateProxy on every row as a metric
          rate = ParentAbun * XS_eff
          XS_eff = (phi_th * XSth + phi_fast * XSfast) / (phi_th + phi_fast)
          This is informational -- nothing is gated on it.

Usage
-----
    from naa_filter import bucket_filter
    from naa_parent_hypotheses import expand_parent_hypotheses, print_expansion_summary

    p1 = bucket_filter(candidates_df, nuclear_data)
    result = expand_parent_hypotheses(p1, nuclear_data, config)

    hypotheses_df = result.expanded_df   # feed to scoring
    print_expansion_summary(result)

Output columns added per row
-----------------------------
    ParentType       : "n,gamma" | "n,p" | "metastable" | "unknown"
    Hypothesis       : "{Iso}_ng" | "{Iso}_np" | "{Iso}_meta" | "{Iso}_unknown"
    ParentIsotope    : parent nuclide for THIS pathway
    XSth             : thermal XS for THIS pathway's parent (barns)
    XSfast           : fast XS for THIS pathway's parent (barns)
    ParentAbun       : isotopic abundance of THIS pathway's parent (fraction)
    ParentRateProxy  : flux-weighted rate metric (not a cut!)

Dependencies
------------
    naa_nuclear_data -- ensure_xs_coverage, get_cross_section
    naa_config       -- NAAConfig
    numpy, pandas
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, NamedTuple, Optional, Union

import numpy as np
import pandas as pd

from naa_nuclear_data import (
    ensure_xs_coverage,
    get_cross_section,
    save_xs_lut_updates,
    _build_element_z_map,
)
from nuclear_data_unified import compute_reaction_qvalue
from naa_utils import parse_isotope

logger = logging.getLogger(__name__)


# =====================================================================
#  Reaction-string normaliser (kills the gamma encoding nightmare)
# =====================================================================

# All known garbled representations of the gamma character (U+03B3)
_GAMMA_VARIANTS = re.compile(
    r"["
    r"\u03b3"           # gamma -- correct Unicode
    r"\u00ce\u00b3"     # UTF-8 bytes read as Latin-1
    r"\u00c3\u0178\u00c2\u00b3"  # triple-encoded
    r"\u00c3\u008e\u00c2\u00b3"  # another triple variant
    r"]+"
)

RXN_NG = "(n,g)"      # canonical internal form for (n,gamma)
RXN_NP = "(n,p)"      # already ASCII-safe


def normalise_reaction(rxn: str) -> str:
    """
    Collapse any encoding variant of (n,gamma) into canonical ASCII '(n,g)'.
    Pure ASCII strings like '(n,p)' pass through unchanged.
    """
    if not isinstance(rxn, str):
        return str(rxn)

    low = rxn.strip().lower()
    if low in ("(n,g)", "(n,gamma)", "ng", "n,g"):
        return RXN_NG
    if low in ("(n,p)", "np", "n,p"):
        return RXN_NP

    if _GAMMA_VARIANTS.search(rxn):
        return RXN_NG
    if "gamma" in low:
        return RXN_NG

    return rxn


# =====================================================================
#  Return type
# =====================================================================

class HypothesisResult(NamedTuple):
    """
    Output of expand_parent_hypotheses().

    Attributes
    ----------
    expanded_df : pd.DataFrame
        One row per (Spectrum, Isotope, ParentType) hypothesis.
        No rows are dropped -- everything from bucket filter is preserved.
        Columns added: ParentType, Hypothesis, ParentIsotope,
        XSth, XSfast, ParentAbun, ParentRateProxy,
        NGParent_XSth, NGParent_XSfast, NPParent_XSth, NPParent_XSfast.

    xs_coverage : dict
        Diagnostic counts: ng_xs_count, np_xs_count, total_rows, etc.

    rate_range : tuple[float, float] | None
        (min, max) of ParentRateProxy across all rows, or None if empty.

    chain_cache : dict
        Pre-computed cross-section lookups from hypothesis expansion.
        Keyed by (parent_isotope, reaction, energy) -> float XS value.
        Can be passed to compute_all_fom() / compute_element_fom() in
        naa_matrix_priors to avoid redundant get_cross_section() calls.
    """
    expanded_df: pd.DataFrame
    xs_coverage: dict
    rate_range: Optional[tuple]
    chain_cache: dict


# =====================================================================
#  Helpers
# =====================================================================

def _safe_float(val, default=None):
    """Convert to float, returning default for NaN/None/non-numeric."""
    if val is None:
        return default
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def compute_parent_rate(
    xs_th: float,
    xs_fast: float,
    abun: float,
    phi_th: float = 1.0,
    phi_fast: float = 0.0,
) -> float:
    """
    Flux-weighted reaction rate proxy.

    rate = ParentAbun * XS_eff
    XS_eff = (phi_th * XSth + phi_fast * XSfast) / (phi_th + phi_fast)

    Returns NaN when data is insufficient.
    """
    if not np.isfinite(abun) or abun <= 0:
        return np.nan
    if not np.isfinite(xs_th):
        xs_th = 0.0
    if not np.isfinite(xs_fast):
        xs_fast = 0.0
    if xs_th == 0.0 and xs_fast == 0.0:
        return np.nan

    phi_sum = max(phi_th + phi_fast, 1e-20)
    xs_eff = (phi_th * xs_th + phi_fast * xs_fast) / phi_sum
    rate = abun * xs_eff
    return float(rate) if np.isfinite(rate) and rate > 0 else np.nan


# =====================================================================
#  Step A: XS attachment
# =====================================================================

def _normalise_xs_lut_reactions(xs_lut: pd.DataFrame) -> pd.DataFrame:
    """Normalise the reaction column in the XS LUT to ASCII."""
    if xs_lut is None or xs_lut.empty:
        return xs_lut
    if "reaction" not in xs_lut.columns:
        return xs_lut
    out = xs_lut.copy()
    out["reaction"] = out["reaction"].apply(normalise_reaction)
    return out


def _attach_parent_xs(
    df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Add NGParent_XSth, NGParent_XSfast, NPParent_XSth, NPParent_XSfast.

    Uses normalised ASCII reaction strings so the gamma encoding
    mismatch between files can never cause silent NaN results.

    Performance: pre-builds a dict cache of all unique parents → XS values,
    then uses fast dict lookup in .apply() instead of per-row DataFrame search.
    """
    out = df.copy()
    xs_lut = nuclear_data.get("xs_lut", None)

    if xs_lut is None or (hasattr(xs_lut, "empty") and xs_lut.empty):
        if verbose:
            print("  [!] xs_lut is empty or missing -- all XS columns will be NaN")
        for col in ("NGParent_XSth", "NGParent_XSfast", "NPParent_XSth", "NPParent_XSfast"):
            out[col] = np.nan
        return out, {}

    xs_lut = _normalise_xs_lut_reactions(xs_lut)

    # ── Pre-cache: lookup all unique parents ONCE, store in dict ──
    all_parents = set()
    for col in ("NGParent", "NPParent"):
        if col in out.columns:
            all_parents |= set(
                str(p) for p in out[col].dropna().unique()
                if not (isinstance(p, float) and np.isnan(p))
            )

    if verbose:
        print(f"\n  Looking up XS for {len(all_parents)} unique parents (pre-cached)...")

    xs_cache = {}
    for parent in all_parents:
        for rxn in (RXN_NG, RXN_NP):
            for eng in ("thermal", "fast"):
                try:
                    val = float(get_cross_section(
                        xs_lut, isotope=parent,
                        reaction=rxn, energy=eng
                    ))
                except Exception:
                    val = np.nan
                xs_cache[(parent, rxn, eng)] = val

    if verbose:
        n_valid = sum(1 for v in xs_cache.values() if np.isfinite(v))
        print(f"  Pre-cached {len(xs_cache)} lookups ({n_valid} valid values)")

    # ── Fast dict-based apply ──
    def _xs_fast(parent, rxn, eng):
        if parent is None or (isinstance(parent, float) and np.isnan(parent)):
            return np.nan
        return xs_cache.get((str(parent), rxn, eng), np.nan)

    out["NGParent_XSth"]   = out["NGParent"].apply(lambda p: _xs_fast(p, RXN_NG, "thermal"))
    out["NGParent_XSfast"] = out["NGParent"].apply(lambda p: _xs_fast(p, RXN_NG, "fast"))
    out["NPParent_XSth"]   = out["NPParent"].apply(lambda p: _xs_fast(p, RXN_NP, "thermal"))
    out["NPParent_XSfast"] = out["NPParent"].apply(lambda p: _xs_fast(p, RXN_NP, "fast"))

    return out, xs_cache


def _attach_xs_with_coverage(
    df: pd.DataFrame,
    nuclear_data: Dict[str, Any],
    config: "NAAConfig",
    verbose: bool = False,
) -> tuple:
    """
    Attach XS columns and return a coverage diagnostic dict.

    Calls ensure_xs_coverage() first to fill LUT gaps from JAEA,
    normalises reaction strings, then does the lookup.
    """
    # Normalise existing LUT
    xs_lut = nuclear_data.get("xs_lut", pd.DataFrame())
    if not xs_lut.empty and "reaction" in xs_lut.columns:
        nuclear_data["xs_lut"] = _normalise_xs_lut_reactions(xs_lut)

    if verbose:
        print(f"\n{'-'*72}")
        print(f"  STEP A: CROSS-SECTION ATTACHMENT")
        n_iso = df["Isotope"].nunique() if "Isotope" in df.columns else "?"
        print(f"  {len(df)} rows  |  {n_iso} unique isotopes")
        print(f"{'-'*72}")

    # Fill LUT gaps via JAEA scrape
    nuclear_data = ensure_xs_coverage(
        df, nuclear_data, config,
        reactions=(RXN_NG, RXN_NP),
        energies=("thermal", "fast"),
        verbose=verbose,
    )

    # Re-normalise after potential update
    xs_lut = nuclear_data.get("xs_lut", pd.DataFrame())
    if not xs_lut.empty and "reaction" in xs_lut.columns:
        nuclear_data["xs_lut"] = _normalise_xs_lut_reactions(xs_lut)

    # Attach columns
    df, xs_cache = _attach_parent_xs(df, nuclear_data, verbose=verbose)

    # Coverage stats
    def _valid_xs(col: str) -> int:
        if col not in df.columns:
            return 0
        return int(df[col].apply(
            lambda x: isinstance(x, (int, float)) and np.isfinite(x) and x > 0
        ).sum())

    coverage = {
        "total_rows":    len(df),
        "ng_xs_count":   _valid_xs("NGParent_XSth"),
        "np_xs_count":   _valid_xs("NPParent_XSth"),
        "ng_fast_count": _valid_xs("NGParent_XSfast"),
        "np_fast_count": _valid_xs("NPParent_XSfast"),
    }

    if verbose:
        _print_xs_table(df)
    else:
        logger.info(
            f"  XS coverage: NG_th={coverage['ng_xs_count']}/{coverage['total_rows']}  "
            f"NP_th={coverage['np_xs_count']}/{coverage['total_rows']}"
        )

    return df, coverage, xs_cache


# =====================================================================
#  XS table printing
# =====================================================================

def _fmt_xs(val) -> str:
    try:
        f = float(val)
        return f"{f:>9.3g}" if np.isfinite(f) and f > 0 else "        --"
    except (TypeError, ValueError):
        return "        --"


def _print_xs_table(df: pd.DataFrame) -> None:
    """Print a per-isotope cross-section summary table."""
    xs_cols = ["NGParent_XSth", "NGParent_XSfast", "NPParent_XSth", "NPParent_XSfast"]
    for col in xs_cols:
        if col not in df.columns:
            df = df.copy()
            df[col] = np.nan

    key_cols = [c for c in
                ["Isotope", "NGParent", "NGParent_XSth", "NGParent_XSfast",
                 "NPParent", "NPParent_XSth", "NPParent_XSfast"]
                if c in df.columns]
    iso_df = (df[key_cols]
              .drop_duplicates(subset=["Isotope"])
              .sort_values("Isotope")
              .reset_index(drop=True))

    hdr = (
        f"  {'Isotope':<12}  {'NGParent':<10}  "
        f"{'NG_th(b)':>9}  {'NG_fast(b)':>10}  "
        f"{'NPParent':<10}  "
        f"{'NP_th(b)':>9}  {'NP_fast(b)':>10}"
    )
    sep = "  " + "-" * (len(hdr) - 2)
    print(hdr)
    print(sep)

    n_ng = n_np = n_ng_fast = n_np_fast = 0
    for _, row in iso_df.iterrows():
        ng_par  = str(row.get("NGParent") or "--")
        np_par  = str(row.get("NPParent") or "--")
        ng_th   = _fmt_xs(row.get("NGParent_XSth"))
        ng_fast = _fmt_xs(row.get("NGParent_XSfast"))
        np_th   = _fmt_xs(row.get("NPParent_XSth"))
        np_fast = _fmt_xs(row.get("NPParent_XSfast"))
        try:
            if np.isfinite(float(row.get("NGParent_XSth", np.nan))) and float(row["NGParent_XSth"]) > 0:
                n_ng += 1
        except Exception:
            pass
        try:
            if np.isfinite(float(row.get("NGParent_XSfast", np.nan))) and float(row["NGParent_XSfast"]) > 0:
                n_ng_fast += 1
        except Exception:
            pass
        try:
            if np.isfinite(float(row.get("NPParent_XSth", np.nan))) and float(row["NPParent_XSth"]) > 0:
                n_np += 1
        except Exception:
            pass
        try:
            if np.isfinite(float(row.get("NPParent_XSfast", np.nan))) and float(row["NPParent_XSfast"]) > 0:
                n_np_fast += 1
        except Exception:
            pass
        print(
            f"  {str(row['Isotope']):<12}  {ng_par:<10}  "
            f"{ng_th:>9}  {ng_fast:>10}  "
            f"{np_par:<10}  "
            f"{np_th:>9}  {np_fast:>10}"
        )

    print(sep)
    print(
        f"  Coverage -> NG_th: {n_ng}/{len(iso_df)}  NG_fast: {n_ng_fast}/{len(iso_df)}  "
        f"NP_th: {n_np}/{len(iso_df)}  NP_fast: {n_np_fast}/{len(iso_df)}  "
        f"(-- = not found in xs_lut)"
    )
    print()


# =====================================================================
#  Step B: Hypothesis expansion
# =====================================================================

def _expand_hypotheses(df: pd.DataFrame,
                       max_neutron_energy_MeV: float = 0.0,
                       ) -> pd.DataFrame:
    """
    Expand each (Spectrum, Isotope) into one row per viable production
    pathway.  Nothing is dropped (unless blocked by threshold gate).

    Pathway rules:
      - NGParent has abundance > 0  -->  emit (n,gamma) row
      - NPParent has abundance > 0  -->  emit (n,p) row
        UNLESS E_thr > max_neutron_energy_MeV (threshold gate)
      - Both viable                 -->  emit BOTH rows
      - Metastable isotope          -->  emit metastable row
      - No parent data              -->  emit unknown row
    """
    # Build element→Z map once for threshold energy computation
    _z_map = None
    if max_neutron_energy_MeV > 0:
        _z_map = _build_element_z_map()

    records = []
    blocked_log = []

    for _, row in df.iterrows():
        base = row.to_dict()
        iso = str(base.get("Isotope", ""))
        is_meta = iso.endswith("m")
        bucket = base.get("Bucket", "")

        if is_meta or bucket == "traceable_meta":
            meta_row = base.copy()
            meta_row.update({
                "ParentType":     "metastable",
                "ParentIsotope":  iso.rstrip("m"),
                "XSth":           np.nan,
                "XSfast":         np.nan,
                "ParentAbun":     np.nan,
                "Hypothesis":     f"{iso}_meta",
            })
            records.append(meta_row)
            continue

        expanded = False

        # -- (n,gamma) pathway --
        ng_abun = _safe_float(base.get("NGParentAbun"))
        if ng_abun is not None and ng_abun > 0:
            ng = base.copy()
            ng.update({
                "ParentType":     "n,gamma",
                "ParentIsotope":  base.get("NGParent"),
                "XSth":           _safe_float(base.get("NGParent_XSth")),
                "XSfast":         _safe_float(base.get("NGParent_XSfast")),
                "ParentAbun":     ng_abun,
                "Hypothesis":     f"{iso}_ng",
            })
            records.append(ng)
            expanded = True

        # -- (n,p) pathway with threshold energy gate --
        np_abun = _safe_float(base.get("NPParentAbun"))
        if np_abun is not None and np_abun > 0:
            _np_blocked = False
            if max_neutron_energy_MeV > 0 and _z_map is not None:
                np_parent = base.get("NPParent")
                if np_parent:
                    _elt, _A, _ = parse_isotope(str(np_parent))
                    if _elt and _A:
                        _Z = _z_map.get(_elt)
                        if _Z is not None:
                            _Q = compute_reaction_qvalue(_Z, _A, "(n,p)")
                            if _Q is not None and _Q < 0:
                                _E_thr_MeV = (-_Q / 1000.0) * (_A + 1) / _A
                                if _E_thr_MeV > max_neutron_energy_MeV:
                                    _np_blocked = True
                                    blocked_log.append(
                                        f"Blocked {iso} via {np_parent}(n,p): "
                                        f"E_thr={_E_thr_MeV:.1f} MeV "
                                        f"> max={max_neutron_energy_MeV:.1f} MeV"
                                    )

            if not _np_blocked:
                npv = base.copy()
                npv.update({
                    "ParentType":     "n,p",
                    "ParentIsotope":  base.get("NPParent"),
                    "XSth":           _safe_float(base.get("NPParent_XSth")),
                    "XSfast":         _safe_float(base.get("NPParent_XSfast")),
                    "ParentAbun":     np_abun,
                    "Hypothesis":     f"{iso}_np",
                })
                records.append(npv)
                expanded = True

        # -- fallback --
        if not expanded:
            fallback = base.copy()
            fallback.update({
                "ParentType":     "unknown",
                "ParentIsotope":  np.nan,
                "XSth":           np.nan,
                "XSfast":         np.nan,
                "ParentAbun":     np.nan,
                "Hypothesis":     f"{iso}_unknown",
            })
            records.append(fallback)

    # Log blocked hypotheses
    for msg in blocked_log:
        logger.info(f"  {msg}")

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records)


# =====================================================================
#  Step C: Compute ParentRateProxy as a metric
# =====================================================================

def _compute_rate_column(
    df: pd.DataFrame,
    phi_th: float,
    phi_fast: float,
) -> pd.DataFrame:
    """
    Add ParentRateProxy column to every row.  Pure metric, no gate.
    """
    out = df.copy()

    is_meta = out.get("ParentType", pd.Series(dtype=str)).eq("metastable")

    out["ParentRateProxy"] = np.nan
    non_meta = ~is_meta
    if non_meta.any():
        out.loc[non_meta, "ParentRateProxy"] = out.loc[non_meta].apply(
            lambda r: compute_parent_rate(
                xs_th=_safe_float(r.get("XSth"), np.nan) or np.nan,
                xs_fast=_safe_float(r.get("XSfast"), np.nan) or np.nan,
                abun=_safe_float(r.get("ParentAbun"), np.nan) or np.nan,
                phi_th=phi_th,
                phi_fast=phi_fast,
            ),
            axis=1,
        )
    return out


# =====================================================================
#  Public API
# =====================================================================

def expand_parent_hypotheses(
    phase1_input: Union[pd.DataFrame, Any],
    nuclear_data: Dict[str, Any],
    config: "NAAConfig",
    verbose: bool = True,
) -> HypothesisResult:
    """
    Expand bucket filter survivors into parent hypotheses with XS + rate metrics.

    Parameters
    ----------
    phase1_input : DataFrame or BucketFilterResult
        If BucketFilterResult, uses .traceable_ground.
        If DataFrame, uses it directly.
    nuclear_data : dict
        Must contain 'xs_lut' DataFrame.
    config : NAAConfig
        Must have flux_thermal, flux_fast.
    verbose : bool
        Print diagnostic tables.

    Returns
    -------
    HypothesisResult
        .expanded_df    -- one row per hypothesis (no drops)
        .xs_coverage    -- diagnostic dict
        .rate_range     -- (min, max) of ParentRateProxy or None
    """
    # -- unpack bucket filter input --
    if hasattr(phase1_input, "traceable_ground"):
        df = phase1_input.traceable_ground.copy()
    elif isinstance(phase1_input, pd.DataFrame):
        df = phase1_input.copy()
    else:
        raise TypeError(
            f"Expected DataFrame or BucketFilterResult, got {type(phase1_input)}"
        )

    n_in_raw = len(df)
    if df.empty:
        logger.warning("Received empty DataFrame -- nothing to expand.")
        return HypothesisResult(
            expanded_df=df, xs_coverage={}, rate_range=None, chain_cache={}
        )

    # -- dedup (Spectrum, Isotope) --
    # Bucket filter may pass multiple rows for the same isotope in the same
    # spectrum (e.g. from different peaks).  Parent metadata is identical
    # across these rows, so we collapse to one per (Spectrum, Isotope).
    # Keep the row with the most matched lines (strongest gamma evidence).
    if "Spectrum" in df.columns and "Isotope" in df.columns:
        before = len(df)
        sort_col = "MatchedExpLines" if "MatchedExpLines" in df.columns else None
        if sort_col:
            df = (df.sort_values(sort_col, ascending=False)
                    .drop_duplicates(subset=["Spectrum", "Isotope"], keep="first")
                    .reset_index(drop=True))
        else:
            df = (df.drop_duplicates(subset=["Spectrum", "Isotope"], keep="first")
                    .reset_index(drop=True))
        n_dedup = before - len(df)
        if n_dedup > 0:
            logger.info(
                f"  Deduped {n_dedup} duplicate (Spectrum, Isotope) rows "
                f"({before} -> {len(df)})"
            )

    n_in = len(df)
    logger.info(f"Parent hypothesis expansion: {n_in} input rows (from {n_in_raw} raw)")

    # -- validate flux --
    phi_th  = getattr(config, "flux_thermal", 0.0) or 0.0
    phi_fast = getattr(config, "flux_fast", 0.0) or 0.0
    if phi_th <= 0 and phi_fast <= 0:
        raise ValueError(
            "Both flux_thermal and flux_fast are zero or unset.\n"
            "  e.g. config.flux_thermal = 1e12   # n/cm^2/s"
        )

    # -- Step A: attach cross-sections --
    logger.info("Step A: Attaching parent cross-sections...")
    df, coverage, xs_cache = _attach_xs_with_coverage(df, nuclear_data, config, verbose=verbose)

    # -- Step B: expand hypotheses --
    _max_neut_E = getattr(config, "max_neutron_energy", 0.0) or 0.0
    logger.info("Step B: Expanding parent hypotheses...")
    expanded = _expand_hypotheses(df, max_neutron_energy_MeV=_max_neut_E)
    logger.info(f"  {n_in} input rows -> {len(expanded)} hypothesis rows")

    # -- Step C: compute rate proxy --
    logger.info("Step C: Computing ParentRateProxy metric...")
    expanded = _compute_rate_column(expanded, phi_th, phi_fast)

    # -- rate range --
    rates = expanded["ParentRateProxy"].dropna()
    rate_range = (float(rates.min()), float(rates.max())) if len(rates) > 0 else None

    return HypothesisResult(
        expanded_df=expanded,
        xs_coverage=coverage,
        rate_range=rate_range,
        chain_cache=xs_cache,
    )


# =====================================================================
#  Summary printer
# =====================================================================

def print_expansion_summary(
    result: HypothesisResult,
    n_in: Optional[int] = None,
) -> None:
    """
    Print a human-readable summary of the hypothesis expansion.
    """
    df = result.expanded_df
    cov = result.xs_coverage

    n_after = len(df)
    if n_in is None:
        n_in = cov.get("total_rows", "--")

    print()
    print("=" * 60)
    print("  PARENT HYPOTHESIS EXPANSION SUMMARY")
    print("=" * 60)
    print(f"  Bucket filter input rows:  {n_in}")
    print(f"  Hypothesis rows:     {n_after}")
    print()

    # XS coverage
    if cov:
        ng_ = cov.get("ng_xs_count", 0)
        ng_f = cov.get("ng_fast_count", 0)
        np_ = cov.get("np_xs_count", 0)
        np_f = cov.get("np_fast_count", 0)
        total = cov.get("total_rows", n_after)
        print(f"  XS coverage (pre-expansion, {total} rows):")
        print(f"    NG thermal XS:  {ng_}/{total}")
        print(f"    NG fast XS:     {ng_f}/{total}")
        note = "  (expected: n,p is a threshold reaction)" if np_ == 0 else ""
        print(f"    NP thermal XS:  {np_}/{total}{note}")
        print(f"    NP fast XS:     {np_f}/{total}")
    print()

    # Rate proxy stats
    rates = df["ParentRateProxy"].dropna()
    if len(rates) > 0:
        print(f"  ParentRateProxy computed: {len(rates)}/{n_after} rows")
        lo, hi = rates.min(), rates.max()
        print(f"  Rate range: {lo:.2e} -- {hi:.2e}")
        print(f"  Rate median: {rates.median():.2e}")
    else:
        print("  ParentRateProxy: no finite values computed")
    print()

    # ParentType breakdown
    if "ParentType" in df.columns:
        print("  ParentType breakdown:")
        for pt, count in df["ParentType"].value_counts().items():
            print(f"    {pt:<15}: {count}")
    print()

    # Per-spectrum breakdown
    if "Spectrum" in df.columns:
        print("  Hypotheses per spectrum:")
        for spec in sorted(df["Spectrum"].unique()):
            sdf = df[df["Spectrum"] == spec]
            n_iso = sdf["Isotope"].nunique() if "Isotope" in sdf.columns else "?"
            print(f"    {spec}: {len(sdf)} rows, {n_iso} unique isotopes")
    print()

    # Dual-pathway isotopes (the interesting ones)
    if "Hypothesis" in df.columns and "Spectrum" in df.columns:
        pathway_counts = df.groupby(["Spectrum", "Isotope"]).size()
        n_dual = int((pathway_counts > 1).sum())
        n_single = int((pathway_counts == 1).sum())
        if n_dual > 0:
            print(f"  Dual-pathway isotopes: {n_dual} (Spectrum, Isotope) pairs")
            print(f"  Single-pathway:        {n_single}")
            # Show a few genuine dual-pathway examples (ng + np)
            duals = pathway_counts[pathway_counts > 1].head(8)
            print(f"    Examples:")
            for (spec, iso), cnt in duals.items():
                rows = df[(df["Spectrum"] == spec) & (df["Isotope"] == iso)]
                parts = []
                for _, r in rows.iterrows():
                    rate = r.get("ParentRateProxy", np.nan)
                    rate_s = f"{rate:.2e}" if np.isfinite(rate) else "NaN"
                    parent = r.get("ParentIsotope", "?")
                    parts.append(f"{r['ParentType']}({parent})={rate_s}")
                print(f"      {spec}/{iso}: {', '.join(parts)}")

        # Sanity: check for duplicate (Spectrum, Isotope, ParentType)
        trip_counts = df.groupby(["Spectrum", "Isotope", "ParentType"]).size()
        n_trip_dup = int((trip_counts > 1).sum())
        if n_trip_dup > 0:
            print(f"\n  WARNING: {n_trip_dup} (Spectrum, Isotope, ParentType) duplicates!")
            print(f"    This means bucket filter input had duplicate (Spectrum, Isotope) rows.")
            print(f"    The dedup step should have caught these -- check input data.")

    print("=" * 60)