"""
Metrics computation for NAA isotope candidates.

Steps:
    1. _calculate_activities()   -> Activities, AvgActivity, parent info
    2. _add_snr_columns()        -> SNRs, AvgSNR
    4. _append_brmatch_score()   -> BRMatchScore
    6. _attach_parent_xs()       -> NGParent_XSth/fast, NPParent_XSth/fast

Reaction string convention (2026 cleanup):
    All reaction strings use pure ASCII: "(n,g)" and "(n,p)".
    See naa_nuclear_data.normalise_reaction() for details.
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import ast
import logging

from naa_utils import (
    get_ng_parent,
    get_np_parent,
    safe_divide,
    make_eff_cache,
    _br_to_frac,
)

from naa_nuclear_data import (
    get_natural_abundance,
    get_cross_section,
    is_background,
    RXN_NG,        # "(n,g)" — canonical ASCII
    RXN_NP,        # "(n,p)"
)

logger = logging.getLogger(__name__)


# =====================================================================
#  STEP 1: Activities + traceability metadata
# =====================================================================

def _calculate_activities(
    candidate_df: pd.DataFrame,
    eff_func: Any,
    spectra_dict: Dict[str, Any],
    nuclear_data: Dict[str, Any],
) -> pd.DataFrame:
    """
    Add:
      Activities, ActivityUncertainties, AvgActivity, AvgActivityUncertainty,
      NGParent, NPParent, NGParentAbun, NPParentAbun,
      is_background, NatAbundance
    """
    df = candidate_df.copy()

    abund = nuclear_data.get("natural_abundance", None)
    bg_set = nuclear_data.get("background_isotopes", None)
    get_eff = make_eff_cache(eff_func)

    # Background + natural abundance
    df["is_background"] = df["Isotope"].apply(
        lambda s: bool(is_background(str(s), bg_set)) if bg_set is not None else False
    )
    df["NatAbundance"] = df["Isotope"].apply(
        lambda s: float(get_natural_abundance(str(s), abund)) if abund is not None else np.nan
    )

    # Parents + parent abundances
    df["NGParent"] = df["Isotope"].apply(lambda s: get_ng_parent(str(s)))
    df["NPParent"] = df["Isotope"].apply(lambda s: get_np_parent(str(s)))

    df["NGParentAbun"] = df["NGParent"].apply(
        lambda p: float(get_natural_abundance(str(p), abund))
        if (p is not None and abund is not None) else 0.0
    )
    df["NPParentAbun"] = df["NPParent"].apply(
        lambda p: float(get_natural_abundance(str(p), abund))
        if (p is not None and abund is not None) else 0.0
    )

    def _row_activities(row: pd.Series) -> Tuple[list, list, float, float]:
        spec_label = str(row.get("Spectrum", ""))
        spec = spectra_dict.get(spec_label)

        livetime = getattr(spec, "livetime", None)
        try:
            livetime = float(livetime) if livetime is not None else np.nan
        except Exception:
            livetime = np.nan

        es = row.get("DetectedEnergies", [])
        cs = row.get("Counts", [])
        us = row.get("Uncertainties", [])
        brs = row.get("BranchingRatios", [])

        if isinstance(es, str): es = ast.literal_eval(es)
        if isinstance(cs, str): cs = ast.literal_eval(cs)
        if isinstance(us, str): us = ast.literal_eval(us)
        if isinstance(brs, str): brs = ast.literal_eval(brs)

        n = min(len(es), len(cs), len(brs))
        if n == 0 or not np.isfinite(livetime) or livetime <= 0:
            return [], [], np.nan, np.nan

        # Normalize uncertainties to length n, fill missing with Poisson sqrt(counts)
        if not isinstance(us, (list, tuple, np.ndarray)):
            us = [np.nan] * n
        else:
            us = list(us)

        if len(us) < n:
            us = us + [np.nan] * (n - len(us))
        else:
            us = us[:n]

        for i in range(n):
            try:
                ui = float(us[i])
            except Exception:
                ui = np.nan
            if not np.isfinite(ui) or ui < 0:
                us[i] = np.sqrt(max(float(cs[i]), 0.0))
            else:
                us[i] = ui


        acts = []
        auncs = []
        for i in range(n):
            E = float(es[i])
            c = float(cs[i])
            u = float(us[i])
            br = _br_to_frac(float(brs[i]))

            eff, eff_err = get_eff(E)
            denom = eff * br * livetime

            if not np.isfinite(denom) or denom <= 0 or c < 0:
                acts.append(np.nan)
                auncs.append(np.nan)
                continue

            A = c / denom

            rel2 = 0.0

            # counting term
            if c > 0 and np.isfinite(u) and u >= 0:
                rel2 += (u / c) ** 2

            # efficiency term (absolute -> relative)
            if np.isfinite(eff) and eff > 0 and np.isfinite(eff_err) and eff_err >= 0:
                rel2 += (eff_err / eff) ** 2

            dA = abs(A) * np.sqrt(rel2)

            # Optional fallback if something degenerates
            if not np.isfinite(dA):
                dA = np.nan


            acts.append(A)
            auncs.append(dA)

        w = []
        v = []
        for A, dA in zip(acts, auncs):
            if np.isfinite(A) and np.isfinite(dA) and dA > 0:
                w.append(1.0 / (dA * dA))
                v.append(A)

        if len(w) == 0:
            return acts, auncs, np.nan, np.nan

        wsum = float(np.sum(w))
        avgA = float(np.sum(np.array(w) * np.array(v)) / wsum)
        avgdA = float(np.sqrt(1.0 / wsum))
        return acts, auncs, avgA, avgdA

    out = df.apply(_row_activities, axis=1, result_type="expand")
    df["Activities"] = out[0]
    df["ActivityUncertainties"] = out[1]
    df["AvgActivity"] = out[2]
    df["AvgActivityUncertainty"] = out[3]

    return df


# =====================================================================
#  STEP 2: SNR
# =====================================================================

def _add_line_strength_sigma(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute LineStrengthSigma_i = Counts_i / Uncertainties_i per detected line.

    Diagnostic only -- NOT used to drop rows.

    Rules:
      Uncertainties_i non-finite or <= 0  -> NaN
      Counts_i non-finite                 -> NaN
      Counts_i <= 0 and uncertainty valid -> 0.0

    Adds columns:
      LineStrengthSigmas       list[float]  per-line, same length as Counts
      MedianLineStrengthSigma  float
      MaxLineStrengthSigma     float
      NLinesAbove2Sigma        int
      NLinesAbove3Sigma        int
    """
    out = df.copy()

    def _row(row):
        cs = row.get("Counts", [])
        us = row.get("Uncertainties", [])
        if isinstance(cs, str):
            cs = ast.literal_eval(cs)
        if isinstance(us, str):
            us = ast.literal_eval(us)

        n = len(cs)
        if n == 0:
            return [], np.nan, np.nan, 0, 0

        us_list = list(us) if isinstance(us, (list, tuple, np.ndarray)) else []
        while len(us_list) < n:
            us_list.append(np.nan)

        lss = []
        for i in range(n):
            try:
                c = float(cs[i])
            except (TypeError, ValueError):
                lss.append(np.nan)
                continue
            if not np.isfinite(c):
                lss.append(np.nan)
                continue
            try:
                u = float(us_list[i])
            except (TypeError, ValueError):
                u = np.nan
            if not np.isfinite(u) or u <= 0:
                lss.append(np.nan)
            elif c <= 0:
                lss.append(0.0)
            else:
                lss.append(c / u)

        finite = [x for x in lss if np.isfinite(x)]
        median_val = float(np.median(finite)) if finite else np.nan
        max_val    = float(np.max(finite))    if finite else np.nan
        n2 = int(sum(1 for x in finite if x >= 2.0))
        n3 = int(sum(1 for x in finite if x >= 3.0))
        return lss, median_val, max_val, n2, n3

    res = out.apply(_row, axis=1, result_type="expand")
    out["LineStrengthSigmas"]      = res[0]
    out["MedianLineStrengthSigma"] = res[1].astype(float)
    out["MaxLineStrengthSigma"]    = res[2].astype(float)
    out["NLinesAbove2Sigma"]       = res[3].astype(int)
    out["NLinesAbove3Sigma"]       = res[4].astype(int)
    return out


# Backward-compat alias -- keeps SNRs/AvgSNR for any existing downstream code.
def _add_snr_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Deprecated alias for _add_line_strength_sigma. Do not use in new code."""
    out = _add_line_strength_sigma(df)
    out["SNRs"]   = out["LineStrengthSigmas"]
    out["AvgSNR"] = out["MedianLineStrengthSigma"]
    return out



# =====================================================================
#  STEP 3: BR match score
# =====================================================================

def _append_brmatch_score(df: pd.DataFrame, eff_func: Any, delta_e: float) -> pd.DataFrame:
    """Add BRMatchScore: fraction of expected BR covered by detected peaks."""
    out = df.copy()

    def _score(row: pd.Series) -> float:
        detE = row.get("DetectedEnergies", [])
        expE = row.get("ExpectedEnergies", [])
        expBR = row.get("ExpectedBranchingRatios", [])

        if isinstance(detE, str): detE = ast.literal_eval(detE)
        if isinstance(expE, str): expE = ast.literal_eval(expE)
        if isinstance(expBR, str): expBR = ast.literal_eval(expBR)

        if not detE or not expE or not expBR:
            return 0.0

        detE_arr = np.array([float(e) for e in detE], dtype=float)
        expE_arr = np.array([float(e) for e in expE], dtype=float)
        expW_arr = np.array([_br_to_frac(float(b)) for b in expBR], dtype=float)

        total = float(np.sum(expW_arr))
        if total <= 0:
            return 0.0

        matched = 0.0
        for E, w in zip(expE_arr, expW_arr):
            if w <= 0:
                continue
            if np.any(np.abs(detE_arr - E) <= float(delta_e)):
                matched += w

        return float(np.clip(matched / total, 0.0, 1.0))

    out["BRMatchScore"] = out.apply(_score, axis=1)
    return out


# =====================================================================
#  STEP 4: Parent XS attachment
# =====================================================================

def _attach_parent_xs(df: pd.DataFrame, nuclear_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Add NGParent_XSth, NGParent_XSfast, NPParent_XSth, NPParent_XSfast.

    Uses ASCII canonical reaction strings: "(n,g)" and "(n,p)".
    get_cross_section() handles normalisation internally, so even if old
    LUT CSVs have garbled gamma chars they'll still match.
    """
    out = df.copy()
    xs_lut = nuclear_data.get("xs_lut", None)

    if xs_lut is None or (hasattr(xs_lut, "empty") and xs_lut.empty):
        out["NGParent_XSth"] = np.nan
        out["NGParent_XSfast"] = np.nan
        out["NPParent_XSth"] = np.nan
        out["NPParent_XSfast"] = np.nan
        return out

    def _xs(parent: Optional[str], reaction: str, energy: str) -> float:
        if parent is None:
            return np.nan
        try:
            return float(get_cross_section(xs_lut, isotope=str(parent), reaction=reaction, energy=energy))
        except Exception:
            return np.nan

    # FIX: Use ASCII "(n,g)" instead of garbled Unicode gamma
    out["NGParent_XSth"]   = out["NGParent"].apply(lambda p: _xs(p, RXN_NG, "thermal"))
    out["NGParent_XSfast"] = out["NGParent"].apply(lambda p: _xs(p, RXN_NG, "fast"))
    out["NPParent_XSth"]   = out["NPParent"].apply(lambda p: _xs(p, RXN_NP, "thermal"))
    out["NPParent_XSfast"] = out["NPParent"].apply(lambda p: _xs(p, RXN_NP, "fast"))

    return out