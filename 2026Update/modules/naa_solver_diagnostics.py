"""
naa_solver_diagnostics.py
=========================
Standalone diagnostic utilities for inspecting SolverResult objects
from naa_iterative_solver.  Each function takes a SolverResult or a
scored DataFrame and returns a figure, DataFrame, or summary dict.

Usage
-----
    from naa_solver_diagnostics import (
        plot_convergence_history,
        identify_oscillating_hypotheses,
        score_dimension_breakdown,
        veto_summary,
        convergence_quality_report,
    )

    # After running the pipeline:
    plot_convergence_history(result.solver_results)
    osc = identify_oscillating_hypotheses(result.solver_results)
    breakdown = score_dimension_breakdown(result.scored_df, solver_cfg.normalized_weights())
    vetoed = veto_summary(result.scored_df, solver_cfg)
    report = convergence_quality_report(result.solver_results)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ── Score column names (canonical order) ──
SCORE_COLUMNS = [
    "S1_ActivityConsistency",
    "S2_BRMatch",
    "S3_ActivityRobustness",
    "S4_SignalStrength",
    "S5_BRepsilonCorrelation",
    "S6_TimingPlausibility",
    "S7_ParentPlausibility",
    "S8_DecayConsistency",
    "S9_ProductionRate",
    "S10_MetastableFeeding",
    "S11_SignalCoverage",
    "S12_AssignedCountMass",
    "S_deconv_CountCompetition",
    "S_matrix",
]

# Map column names to weight keys
_COL_TO_WEIGHT_KEY = {
    "S1_ActivityConsistency": "S1",
    "S2_BRMatch": "S2",
    "S3_ActivityRobustness": "S3",
    "S4_SignalStrength": "S4",
    "S5_BRepsilonCorrelation": "S5",
    "S6_TimingPlausibility": "S6",
    "S7_ParentPlausibility": "S7",
    "S8_DecayConsistency": "S8",
    "S9_ProductionRate": "S9",
    "S10_MetastableFeeding": "S10",
    "S11_SignalCoverage": "S11",
    "S12_AssignedCountMass": "S12",
    "S_deconv_CountCompetition": "S_deconv",
    "S_matrix": "S_matrix",
}


def _hyp_to_isotope(hyp: str) -> str:
    """Extract readable isotope name from hypothesis key."""
    base = re.sub(r"_(ng|np|na|n2n|it|bp)$", "", hyp)
    m = re.match(r"^([A-Z][a-z]?)(\d+)(.*)$", base)
    if m:
        return f"{m.group(1)}-{m.group(2)}{m.group(3)}"
    return base


# =====================================================================
#  1. Convergence history plot
# =====================================================================

def plot_convergence_history(
    result,
    top_n: int = 25,
    figsize: Tuple[float, float] = (16, 10),
    highlight_isotopes: Optional[List[str]] = None,
) -> Any:
    """
    Plot confidence traces over EM iterations.

    Parameters
    ----------
    result : SolverResult
        Output of iterative_solve().
    top_n : int
        Number of highest-final-confidence traces to show (default 25).
    figsize : tuple
        Figure size.
    highlight_isotopes : list of str, optional
        Isotope names to draw in bold (case-insensitive substring match).

    Returns
    -------
    matplotlib Figure, or None if matplotlib is unavailable.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available.")
        return None

    history = result.history
    if not history:
        print("No iteration history available.")
        return None

    n_iters = len(history)
    iters_x = list(range(n_iters))

    # Build {key: [conf per iter]}
    all_keys = set()
    for snap in history:
        all_keys.update(snap.confidence_values.keys())

    trajectories = {}
    for key in all_keys:
        trajectories[key] = [
            snap.confidence_values.get(key, np.nan) for snap in history
        ]

    # Final confidence for ranking
    final_conf = {
        k: next((v for v in reversed(vals) if np.isfinite(v)), 0.0)
        for k, vals in trajectories.items()
    }

    # Highlight set
    highlight_set = set()
    if highlight_isotopes:
        for h_iso in highlight_isotopes:
            for key in all_keys:
                if h_iso.lower() in key.lower():
                    highlight_set.add(key)

    # Confident keys (above valley)
    confident_keys = set()
    if hasattr(result, "confident_df") and not result.confident_df.empty:
        for _, row in result.confident_df.iterrows():
            hyp = str(row.get("Hypothesis", row.get("Isotope", "?")))
            spec = str(row.get("Spectrum", "?"))
            confident_keys.add(f"{hyp}|{spec}")

    # Top N by final confidence
    top_keys = sorted(final_conf, key=final_conf.get, reverse=True)[:top_n]
    top_set = set(top_keys)

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle("EM Solver Convergence Diagnostics", fontsize=14, fontweight="bold")

    # ── Panel 1: Confidence trajectories ──
    ax1 = axes[0, 0]
    for key, traj in trajectories.items():
        is_top = key in top_set
        is_hl = key in highlight_set
        is_conf = key in confident_keys

        if is_hl:
            color = "tab:green" if is_conf else "tab:orange"
            alpha, lw, zorder = 0.9, 2.5, 10
        elif is_top:
            color = "tab:blue" if is_conf else "tab:red"
            alpha, lw, zorder = 0.6, 1.2, 5
        else:
            color = "tab:blue" if is_conf else "tab:red"
            alpha, lw, zorder = 0.08, 0.4, 1

        ax1.plot(iters_x, traj, color=color, alpha=alpha, lw=lw, zorder=zorder)

        if is_hl:
            label_text = key.split("|")[0]
            last_val = final_conf.get(key, np.nan)
            if np.isfinite(last_val):
                ax1.annotate(
                    label_text, (n_iters - 1, last_val),
                    fontsize=7, fontweight="bold",
                    xytext=(5, 0), textcoords="offset points",
                )

    ax1.axhline(result.valley_cutoff, color="green", ls="--", lw=1.5,
                label=f"Valley = {result.valley_cutoff:.3f}")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Confidence")
    ax1.set_title(f"Confidence Trajectories (top {top_n} bold)")
    ax1.legend(fontsize=8)
    ax1.set_ylim(-0.02, 1.02)

    # ── Panel 2: Final confidence histogram ──
    ax2 = axes[0, 1]
    all_final = [final_conf[k] for k in final_conf if np.isfinite(final_conf[k])]
    if all_final:
        ax2.hist(all_final, bins=30, range=(0, 1), alpha=0.7,
                 color="steelblue", edgecolor="white")
    ax2.axvline(result.valley_cutoff, color="green", ls="--", lw=2,
                label=f"Valley = {result.valley_cutoff:.3f}")
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Count")
    ax2.set_title(f"Final Distribution ({result.valley_method_used})")
    ax2.legend(fontsize=8)

    # ── Panel 3: max|dConf| + active count ──
    ax3 = axes[1, 0]
    maxdeltas = [s.max_delta_conf for s in history]
    n_actives = [s.n_active for s in history]

    ax3.plot(iters_x, maxdeltas, "o-", color="tab:orange", label="max|dConf|", markersize=4)
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("max |delta Conf|", color="tab:orange")
    ax3.tick_params(axis="y", labelcolor="tab:orange")

    ax3b = ax3.twinx()
    ax3b.plot(iters_x, n_actives, "s-", color="tab:purple", label="Active rows", markersize=4)
    ax3b.set_ylabel("Active hypotheses", color="tab:purple")
    ax3b.tick_params(axis="y", labelcolor="tab:purple")

    ax3.set_title("Convergence Metrics")
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

    # ── Panel 4: Oscillation + pruning timeline ──
    ax4 = axes[1, 1]
    prune_counts = [s.n_pruned_this_iter for s in history]
    n_osc = [s.n_oscillating for s in history]

    ax4.bar(iters_x, prune_counts, color="coral", alpha=0.7, label="Pruned")
    ax4.plot(iters_x, n_osc, "D-", color="darkblue", markersize=4,
             label="Oscillating", alpha=0.8)
    ax4.set_xlabel("Iteration")
    ax4.set_ylabel("Count")
    ax4.set_title("Pruning & Oscillation Timeline")
    ax4.legend(fontsize=8)

    plt.tight_layout()
    return fig


# =====================================================================
#  2. Oscillating hypothesis detection
# =====================================================================

def identify_oscillating_hypotheses(
    result,
    threshold: float = 0.1,
    min_flips: int = 3,
) -> pd.DataFrame:
    """
    Return a DataFrame of hypotheses that oscillated during the solve.

    Parameters
    ----------
    result : SolverResult
        Output of iterative_solve().
    threshold : float
        Minimum confidence variance (over last 5 iterations) to flag.
    min_flips : int
        Minimum sign-flip count to flag (from oscillation_info).

    Returns
    -------
    DataFrame with columns:
        RowID, Isotope, Spectrum, Tier, Confidence, SignFlips,
        ConfVariance, u_stability, Stab%
    """
    osc_info = result.oscillation_info or {}
    conf_hist = result.conf_history or {}
    stab_map = result.stability_unc_map or {}
    scored = result.scored_df

    rows = []
    for _, row in scored.iterrows():
        rid = int(row.get("RowID", -1))
        n_flips = osc_info.get(rid, 0)

        ch = conf_hist.get(rid, [])
        conf_var = float(np.var(ch[-5:])) if len(ch) >= 5 else 0.0

        if n_flips < min_flips and conf_var < threshold:
            continue

        u_stab = stab_map.get(rid, 0.0)
        u_total = float(row.get("AvgActivityUnc_iterative", 0.0))
        stab_pct = (u_stab / u_total * 100) if u_total > 0 and u_stab > 0 else 0.0

        rows.append({
            "RowID": rid,
            "Isotope": str(row.get("Isotope", "?")),
            "Spectrum": str(row.get("Spectrum", "?")),
            "Tier": int(row.get("TierNumeric", 99)),
            "Confidence": float(row.get("Confidence", 0.0)),
            "SignFlips": n_flips,
            "ConfVariance": conf_var,
            "u_stability": u_stab,
            "Stab%": stab_pct,
        })

    if not rows:
        return pd.DataFrame(columns=[
            "RowID", "Isotope", "Spectrum", "Tier", "Confidence",
            "SignFlips", "ConfVariance", "u_stability", "Stab%",
        ])

    df = pd.DataFrame(rows).sort_values(
        ["SignFlips", "ConfVariance"], ascending=[False, False]
    )
    return df.reset_index(drop=True)


# =====================================================================
#  3. Score dimension breakdown
# =====================================================================

def score_dimension_breakdown(
    scored_df: pd.DataFrame,
    weights: Dict[str, float],
    max_tier: int = 3,
) -> pd.DataFrame:
    """
    Per-isotope weighted S-score contribution table.

    Parameters
    ----------
    scored_df : DataFrame
        The scored DataFrame (result.scored_df or result.solver_results.scored_df).
    weights : dict
        Normalized weight dict, e.g. solver_cfg.normalized_weights().
    max_tier : int
        Only include isotopes with TierNumeric <= max_tier (default 3).

    Returns
    -------
    DataFrame indexed by Isotope, with columns for each score dimension
    showing the weighted contribution (score * weight), plus a
    "WeightedSum" column and the raw "Confidence".
    """
    df = scored_df.copy()

    # Filter by tier
    if "TierNumeric" in df.columns:
        df = df[df["TierNumeric"] <= max_tier]

    # Deduplicate by isotope (keep highest-confidence row)
    df = df.sort_values("Confidence", ascending=False).drop_duplicates(
        "Isotope", keep="first"
    )

    if df.empty:
        return pd.DataFrame()

    # Find available score columns
    available = [c for c in SCORE_COLUMNS if c in df.columns]
    if not available:
        return pd.DataFrame()

    # Normalize weights
    total_w = sum(weights.values())
    if total_w <= 0:
        total_w = 1.0
    norm_w = {k: v / total_w for k, v in weights.items()}

    # Build contribution table
    records = []
    for _, row in df.iterrows():
        rec = {"Isotope": row["Isotope"], "Confidence": float(row["Confidence"])}
        weighted_sum = 0.0
        for col in available:
            wkey = _COL_TO_WEIGHT_KEY.get(col, col.split("_")[0])
            w = norm_w.get(wkey, 0.0)
            raw = float(row.get(col, 0.0))
            raw = raw if np.isfinite(raw) else 0.0
            contribution = raw * w
            rec[f"{wkey}_raw"] = raw
            rec[f"{wkey}_wtd"] = contribution
            weighted_sum += contribution
        rec["WeightedSum"] = weighted_sum
        records.append(rec)

    result_df = pd.DataFrame(records).set_index("Isotope")

    # Reorder: raw/wtd pairs, then summary columns
    pair_cols = []
    for col in available:
        wkey = _COL_TO_WEIGHT_KEY.get(col, col.split("_")[0])
        pair_cols.extend([f"{wkey}_raw", f"{wkey}_wtd"])
    summary_cols = ["WeightedSum", "Confidence"]
    ordered = [c for c in pair_cols if c in result_df.columns]
    ordered += [c for c in summary_cols if c in result_df.columns]
    # Add any remaining columns
    ordered += [c for c in result_df.columns if c not in ordered]
    result_df = result_df[ordered]

    return result_df.sort_values("Confidence", ascending=False)


# =====================================================================
#  4. Veto summary
# =====================================================================

def veto_summary(
    scored_df: pd.DataFrame,
    solver_cfg=None,
    veto_penalty: float = 0.05,
) -> pd.DataFrame:
    """
    Identify which vetoes fired on which isotopes.

    Inspects score columns and flags to determine the likely veto cause
    for isotopes with very low confidence.

    Parameters
    ----------
    scored_df : DataFrame
        The scored DataFrame.
    solver_cfg : IterativeSolverConfig, optional
        If provided, uses its soft_veto_penalty.  Otherwise uses veto_penalty.
    veto_penalty : float
        Fallback veto penalty value (default 0.05).

    Returns
    -------
    DataFrame with columns:
        Isotope, Confidence, Tier, VetoRule, S2, S6, S8, S11,
        EQ_BestDeltaE, TotalAssigned
    """
    if solver_cfg is not None:
        veto_penalty = getattr(solver_cfg, "soft_veto_penalty", veto_penalty)

    threshold = veto_penalty * 2  # likely vetoed if Conf < 2x penalty

    df = scored_df.copy()

    # Find likely vetoed: nonzero confidence below threshold, or exactly zero
    vetoed = df[df["Confidence"] < threshold].copy()
    vetoed = vetoed.sort_values(
        "TierNumeric" if "TierNumeric" in vetoed.columns else "Confidence"
    ).drop_duplicates("Isotope", keep="first")

    if vetoed.empty:
        return pd.DataFrame(columns=[
            "Isotope", "Confidence", "Tier", "VetoRule",
            "S2", "S6", "S8", "S11", "EQ_BestDeltaE", "TotalAssigned",
        ])

    # Helper to safely get score value
    def _get(row, patterns):
        for pat in patterns:
            for c in df.columns:
                if pat in c:
                    val = row.get(c, np.nan)
                    return float(val) if np.isfinite(float(val)) else np.nan
        return np.nan

    records = []
    for _, row in vetoed.iterrows():
        iso = str(row.get("Isotope", "?"))
        conf = float(row.get("Confidence", 0.0))
        tier = int(row.get("TierNumeric", 99)) if "TierNumeric" in row.index else 99

        s2 = _get(row, ["S2_BRMatch"])
        s6 = _get(row, ["S6_Timing"])
        s8 = _get(row, ["S8_Decay"])
        s11 = _get(row, ["S11_Signal"])
        eq = _get(row, ["_EQ_BestDeltaE"])
        ta = _get(row, ["_TotalAssigned"])

        # Determine veto rule
        elem = re.sub(r"[0-9]+m?$", "", iso)

        # Check physics-impossible (noble gases etc.)
        try:
            from naa_matrix_priors import is_physics_impossible
            phys_imp = is_physics_impossible(elem)
        except ImportError:
            phys_imp = elem in ("He", "Ne", "Ar", "Kr", "Xe", "Rn")

        if phys_imp:
            rule = "physics-impossible (noble gas)"
        elif np.isfinite(s6) and s6 == 0.0:
            rule = "S6=0 (timing impossible)"
        elif np.isfinite(s2) and s2 < 0.05:
            rule = f"S2={s2:.3f} < 0.05 (BR mismatch)"
        elif np.isfinite(s8) and s8 < 0.02:
            rule = f"S8={s8:.3f} < 0.02 (decay inconsistency)"
        elif np.isfinite(s11) and s11 < 0.05:
            rule = f"S11={s11:.3f} < 0.05 (signal coverage hard veto)"
        elif np.isfinite(s11) and s11 < 0.10:
            rule = f"S11={s11:.3f} < 0.10 (signal coverage graduated)"
        elif np.isfinite(ta) and ta < 10.0:
            rule = f"TotalAssigned={ta:.1f} < 10 (low counts)"
        elif np.isfinite(eq) and eq > 10.0:
            rule = f"EQ_DeltaE={eq:.1f} keV (energy mismatch)"
        elif conf == 0.0:
            rule = "hard zeroed (pre-veto or pruned)"
        else:
            rule = "EM starvation / multi-veto"

        records.append({
            "Isotope": iso,
            "Confidence": conf,
            "Tier": tier,
            "VetoRule": rule,
            "S2": s2,
            "S6": s6,
            "S8": s8,
            "S11": s11,
            "EQ_BestDeltaE": eq if np.isfinite(eq) else None,
            "TotalAssigned": ta if np.isfinite(ta) else None,
        })

    return pd.DataFrame(records).sort_values("Tier").reset_index(drop=True)


# =====================================================================
#  5. Convergence quality report
# =====================================================================

def convergence_quality_report(result) -> Dict[str, Any]:
    """
    Summary dict of convergence quality metrics from a SolverResult.

    Parameters
    ----------
    result : SolverResult
        Output of iterative_solve().

    Returns
    -------
    dict with keys:
        converged : bool
        n_iters : int
        valley_cutoff : float
        valley_method : str
        final_max_delta_conf : float
        final_max_conf_var : float
        final_n_active : int
        final_n_oscillating : int
        final_n_coupled_oscillating : int
        final_damping_alpha : float
        physics_converged : bool
        final_max_chi2 : float
        final_min_s8 : float
        final_max_conc_z : float
        n_confident : int
        n_rejected : int
        conf_mean : float
        conf_std : float
        oscillating_isotopes : list of str
        pruning_total : int
        pruning_timeline : list of int
    """
    history = result.history
    if not history:
        return {"converged": False, "n_iters": 0, "error": "no iteration history"}

    last = history[-1]

    # Oscillation details
    osc_info = result.oscillation_info or {}
    scored = result.scored_df
    osc_isotopes = []
    for rid, n_flips in osc_info.items():
        if n_flips >= 3:
            match = scored.loc[scored["RowID"] == rid]
            if not match.empty:
                iso = str(match.iloc[0].get("Isotope", "?"))
                spec = str(match.iloc[0].get("Spectrum", "?"))
                osc_isotopes.append(f"{iso}|{spec} ({n_flips} flips)")

    # Pruning timeline
    prune_timeline = [s.n_pruned_this_iter for s in history]

    # Confidence stats from final scored_df
    active_mask = scored.get("Active", pd.Series(True, index=scored.index))
    active_confs = scored.loc[active_mask, "Confidence"].values

    report = {
        "converged": result.converged,
        "n_iters": result.n_iters,
        "valley_cutoff": result.valley_cutoff,
        "valley_method": result.valley_method_used,
        "final_max_delta_conf": last.max_delta_conf,
        "final_max_conf_var": last.max_conf_var,
        "final_n_active": last.n_active,
        "final_n_oscillating": last.n_oscillating,
        "final_n_coupled_oscillating": last.n_coupled_oscillating,
        "final_damping_alpha": last.damping_alpha,
        "physics_converged": getattr(result, "physics_converged", last.physics_converged),
        "final_max_chi2": getattr(result, "final_max_chi2", last.max_chi2_red),
        "final_min_s8": getattr(result, "final_min_s8", last.min_s8),
        "final_max_conc_z": getattr(result, "final_max_conc_z", last.max_conc_z),
        "n_confident": len(result.confident_df) if hasattr(result, "confident_df") else 0,
        "n_rejected": len(result.rejected_df) if hasattr(result, "rejected_df") else 0,
        "conf_mean": float(np.mean(active_confs)) if len(active_confs) > 0 else 0.0,
        "conf_std": float(np.std(active_confs)) if len(active_confs) > 0 else 0.0,
        "oscillating_isotopes": osc_isotopes,
        "pruning_total": sum(prune_timeline),
        "pruning_timeline": prune_timeline,
    }

    return report


def print_convergence_report(result) -> None:
    """Pretty-print the convergence quality report."""
    r = convergence_quality_report(result)
    if "error" in r:
        print(f"Error: {r['error']}")
        return

    print("=" * 65)
    print("CONVERGENCE QUALITY REPORT")
    print("=" * 65)
    print(f"  Converged:          {r['converged']}")
    print(f"  Iterations:         {r['n_iters']}")
    print(f"  Valley cutoff:      {r['valley_cutoff']:.4f} ({r['valley_method']})")
    print(f"  Final max|dConf|:   {r['final_max_delta_conf']:.6f}")
    print(f"  Final max ConfVar:  {r['final_max_conf_var']:.6f}")
    print(f"  Active hypotheses:  {r['final_n_active']}")
    print(f"  Confident / Rejected: {r['n_confident']} / {r['n_rejected']}")
    print(f"  Conf mean +/- std:  {r['conf_mean']:.4f} +/- {r['conf_std']:.4f}")
    print()
    print(f"  Physics converged:  {r['physics_converged']}")
    print(f"  Final max Chi2Red:  {r['final_max_chi2']:.3f}")
    print(f"  Final min S8:       {r['final_min_s8']:.3f}")
    print(f"  Final max conc z:   {r['final_max_conc_z']:.3f}")
    print()
    print(f"  Oscillating (final): {r['final_n_oscillating']} "
          f"(coupled: {r['final_n_coupled_oscillating']})")
    if r["oscillating_isotopes"]:
        for osc in r["oscillating_isotopes"]:
            print(f"    - {osc}")
    print()
    print(f"  Total pruned:       {r['pruning_total']}")
    print(f"  Pruning timeline:   {r['pruning_timeline']}")
    print(f"  Damping alpha:      {r['final_damping_alpha']:.3f}")
    print("=" * 65)
