"""
Plotting utilities for the NAA pipeline.

Functions:
  plot_peakfinder_diagnostics()    — spectrum + peak overlay
  plot_confidence_distribution()   — histogram + boxplot by spectrum (ONE call)
  plot_activity_trends()           — detected isotope activities (BEFORE concentrations)
  plot_concentrations()            — neutron parent isotope concentrations (AFTER activities)

Additional functions:
  plot_concentrations_publication() — bar chart with literature range bands
  format_results_table()            — summary DataFrame (LEGACY, see naa_discrimination.py)
  build_evidence_table()            — per-isotope evidence (line matches, ownership)
  style_evidence_table()            — tier-colored styling for evidence table
  plot_decay_curves()               — measured vs expected decay per isotope
  plot_peak_assignments()           — EM deconvolution stacked bars
  plot_pipeline_dashboard()         — single-figure 2x3 summary grid
  plot_spectrum_with_candidates()  — annotated spectrum overlay
  plot_uncertainty_budget()         — stacked bar chart of uncertainty sources per element
  compute_peak_bg_fractions()      — standalone per-peak background fraction calculator
  plot_background_analysis()       — raw vs background overlay + per-peak bg fraction bars

Fixes vs prior version:
  - Confidence distribution no longer duplicates itself.
  - Activity plot is for DETECTED isotopes, plotted before concentrations.
  - Concentration plot is for PARENT isotopes, all spectra side-by-side.
  - Title correctly pulls sample_info, sample_masses, sample_index from config.
"""

from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import json
import numpy as np
import pandas as pd
import logging
import re

logger = logging.getLogger(__name__)

# Try importing plotly (preferred for interactive plots)
try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# matplotlib always available
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# =====================================================================
#  HELPERS (private)
# =====================================================================

def fmt_ppm(val: float) -> str:
    """Auto-scale formatting for concentration / ppm values.

    Returns
    -------
    str
        '>= 1'      -> no decimals   (e.g. "1234")
        '0.01 – 1'  -> 2 decimals    (e.g. "0.45")
        '0.001–0.01'-> 3 decimals    (e.g. "0.007")
        '< 0.001'   -> scientific     (e.g. "3.2e-04")
    """
    if not np.isfinite(val):
        return "—"
    abs_val = abs(val)
    if abs_val >= 1:
        return f"{val:.0f}"
    elif abs_val >= 0.01:
        return f"{val:.2f}"
    elif abs_val >= 0.001:
        return f"{val:.3f}"
    else:
        return f"{val:.1e}"


def _extract_livetime_hint(spec_name: str) -> float:
    """Extract livetime from spec name like 'spec30' → 30."""
    m = re.search(r'(\d+)', str(spec_name))
    return float(m.group(1)) if m else 0.0


def _chronological_sort_key(spec_name: str, spectra_dict: dict = None) -> float:
    """
    Sort key that puts spectra in true chronological order.

    Strategy:
      1. If spectra_dict has actual start_time → use that (best)
      2. Otherwise, parse name intelligently:
         'spec30' or 'spec30m' or 'spec30min' → 30 minutes
         'spec3h' or 'spec3hr' → 3 * 60 = 180 minutes
         'spec24h' or 'spec1d' → 24 * 60 = 1440 minutes
      3. Fall back to extracted number
    """
    # Strategy 1: use actual start_time from spectra_dict
    if spectra_dict and spec_name in spectra_dict:
        spec = spectra_dict[spec_name]
        st = getattr(spec, 'start_time', None)
        if st is not None:
            try:
                from datetime import datetime
                if isinstance(st, datetime):
                    return st.timestamp()
                return float(st.timestamp()) if hasattr(st, 'timestamp') else 0.0
            except Exception:
                pass

    # Strategy 2: parse name with time-unit awareness
    name = str(spec_name).lower().strip()

    # Match patterns like "spec3h", "spec24hr", "spec30m", "spec30min", "spec1d"
    m = re.search(r'(\d+(?:\.\d+)?)\s*(h(?:r|ours?)?|d(?:ays?)?|m(?:in(?:utes?)?)?|s(?:ec(?:onds?)?)?)?$', name)
    if m:
        val = float(m.group(1))
        unit = (m.group(2) or '').lower()
        if unit.startswith('h'):
            return val * 60.0       # hours → minutes
        elif unit.startswith('d'):
            return val * 1440.0     # days → minutes
        elif unit.startswith('s'):
            return val / 60.0       # seconds → minutes
        elif unit.startswith('m') and unit != '':
            return val              # already minutes
        else:
            # No unit suffix — guess from magnitude
            # "spec30" with no suffix: if < 60, likely minutes; if >= 60, likely minutes too
            # But "spec3" with no suffix could be 3 hours...
            # Heuristic: numbers < 5 with no unit are likely hours, >= 5 are likely minutes
            if val < 5:
                return val * 60.0   # small numbers = hours
            else:
                return val          # larger numbers = minutes

    # Strategy 3: bare number fallback
    m2 = re.search(r'(\d+)', name)
    if m2:
        val = float(m2.group(1))
        return val * 60.0 if val < 5 else val

    return 0.0


def _get_chronological_order(spec_names, spectra_dict=None):
    """
    Sort spectrum names in chronological order.

    Uses actual start_times from spectra_dict when available,
    falls back to intelligent name parsing.

    Returns
    -------
    list[str]
        Spectrum names sorted chronologically (earliest first).
    """
    return sorted(spec_names, key=lambda s: _chronological_sort_key(s, spectra_dict))


def _get_spectrum_labels(spec_order, config, spectra_dict=None):
    """Get human-readable spectrum labels from config or generate defaults."""
    if config and getattr(config, "spectrum_labels", None):
        labels = list(config.spectrum_labels)
        while len(labels) < len(spec_order):
            labels.append(spec_order[len(labels)])
        return labels

    # Generate labels with livetime info from spectra_dict
    labels = []
    for s in spec_order:
        if spectra_dict and s in spectra_dict:
            lt = getattr(spectra_dict[s], 'livetime', 0)
            if lt > 0:
                labels.append(f"{s} (t={lt:.0f}s)")
                continue
        labels.append(s)
    return labels


def _get_mass(config) -> float:
    """Get sample mass from config."""
    if config is None:
        return 0.0
    masses = getattr(config, "sample_masses", None) or []
    idx = getattr(config, "sample_index", 0) or 0
    if isinstance(masses, (list, tuple)) and idx < len(masses):
        try:
            return float(masses[idx])
        except (ValueError, TypeError):
            pass
    return 0.0


def _get_info(config) -> str:
    """Get sample info string from config."""
    if config is None:
        return "Unknown"
    info = getattr(config, "sample_info", None) or []
    idx = getattr(config, "sample_index", 0) or 0
    if isinstance(info, (list, tuple)) and idx < len(info):
        s = str(info[idx]).strip()
        if s and s.lower() not in ("nan", "none", ""):
            return s
    return "Unknown"


def _get_sample_id(config) -> str:
    """Get sample identifier from config (V20)."""
    if config is None:
        return ""
    # Try sample_id first, then sample_ids list
    sid = getattr(config, "sample_id", None)
    if sid:
        return str(sid).strip()
    sids = getattr(config, "sample_ids", None) or []
    idx = getattr(config, "sample_index", 0) or 0
    if isinstance(sids, (list, tuple)) and idx < len(sids):
        return str(sids[idx]).strip()
    return ""


def _build_sample_title(config, method: str = "NAA") -> str:
    """
    Build a publication-quality title string with full sample context (V20).

    Returns something like: "NAA — ucb1901 Petrale Sole (1.0000 g)"
    """
    parts = [method]
    sid = _get_sample_id(config)
    if sid:
        parts.append(sid)
    info = _get_info(config)
    if info and info != "Unknown":
        parts.append(info)
    mass = _get_mass(config)
    if mass > 0:
        parts.append(f"({mass:.4f} g)")
    return " — ".join(parts[:2]) + (" " + " ".join(parts[2:]) if len(parts) > 2 else "")


def _parent_label(row):
    """Choose parent isotope label, falling back to Element+MassNumber-1."""
    p = str(row.get("NGParent", "")).strip()
    if p and p.lower() not in ("nan", "none", ""):
        return p
    elt = row.get("Element", "")
    mass = row.get("MassNumber", "")
    if elt and mass:
        try:
            return f"{elt}{int(mass)-1}"
        except (ValueError, TypeError):
            pass
    return str(row.get("Isotope", "?"))


def _filter_conc_bounds(df, config):
    """Apply concentration sanity bounds from config."""
    mn = getattr(config, "conc_min_ppm", 0.0) if config else 0.0
    mx = getattr(config, "conc_max_ppm", 1e6) if config else 1e6
    before = len(df)
    mask = (df["Concentration_ppm"] >= mn) & (df["Concentration_ppm"] <= mx)
    df = df[mask]
    dropped = before - len(df)
    if dropped > 0:
        logger.info(f"  Concentration bounds: dropped {dropped} rows outside [{mn}, {mx}] ppm")
    return df


# =====================================================================
#  PEAK-FINDER DIAGNOSTICS (matplotlib)
# =====================================================================

def plot_peakfinder_diagnostics(sample_spec, finder, figsize=(16, 5)):
    """
    Plot spectrum components and detected peaks from becquerel PeakFinder.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    ax = axes[0]
    ax.plot(
        sample_spec.bin_centers_kev,
        sample_spec.counts_vals.clip(1e-1),
        label="Counts",
    )
    if hasattr(finder, "_bkg"):
        ax.plot(
            sample_spec.bin_centers_kev,
            finder._bkg.clip(1e-1),
            label="Continuum", alpha=0.7,
        )
    if hasattr(finder, "_signal"):
        ax.plot(
            sample_spec.bin_centers_kev,
            finder._signal.clip(1e-1),
            label="Signal", alpha=0.7,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Counts")
    ax.legend()
    ax.set_title("Spectrum Components")

    ax = axes[1]
    ax.set_title("Detected Peaks")
    finder.plot()

    plt.tight_layout()
    plt.show()


# =====================================================================
#  CONFIDENCE DISTRIBUTION (ONE figure, not duplicated)
# =====================================================================

def plot_confidence_distribution(
    scored_df: pd.DataFrame,
    bins: int = 20,
    figsize: tuple = (10, 5),
):
    """
    Plot the distribution of confidence scores across all candidates.

    Creates ONE figure with two subplots:
      Left:  histogram of all confidence scores
      Right: boxplot broken out by spectrum (if multiple)

    NOTE: Call this ONCE. If you see it twice, the notebook is calling it
    twice — remove the duplicate call.
    """
    if "Confidence" not in scored_df.columns:
        logger.warning("No 'Confidence' column found; cannot plot distribution.")
        return None

    conf = scored_df["Confidence"].dropna()
    if conf.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # ── Left: Histogram ──
    ax = axes[0]
    ax.hist(conf, bins=bins, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(conf.median(), color="red", linestyle="--",
               label=f"Median = {conf.median():.3f}")
    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Count")
    ax.set_title("Confidence Distribution (all candidates)")
    ax.legend()

    # ── Right: Boxplot by spectrum ──
    ax = axes[1]
    if "Spectrum" in scored_df.columns and scored_df["Spectrum"].nunique() > 1:
        specs = _get_chronological_order(scored_df["Spectrum"].unique())
        data_by_spec = []
        labels = []
        for spec in specs:
            d = scored_df[scored_df["Spectrum"] == spec]["Confidence"].dropna()
            if not d.empty:
                data_by_spec.append(d.values)
                labels.append(spec)
        if data_by_spec:
            bp = ax.boxplot(data_by_spec, patch_artist=True, labels=labels)
            for i, box in enumerate(bp["boxes"]):
                box.set_facecolor(f"C{i}")
            ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title("Confidence by Spectrum")
    else:
        ax.boxplot([conf.values], vert=True, patch_artist=True)
        ax.set_title("Confidence (all spectra)")
    ax.set_ylabel("Confidence Score")

    plt.tight_layout()
    plt.show()
    return fig


# =====================================================================
#  ACTIVITY TRENDS — detected isotopes (call BEFORE concentrations)
# =====================================================================

def plot_activity_trends(
    activities_df: pd.DataFrame,
    spectra_dict: dict = None,
    config: "NAAConfig" = None,
    sort_by: str = "auto",
    figsize: tuple = (14, 7),
):
    """
    Interactive (plotly) or static (mpl) bar chart of DETECTED isotope
    activities with confidence colour scale.

    This should be called BEFORE calculate_concentrations().
    X-axis: detected isotopes (product nuclei like Na-24, Mn-56, etc.)
    Grouped bars: one per spectrum, side by side.

    Parameters
    ----------
    activities_df : pd.DataFrame
        Scored isotope table with AvgActivity, AvgActivityUncertainty,
        Confidence, Spectrum, Isotope columns.
    spectra_dict : dict, optional
        {spec_label: Spectrum} for livetime access.
    config : NAAConfig, optional
        For sample_info, sample_masses.
    sort_by : str
        'auto', 'count', or 'confidence'.
    """
    if activities_df is None or activities_df.empty:
        logger.warning("Empty activities DataFrame; nothing to plot.")
        return None

    df = activities_df

    # Column name fallback: iterative solver uses *_iterative suffix
    if "AvgActivity" not in df.columns and "AvgActivity_iterative" in df.columns:
        df["AvgActivity"] = df["AvgActivity_iterative"]
    if "AvgActivityUncertainty" not in df.columns and "AvgActivityUnc_iterative" in df.columns:
        df["AvgActivityUncertainty"] = df["AvgActivityUnc_iterative"]

    # Filter to valid activities
    if "AvgActivity" in df.columns:
        df = df[np.isfinite(df["AvgActivity"]) & (df["AvgActivity"] > 0)]
    if df.empty:
        logger.warning("No valid activities to plot.")
        return None

    mass = _get_mass(config)
    info = _get_info(config)

    if HAS_PLOTLY:
        return _plot_activity_trends_plotly(df, spectra_dict, config, mass, info, sort_by)
    return _plot_activity_trends_mpl(df, spectra_dict, config, mass, info, sort_by, figsize)


def _plot_activity_trends_plotly(df, spectra_dict, config, mass, info, sort_by):
    """Plotly grouped bar chart of detected isotope activities."""
    spectra_dict = spectra_dict or {}

    # Add livetime annotation
    def _spec_label(s):
        if s in spectra_dict:
            lt = getattr(spectra_dict[s], "livetime", 0)
            return f"{s} (t={lt:.0f}s)"
        return s

    df["Spec (t)"] = df["Spectrum"].map(_spec_label)

    # Spectrum ordering: CHRONOLOGICAL using actual start_times
    raw_specs = sorted(df["Spectrum"].unique(), key=lambda s: _chronological_sort_key(s, spectra_dict))
    spec_order = [_spec_label(s) for s in raw_specs]

    # Isotope ordering
    if sort_by == "auto":
        metric = "confidence"   # best identifications on the left
    else:
        metric = sort_by

    if metric == "count":
        counts = df.groupby("Isotope")["Spectrum"].nunique()
        iso_order = counts.sort_values(ascending=False).index.tolist()
    elif metric == "confidence":
        maxconf = df.groupby("Isotope")["Confidence"].max()
        iso_order = maxconf.sort_values(ascending=False).index.tolist()
    else:
        iso_order = sorted(df["Isotope"].unique())

    # Ensure columns exist
    if "AvgActivityUncertainty" not in df.columns:
        df["AvgActivityUncertainty"] = 0.0
    if "Confidence" not in df.columns:
        df["Confidence"] = 0.5

    fig = px.bar(
        df,
        x="Isotope",
        y="AvgActivity",
        error_y="AvgActivityUncertainty",
        color="Confidence",
        color_continuous_scale="Viridis",
        pattern_shape="Spec (t)",
        pattern_shape_sequence=["", "/", "x"],
        barmode="group",
        category_orders={
            "Isotope": iso_order,
            "Spec (t)": spec_order,
        },
    )

    title_text = "Detected Isotope Activities"
    if mass > 0 and info != "Unknown":
        title_text = f"Detected Isotope Activities in {mass:.3f} g of {info}"

    fig.update_layout(
        title={
            "text": title_text,
            "y": 0.96, "x": 0.5, "xanchor": "center",
        },
        yaxis_type="log",
        yaxis_title="Average Activity (Bq)",
        xaxis_title="Detected Isotope (product nucleus)",
        legend_title="Spectrum (livetime)",
        margin=dict(t=100, b=80, l=80, r=200),
    )

    fig.update_coloraxes(
        colorbar=dict(
            thickness=30,
            lenmode="fraction", len=0.6,
            title=dict(text="Confidence Score", side="bottom"),
            tickfont=dict(size=10),
        ),
        cmin=0, cmax=1,
    )

    return fig


def _plot_activity_trends_mpl(df, spectra_dict, config, mass, info, sort_by, figsize):
    """Matplotlib fallback for activity trends with grouped bars per spectrum."""
    spectra_dict = spectra_dict or {}

    if "Confidence" not in df.columns:
        df["Confidence"] = 0.5

    # Isotope ordering
    isotopes = df.groupby("Isotope")["Confidence"].max().sort_values(ascending=False).index.tolist()
    spectra = _get_chronological_order(df["Spectrum"].unique(), spectra_dict)

    n_iso = len(isotopes)
    n_spec = len(spectra)
    bar_width = 0.8 / max(n_spec, 1)
    x = np.arange(n_iso)

    fig, ax = plt.subplots(figsize=figsize)
    cmap = plt.cm.viridis
    norm = mcolors.Normalize(vmin=0, vmax=1)
    hatches = ["", "//", "xx", "\\\\", "++", "--"]

    for s_idx, spec in enumerate(spectra):
        sdf = df[df["Spectrum"] == spec]
        for i_idx, iso in enumerate(isotopes):
            sub = sdf[sdf["Isotope"] == iso]
            if sub.empty:
                continue
            for _, row in sub.iterrows():
                color = cmap(norm(row.get("Confidence", 0.5)))
                unc = row.get("AvgActivityUncertainty", 0)
                ax.bar(
                    x[i_idx] + s_idx * bar_width,
                    row["AvgActivity"],
                    width=bar_width,
                    yerr=unc if np.isfinite(unc) else 0,
                    capsize=2,
                    color=color,
                    edgecolor="black",
                    linewidth=0.5,
                    hatch=hatches[s_idx % len(hatches)],
                    label=spec if i_idx == 0 else "",
                )

    ax.set_xticks(x + bar_width * (n_spec - 1) / 2)
    ax.set_xticklabels(isotopes, rotation=45, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Average Activity (Bq)")
    ax.set_xlabel("Detected Isotope (product nucleus)")

    title = "Detected Isotope Activities"
    if mass > 0 and info != "Unknown":
        title = f"Detected Isotope Activities in {mass:.3f} g of {info}"
    ax.set_title(title)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Confidence")

    # Legend for spectra
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label:
        ax.legend(by_label.values(), by_label.keys(), title="Spectrum")

    plt.tight_layout()
    plt.show()
    return fig


# =====================================================================
#  CONCENTRATIONS — neutron parent isotopes (call AFTER activities)
# =====================================================================

def plot_concentrations(
    conc_df: pd.DataFrame,
    config: "NAAConfig" = None,
    spectra_dict: dict = None,
    figsize: tuple = (14, 7),
    log_scale: bool = True,
):
    """
    Grouped bar chart of concentrations by PARENT isotope and spectrum.

    X-axis: parent capture isotope (NGParent) — the target nucleus.
    Grouped bars: one per spectrum, all side by side for each parent.
    Bar colour: confidence score (Viridis scale).
    Hatching: differentiates spectra.

    Spectra are ordered CHRONOLOGICALLY (earliest measurement first)
    using start_time from spectra_dict when available, or intelligent
    name parsing (e.g. spec30 → 30min, spec3h → 3hr, spec24h → 24hr).

    This should be called AFTER calculate_concentrations().

    Parameters
    ----------
    conc_df : pd.DataFrame
        Output of calculate_concentrations().
        Must contain: Concentration_ppm, Spectrum.
    config : NAAConfig, optional
    spectra_dict : dict, optional
        {label: Spectrum} for chronological ordering via start_time.
    """
    if conc_df is None or conc_df.empty:
        logger.warning("Empty concentration DataFrame; nothing to plot.")
        return None

    if HAS_PLOTLY:
        return _plot_concentrations_plotly(conc_df, config, log_scale, spectra_dict)
    return _plot_concentrations_mpl(conc_df, config, figsize, log_scale, spectra_dict)


def _plot_concentrations_plotly(conc_df, config, log_scale, spectra_dict=None):
    """Plotly grouped-bar concentration plot with all spectra side-by-side."""
    df = conc_df
    df = _filter_conc_bounds(df, config)
    if df.empty:
        logger.warning("No concentrations within bounds to plot.")
        return None

    df["PlotIsotope"] = df.apply(_parent_label, axis=1)

    if "Confidence" not in df.columns:
        df["Confidence"] = 0.5

    # Aggregate per (Spectrum, PlotIsotope) — inv-var weighted average
    # (NOT sum — multiple isotopes of same element are independent
    #  estimates of the same elemental concentration)
    agg_rows = []
    for (spec, piso), grp in df.groupby(["Spectrum", "PlotIsotope"], sort=False):
        _cs = grp["Concentration_ppm"].values
        _us = grp["ConcentrationUnc_ppm"].values if "ConcentrationUnc_ppm" in grp.columns else np.full(len(grp), np.nan)
        _ok = np.isfinite(_cs) & np.isfinite(_us) & (_us > 0) & (_cs > 0)
        if _ok.sum() >= 2:
            _w = 1.0 / np.square(_us[_ok])
            c = float(np.sum(_w * _cs[_ok]) / np.sum(_w))
            u = float(np.sqrt(1.0 / np.sum(_w)))
        elif _ok.sum() == 1:
            c, u = float(_cs[_ok][0]), float(_us[_ok][0])
        else:
            c = float(np.nanmean(_cs)) if len(_cs) > 0 else np.nan
            u = np.nan
        conf = grp["Confidence"].mean()
        agg_rows.append({
            "Spectrum": spec,
            "PlotIsotope": piso,
            "ppm": c,
            "ppm_unc": u,
            "Confidence": conf,
        })
    agg = pd.DataFrame(agg_rows)

    # Spectrum ordering + labels — CHRONOLOGICAL
    spec_order = _get_chronological_order(agg["Spectrum"].unique(), spectra_dict)
    spec_labels = _get_spectrum_labels(spec_order, config, spectra_dict)

    # Isotope ordering by max confidence (best IDs on left)
    iso_order = (
        agg.groupby("PlotIsotope")["Confidence"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig = go.Figure()
    pattern_styles = ["", "/", "x", "\\", "+", "-"]

    for idx, spec in enumerate(spec_order):
        sdf = agg[agg["Spectrum"] == spec]
        if sdf.empty:
            continue

        label = spec_labels[idx] if idx < len(spec_labels) else spec
        pattern = pattern_styles[idx % len(pattern_styles)]

        sdf = sdf.set_index("PlotIsotope").reindex(iso_order).dropna(subset=["ppm"]).reset_index()

        fig.add_trace(go.Bar(
            x=sdf["PlotIsotope"],
            y=sdf["ppm"],
            error_y=dict(
                type="data",
                array=sdf["ppm_unc"].tolist(),
                visible=True,
            ) if "ppm_unc" in sdf.columns and sdf["ppm_unc"].notna().any() else None,
            name=label,
            marker=dict(
                color=sdf["Confidence"].fillna(0.5).tolist(),
                colorscale="Viridis",
                cmin=0, cmax=1,
                line=dict(width=0.5, color="black"),
                pattern_shape=pattern,
            ),
            showlegend=True,
        ))

    # Invisible colorbar trace
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode="markers",
        marker=dict(
            colorscale="Viridis", cmin=0, cmax=1,
            colorbar=dict(title="Confidence Score", thickness=20, len=0.5),
            showscale=True,
        ),
        showlegend=False,
    ))

    mass = _get_mass(config)
    info = _get_info(config)
    methods = getattr(config, "methods", ["PF"]) if config else ["PF"]
    method_str = ", ".join(methods)

    title_text = "Concentrations of NAA Parent Isotopes"
    if mass > 0 and info != "Unknown":
        title_text = (
            f"Concentrations of NAA Parent Isotopes<br>"
            f"in {mass:.3f} g sample of {info}"
        )

    fig.update_layout(
        barmode="group",
        title={
            "text": title_text + f"<br>HPGe with method(s): {method_str}",
            "y": 0.95, "x": 0.5, "xanchor": "center",
            "font": dict(size=16),
        },
        xaxis_title="Parent isotope (capture target)",
        xaxis_tickangle=-45,
        yaxis_title="Concentration (ppm)",
        yaxis_type="log" if log_scale else "linear",
        legend_title="Measurement Spectrum",
        font=dict(family="Courier New, monospace", size=13, color="RebeccaPurple"),
        margin=dict(t=140, b=100, l=80, r=40),
    )

    return fig


def _plot_concentrations_mpl(conc_df, config, figsize, log_scale, spectra_dict=None):
    """Matplotlib grouped-bar concentration plot with all spectra side-by-side."""
    df = conc_df
    df = _filter_conc_bounds(df, config)
    if df.empty:
        logger.warning("No concentrations within bounds to plot.")
        return None

    df["PlotIsotope"] = df.apply(_parent_label, axis=1)
    if "Confidence" not in df.columns:
        df["Confidence"] = 0.5

    spectra = _get_chronological_order(df["Spectrum"].unique(), spectra_dict)
    spec_labels = _get_spectrum_labels(spectra, config, spectra_dict)
    isotopes = (
        df.groupby("PlotIsotope")["Confidence"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )

    n_spec = len(spectra)
    n_iso = len(isotopes)
    bar_width = 0.8 / max(n_spec, 1)
    x = np.arange(n_iso)

    fig, ax = plt.subplots(figsize=figsize)
    cmap = plt.cm.viridis
    norm_c = mcolors.Normalize(vmin=0, vmax=1)
    hatches = ["", "//", "xx", "\\\\", "++", "--"]

    for s_idx, spec in enumerate(spectra):
        sdf = df[df["Spectrum"] == spec]
        for i_idx, iso in enumerate(isotopes):
            sub = sdf[sdf["PlotIsotope"] == iso]
            if sub.empty:
                continue
            # Inv-var weighted average (not sum — same element, multiple isotopes)
            _cs = sub["Concentration_ppm"].values
            _us = sub["ConcentrationUnc_ppm"].values if "ConcentrationUnc_ppm" in sub.columns else np.full(len(sub), np.nan)
            _ok = np.isfinite(_cs) & np.isfinite(_us) & (_us > 0) & (_cs > 0)
            if _ok.sum() >= 2:
                _w = 1.0 / np.square(_us[_ok])
                val = float(np.sum(_w * _cs[_ok]) / np.sum(_w))
                unc = float(np.sqrt(1.0 / np.sum(_w)))
            elif _ok.sum() == 1:
                val, unc = float(_cs[_ok][0]), float(_us[_ok][0])
            else:
                val = float(np.nanmean(_cs)) if len(_cs) > 0 else 0.0
                unc = 0.0
            conf = sub["Confidence"].mean()

            ax.bar(
                x[i_idx] + s_idx * bar_width,
                val,
                width=bar_width,
                yerr=unc,
                capsize=2,
                color=cmap(norm_c(conf)),
                edgecolor="black",
                linewidth=0.5,
                hatch=hatches[s_idx % len(hatches)],
                label=spec_labels[s_idx] if i_idx == 0 else "",
            )

    ax.set_xticks(x + bar_width * (n_spec - 1) / 2)
    ax.set_xticklabels(isotopes, rotation=45, ha="right")
    ax.set_ylabel("Concentration (ppm)")
    ax.set_xlabel("Parent isotope (capture target)")
    if log_scale:
        ax.set_yscale("log")

    mass = _get_mass(config)
    info = _get_info(config)
    title = "NAA Parent Isotope Concentrations"
    if mass > 0 and info != "Unknown":
        title = f"NAA Parent Isotope Concentrations in {mass:.3f} g of {info}"
    ax.set_title(title)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm_c)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Confidence Score")

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label:
        ax.legend(by_label.values(), by_label.keys(), title="Measurement Spectrum")

    plt.tight_layout()
    plt.show()
    return fig


# =====================================================================
#  SPECTRUM OVERLAY
# =====================================================================

def plot_spectrum_with_candidates(
    spectrum,
    candidates_df: pd.DataFrame,
    spec_label: str,
    energy_range: Optional[tuple] = None,
    figsize: tuple = (16, 6),
):
    """
    Overlay isotope candidate annotations on a spectrum plot.
    """
    fig, ax = plt.subplots(figsize=figsize)

    E = spectrum.bin_centers_kev
    counts = spectrum.counts_vals
    ax.plot(E, counts.clip(1e-1), "k-", linewidth=0.5, alpha=0.7)
    ax.set_yscale("log")

    if "Spectrum" in candidates_df.columns:
        df = candidates_df[candidates_df["Spectrum"] == spec_label]
    else:
        df = candidates_df

    cmap = plt.cm.viridis
    norm = mcolors.Normalize(vmin=0, vmax=1)

    for _, row in df.iterrows():
        det_energies = row.get("DetectedEnergies", [])
        isotope = row.get("Isotope", "?")
        conf = row.get("Confidence", 0.5)
        color = cmap(norm(conf))

        if not det_energies:
            continue

        if isinstance(det_energies, str):
            import ast
            try:
                det_energies = ast.literal_eval(det_energies)
            except Exception:
                continue

        for edet in det_energies:
            idx = np.argmin(np.abs(E - edet))
            yval = counts[idx] if idx < len(counts) else 1

            ax.axvline(edet, color=color, alpha=0.4, linewidth=0.8)
            ax.annotate(
                f"{isotope}\n{edet:.1f}",
                xy=(edet, yval),
                fontsize=6, rotation=90,
                ha="center", va="bottom",
                color=color,
            )

    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Counts")
    ax.set_title(f"Spectrum: {spec_label}")

    if energy_range:
        ax.set_xlim(energy_range)

    plt.tight_layout()
    plt.show()
    return fig

# =====================================================================
#  Calibration diagnostic: 511 / 1022 keV pair check
# =====================================================================

def check_511_1022_pair(combined_peaks: dict, tol_keV: float = 5.0) -> None:
    """
    Diagnostic: check for 511/1022 keV annihilation pair and sum-peak signatures.

    For each spectrum in combined_peaks, reports:
      - Whether 511 keV is detected (pair production)
      - Whether 1022 keV is detected (double escape)
      - Offset from expected 511.0 (calibration quality indicator)
      - Any peak P where P + 511 ≈ another detected peak (sum-peak)

    Parameters
    ----------
    combined_peaks : dict
        Output of peak extraction: {spec_label: {"all_peaks": [...]}}
    tol_keV : float
        Matching tolerance in keV (default: 5.0)
    """
    import numpy as np

    print("=" * 60)
    print("  511 / 1022 keV Pair-Production Calibration Check")
    print("=" * 60)

    for label, energy_sets in combined_peaks.items():
        peaks = np.array(energy_sets.get("all_peaks", []), float)
        if peaks.size == 0:
            print(f"\n[{label}] No peaks found.")
            continue

        print(f"\n[{label}] ({len(peaks)} peaks)")

        near_511 = peaks[np.abs(peaks - 511.0) < tol_keV]
        near_1022 = peaks[np.abs(peaks - 1022.0) < tol_keV]

        if len(near_511) > 0:
            best = near_511[np.argmin(np.abs(near_511 - 511.0))]
            offset = best - 511.0
            print(f"  511 keV: DETECTED at {best:.2f} keV "
                  f"(offset {offset:+.2f} keV)")
        else:
            print(f"  511 keV: not detected within ±{tol_keV} keV")

        if len(near_1022) > 0:
            best = near_1022[np.argmin(np.abs(near_1022 - 1022.0))]
            offset = best - 1022.0
            print(f"  1022 keV: DETECTED at {best:.2f} keV "
                  f"(offset {offset:+.2f} keV)")
        else:
            print(f"  1022 keV: not detected within ±{tol_keV} keV")

        # Sum-peak search: look for P where P + 511 ≈ another peak
        print(f"  Sum-peak candidates (P + 511 ≈ Q):")
        found_any = False
        for P in peaks:
            if np.abs(P - 511.0) < tol_keV:
                continue
            companion = P + 511.0
            matches = peaks[np.abs(peaks - companion) < tol_keV]
            if len(matches) > 0:
                print(f"    {P:.1f} keV + 511 → {matches[0]:.1f} keV "
                      f"(Δ = {matches[0] - P:.1f} keV)")
                found_any = True
        if not found_any:
            print("    (none found)")


# =====================================================================
#  Tiered convergence plot (4-panel)
# =====================================================================

def plot_tiered_convergence(
    result,
    scored_df,
    tier_thresholds=None,
    target_isos=None,
    figsize=(18, 12),
) -> None:
    """
    4-panel convergence diagnostic plot:
      Panel 1: Confidence trajectories with tier bands
      Panel 2: Final confidence histogram with tier coloring
      Panel 3: Convergence metrics (max delta, active count)
      Panel 4: Tier distribution bar chart

    Parameters
    ----------
    result : SolverResult
        Output of iterative_solve(). Must have .history attribute.
    scored_df : pd.DataFrame
        With TierNumeric, Tier, Confidence columns.
    tier_thresholds : dict, optional
        Override tier boundaries.
    target_isos : list, optional
        Isotope names to highlight on trajectories.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np

    if tier_thresholds is None:
        tier_thresholds = {"confirmed": 0.65, "probable": 0.50, "possible": 0.30}

    history = getattr(result, 'history', [])
    tier_colors = {1: "#2ecc71", 2: "#f39c12", 3: "#e67e22", 4: "#e74c3c"}
    tier_names = {1: "Confirmed", 2: "Probable", 3: "Possible", 4: "Rejected"}

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax1, ax2, ax3, ax4 = axes.flat

    # ── Panel 1: Trajectories with tier bands ──
    bands = [
        (tier_thresholds["confirmed"], 1.0, "#2ecc71", 0.10, "Confirmed"),
        (tier_thresholds["probable"], tier_thresholds["confirmed"], "#f39c12", 0.10, "Probable"),
        (tier_thresholds["possible"], tier_thresholds["probable"], "#e67e22", 0.08, "Possible"),
        (0.0, tier_thresholds["possible"], "#e74c3c", 0.06, "Rejected"),
    ]
    for lo, hi, color, alpha, label in bands:
        ax1.axhspan(lo, hi, color=color, alpha=alpha, zorder=0)

    for thr_val in tier_thresholds.values():
        ax1.axhline(thr_val, color="gray", ls="--", lw=0.5, alpha=0.5)

    if history:
        n_iters = len(history)
        hyp_ids = {}
        for rec in history:
            conf_dict = getattr(rec, 'confidence_values', {})
            for hid in conf_dict:
                if hid not in hyp_ids:
                    hyp_ids[hid] = []

        for rec in history:
            conf_dict = getattr(rec, 'confidence_values', {})
            for hid in hyp_ids:
                hyp_ids[hid].append(conf_dict.get(hid, np.nan))

        for hid, traj in hyp_ids.items():
            final_val = traj[-1] if traj else 0
            # hid format is "Hypothesis|Spectrum" — match on Hypothesis part
            hyp_part = hid.split("|")[0] if "|" in hid else hid
            spec_part = hid.split("|")[1] if "|" in hid else ""
            if "Hypothesis" in scored_df.columns and "Spectrum" in scored_df.columns:
                mask = (scored_df["Hypothesis"].astype(str) == hyp_part)
                if spec_part:
                    mask = mask & (scored_df["Spectrum"].astype(str) == spec_part)
                row = scored_df[mask]
            elif "Hypothesis" in scored_df.columns:
                row = scored_df[scored_df["Hypothesis"].astype(str) == hyp_part]
            else:
                row = pd.DataFrame()
            tier = int(row["TierNumeric"].iloc[0]) if not row.empty and "TierNumeric" in row.columns else 4
            color = tier_colors.get(tier, "#999999")
            alpha = 0.7 if tier <= 2 else 0.2
            lw = 1.2 if tier <= 2 else 0.4

            # Highlight targets
            iso = row["Isotope"].iloc[0] if not row.empty else ""
            if target_isos and iso in target_isos:
                lw = 2.0
                alpha = 0.9

            ax1.plot(range(n_iters), traj, color=color, alpha=alpha, lw=lw)

    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Confidence")
    ax1.set_title("Confidence Trajectories")
    ax1.set_ylim(-0.02, 1.02)

    # ── Panel 2: Histogram ──
    for tier_num in [1, 2, 3, 4]:
        subset = scored_df[scored_df["TierNumeric"] == tier_num]["Confidence"]
        if not subset.empty:
            ax2.hist(subset, bins=30, range=(0, 1), alpha=0.6,
                     color=tier_colors[tier_num], label=tier_names[tier_num])
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Count")
    ax2.set_title("Confidence Distribution")
    ax2.legend(fontsize=8)

    # ── Panel 3: Convergence metrics ──
    if history:
        max_deltas = [getattr(h, 'max_delta_conf', 0) for h in history]
        n_active = [getattr(h, 'n_active', 0) for h in history]
        iters = range(len(history))

        ax3.plot(iters, max_deltas, "b-o", ms=3, label="Max Δ Confidence")
        ax3.set_ylabel("Max Δ Confidence", color="blue")
        ax3.tick_params(axis="y", labelcolor="blue")

        ax3b = ax3.twinx()
        ax3b.plot(iters, n_active, "r-s", ms=3, label="Active hypotheses")
        ax3b.set_ylabel("Active count", color="red")
        ax3b.tick_params(axis="y", labelcolor="red")

        ax3.set_xlabel("Iteration")
        ax3.set_title("Convergence Metrics")

    # ── Panel 4: Tier distribution bar chart ──
    tier_counts = scored_df["TierNumeric"].value_counts().sort_index()
    labels = [tier_names.get(t, f"T{t}") for t in tier_counts.index]
    colors = [tier_colors.get(t, "#999") for t in tier_counts.index]
    bars = ax4.bar(labels, tier_counts.values, color=colors, edgecolor="white")

    for bar, count in zip(bars, tier_counts.values):
        # Count unique isotopes in this tier
        tier_num = list(tier_counts.index)[list(tier_counts.values).index(count)]
        n_iso = scored_df[scored_df["TierNumeric"] == tier_num]["Isotope"].nunique()
        ax4.text(bar.get_x() + bar.get_width() / 2, count / 2,
                 f"{n_iso} iso", ha="center", fontsize=9,
                 color="white", fontweight="bold")

    ax4.set_ylabel("Hypotheses")
    ax4.set_title("Tier Distribution")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()
    return fig


# =====================================================================
#  Concentration & Summary Plots
# =====================================================================

# Tier color palette (shared across pipeline plots)
_TIER_COLORS = {
    "CONFIRMED": "#2ecc71",
    "PROBABLE":  "#f39c12",
    "POSSIBLE":  "#e67e22",
    "REJECTED":  "#e74c3c",
    1: "#2ecc71", 2: "#f39c12", 3: "#e67e22", 4: "#e74c3c",
}

_LUT_CACHE: Optional[Dict] = None


def load_concentration_lut(matrix: str = "fish_tissue") -> Dict[str, Dict]:
    """Load literature concentration ranges from the LUT JSON."""
    global _LUT_CACHE
    if _LUT_CACHE is None:
        lut_path = Path(__file__).parent.parent / "data" / "concentration_ranges_lut.json"
        if lut_path.exists():
            with open(lut_path) as f:
                _LUT_CACHE = json.load(f)
        else:
            _LUT_CACHE = {}
    return _LUT_CACHE.get(matrix, {})


def plot_concentrations_publication(
    conc_df: pd.DataFrame,
    agg_df: pd.DataFrame = None,
    scored_df: pd.DataFrame = None,
    config: Any = None,
    spectra_dict: dict = None,
    matrix: str = "fish_tissue",
    figsize: tuple = None,
    log_scale: bool = True,
) -> None:
    """
    Concentration bar chart with literature range bands and aggregated overlay.

    Features:
      - Literature range shaded bands from concentration_ranges_lut.json
      - Color coding by tier (green=Confirmed, amber=Probable)
      - Grouped bars per element (one per spectrum)
      - Log scale, error bars, auto-unit label (ppm/ppb)
      - Elements sorted by descending median concentration

    Parameters
    ----------
    conc_df : pd.DataFrame
        Output of calculate_concentrations().
    agg_df : pd.DataFrame, optional
        Output of aggregate_concentrations() (for best-estimate overlay).
    scored_df : pd.DataFrame, optional
        For tier information per isotope.
    config : NAAConfig, optional
    spectra_dict : dict, optional
    matrix : str
        Matrix type for LUT lookup.
    figsize : tuple, optional
        (width, height) in inches. If None, auto-sizes to fill a wide
        display: width scales with number of elements (min 18 in),
        height scales proportionally (min 8 in).
    """
    if conc_df is None or conc_df.empty:
        logger.warning("Empty concentration DataFrame; nothing to plot.")
        return

    if HAS_PLOTLY:
        return _plot_concentrations_publication_plotly(
            conc_df, agg_df, scored_df, config, spectra_dict, matrix, log_scale)

    df = conc_df
    df = _filter_conc_bounds(df, config)
    if df.empty:
        return

    # Extract element from isotope or use Element column
    if "Element" not in df.columns:
        from naa_utils import parse_isotope
        df["Element"] = df["Isotope"].apply(
            lambda x: parse_isotope(str(x))[0] or str(x))

    # Get tier info from scored_df
    tier_map = {}
    if scored_df is not None and "Tier" in scored_df.columns:
        for _, r in scored_df.iterrows():
            key = (str(r.get("Isotope", "")), str(r.get("Spectrum", "")))
            tier_map[key] = str(r.get("Tier", "POSSIBLE"))

    lut = load_concentration_lut(matrix)

    # Get unique elements sorted by median concentration (descending)
    elem_medians = df.groupby("Element")["Concentration_ppm"].median().sort_values(ascending=False)
    elements = list(elem_medians.index)

    # Spectrum ordering
    specs = sorted(df["Spectrum"].unique(),
                   key=lambda s: _chronological_sort_key(s, spectra_dict))
    n_specs = len(specs)
    hatches = ["", "//", "xx", "\\\\", "++", "--"]

    # Dynamic figsize: scale to fill wide displays
    if figsize is None:
        _dyn_width = max(18, len(elements) * 1.4)
        _dyn_height = max(8, _dyn_width * 0.45)
        figsize = (_dyn_width, _dyn_height)
    else:
        _dyn_width = max(figsize[0], len(elements) * 1.2)
        figsize = (_dyn_width, figsize[1])
    fig, ax = plt.subplots(figsize=figsize)

    bar_width = 0.7 / max(n_specs, 1)
    x_positions = np.arange(len(elements))

    # Determine literature range status for each element
    # Used for color coding: within=green(bright), above=red, below=amber, no_data=blue
    def _lit_status_color(elem, conc_val):
        """Return face color based on literature range comparison."""
        if elem not in lut or not np.isfinite(conc_val) or conc_val <= 0:
            return "#3498db"   # blue — no literature data
        lo = lut[elem].get("low_ppm", 0)
        hi = lut[elem].get("high_ppm", np.inf)
        if lo <= conc_val <= hi:
            return "#27ae60"   # green — within range
        elif conc_val > hi:
            return "#c0392b"   # red — above range
        else:
            return "#d4a017"   # dark amber — below range

    _spec_labeled = set()  # track which spectra have been labeled in legend
    for si, spec in enumerate(specs):
        spec_df = df[df["Spectrum"] == spec]
        concs = []
        uncs = []
        colors = []
        for elem in elements:
            edf = spec_df[spec_df["Element"] == elem]
            if edf.empty:
                concs.append(np.nan)
                uncs.append(np.nan)
                colors.append("#cccccc")
            else:
                # Inv-var weighted average (not sum — multiple isotopes
                # of same element are independent estimates, not additive)
                _cs = edf["Concentration_ppm"].values
                _us = edf["ConcentrationUnc_ppm"].values if "ConcentrationUnc_ppm" in edf.columns else np.full(len(edf), np.nan)
                _ok = np.isfinite(_cs) & np.isfinite(_us) & (_us > 0) & (_cs > 0)
                if _ok.sum() >= 2:
                    _w = 1.0 / np.square(_us[_ok])
                    c = float(np.sum(_w * _cs[_ok]) / np.sum(_w))
                    u = float(np.sqrt(1.0 / np.sum(_w)))
                elif _ok.sum() == 1:
                    c, u = float(_cs[_ok][0]), float(_us[_ok][0])
                else:
                    c = float(np.nanmean(_cs)) if len(_cs) > 0 else np.nan
                    u = 0.0
                concs.append(c)
                uncs.append(u)
                # Color by literature range status
                colors.append(_lit_status_color(elem, c))

        concs = np.array(concs, dtype=float)
        uncs = np.array(uncs, dtype=float)
        valid = np.isfinite(concs) & (concs > 0)

        xpos = x_positions + (si - n_specs / 2 + 0.5) * bar_width
        for i in range(len(elements)):
            if valid[i]:
                # Log-safe asymmetric error bars
                _yerr = None
                if np.isfinite(uncs[i]) and uncs[i] > 0:
                    if log_scale:
                        lo_err = min(uncs[i], concs[i] * 0.95)  # don't cross zero
                        hi_err = uncs[i]
                        _yerr = np.array([[lo_err], [hi_err]])
                    else:
                        _yerr = uncs[i]
                # Label first valid bar per spectrum (not first element index)
                _lbl = spec if spec not in _spec_labeled else ""
                if _lbl:
                    _spec_labeled.add(spec)
                ax.bar(xpos[i], concs[i], width=bar_width * 0.9,
                       color=colors[i], edgecolor="black", linewidth=0.5,
                       hatch=hatches[si % len(hatches)],
                       label=_lbl,
                       yerr=_yerr,
                       capsize=2, error_kw={"linewidth": 0.8})

    # Aggregated best-estimate overlay (diamond markers)
    if agg_df is not None and not agg_df.empty:
        _agg_col = "AvgConcentration_ppm" if "AvgConcentration_ppm" in agg_df.columns else "Concentration_ppm"
        _agg_unc_col = "AvgConcentrationUnc_ppm" if "AvgConcentrationUnc_ppm" in agg_df.columns else "ConcentrationUnc_ppm"
        _first_agg = True
        for i, elem in enumerate(elements):
            amatch = agg_df[agg_df["Element"] == elem] if "Element" in agg_df.columns else pd.DataFrame()
            if not amatch.empty:
                ac = float(amatch.iloc[0].get(_agg_col, np.nan))
                au = float(amatch.iloc[0].get(_agg_unc_col, 0.0))
                if np.isfinite(ac) and ac > 0:
                    _lbl = "Aggregated" if _first_agg else ""
                    _first_agg = False
                    ax.scatter(x_positions[i], ac, marker="D", s=60,
                               color="black", zorder=5, label=_lbl)
                    if np.isfinite(au) and au > 0:
                        if log_scale:
                            _lo_e = min(au, ac * 0.95)
                            ax.errorbar(x_positions[i], ac,
                                        yerr=np.array([[_lo_e], [au]]),
                                        fmt="none", ecolor="black",
                                        elinewidth=1.5, capsize=3, zorder=5)
                        else:
                            ax.errorbar(x_positions[i], ac, yerr=au,
                                        fmt="none", ecolor="black",
                                        elinewidth=1.5, capsize=3, zorder=5)

    # Literature range bands (data-coordinate rectangles) with CRM source labels
    from matplotlib.patches import FancyBboxPatch
    for i, elem in enumerate(elements):
        if elem in lut:
            lo = lut[elem].get("low_ppm", np.nan)
            hi = lut[elem].get("high_ppm", np.nan)
            if np.isfinite(lo) and np.isfinite(hi) and hi > 0:
                lo_plot = max(lo, 1e-6) if log_scale else lo
                ax.fill_between([i - 0.45, i + 0.45], lo_plot, hi,
                                alpha=0.15, color="#4A90D9", zorder=0)
                ax.hlines([lo_plot, hi], i - 0.45, i + 0.45,
                          colors="#4A90D9", linewidth=0.8, linestyles="--",
                          alpha=0.6, zorder=1)
                # Annotate CRM sources at the top of the range band
                sources = lut[elem].get("sources", [])
                if sources:
                    src_str = ", ".join(sources[:2])
                    if len(sources) > 2:
                        src_str += f" +{len(sources)-2}"
                    ax.text(i, hi * 1.15 if log_scale else hi + (hi - lo) * 0.05,
                            src_str, fontsize=5, ha="center", va="bottom",
                            color="#2c3e50", alpha=0.7, style="italic")

    ax.set_xticks(x_positions)
    _label_fs = max(7, min(10, 120 // max(len(elements), 1)))
    ax.set_xticklabels(elements, rotation=45, ha="right", fontsize=_label_fs)
    if log_scale:
        ax.set_yscale("log")
    ax.set_ylabel("Concentration (ppm)", fontsize=11)
    ax.set_xlabel("Element", fontsize=11)

    # V20: Sample-aware title
    if config:
        title = _build_sample_title(config)
        title = f"Elemental Concentrations (mg/kg) — {title}"
    else:
        title = "Elemental Concentrations (mg/kg) — Instrumental NAA"
    ax.set_title(title, fontsize=13, fontweight="bold")

    # Legend: spectra + literature range status colors
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    # Deduplicate
    seen = set()
    unique_h, unique_l = [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen.add(l)
            unique_h.append(h)
            unique_l.append(l)
    # Add range status patches
    unique_h.append(Patch(facecolor="#27ae60", label="Within lit. range"))
    unique_l.append("Within lit. range")
    unique_h.append(Patch(facecolor="#c0392b", label="Above lit. range"))
    unique_l.append("Above lit. range")
    unique_h.append(Patch(facecolor="#d4a017", label="Below lit. range"))
    unique_l.append("Below lit. range")
    unique_h.append(Patch(facecolor="#3498db", label="No lit. data"))
    unique_l.append("No lit. data")
    unique_h.append(Patch(facecolor="#4A90D9", alpha=0.15, label="Lit. range band"))
    unique_l.append("Lit. range band")
    ax.legend(unique_h, unique_l, loc="upper right", fontsize=7, framealpha=0.9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.show()
    return fig


def _plot_concentrations_publication_plotly(
    conc_df: pd.DataFrame,
    agg_df: pd.DataFrame = None,
    scored_df: pd.DataFrame = None,
    config: Any = None,
    spectra_dict: dict = None,
    matrix: str = "fish_tissue",
    log_scale: bool = True,
):
    """Plotly interactive version of the publication concentration chart."""
    import plotly.graph_objects as go

    df = conc_df
    df = _filter_conc_bounds(df, config)
    if df.empty:
        return None

    if "Element" not in df.columns:
        from naa_utils import parse_isotope
        df["Element"] = df["Isotope"].apply(
            lambda x: parse_isotope(str(x))[0] or str(x))

    # Tier map
    tier_map = {}
    if scored_df is not None and "Tier" in scored_df.columns:
        for _, r in scored_df.iterrows():
            key = (str(r.get("Isotope", "")), str(r.get("Spectrum", "")))
            tier_map[key] = str(r.get("Tier", "POSSIBLE"))

    lut = load_concentration_lut(matrix)

    # Elements sorted by descending median concentration
    elem_medians = df.groupby("Element")["Concentration_ppm"].median().sort_values(ascending=False)
    elements = list(elem_medians.index)
    n_elems = len(elements)

    # Spectrum ordering
    specs = sorted(df["Spectrum"].unique(),
                   key=lambda s: _chronological_sort_key(s, spectra_dict))
    n_specs = len(specs)

    # Distinct spectrum colors (not range-status colors — those go to bar outline)
    _spec_palette = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63", "#9C27B0", "#00BCD4"]

    # Range status: determines bar outline color + status annotation
    # Only flag above/below when the measurement is beyond 1σ of the range bound
    def _range_status(elem, conc_val, unc=0.0):
        """Return (status_str, outline_color). Uses 1σ uncertainty band."""
        if elem not in lut or not np.isfinite(conc_val) or conc_val <= 0:
            return "no_data", "#999999"
        lo = lut[elem].get("low_ppm", 0)
        hi = lut[elem].get("high_ppm", np.inf)
        sigma = float(unc) if np.isfinite(unc) and unc > 0 else 0.0
        # Above: only if lower bound of measurement (conc - σ) exceeds hi
        if conc_val - sigma > hi:
            return "above", "#c0392b"
        # Below: only if upper bound of measurement (conc + σ) is below lo
        if conc_val + sigma < lo:
            return "below", "#d4a017"
        return "within", "#27ae60"

    fig = go.Figure()

    # ── Literature range bands (plotted first, behind bars) ──
    # Use numeric x-axis for proper rectangle width
    # We'll map elements to integer positions
    elem_to_x = {e: i for i, e in enumerate(elements)}

    _lit_added = False
    for elem in elements:
        if elem not in lut:
            continue
        lo = lut[elem].get("low_ppm", np.nan)
        hi = lut[elem].get("high_ppm", np.nan)
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > 0):
            continue
        lo_plot = max(lo, 1e-6) if log_scale else lo
        sources = lut[elem].get("sources", [])
        src_str = ", ".join(sources[:2]) + (f" +{len(sources)-2}" if len(sources) > 2 else "")

        # Scatter trace for literature range (vertical line + markers at endpoints)
        fig.add_trace(go.Scatter(
            x=[elem, elem],
            y=[lo_plot, hi],
            mode="lines+markers",
            line=dict(color="rgba(74, 144, 217, 0.5)", width=6),
            marker=dict(symbol="line-ew-open", size=12, color="rgba(74, 144, 217, 0.7)",
                        line=dict(width=2, color="rgba(74, 144, 217, 0.7)")),
            name="Literature range" if not _lit_added else "",
            showlegend=not _lit_added,
            legendgroup="lit_range",
            hovertext=(
                f"<b>{elem}</b> literature range<br>"
                f"{lo:.3g} – {hi:.3g} ppm<br>"
                f"Sources: {src_str}"
            ),
            hoverinfo="text",
        ))
        _lit_added = True

    # ── Human-readable spectrum labels ──
    def _spec_label(s):
        s = str(s)
        if s.lower().startswith("spec"):
            short = s[4:].lower()
            if short.endswith('hr'):
                short = short[:-2]
            elif short.endswith('h'):
                short = short[:-1]
            else:
                # bare number → minutes
                return f"{short}-min count"
            return f"{short}-hour count"
        return s

    # ── Grouped bars per spectrum ──
    for si, spec in enumerate(specs):
        spec_df = df[df["Spectrum"] == spec]
        spec_color = _spec_palette[si % len(_spec_palette)]

        concs, uncs, outlines, hover_texts = [], [], [], []

        for elem in elements:
            edf = spec_df[spec_df["Element"] == elem]
            if edf.empty:
                concs.append(None)
                uncs.append(None)
                outlines.append("#cccccc")
                hover_texts.append("")
                continue

            _cs = edf["Concentration_ppm"].values
            _us = (edf["ConcentrationUnc_ppm"].values
                   if "ConcentrationUnc_ppm" in edf.columns
                   else np.full(len(edf), np.nan))
            _ok = np.isfinite(_cs) & (_cs > 0)
            _ok_unc = _ok & np.isfinite(_us) & (_us > 0)

            if _ok_unc.sum() >= 2:
                _w = 1.0 / np.square(_us[_ok_unc])
                c = float(np.sum(_w * _cs[_ok_unc]) / np.sum(_w))
                u = float(np.sqrt(1.0 / np.sum(_w)))
            elif _ok_unc.sum() == 1:
                c, u = float(_cs[_ok_unc][0]), float(_us[_ok_unc][0])
            elif _ok.sum() >= 1:
                # Have concentrations but no valid uncertainties — still show them
                c = float(np.mean(_cs[_ok]))
                u = 0.0
            else:
                concs.append(None)
                uncs.append(None)
                outlines.append("#cccccc")
                hover_texts.append("")
                continue

            concs.append(c)
            uncs.append(u if np.isfinite(u) and u > 0 else None)

            status, outline_c = _range_status(elem, c, unc=u)
            outlines.append(outline_c)

            # Hover text
            isotopes = ", ".join(edf["Isotope"].unique())
            tier_str = tier_map.get(
                (str(edf.iloc[0]["Isotope"]), spec), "—")
            lit_lo = lut.get(elem, {}).get("low_ppm", None)
            lit_hi = lut.get(elem, {}).get("high_ppm", None)
            lit_str = (f"{lit_lo:.3g} – {lit_hi:.3g} ppm"
                       if lit_lo is not None and lit_hi is not None
                       else "No literature data")
            sources = lut.get(elem, {}).get("sources", [])
            src_str = ", ".join(sources[:3]) if sources else "—"
            u_str = f" ± {u:.2g}" if u and u > 0 else ""
            hover_texts.append(
                f"<b>{elem}</b> ({isotopes})<br>"
                f"Spectrum: {spec}<br>"
                f"Conc: {c:.3g}{u_str} ppm<br>"
                f"Lit. range: {lit_str}<br>"
                f"CRM: {src_str}<br>"
                f"Tier: {tier_str}<br>"
                f"Status: {status}"
            )

        # Error bars
        error_y = None
        if any(u is not None and u > 0 for u in uncs):
            err_vals = [u if u is not None and u > 0 else 0 for u in uncs]
            error_y = dict(type="data", array=err_vals, visible=True,
                           thickness=1.5, width=3)

        fig.add_trace(go.Bar(
            name=_spec_label(spec),
            x=elements,
            y=concs,
            error_y=error_y,
            marker=dict(
                color=spec_color,
                opacity=0.85,
                line=dict(color=outlines, width=2.5),
            ),
            hovertext=hover_texts,
            hoverinfo="text",
        ))

    # ── Aggregated best-estimate overlay (diamond markers) ──
    if agg_df is not None and not agg_df.empty:
        _agg_col = ("AvgConcentration_ppm" if "AvgConcentration_ppm" in agg_df.columns
                     else "Concentration_ppm")
        _agg_unc_col = ("AvgConcentrationUnc_ppm" if "AvgConcentrationUnc_ppm" in agg_df.columns
                         else "ConcentrationUnc_ppm")
        agg_x, agg_y, agg_err, agg_hover = [], [], [], []
        for elem in elements:
            amatch = (agg_df[agg_df["Element"] == elem]
                      if "Element" in agg_df.columns else pd.DataFrame())
            if not amatch.empty:
                ac = float(amatch.iloc[0].get(_agg_col, np.nan))
                au = float(amatch.iloc[0].get(_agg_unc_col, 0.0))
                if np.isfinite(ac) and ac > 0:
                    agg_x.append(elem)
                    agg_y.append(ac)
                    agg_err.append(au if np.isfinite(au) else 0)
                    u_str = f" ± {au:.2g}" if np.isfinite(au) and au > 0 else ""
                    agg_hover.append(
                        f"<b>{elem}</b> (aggregated best estimate)<br>"
                        f"Conc: {ac:.3g}{u_str} ppm"
                    )
        if agg_x:
            fig.add_trace(go.Scatter(
                name="Aggregated",
                x=agg_x,
                y=agg_y,
                mode="markers",
                marker=dict(symbol="diamond", size=7, color="black",
                            line=dict(width=1, color="white")),
                error_y=dict(type="data", array=agg_err, visible=True,
                             color="black", thickness=2, width=5),
                hovertext=agg_hover,
                hoverinfo="text",
            ))

    # ── Title ──
    if config:
        title_text = f"Elemental Concentrations (mg/kg) — {_build_sample_title(config)}"
    else:
        title_text = "Elemental Concentrations (mg/kg) — NAA"

    fig.update_layout(
        barmode="group",
        bargap=0.25,
        bargroupgap=0.08,
        title=dict(text=title_text, font=dict(size=14),
                   y=0.98, x=0.5, xanchor="center", yanchor="top"),
        xaxis_title="Element",
        yaxis_title="Concentration (ppm)",
        yaxis_type="log" if log_scale else "linear",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5,
            font=dict(size=10),
        ),
        template="plotly_white",
        hovermode="x unified",
        height=580,
        margin=dict(t=120, b=60),
        updatemenus=[dict(
            type="buttons",
            direction="left",
            x=0.0, y=1.16,
            buttons=[
                dict(label="Log", method="relayout",
                     args=[{"yaxis.type": "log"}]),
                dict(label="Linear", method="relayout",
                     args=[{"yaxis.type": "linear"}]),
            ],
        )],
        # Bar outline color key — placed well below x-axis labels
        annotations=[dict(
            text=("<b>Bar outline:</b> "
                  "<span style='color:#27ae60'>■</span> within lit. range  "
                  "<span style='color:#c0392b'>■</span> above  "
                  "<span style='color:#d4a017'>■</span> below  "
                  "<span style='color:#999999'>■</span> no data"),
            xref="paper", yref="paper", x=0.5, y=-0.22,
            showarrow=False, font=dict(size=10),
            xanchor="center",
        )],
    )
    # Ensure x-axis labels aren't clipped by bottom margin
    fig.update_xaxes(tickangle=-45)
    fig.update_layout(margin=dict(b=120))
    fig.show()
    return fig


# LEGACY — superseded by format_discrimination_table() in naa_discrimination.py
# Kept for backward compatibility with existing notebooks.
def format_results_table(
    scored_df: pd.DataFrame,
    concentration_df: pd.DataFrame = None,
    agg_df: pd.DataFrame = None,
    matrix: str = "fish_tissue",
) -> pd.DataFrame:
    """
    Summary table with concentration, tier, literature range, and status.

    Columns: Element | Isotope | Conc +/- Unc | Tier | Spectra | Lit. Range | Status

    Parameters
    ----------
    scored_df : pd.DataFrame
        Final scored hypotheses with Tier column.
    concentration_df : pd.DataFrame, optional
        Per-spectrum concentrations.
    agg_df : pd.DataFrame, optional
        Aggregated concentrations.
    matrix : str
        For LUT lookup.

    Returns
    -------
    pd.DataFrame styled for display.
    """
    lut = load_concentration_lut(matrix)

    # Build from confident hypotheses
    if "TierNumeric" in scored_df.columns:
        conf_df = scored_df[scored_df["TierNumeric"] <= 2]
    elif "Tier" in scored_df.columns:
        conf_df = scored_df[scored_df["Tier"].isin(["CONFIRMED", "PROBABLE"])]
    else:
        conf_df = scored_df[scored_df["Confidence"] >= 0.50]

    if "Element" not in conf_df.columns:
        from naa_utils import parse_isotope
        conf_df["Element"] = conf_df["Isotope"].apply(
            lambda x: parse_isotope(str(x))[0] or str(x))

    # Build element-level table
    rows = []
    for elem, grp in conf_df.groupby("Element"):
        isotopes = sorted(grp["Isotope"].unique())
        spectra = sorted(grp["Spectrum"].unique())
        best_tier = int(grp["TierNumeric"].min()) if "TierNumeric" in grp.columns else 0
        tier_label = {1: "Confirmed", 2: "Probable", 3: "Possible"}.get(best_tier, "—")
        conf_mean = float(grp["Confidence"].mean())

        # Concentration
        conc_str = "—"
        _quantifiable = True
        if agg_df is not None and "Element" in agg_df.columns and elem in agg_df["Element"].values:
            arow = agg_df[agg_df["Element"] == elem].iloc[0]
            c = float(arow.get("AvgConcentration_ppm", arow.get("Concentration_ppm", np.nan)))
            u = float(arow.get("AvgConcentrationUnc_ppm", arow.get("ConcentrationUnc_ppm", np.nan)))
            if np.isfinite(c) and c > 0:
                _rel_unc = (u / c) if (np.isfinite(u) and u > 0) else 0.0
                if _rel_unc > 1.0:
                    # Uncertainty > 100% of value — not a real measurement
                    conc_str = f"~{fmt_ppm(c)} (unc > value)"
                    _quantifiable = False
                elif np.isfinite(u) and u > 0:
                    conc_str = f"{fmt_ppm(c)} ± {fmt_ppm(u)}"
                else:
                    conc_str = fmt_ppm(c)
        elif concentration_df is not None and "Element" in concentration_df.columns:
            cdf_e = concentration_df[concentration_df["Element"] == elem]
            if len(cdf_e) > 0:
                c = float(cdf_e["Concentration_ppm"].median())
                conc_str = f"~{fmt_ppm(c)}"

        # If concentration is still unknown but activity was measured,
        # it means cross-section data is missing for the quantification step.
        if conc_str == "—":
            has_activity = (
                "AvgActivity" in grp.columns
                and grp["AvgActivity"].apply(
                    lambda v: np.isfinite(v) and v > 0
                ).any()
            )
            if has_activity:
                conc_str = "no XS data"

        # Literature range
        if elem in lut:
            lo = lut[elem].get("low_ppm", np.nan)
            hi = lut[elem].get("high_ppm", np.nan)
            lit_str = f"{fmt_ppm(lo)}–{fmt_ppm(hi)}" if np.isfinite(lo) and np.isfinite(hi) else "—"
        else:
            lit_str = "—"

        # Status (sigma-aware literature comparison)
        # GREEN "OK"       = point estimate inside range
        # YELLOW "~high/~low" = point estimate outside, but < 1σ from boundary
        # ORANGE "HIGH/LOW"  = 1-2σ outside boundary
        # RED "HIGH!/LOW!"   = > 2σ outside boundary
        status = "—"
        _c_num = np.nan
        _u_num = 0.0
        if agg_df is not None and "Element" in agg_df.columns and elem in agg_df["Element"].values:
            arow = agg_df[agg_df["Element"] == elem].iloc[0]
            _c_num = float(arow.get("AvgConcentration_ppm", arow.get("Concentration_ppm", np.nan)))
            _u_num = float(arow.get("AvgConcentrationUnc_ppm", arow.get("ConcentrationUnc_ppm", 0)))
            if not np.isfinite(_u_num) or _u_num < 0:
                _u_num = 0.0

        if np.isfinite(_c_num) and _c_num > 0 and elem in lut:
            lo = lut[elem].get("low_ppm", 0)
            hi = lut[elem].get("high_ppm", np.inf)
            if lo <= _c_num <= hi:
                status = "OK"
            elif _c_num > hi:
                # Overshooting — how many sigma above upper limit?
                n_sig = (_c_num - hi) / _u_num if _u_num > 0 else 99.0
                if n_sig < 1.0:
                    status = "~high"
                elif n_sig < 2.0:
                    status = "HIGH"
                else:
                    status = "HIGH!"
            else:  # c < lo
                # Undershooting — how many sigma below lower limit?
                n_sig = (lo - _c_num) / _u_num if _u_num > 0 else 99.0
                if n_sig < 1.0:
                    status = "~low"
                elif n_sig < 2.0:
                    status = "LOW"
                else:
                    status = "LOW!"
        elif np.isfinite(_c_num) and _c_num > 0 and elem not in lut:
            status = "—"
        elif conc_str == "no XS data":
            status = "—"
        else:
            status = "OK"

        # Spectrum labels: use short names (e.g. "30m, 3h, 24h")
        def _short_spec(s):
            s = str(s)
            if s.lower().startswith("spec"):
                return s[4:]
            return s[:8]
        spec_str = ", ".join(_short_spec(s) for s in spectra)

        rows.append({
            "Element": elem,
            "Isotope(s)": ", ".join(isotopes),
            "Conc (ppm)": conc_str,
            "Tier": tier_label,
            "Spectra": spec_str,
            "Lit. Range (ppm)": lit_str,
            "Status": status,
            "Confidence": f"{conf_mean:.3f}",
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Sort by tier then element
    tier_order = {"Confirmed": 0, "Probable": 1, "Possible": 2, "—": 3}
    result["_sort"] = result["Tier"].map(tier_order).fillna(3)
    result = result.sort_values(["_sort", "Element"]).drop(columns="_sort").reset_index(drop=True)

    # Color-code Status column (semi-transparent for light + dark theme compat)
    _STATUS_COLORS = {
        "OK":    "background-color: rgba(39, 174, 96, 0.25); color: inherit",
        "~high": "background-color: rgba(243, 156, 18, 0.25); color: inherit",
        "~low":  "background-color: rgba(243, 156, 18, 0.25); color: inherit",
        "HIGH":  "background-color: rgba(230, 126, 34, 0.35); color: inherit",
        "LOW":   "background-color: rgba(230, 126, 34, 0.35); color: inherit",
        "HIGH!": "background-color: rgba(231, 76, 60, 0.35); color: inherit",
        "LOW!":  "background-color: rgba(231, 76, 60, 0.35); color: inherit",
    }

    def _style_status(val):
        return _STATUS_COLORS.get(str(val), "")

    styled = result.style.map(_style_status, subset=["Status"])
    styled = styled.hide(axis="index")
    return styled


def plot_decay_curves(
    scored_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    spectra_dict: Dict[str, Any],
    config: Any,
    max_panels: int = 12,
    figsize: tuple = (16, 12),
) -> None:
    """
    Plot measured vs expected decay curves for confirmed isotopes.

    For each confirmed isotope detected in 2+ spectra:
      - Measured activity (data points) vs time since irradiation stop
      - Expected exponential decay curve overlay
      - S8 score displayed per panel

    Parameters
    ----------
    scored_df : pd.DataFrame
        Must have Tier/TierNumeric and S8_DecayConsistency columns.
    edges_df : pd.DataFrame
        Edge table from EM solver (for A_row values).
    spectra_dict : dict
    config : NAAConfig
    max_panels : int
        Maximum number of isotope panels to show.
    """
    from naa_utils import parse_dt

    irr_stop = parse_dt(getattr(config, "irr_stop", None))
    if irr_stop is None:
        logger.warning("No irr_stop in config; cannot plot decay curves.")
        return

    # Select confirmed/probable isotopes in 2+ spectra
    if "TierNumeric" in scored_df.columns:
        sel = scored_df[scored_df["TierNumeric"] <= 2]
    else:
        sel = scored_df[scored_df["Confidence"] >= 0.50]

    # Group by isotope, require 2+ spectra
    iso_groups = {}
    for iso, grp in sel.groupby("Isotope"):
        specs = grp["Spectrum"].unique()
        if len(specs) >= 2:
            iso_groups[iso] = grp

    if not iso_groups:
        logger.info("No multi-spectrum confirmed isotopes for decay curves.")
        return

    # Sort by S8 (ascending — worst first, most interesting)
    iso_list = sorted(iso_groups.keys(),
                      key=lambda x: float(iso_groups[x]["S8_DecayConsistency"].mean())
                      if "S8_DecayConsistency" in iso_groups[x].columns else 0.5)
    iso_list = iso_list[:max_panels]

    n = len(iso_list)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for idx, iso in enumerate(iso_list):
        ax = axes[idx // ncols, idx % ncols]
        grp = iso_groups[iso]
        hl = float(grp.iloc[0].get("HalfLife", np.nan))
        s8_mean = float(grp["S8_DecayConsistency"].mean()) if "S8_DecayConsistency" in grp.columns else np.nan

        times, activities, uncs = [], [], []
        for _, row in grp.iterrows():
            spec_label = str(row.get("Spectrum", ""))
            spec_obj = spectra_dict.get(spec_label)
            if spec_obj is None:
                continue
            s_start = parse_dt(getattr(spec_obj, "start_time", None))
            if s_start is None:
                continue
            Td = (s_start - irr_stop).total_seconds()
            # Activity from row
            A = float(row.get("AvgActivity", np.nan))
            dA = float(row.get("AvgActivityUncertainty", np.nan))
            if not np.isfinite(A) or A <= 0:
                continue
            times.append(Td)
            activities.append(A)
            uncs.append(dA if np.isfinite(dA) and dA > 0 else A * 0.2)

        if len(times) < 2:
            ax.set_visible(False)
            continue

        times = np.array(times)
        activities = np.array(activities)
        uncs = np.array(uncs)

        # Sort by time
        order = np.argsort(times)
        times, activities, uncs = times[order], activities[order], uncs[order]

        # Plot measured data points with spectrum labels
        t_hours = times / 3600.0
        ax.errorbar(t_hours, activities, yerr=uncs,
                     fmt="o", color="#2ecc71", markersize=6,
                     capsize=3, label="Measured", zorder=3)

        # Annotate each data point with spectrum label
        for pt_idx, row_iter in enumerate(grp.iterrows()):
            _, row_data = row_iter
            sp = str(row_data.get("Spectrum", ""))
            if pt_idx < len(t_hours):
                ax.annotate(sp, (t_hours[pt_idx], activities[pt_idx]),
                           textcoords="offset points", xytext=(4, 4),
                           fontsize=5, alpha=0.7)

        # Expected decay curve (theoretical from known half-life)
        if np.isfinite(hl) and hl > 0:
            lam = np.log(2.0) / hl
            # Back-correct first point to t=0 for reference
            A0_est = activities[0] * np.exp(lam * times[0])
            t_curve = np.linspace(0, times[-1] * 1.2, 200)
            A_curve = A0_est * np.exp(-lam * t_curve)
            ax.plot(t_curve / 3600.0, A_curve, "--", color="#3498db",
                    linewidth=1.5, alpha=0.6, label="Theory (NNDC t½)")

        # Exponential fit to measured data (line of best fit)
        if len(times) >= 2:
            try:
                # Log-linear fit: ln(A) = ln(A0) - λ_fit * t
                log_A = np.log(activities)
                coeffs = np.polyfit(times, log_A, 1)
                lam_fit = -coeffs[0]
                A0_fit = np.exp(coeffs[1])
                t_fit = np.linspace(times[0] * 0.9, times[-1] * 1.1, 200)
                A_fit = A0_fit * np.exp(-lam_fit * t_fit)
                hl_fit = np.log(2.0) / lam_fit if lam_fit > 0 else np.inf
                hl_fit_str = (f"t½_fit={hl_fit:.0f}s" if hl_fit < 3600
                              else f"t½_fit={hl_fit/3600:.1f}h")
                ax.plot(t_fit / 3600.0, A_fit, "-", color="#e74c3c",
                        linewidth=1.2, alpha=0.8, label=f"Fit ({hl_fit_str})")
            except Exception:
                pass

        ax.set_yscale("log")
        ax.set_xlabel("Time since irr. stop (h)", fontsize=8)
        ax.set_ylabel("Activity (Bq)", fontsize=8)

        s8_str = f"S8={s8_mean:.2f}" if np.isfinite(s8_mean) else "S8=N/A"
        hl_str = f"t½={hl:.0f}s" if np.isfinite(hl) and hl < 3600 else (
            f"t½={hl/3600:.1f}h" if np.isfinite(hl) else "t½=?")
        ax.set_title(f"{iso}  ({hl_str}, {s8_str})", fontsize=9, fontweight="bold")
        ax.legend(fontsize=6, loc="upper right")
        ax.tick_params(labelsize=7)

    # Hide unused panels
    for idx in range(n, nrows * ncols):
        axes[idx // ncols, idx % ncols].set_visible(False)

    fig.suptitle("Cross-Spectrum Decay Consistency", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.show()
    return fig


def plot_peak_assignments(
    edges_df: pd.DataFrame,
    scored_df: pd.DataFrame = None,
    top_n: int = 15,
    figsize: tuple = (16, 9),
) -> None:
    """
    Stacked horizontal bar chart showing EM deconvolution peak assignments.

    Shows the top N most-contested peaks (aggregated across all spectra),
    with each segment representing one isotope's share of the peak's total
    counts.  Total counts annotated on the right axis.

    Parameters
    ----------
    edges_df : pd.DataFrame
        Edge table from EM solver with c_assigned, PeakEnergy, Isotope columns.
    scored_df : pd.DataFrame, optional
        For tier information (coloring).
    top_n : int
        Number of most-contested peaks to show.
    """
    if edges_df is None or edges_df.empty:
        logger.warning("Empty edges DataFrame; nothing to plot.")
        return

    required = {"PeakEnergy", "Isotope", "c_assigned"}
    if not required.issubset(edges_df.columns):
        missing = required - set(edges_df.columns)
        logger.warning(f"Missing columns in edges_df: {missing}")
        return

    df = edges_df
    df["c_assigned"] = df["c_assigned"].astype(float)
    df = df[np.isfinite(df["c_assigned"]) & (df["c_assigned"] > 0)]

    # Filter out __BG__ rows
    if "Isotope" in df.columns:
        df = df[~df["Isotope"].str.contains("__BG__", na=False)]

    # Filter out Conf=0 isotopes (rejected hypotheses shouldn't appear as claimants)
    if scored_df is not None and not scored_df.empty and "Confidence" in scored_df.columns:
        rejected = set(scored_df.loc[scored_df["Confidence"] <= 0, "Isotope"].unique())
        if rejected:
            df = df[~df["Isotope"].isin(rejected)]

    if df.empty:
        return

    # Aggregate across all spectra per peak
    n_spectra = df["Spectrum"].nunique() if "Spectrum" in df.columns else 1

    # Find most-contested peaks (most isotopes contributing)
    peak_contest = df.groupby("PeakEnergy").agg(
        n_isos=("Isotope", "nunique"),
        total_counts=("c_assigned", "sum"),
    ).reset_index()
    peak_contest = peak_contest.sort_values(
        ["n_isos", "total_counts"], ascending=[False, False]
    ).head(top_n)

    peak_energies = peak_contest["PeakEnergy"].values
    df_sel = df[df["PeakEnergy"].isin(peak_energies)]

    # Pivot: peaks x isotopes (summed across spectra)
    pivot = df_sel.pivot_table(
        index="PeakEnergy", columns="Isotope",
        values="c_assigned", aggfunc="sum", fill_value=0,
    )
    # Sort peaks by total counts
    row_totals = pivot.sum(axis=1).sort_values(ascending=True)
    pivot = pivot.loc[row_totals.index]

    # Get tier colors if available; use tab20 for unique isotope colors
    iso_colors = {}
    cmap = plt.cm.tab20
    for i, iso in enumerate(pivot.columns):
        if scored_df is not None and "Tier" in scored_df.columns:
            tier_rows = scored_df[scored_df["Isotope"] == iso]
            if not tier_rows.empty:
                tier = str(tier_rows.iloc[0].get("Tier", "POSSIBLE"))
                iso_colors[iso] = _TIER_COLORS.get(tier, mcolors.to_hex(cmap(i % 20)))
                continue
        iso_colors[iso] = mcolors.to_hex(cmap(i % 20))

    # Use wider figure with extra right margin for legend
    fig, ax = plt.subplots(figsize=figsize)

    # Normalize to fractions
    row_sums = pivot.sum(axis=1).replace(0, 1)
    pivot_frac = pivot.div(row_sums, axis=0)

    # Y-labels include total counts
    y_labels = []
    for e in pivot_frac.index:
        total = row_totals.get(e, 0)
        n_claimants = int((pivot.loc[e] > 0).sum())
        y_labels.append(f"{e:.1f} keV  ({total:.0f} cts, {n_claimants} iso)")
    y_pos = np.arange(len(y_labels))

    left = np.zeros(len(y_labels))
    for iso in pivot_frac.columns:
        widths = pivot_frac[iso].values
        ax.barh(y_pos, widths, left=left, height=0.7,
                color=iso_colors.get(iso, "#95a5a6"),
                edgecolor="white", linewidth=0.5,
                label=iso)
        # Label segments > 8% (lowered threshold for readability)
        for j, w in enumerate(widths):
            if w > 0.08:
                pct = f"{w:.0%}" if w < 0.15 else f"{iso}\n{w:.0%}"
                ax.text(left[j] + w / 2, y_pos[j],
                        iso if w > 0.15 else f"{w:.0%}",
                        ha="center", va="center", fontsize=6,
                        fontweight="bold", color="white")
        left += widths

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9, fontfamily="monospace")
    ax.set_xlabel("Fraction of Peak Counts", fontsize=11)
    title = "EM Deconvolution — Most Contested Peaks"
    if n_spectra > 1:
        title += f" (aggregated across {n_spectra} spectra)"
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1)

    # Legend: deduplicate, place outside plot area to avoid cutoff
    handles, labels = ax.get_legend_handles_labels()
    # Deduplicate
    seen = {}
    unique_h, unique_l = [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = True
            unique_h.append(h)
            unique_l.append(l)

    # Sort legend entries by total assigned counts (descending)
    iso_totals = pivot.sum(axis=0).to_dict()
    paired = sorted(zip(unique_l, unique_h),
                    key=lambda x: iso_totals.get(x[0], 0), reverse=True)
    unique_l, unique_h = zip(*paired) if paired else ([], [])

    # Place legend outside right edge with dynamic columns
    n_legend = len(unique_h)
    ncols = max(1, min(3, n_legend // 8 + 1))
    ax.legend(unique_h, unique_l,
              loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=7, ncol=ncols, framealpha=0.95,
              borderaxespad=0.0, title="Isotope (by total cts)",
              title_fontsize=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(right=0.75)  # make room for legend
    plt.tight_layout(rect=[0, 0, 0.75, 1])
    plt.show()
    return fig


def plot_pipeline_dashboard(
    scored_df: pd.DataFrame,
    concentration_df: pd.DataFrame = None,
    agg_df: pd.DataFrame = None,
    feedback_history: List[Dict] = None,
    config: Any = None,
    matrix: str = "fish_tissue",
    figsize: tuple = (22, 12),
) -> None:
    """
    Single-figure 2x3 dashboard summarizing the full pipeline result.

    Layout:
      [Tier donut]  [Concentration overview]  [Score radar]
      [Confidence histogram]  [Multi-spectrum scatter]  [Key metrics]

    Parameters
    ----------
    scored_df : pd.DataFrame
        Final scored hypotheses.
    concentration_df : pd.DataFrame, optional
    agg_df : pd.DataFrame, optional
    feedback_history : list, optional
    config : NAAConfig, optional
    matrix : str
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)

    # -- Panel 1: Tier Donut Chart --
    ax1 = axes[0, 0]
    if "TierNumeric" in scored_df.columns:
        tier_counts = scored_df["TierNumeric"].value_counts().sort_index()
        tier_names = {1: "Confirmed", 2: "Probable", 3: "Possible", 4: "Rejected"}
        labels = [tier_names.get(t, f"T{t}") for t in tier_counts.index]
        colors = [_TIER_COLORS.get(t, "#95a5a6") for t in tier_counts.index]
        wedges, texts, autotexts = ax1.pie(
            tier_counts.values, labels=labels, colors=colors,
            autopct="%1.0f%%", startangle=90, pctdistance=0.75,
            textprops={"fontsize": 9},
        )
        # Donut hole
        centre_circle = plt.Circle((0, 0), 0.55, fc="white")
        ax1.add_artist(centre_circle)
        total = int(tier_counts.sum())
        ax1.text(0, 0, f"{total}\nhyp.", ha="center", va="center",
                 fontsize=12, fontweight="bold")
    ax1.set_title("Tier Distribution", fontsize=11, fontweight="bold")

    # -- Panel 2: Concentration Overview (color = lit. range status) --
    ax2 = axes[0, 1]
    if agg_df is not None and not agg_df.empty and "Element" in agg_df.columns:
        lut = load_concentration_lut(matrix)
        _conc_col = "AvgConcentration_ppm" if "AvgConcentration_ppm" in agg_df.columns else "Concentration_ppm"
        _unc_col = "AvgConcentrationUnc_ppm" if "AvgConcentrationUnc_ppm" in agg_df.columns else "ConcentrationUnc_ppm"
        plot_df = agg_df.sort_values(_conc_col, ascending=True).tail(15)
        y_pos = np.arange(len(plot_df))
        colors_c = []
        for _, r in plot_df.iterrows():
            elem = str(r.get("Element", ""))
            c = float(r.get(_conc_col, 0))
            if elem in lut:
                lo = lut[elem].get("low_ppm", 0)
                hi = lut[elem].get("high_ppm", np.inf)
                if lo <= c <= hi:
                    colors_c.append("#27ae60")   # green — within
                elif c > hi:
                    colors_c.append("#c0392b")   # red — above
                else:
                    colors_c.append("#d4a017")   # amber — below
            else:
                colors_c.append("#3498db")       # blue — no data

        ax2.barh(y_pos, plot_df[_conc_col].values,
                 color=colors_c, edgecolor="black", linewidth=0.5, height=0.7)
        if _unc_col in plot_df.columns:
            ax2.errorbar(plot_df[_conc_col].values, y_pos,
                         xerr=plot_df[_unc_col].values,
                         fmt="none", color="black", capsize=2, linewidth=0.8)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(plot_df["Element"].values, fontsize=9)
        ax2.set_xscale("log")
        ax2.set_xlabel("ppm", fontsize=9)
    ax2.set_title("Elemental Concentrations", fontsize=11, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # -- Panel 3: Score Radar (Tier 1 vs Tier 2 means) --
    ax3 = axes[0, 2]
    # Collect score columns: S1_*, S2_*, ..., S12_*, S_deconv, S_matrix
    _SCORE_PREFIXES = {
        "S1_": "S1", "S2_": "S2", "S3_": "S3", "S4_": "S4",
        "S5_": "S5", "S6_": "S6", "S7_": "S7", "S8_": "S8",
        "S9_": "S9", "S10_": "S10", "S11_": "S11", "S12_": "S12",
        "S_deconv": "Sdc", "S_matrix": "Smx",
    }
    score_cols = []
    short_names_map = []
    for c in scored_df.columns:
        for prefix, label in _SCORE_PREFIXES.items():
            if c == prefix.rstrip("_") or c.startswith(prefix):
                score_cols.append(c)
                short_names_map.append(label)
                break
    if score_cols and "TierNumeric" in scored_df.columns:
        t1 = scored_df[scored_df["TierNumeric"] == 1]
        t2 = scored_df[scored_df["TierNumeric"] == 2]
        short_names = short_names_map
        angles = np.linspace(0, 2 * np.pi, len(score_cols), endpoint=False).tolist()
        angles += angles[:1]  # close the loop

        # Compute means excluding NaN and zero (inapplicable scores).
        # For isotopes where a score can't be computed (e.g. single-line
        # isotope → S5=NaN, S1≈0.1, S3≈0.3), these drag down the mean
        # unfairly.  We compute the mean of *applicable* values (>0 and
        # finite) so the radar shows average quality *where the score
        # applies*, not penalised by missing data.
        def _applicable_mean(series):
            """Mean of finite, positive values (score was actually computed)."""
            vals = series.values.astype(float)
            ok = np.isfinite(vals) & (vals > 0.05)  # 0.05 threshold: skip
            # hardcoded NA-substitute values like s1_single_peak=0.10
            if ok.sum() > 0:
                return float(np.mean(vals[ok]))
            return 0.0

        # Also track what fraction of isotopes had an applicable score
        def _applicable_frac(series):
            vals = series.values.astype(float)
            ok = np.isfinite(vals) & (vals > 0.05)
            return float(ok.sum()) / max(len(vals), 1)

        t1_means = [_applicable_mean(t1[c]) if len(t1) > 0 else 0 for c in score_cols]
        t2_means = [_applicable_mean(t2[c]) if len(t2) > 0 else 0 for c in score_cols]
        t1_fracs = [_applicable_frac(t1[c]) if len(t1) > 0 else 0 for c in score_cols]
        t1_means += t1_means[:1]
        t2_means += t2_means[:1]

        ax3.remove()
        ax3 = fig.add_subplot(2, 3, 3, polar=True)
        ax3.fill(angles, t1_means, alpha=0.25, color="#2ecc71")
        ax3.plot(angles, t1_means, "o-", color="#2ecc71", linewidth=1.5,
                 markersize=3, label=f"Tier 1 (n={len(t1)})")
        if len(t2) > 0:
            ax3.fill(angles, t2_means, alpha=0.15, color="#f39c12")
            ax3.plot(angles, t2_means, "s--", color="#f39c12", linewidth=1.5,
                     markersize=3, label=f"Tier 2 (n={len(t2)})")
        else:
            ax3.plot([], [], "s--", color="#f39c12", label="Tier 2 (n=0)")

        # Mark scores where <50% of T1 isotopes had applicable data
        # (these means are based on a small subset — less reliable)
        for i, frac in enumerate(t1_fracs):
            if 0 < frac < 0.5:
                ax3.plot(angles[i], t1_means[i], "x", color="red",
                         markersize=6, markeredgewidth=1.5, zorder=10)

        ax3.set_xticks(angles[:-1])
        ax3.set_xticklabels(short_names, fontsize=7)
        ax3.set_ylim(0, 1)
        ax3.set_title("Score Profiles (applicable only)", fontsize=11,
                       fontweight="bold", pad=15)
        ax3.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.3, 1.1))

    # -- Panel 4: Confidence Histogram (color-coded by tier) --
    ax4 = axes[1, 0]
    if "Confidence" in scored_df.columns:
        conf_vals = scored_df["Confidence"].values
        # Color bars by tier region
        bins = np.linspace(0, 1, 41)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        counts_hist, _ = np.histogram(conf_vals, bins=bins)
        _t_conf = 0.65
        _t_prob = 0.50
        _t_poss = 0.30
        for i in range(len(bin_centers)):
            bc = bin_centers[i]
            if bc >= _t_conf:
                clr = "#2ecc71"
            elif bc >= _t_prob:
                clr = "#f39c12"
            elif bc >= _t_poss:
                clr = "#e67e22"
            else:
                clr = "#95a5a6"
            ax4.bar(bc, counts_hist[i], width=bins[1] - bins[0],
                    color=clr, edgecolor="white", linewidth=0.3, alpha=0.85)
        # Tier boundary lines
        for thresh, lbl, clr in [
            (_t_conf, "Confirmed", "#2ecc71"),
            (_t_prob, "Probable", "#f39c12"),
            (_t_poss, "Possible", "#e67e22"),
        ]:
            ax4.axvline(thresh, color=clr, linewidth=1.5, linestyle="--",
                        label=f"{lbl} ({thresh})", alpha=0.8)
        # Valley cutoff (from solver) — the actual bimodal split
        _valley = None
        if "ValleyCutoff" in scored_df.columns:
            _valley = float(scored_df["ValleyCutoff"].iloc[0])
        elif hasattr(scored_df, "attrs") and "valley_cutoff" in scored_df.attrs:
            _valley = float(scored_df.attrs["valley_cutoff"])
        if _valley is not None and 0 < _valley < 1:
            ax4.axvline(_valley, color="#e74c3c", linewidth=2.0, linestyle="-",
                        label=f"Valley ({_valley:.2f})", alpha=0.9)
        ax4.set_xlabel("Confidence", fontsize=10)
        ax4.set_ylabel("Count", fontsize=10)
        # Use symlog if dynamic range > 10x
        if counts_hist.max() > 10 * max(np.median(counts_hist[counts_hist > 0]), 1):
            ax4.set_yscale("symlog", linthresh=2)
        ax4.legend(fontsize=7)
    ax4.set_title("Confidence Distribution", fontsize=11, fontweight="bold")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    # -- Panel 5: Cross-Spectrum Agreement --
    ax5 = axes[1, 1]
    _drew_cross = False
    if "Spectrum" in scored_df.columns and "Confidence" in scored_df.columns:
        specs = sorted(scored_df["Spectrum"].unique())
        if len(specs) >= 2:
            # Pivot: isotope x spectrum confidences
            pivot = scored_df.pivot_table(
                index="Isotope", columns="Spectrum",
                values="Confidence", aggfunc="max",
            )
            if len(pivot.columns) >= 2:
                s1, s2 = pivot.columns[0], pivot.columns[1]
                x = pivot[s1].values
                y = pivot[s2].values
                valid = np.isfinite(x) & np.isfinite(y)
                if "TierNumeric" in scored_df.columns:
                    iso_tier = scored_df.groupby("Isotope")["TierNumeric"].min()
                    colors_s = [_TIER_COLORS.get(int(iso_tier.get(iso, 4)), "#cccccc")
                                for iso in pivot.index]
                else:
                    colors_s = "#3498db"
                sc = ax5.scatter(x[valid], y[valid],
                            c=[c for c, v in zip(colors_s, valid) if v]
                            if isinstance(colors_s, list) else colors_s,
                            s=25, alpha=0.6, edgecolor="black", linewidth=0.3)
                ax5.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5, linewidth=0.8)
                ax5.set_xlabel(f"Confidence in {s1}", fontsize=9)
                ax5.set_ylabel(f"Confidence in {s2}", fontsize=9)
                ax5.set_xlim(-0.02, 1.02)
                ax5.set_ylim(-0.02, 1.02)

                # Label confirmed isotopes near the diagonal
                if "TierNumeric" in scored_df.columns:
                    for iso_idx, iso in enumerate(pivot.index):
                        if not valid[iso_idx]:
                            continue
                        tier = int(iso_tier.get(iso, 4))
                        if tier <= 2:
                            ax5.annotate(iso, (x[iso_idx], y[iso_idx]),
                                        textcoords="offset points",
                                        xytext=(3, 3), fontsize=5, alpha=0.8)

                # Add Pearson r statistic
                xv, yv = x[valid], y[valid]
                if len(xv) > 2:
                    r = np.corrcoef(xv, yv)[0, 1]
                    ax5.text(0.05, 0.92, f"r = {r:.3f}",
                             transform=ax5.transAxes, fontsize=8,
                             bbox=dict(boxstyle="round,pad=0.2",
                                       facecolor="white", alpha=0.8))
                _drew_cross = True
    if not _drew_cross:
        n_specs = len(specs) if "Spectrum" in scored_df.columns else 0
        ax5.text(0.5, 0.5, f"N/A\n({n_specs} spectrum)" if n_specs <= 1
                 else "No overlapping\nisotopes",
                 ha="center", va="center", fontsize=11, color="#7f8c8d",
                 transform=ax5.transAxes)
        ax5.set_xlim(0, 1)
        ax5.set_ylim(0, 1)
    ax5.set_title("Cross-Spectrum Agreement", fontsize=11, fontweight="bold")
    ax5.spines["top"].set_visible(False)
    ax5.spines["right"].set_visible(False)

    # -- Panel 6: Key Metrics Text --
    ax6 = axes[1, 2]
    ax6.axis("off")
    metrics = []
    if "TierNumeric" in scored_df.columns:
        n1 = int((scored_df["TierNumeric"] == 1).sum())
        n2 = int((scored_df["TierNumeric"] == 2).sum())
        n_total = len(scored_df)
        metrics.append(f"Total hypotheses: {n_total}")
        metrics.append(f"Tier 1 (Confirmed): {n1}")
        metrics.append(f"Tier 2 (Probable):  {n2}")
        # Unique elements
        if "Element" in scored_df.columns:
            conf_elems = scored_df[scored_df["TierNumeric"] <= 2]["Element"].nunique()
            metrics.append(f"Confirmed elements: {conf_elems}")
    if concentration_df is not None and not concentration_df.empty:
        n_conc = len(concentration_df)
        metrics.append(f"Concentration estimates: {n_conc}")
    if agg_df is not None and not agg_df.empty:
        metrics.append(f"Quantified elements: {len(agg_df)}")
    if feedback_history:
        n_rounds = len(feedback_history)
        total_flags = sum(r.get("n_flagged", 0) for r in feedback_history)
        metrics.append(f"Feedback rounds: {n_rounds}")
        metrics.append(f"Total flags: {total_flags}")

    info = _get_info(config) if config else ""
    if info:
        metrics.insert(0, info)

    text = "\n".join(metrics) if metrics else "No metrics available"
    ax6.text(0.05, 0.95, text, transform=ax6.transAxes,
             fontsize=11, verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#ecf0f1", alpha=0.8))
    ax6.set_title("Summary Metrics", fontsize=11, fontweight="bold")

    fig.suptitle("NAA Pipeline Dashboard", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.show()
    return fig


# =====================================================================
#  Uncertainty Budget Visualization
# =====================================================================

def plot_uncertainty_budget(
    concentration_df: pd.DataFrame,
    agg_df: pd.DataFrame = None,
    max_elements: int = 15,
    figsize: tuple = (14, 7),
) -> None:
    """
    Stacked bar chart showing per-element uncertainty budget.

    Each bar segment represents the fractional contribution of one
    uncertainty source (activity, flux, cross-section, abundance,
    half-life, decay time, irradiation time) to the total uncertainty.

    Parameters
    ----------
    concentration_df : pd.DataFrame
        Output of calculate_concentrations().  Must have
        'UncertaintyBudget' column (dict per row).
    agg_df : pd.DataFrame, optional
        If provided, uses aggregated elements; otherwise aggregates
        budgets per element from concentration_df.
    max_elements : int
        Maximum elements to show (highest concentration first).
    figsize : tuple
    """
    if "UncertaintyBudget" not in concentration_df.columns:
        logger.warning("No UncertaintyBudget column — nothing to plot.")
        return

    # Collect budgets per element (average across spectra/isotopes)
    budget_rows = []
    for elt, grp in concentration_df.groupby("Element"):
        combined = {}
        n_valid = 0
        for _, row in grp.iterrows():
            b = row.get("UncertaintyBudget")
            if not isinstance(b, dict) or not b:
                continue
            n_valid += 1
            for src, val in b.items():
                combined[src] = combined.get(src, 0.0) + val
        if n_valid > 0:
            for src in combined:
                combined[src] /= n_valid
            combined["Element"] = elt
            # Mean concentration for sorting
            combined["_conc"] = grp["Concentration_ppm"].mean()
            budget_rows.append(combined)

    if not budget_rows:
        logger.warning("No valid uncertainty budgets to plot.")
        return

    bdf = pd.DataFrame(budget_rows)
    bdf = bdf.sort_values("_conc", ascending=False).head(max_elements)

    sources = ["activity", "flux", "cross_section", "abundance",
               "half_life", "decay_time", "irrad_time"]
    labels = ["Activity\n(counting+EM)", "Flux", "Cross-section",
              "Abundance", "Half-life", "Decay time", "Irrad. time"]
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12",
              "#9b59b6", "#1abc9c", "#e67e22"]

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(bdf))
    bottoms = np.zeros(len(bdf))

    for src, label, color in zip(sources, labels, colors):
        vals = bdf[src].fillna(0).values if src in bdf.columns else np.zeros(len(bdf))
        ax.bar(x, vals, bottom=bottoms, label=label, color=color, edgecolor="white", linewidth=0.5)
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(bdf["Element"].values, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel("Relative Uncertainty Contribution", fontsize=12)
    ax.set_title("Uncertainty Budget by Element", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.set_ylim(0, max(bottoms.max() * 1.15, 0.5))

    # Annotate total relative uncertainty on top of each bar
    for i, total in enumerate(bottoms):
        if total > 0:
            ax.text(i, total + 0.005, f"{total:.0%}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.show()


# =====================================================================
#  Background Analysis: helper + visualization
# =====================================================================

# Known background gamma lines for annotation (energy_keV, isotope_label)
_BG_ANNOTATION_LINES = [
    (1460.830, "K-40"),
    (609.312, "Bi-214"),
    (351.932, "Pb-214"),
    (2614.533, "Tl-208"),
    (661.657, "Cs-137"),
    (911.204, "Ac-228"),
]


def compute_peak_bg_fractions(
    raw_spectrum,
    bg_spectrum,
    peak_energies: list,
    window_channels: int = 3,
) -> dict:
    """Compute background fraction for each detected peak.

    For each peak energy, integrates raw and livetime-scaled background
    counts in a window of +/- *window_channels* bins centred on the
    nearest bin to that energy.

    Parameters
    ----------
    raw_spectrum : Spectrum
        The raw (unsubtracted) sample spectrum with ``.bin_centers_kev``,
        ``.counts_vals``, and ``.livetime`` attributes.
    bg_spectrum : Spectrum
        The aligned background spectrum (same binning as *raw_spectrum*)
        with ``.bin_centers_kev``, ``.counts_vals``, and ``.livetime``.
    peak_energies : list[float]
        Detected peak centroids in keV.
    window_channels : int
        Half-width of the integration window in channels (default 3).

    Returns
    -------
    dict
        ``{peak_energy: bg_fraction}`` where ``bg_fraction`` is in [0, 1].
        Peaks outside the energy range of the spectrum are omitted.
    """
    E = np.asarray(raw_spectrum.bin_centers_kev)
    raw_counts = np.asarray(raw_spectrum.counts_vals, dtype=float)
    bg_counts = np.asarray(bg_spectrum.counts_vals, dtype=float)

    # Livetime-scale background to match sample counting time
    lt_ratio = raw_spectrum.livetime / bg_spectrum.livetime if bg_spectrum.livetime > 0 else 1.0
    bg_scaled = bg_counts * lt_ratio

    n_bins = len(E)
    fractions = {}

    for peak_e in peak_energies:
        idx = int(np.argmin(np.abs(E - peak_e)))
        lo = max(0, idx - window_channels)
        hi = min(n_bins, idx + window_channels + 1)

        raw_sum = float(np.sum(raw_counts[lo:hi]))
        bg_sum = float(np.sum(bg_scaled[lo:hi]))

        if raw_sum > 0:
            frac = np.clip(bg_sum / raw_sum, 0.0, 1.0)
        else:
            frac = 0.0

        fractions[float(peak_e)] = frac

    return fractions


def plot_background_analysis(
    spectra_dict: dict,
    bg_aligned_dict: dict,
    combined_peaks: dict,
    spec_label: str = None,
    energy_range: tuple = None,
    bg_fraction_threshold: float = 0.30,
    figsize: tuple = (16, 10),
    label_top_n: int = 15,
) -> dict:
    """Two-panel background diagnostic for one or more spectra.

    Panel 1 (top): raw spectrum vs livetime-scaled background overlay,
    with background-subtracted difference and annotated known background
    gamma lines.

    Panel 2 (bottom): per-peak background-fraction bar chart colour-coded
    by severity (green / yellow / red).

    Parameters
    ----------
    spectra_dict : dict[str, Spectrum]
        Raw sample spectra keyed by label.
    bg_aligned_dict : dict[str, Spectrum]
        Background spectra rebinned to match each sample, keyed by the
        same labels as *spectra_dict*.
    combined_peaks : dict
        ``{spec_label: {"sub_peaks": [...], "raw_only": [...],
        "all_peaks": [...]}}`` — detected peak energies per spectrum.
    spec_label : str or None
        If given, plot only this spectrum.  ``None`` plots all spectra
        (one figure each).
    energy_range : tuple or None
        ``(min_keV, max_keV)`` to zoom the top panel.  ``None`` for full
        range.
    bg_fraction_threshold : float
        Fraction above which a peak is flagged as background-dominated.
    figsize : tuple
        Figure size (width, height) in inches.
    label_top_n : int
        Number of strongest background peaks to label in the bar chart.

    Returns
    -------
    dict
        ``bg_fractions``        : dict[spec_label, dict[peak_energy, fraction]]
        ``bg_dominated_peaks``  : list of peak energies exceeding threshold
        ``figure``              : matplotlib Figure (last plotted figure if
                                  multiple spectra)
    """
    # Determine which spectra to process
    if spec_label is not None:
        labels = [spec_label]
    else:
        labels = _get_chronological_order(list(spectra_dict.keys()), spectra_dict)

    all_bg_fractions: Dict[str, dict] = {}
    all_bg_dominated: list = []
    fig = None  # will hold last figure

    for slabel in labels:
        if slabel not in spectra_dict:
            logger.warning(f"plot_background_analysis: '{slabel}' not in spectra_dict — skipping.")
            continue
        if slabel not in bg_aligned_dict:
            logger.warning(f"plot_background_analysis: '{slabel}' not in bg_aligned_dict — skipping.")
            continue

        sample = spectra_dict[slabel]
        bg = bg_aligned_dict[slabel]

        E = np.asarray(sample.bin_centers_kev)
        raw = np.asarray(sample.counts_vals, dtype=float)
        bg_raw = np.asarray(bg.counts_vals, dtype=float)

        lt_ratio = sample.livetime / bg.livetime if bg.livetime > 0 else 1.0
        bg_scaled = bg_raw * lt_ratio
        subtracted = raw - bg_scaled

        # ── Collect peak energies for this spectrum ──
        peaks_info = combined_peaks.get(slabel, {})
        peak_list = peaks_info.get("all_peaks", [])
        if not peak_list:
            # Fallback: merge sub_peaks and raw_only
            peak_list = sorted(
                set(peaks_info.get("sub_peaks", []))
                | set(peaks_info.get("raw_only", []))
            )

        # ── Compute background fractions ──
        fracs = compute_peak_bg_fractions(sample, bg, peak_list)
        all_bg_fractions[slabel] = fracs
        dominated = [e for e, f in fracs.items() if f > bg_fraction_threshold]
        all_bg_dominated.extend(dominated)

        # ── Create figure ──
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=figsize, gridspec_kw={"height_ratios": [2, 1]},
        )

        # ────────────────────────────────────────────────────────────
        #  PANEL 1: Raw vs Background Overlay
        # ────────────────────────────────────────────────────────────
        ax_top.plot(E, raw.clip(1e-1), "k-", linewidth=0.6,
                    label="Raw spectrum", zorder=2)
        ax_top.plot(E, bg_scaled.clip(1e-1), "r-", linewidth=0.8,
                    alpha=0.5, label="Background (scaled)", zorder=3)
        ax_top.plot(E, np.abs(subtracted).clip(1e-1), "b-", linewidth=0.4,
                    alpha=0.6, label="Subtracted (|raw - bg|)", zorder=1)
        ax_top.set_yscale("log")
        ax_top.set_xlabel("Energy (keV)", fontsize=10)
        ax_top.set_ylabel("Counts", fontsize=10)
        ax_top.set_title(
            f"Background Overlay — {slabel}  "
            f"(LT ratio = {lt_ratio:.2f})",
            fontsize=12, fontweight="bold",
        )

        # Annotate known background gamma lines
        y_top = raw.max() if raw.max() > 0 else 1
        for line_e, line_lbl in _BG_ANNOTATION_LINES:
            if energy_range and (line_e < energy_range[0] or line_e > energy_range[1]):
                continue
            ax_top.axvline(line_e, color="purple", linestyle="--",
                           linewidth=0.7, alpha=0.6, zorder=0)
            ax_top.text(
                line_e, y_top * 0.6, line_lbl,
                fontsize=7, rotation=90, ha="right", va="top",
                color="purple", alpha=0.8,
            )

        if energy_range:
            ax_top.set_xlim(energy_range)
        ax_top.legend(fontsize=9, loc="upper right")

        # ────────────────────────────────────────────────────────────
        #  PANEL 2: Background Fraction per Peak
        # ────────────────────────────────────────────────────────────
        if fracs:
            sorted_peaks = sorted(fracs.keys())
            frac_vals = np.array([fracs[p] for p in sorted_peaks])

            # Colour-code by severity
            colors = []
            for fv in frac_vals:
                if fv > 0.60:
                    colors.append("#e74c3c")   # red
                elif fv > bg_fraction_threshold:
                    colors.append("#f39c12")   # yellow
                else:
                    colors.append("#2ecc71")   # green

            ax_bot.bar(sorted_peaks, frac_vals, width=3.0,
                       color=colors, edgecolor="black", linewidth=0.3)
            ax_bot.axhline(bg_fraction_threshold, color="red", linestyle="--",
                           linewidth=1.0, label=f"Threshold ({bg_fraction_threshold:.0%})")

            # Label the top-N highest-fraction peaks
            if label_top_n > 0:
                order = np.argsort(frac_vals)[::-1]
                for rank, idx in enumerate(order[:label_top_n]):
                    pe = sorted_peaks[idx]
                    fv = frac_vals[idx]
                    ax_bot.text(
                        pe, fv + 0.015, f"{pe:.1f}",
                        fontsize=6, rotation=90, ha="center", va="bottom",
                        color="black",
                    )

            ax_bot.set_xlabel("Peak Energy (keV)", fontsize=10)
            ax_bot.set_ylabel("Background Fraction", fontsize=10)
            ax_bot.set_ylim(0, min(1.05, frac_vals.max() + 0.10) if len(frac_vals) else 1.05)
            ax_bot.legend(fontsize=9, loc="upper right")

            if energy_range:
                ax_bot.set_xlim(energy_range)
        else:
            ax_bot.text(0.5, 0.5, "No peaks detected",
                        transform=ax_bot.transAxes, ha="center", va="center",
                        fontsize=12, color="gray")

        ax_bot.set_title(
            f"Per-Peak Background Fraction — {slabel}  "
            f"({len(dominated)} peaks > {bg_fraction_threshold:.0%})",
            fontsize=12, fontweight="bold",
        )

        plt.tight_layout()
        plt.show()

    return {
        "bg_fractions": all_bg_fractions,
        "bg_dominated_peaks": sorted(set(all_bg_dominated)),
        "figure": fig,
    }


# =====================================================================
#  Evidence table
# =====================================================================

def build_evidence_table(result, edges_df=None) -> pd.DataFrame:
    """
    Build a human-readable evidence table from a PipelineResult.

    For each Tier 1-3 isotope shows:
      - Gamma lines matched and their energies
      - How close each match was (delta-E in keV)
      - What fraction of each peak this isotope owns
      - Who else is competing for those peaks
      - Activity consistency across lines
      - How many spectra it appeared in

    Parameters
    ----------
    result : PipelineResult
        Output from ``run_full_pipeline()``.
    edges_df : pd.DataFrame, optional
        Override edge table (defaults to ``result.edges_final``).

    Returns
    -------
    pd.DataFrame with columns: Isotope, Element, Tier, Conf, Spectra,
        Lines, AvgDeltaE, AvgOwnership, Contested, S1_Consistency,
        LineDetails.
    """
    from naa_utils import parse_isotope

    scored = result.scored_df
    if edges_df is None:
        edges_df = result.edges_final

    # Filter to Tier 1-3
    tier_col = "TierNumeric" if "TierNumeric" in scored.columns else None
    if tier_col:
        good = scored[scored[tier_col] <= 3]
    else:
        good = scored[scored["Confidence"] >= 0.30]

    if good.empty:
        return pd.DataFrame()

    rows = []
    for iso in sorted(good["Isotope"].unique()):
        iso_rows = good[good["Isotope"] == iso]
        iso_edges = edges_df[edges_df["Isotope"].astype(str).str.strip() == iso]

        # Tier
        tier = int(iso_rows[tier_col].min()) if tier_col else "?"
        tier_label = {1: "CONFIRMED", 2: "PROBABLE", 3: "POSSIBLE"}.get(tier, "?")

        # Confidence
        conf = float(iso_rows["Confidence"].max())

        # Spectra
        n_spectra = len(sorted(iso_rows["Spectrum"].unique()))

        # Activity consistency
        s1 = (float(iso_rows["S1_ActivityConsistency"].mean())
              if "S1_ActivityConsistency" in iso_rows.columns else np.nan)

        # S8 decay consistency and Chi2Red
        s8 = (float(iso_rows["S8_DecayConsistency"].mean())
              if "S8_DecayConsistency" in iso_rows.columns else np.nan)
        chi2r = (float(iso_rows["Chi2Red_iterative"].mean())
                 if "Chi2Red_iterative" in iso_rows.columns else np.nan)

        # Build library energy lookup from ExpectedEnergies in scored_df
        _lib_energies = []
        if "ExpectedEnergies" in iso_rows.columns:
            for _, _hr in iso_rows.iterrows():
                _ee = _hr.get("ExpectedEnergies")
                if _ee is not None:
                    if isinstance(_ee, (list, np.ndarray)):
                        _lib_energies.extend(float(e) for e in _ee if e is not None)
                    elif isinstance(_ee, str):
                        try:
                            import ast as _ast
                            _lib_energies.extend(float(e) for e in _ast.literal_eval(_ee))
                        except Exception:
                            pass
        _lib_arr = np.array(sorted(set(_lib_energies))) if _lib_energies else np.array([])

        # Per-line evidence
        lines_info = []
        if not iso_edges.empty:
            for _, edge in iso_edges.iterrows():
                peak_e = float(edge.get("DetE", np.nan))  # DetE = detected peak centroid
                # Find closest library energy to compute true delta-E
                if len(_lib_arr) > 0 and np.isfinite(peak_e):
                    _idx = np.argmin(np.abs(_lib_arr - peak_e))
                    lib_e = float(_lib_arr[_idx])
                    delta_e = abs(peak_e - lib_e)
                else:
                    lib_e = peak_e
                    delta_e = np.nan
                frac = float(edge.get("frac_peak", 0.0))
                br = float(edge.get("BRfrac", 0.0))
                spec = str(edge.get("Spectrum", "?"))
                pid = edge.get("PeakID", "?")

                # Find competitors for this peak
                peak_edges = edges_df[edges_df["PeakID"] == pid]
                competitors = []
                for _, comp in peak_edges.iterrows():
                    comp_iso = str(comp.get("Isotope", ""))
                    comp_frac = float(comp.get("frac_peak", 0.0))
                    if comp_iso != iso and comp_frac > 0.01:
                        competitors.append(f"{comp_iso}({comp_frac:.0%})")

                comp_str = (", ".join(competitors[:4])
                            if competitors else "uncontested")

                lines_info.append({
                    "lib_keV": lib_e, "peak_keV": peak_e,
                    "dE_keV": delta_e, "BR": br, "frac": frac,
                    "spectrum": spec, "competitors": comp_str,
                })

        # Deduplicate lines from pathway expansion: same energy+spectrum
        # keep the entry with the highest frac (peak ownership)
        if lines_info:
            _seen = {}  # (lib_keV_rounded, spectrum) -> best entry
            for l in lines_info:
                _key = (round(l["lib_keV"], 1), l["spectrum"])
                if _key not in _seen or l["frac"] > _seen[_key]["frac"]:
                    _seen[_key] = l
            lines_info = list(_seen.values())

        # Summarize
        n_lines = len(lines_info)
        if lines_info:
            avg_de = np.nanmean([l["dE_keV"] for l in lines_info])
            avg_frac = np.mean([l["frac"] for l in lines_info])
            n_contested = sum(
                1 for l in lines_info if l["competitors"] != "uncontested"
            )
            def _spec_label(s):
                """'spec10h' -> '10h', 'spec24h' -> '24h', fallback to first 6 chars."""
                s = str(s)
                if s.lower().startswith("spec"):
                    return s[4:]
                return s[:6]

            lines_str = "; ".join(
                f'{l["lib_keV"]:.1f}keV'
                f'(dE={l["dE_keV"]:.1f}, {l["frac"]:.0%}, {_spec_label(l["spectrum"])})'
                for l in sorted(lines_info, key=lambda l: l["frac"],
                                reverse=True)[:5]
            )
        else:
            avg_de = np.nan
            avg_frac = 0.0
            n_contested = 0
            lines_str = "no edges"

        elem, _, _ = parse_isotope(iso)

        rows.append({
            "Isotope": iso,
            "Element": elem or iso,
            "Tier": tier_label,
            "Conf": f"{conf:.3f}",
            "Spectra": n_spectra,
            "Lines": n_lines,
            "AvgDeltaE": f"{avg_de:.2f}" if np.isfinite(avg_de) else "\u2014",
            "AvgOwnership": f"{avg_frac:.0%}",
            "Contested": f"{n_contested}/{n_lines}",
            "S1_Consistency": f"{s1:.3f}" if np.isfinite(s1) else "\u2014",
            "S8_Decay": f"{s8:.3f}" if np.isfinite(s8) else "\u2014",
            "Chi2_red": f"{chi2r:.2f}" if np.isfinite(chi2r) else "\u2014",
            "LineDetails": lines_str,
        })

    return pd.DataFrame(rows)


def style_evidence_table(ev_df: pd.DataFrame, caption: str = "") -> "pd.io.formats.style.Styler":
    """
    Apply readable tier-colored styling to an evidence DataFrame.

    Parameters
    ----------
    ev_df : pd.DataFrame
        Output from ``build_evidence_table()``.
    caption : str, optional
        Table caption.

    Returns
    -------
    pd.io.formats.style.Styler
    """
    def _tier_color(row):
        colors = {
            "CONFIRMED": "background-color: #b6d7a8; color: #1b4332",
            "PROBABLE":  "background-color: #ffe69c; color: #664d03",
            "POSSIBLE":  "background-color: #f4cccc; color: #842029",
        }
        c = colors.get(row["Tier"], "")
        return [c] * len(row)

    styler = (ev_df.style
              .hide(axis="index")
              .apply(_tier_color, axis=1)
              .set_properties(**{"font-size": "12px", "text-align": "left"})
              .set_properties(subset=["LineDetails"],
                              **{"max-width": "500px", "white-space": "normal"}))
    if caption:
        styler = styler.set_caption(caption)
    return styler


# ═════════════════════════════════════════════════════════════════
#  CALIBRATION DIAGNOSTICS PLOT
# ═════════════════════════════════════════════════════════════════

def plot_calibration_diagnostics(
    cal_matches: List[Tuple[float, float, float, str]],
    cal_diagnostics: Optional[Dict[str, dict]] = None,
    *,
    title: str = "Calibration Diagnostics",
    adaptive_tol: Optional[dict] = None,
) -> plt.Figure:
    """
    Plot calibration anchor residuals and per-spectrum gain summary.

    Works for any cal_source mode (bg_embedded, bg_autocal, etc.).
    Shows:
      - Top panel: anchor residuals (reference energy vs detected offset)
      - Bottom panel: per-spectrum gain comparison (if cal_diagnostics provided)

    Parameters
    ----------
    cal_matches : list of (ref_E, det_E, residual, source)
        Anchor match data from the pipeline's adaptive tolerance step.
    cal_diagnostics : dict, optional
        Per-spectrum calibration diagnostics from build_peak_layer().
        Keys are spectrum labels, values are dicts with 'gain', 'offset', etc.
    title : str
        Plot title.
    adaptive_tol : dict, optional
        Output of adaptive_tolerance() — adds tolerance band to residual plot.

    Returns
    -------
    matplotlib.figure.Figure
    """
    has_diag = (cal_diagnostics is not None and len(cal_diagnostics) > 0)
    n_panels = 2 if has_diag else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 3.5 * n_panels),
                             constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    # ── Panel 1: Anchor residuals ──
    ax = axes[0]
    if cal_matches:
        refs = np.array([m[0] for m in cal_matches])
        resids = np.array([m[2] for m in cal_matches])
        sources = [m[3] for m in cal_matches]

        # Color by source — handle both legacy ("peaks"/"cal"/"qc") and
        # per-spectrum labels ("spec30", "spec3h", "spec24h", etc.)
        _legacy_colors = {"peaks": "#2196F3", "cal": "#4CAF50", "qc": "#FF9800"}
        # Build a dynamic palette for spectrum labels
        _spec_palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
                         "#56B4E9", "#F0E442", "#E69F00"]  # colorblind-safe
        _unique_sources = list(dict.fromkeys(sources))  # preserves order
        _spec_sources = [s for s in _unique_sources if s not in _legacy_colors]
        _spec_color_map = {s: _spec_palette[i % len(_spec_palette)]
                          for i, s in enumerate(_spec_sources)}
        _all_colors = {**_legacy_colors, **_spec_color_map}
        colors = [_all_colors.get(s, "#607D8B") for s in sources]

        # Scatter with per-source legend entries
        _plotted_sources = set()
        for ref, res, src, c in zip(refs, resids, sources, colors):
            label = src if src not in _plotted_sources else None
            ax.scatter(ref, res, c=c, s=60, zorder=5, edgecolors="k",
                       linewidth=0.5, label=label, marker="o")
            _plotted_sources.add(src)

        # Label each point with energy + spectrum source
        for ref, res, src in zip(refs, resids, sources):
            # Show spectrum label when anchors come from multiple spectra
            suffix = f" [{src}]" if len(_spec_sources) > 1 else ""
            ax.annotate(f"{ref:.0f}{suffix}", (ref, res),
                        textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7, color="#555")

        # Zero line
        ax.axhline(0, color="k", linewidth=0.5, linestyle="--", alpha=0.5)

        # Adaptive tolerance band
        if adaptive_tol:
            med = adaptive_tol.get("median_offset", 0.0)
            delta = adaptive_tol.get("delta_e", 4.0)
            sigma = adaptive_tol.get("sigma_match", 1.0)
            ax.axhline(med, color="#E91E63", linewidth=1.0, linestyle="-", alpha=0.7,
                        label=f"median offset = {med:+.2f} keV")
            ax.axhspan(med - delta, med + delta, alpha=0.08, color="#E91E63",
                        label=f"adaptive tol = +/-{delta:.2f} keV")
            ax.axhspan(med - sigma, med + sigma, alpha=0.15, color="#E91E63",
                        label=f"sigma_match = {sigma:.2f} keV")

        ax.set_xlabel("Reference Energy (keV)")
        ax.set_ylabel("Residual (keV)")
        ax.set_title(f"{title} — Anchor Residuals ({len(cal_matches)} anchors)")
        ax.legend(fontsize=7, loc="upper left", ncol=2)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No anchor matches available", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="#999")
        ax.set_title(f"{title} — No Anchors")

    # ── Panel 2: Per-spectrum gain summary ──
    if has_diag:
        ax2 = axes[1]
        labels = []
        gains = []
        offsets = []
        statuses = []
        for lbl, diag in cal_diagnostics.items():
            if lbl.startswith("_"):
                continue
            labels.append(lbl)
            gains.append(diag.get("gain", np.nan))
            offsets.append(diag.get("offset", np.nan))
            statuses.append(diag.get("status", "unknown"))

        if labels:
            x = np.arange(len(labels))
            bar_colors = ["#4CAF50" if s == "ok" else "#F44336" for s in statuses]

            bars = ax2.bar(x, gains, color=bar_colors, edgecolor="k", linewidth=0.5, alpha=0.8)

            # Add offset annotation on each bar
            for xi, g, o in zip(x, gains, offsets):
                if np.isfinite(g):
                    ax2.text(xi, g + 0.0001, f"{g:.4f}\noff={o:.2f}",
                             ha="center", va="bottom", fontsize=7)

            # Reference line at median gain
            valid_gains = [g for g in gains if np.isfinite(g)]
            if valid_gains:
                med_gain = np.median(valid_gains)
                ax2.axhline(med_gain, color="#E91E63", linewidth=1, linestyle="--",
                            label=f"median gain = {med_gain:.5f} keV/ch")

            ax2.set_xticks(x)
            ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
            ax2.set_ylabel("Gain (keV/ch)")
            ax2.set_title("Per-Spectrum Calibration Gain")
            ax2.legend(fontsize=8)
            ax2.grid(True, alpha=0.3, axis="y")

    return fig
