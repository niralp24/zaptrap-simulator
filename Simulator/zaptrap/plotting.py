"""Plotting helpers; every chart is in Hz or a ratio, never capacitance."""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Callable, Sequence

import numpy as np
import matplotlib as mpl
# Force Agg before pyplot loads -- GUI probing can hang on headless/WSL2 boxes.
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import matplotlib.patches as mpatches

from .simulator import SimulationResult
from .sweep import SweepResult1D, SweepResult2D, MonteCarloResult


# Design system
ZAPTRAP_PALETTE = {
    "primary":   "#0B5FFF",   # signal blue
    "secondary": "#FF6A3D",   # accent orange
    "accent":    "#7C3AED",   # purple
    "ok":        "#10B981",   # green (good signal)
    "warn":      "#F59E0B",   # amber (warning)
    "bad":       "#EF4444",   # red (saturation, error)
    "ink":       "#0F172A",   # near-black for text
    "muted":     "#64748B",   # gray for secondary labels
    "grid":      "#E2E8F0",   # very light gray gridlines
    "bg":        "#FFFFFF",
    "panel":     "#F8FAFC",
}

# One colour per readout, used consistently across every figure.
READOUT_COLORS = {
    "LC":  ZAPTRAP_PALETTE["accent"],     # LC tank oscillator (primary)
    "555": ZAPTRAP_PALETTE["secondary"],  # 555 astable (primary)
    "dC":  ZAPTRAP_PALETTE["primary"],    # direct capacitance change (reference; text only)
}

LAYER_COLORS = {
    "solder_mask": "#94A3B8",
    "air_gap":     "#CBD5E1",
    "electret":    "#0B5FFF",
    "water_film":  "#06B6D4",
    "particles":   "#FF6A3D",
    "air_above":   "#E2E8F0",
}

POLYMER_COLORS = {
    "PE":  "#0B5FFF",
    "PP":  "#10B981",
    "PS":  "#FF6A3D",
    "PET": "#7C3AED",
    "PVC": "#F59E0B",
}


def use_zaptrap_style() -> None:
    """Apply the ZapTrap house style to matplotlib globals."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 180,
        "figure.facecolor": ZAPTRAP_PALETTE["bg"],
        "axes.facecolor": ZAPTRAP_PALETTE["bg"],
        "axes.edgecolor": ZAPTRAP_PALETTE["ink"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": ZAPTRAP_PALETTE["ink"],
        "axes.titlecolor": ZAPTRAP_PALETTE["ink"],
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.labelsize": 11,
        "axes.labelweight": "regular",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": ZAPTRAP_PALETTE["grid"],
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "grid.alpha": 0.8,
        "xtick.color": ZAPTRAP_PALETTE["ink"],
        "ytick.color": ZAPTRAP_PALETTE["ink"],
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "font.family": ["DejaVu Sans", "sans-serif"],
        "font.size": 11,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "legend.title_fontsize": 10,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "image.cmap": "viridis",
    })


def _decorate_axes(ax: Axes, title: str = "", xlabel: str = "", ylabel: str = "",
                   subtitle: str = "") -> None:
    """Set title and labels, with an optional smaller subtitle line."""
    if title:
        if subtitle:
            ax.set_title(title, loc="left", pad=24)
            ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction",
                        xytext=(0, 6), textcoords="offset points",
                        ha="left", va="bottom",
                        fontsize=9, color=ZAPTRAP_PALETTE["muted"],
                        style="italic")
        else:
            ax.set_title(title, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="major")


def _figure_title(fig: Figure, title: str, subtitle: str = "",
                  x: float = 0.02, y: float = 0.965) -> None:
    fig.text(x, y, title, fontsize=15, fontweight="bold",
             ha="left", color=ZAPTRAP_PALETTE["ink"])
    if subtitle:
        fig.text(x, y - 0.028, subtitle, fontsize=10,
                 color=ZAPTRAP_PALETTE["muted"], style="italic")


def _save_or_return(fig: Figure, save_path: Optional[Path] = None) -> Figure:
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=180)
    return fig


def _fmt_hz(x: float) -> str:
    """Format a frequency shift with a sensible unit (Hz or kHz)."""
    return f"{x/1000.0:+.2f} kHz" if abs(x) >= 1000 else f"{x:+.1f} Hz"


def _fmt_khz(x: float) -> str:
    return f"{x/1e3:.1f} kHz" if x < 1e6 else f"{x/1e6:.3f} MHz"


def _fmt_num(x: float) -> str:
    """Plain (never scientific) number for labels: -1524, 36.0, 0.141."""
    ax = abs(x)
    if ax >= 100:
        return f"{x:,.0f}"
    if ax >= 10:
        return f"{x:.1f}"
    return f"{x:.3g}"


def _auto_unit(values: np.ndarray, base: str) -> tuple[float, str]:
    """Pick fF/pF or Hz/kHz so axis numbers stay readable; returns (multiplier, label)."""
    vmax = float(np.nanmax(np.abs(values))) if np.size(values) else 0.0
    if base == "fF" and vmax >= 5000:
        return 1e-3, "pF"
    if base == "Hz" and vmax >= 10_000:
        return 1e-3, "kHz"
    return 1.0, base


# Plot: single run summary (dashboard)
def plot_single_run_summary(result: SimulationResult,
                             save_path: Optional[Path] = None,
                             title: str = "ZapTrap Single Run") -> Figure:
    """Six-panel dashboard summarising a single run."""
    use_zaptrap_style()
    fig = plt.figure(figsize=(14, 9.5), constrained_layout=False)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.0, 1.4], height_ratios=[1, 1],
                          left=0.05, right=0.97, top=0.90, bottom=0.06,
                          wspace=0.35, hspace=0.55)

    fig.text(0.02, 0.965, title, fontsize=16, fontweight="bold",
             color=ZAPTRAP_PALETTE["ink"], ha="left")
    fig.text(0.02, 0.935,
             "Primary readouts: LC-tank and 555 oscillators (frequency shift), "
             "both in Hz. Direct ΔC (no FDC1004) is kept as a reference method.",
             fontsize=9.5, style="italic", color=ZAPTRAP_PALETTE["muted"])

    # ---- (0,0) Key numbers panel ----
    ax_kpi = fig.add_subplot(gs[0, 0])
    ax_kpi.axis("off")
    snr_col = lambda v: ZAPTRAP_PALETTE["ok"] if v > 3 else ZAPTRAP_PALETTE["warn"]
    kpis = [
        ("Δf  LC tank  (f₀ = %s)" % _fmt_khz(result.f0_LC_Hz),
         _fmt_hz(result.delta_f_LC_Hz), READOUT_COLORS["LC"]),
        ("Δf  555 timer  (f₀ = %s)" % _fmt_khz(result.f0_555_Hz),
         _fmt_hz(result.delta_f_555_Hz), READOUT_COLORS["555"]),
        ("SNR  LC  /  555",
         f"{result.snr_f_LC:.1f}  /  {result.snr_f_555:.1f}",
         snr_col(min(result.snr_f_LC, result.snr_f_555))),
    ]
    for i, (label, value, color) in enumerate(kpis):
        y = 0.87 - i * 0.30
        ax_kpi.text(0.02, y, label, transform=ax_kpi.transAxes,
                    fontsize=9.5, color=ZAPTRAP_PALETTE["muted"])
        ax_kpi.text(0.02, y - 0.10, value, transform=ax_kpi.transAxes,
                    fontsize=19, fontweight="bold", color=color)

    # ---- (0,1) Particle / electret diagnostics ----
    ax_diag = fig.add_subplot(gs[0, 1])
    ax_diag.axis("off")
    diag = [
        ("Mass loaded", f"{result.total_particle_mass_mg:.4f} mg"),
        ("Particle count", f"{result.total_particle_count:.0f}"),
        ("Areal coverage", f"{result.areal_coverage*100:.2f} %"),
        ("Particle layer", f"{result.particle_layer_thickness_um:.2f} µm"),
        ("Pitch / cells × pairs", f"{result.finger_pitch_um:.0f} µm / {result.n_cells:.0f} × {result.n_pairs_per_cell:.0f}"),
        ("Active area", f"{result.active_area_mm2:.0f} mm² ({result.n_cells:.0f} cells)"),
        ("Field depth h_pen", f"{result.h_pen_mm*1000:.1f} µm"),
        ("ε electret", f"{result.eps_electret_eff:.3f}"),
        ("ε particle layer", f"{result.eps_particle_layer:.3f}"),
        ("ε_above (baseline)", f"{result.eps_above_baseline:.4f}"),
        ("ε_above (loaded)", f"{result.eps_above_loaded:.4f}"),
        ("Water film", f"{result.water_film_um:.2f} µm"),
        ("σ_s (aged)", f"{result.sigma_s_aged_uC_per_m2:.1f} µC/m²"),
    ]
    for i, (label, value) in enumerate(diag):
        y = 0.97 - i * 0.075
        ax_diag.text(0.02, y, label, transform=ax_diag.transAxes,
                     fontsize=9.5, color=ZAPTRAP_PALETTE["muted"])
        ax_diag.text(0.98, y, value, transform=ax_diag.transAxes,
                     fontsize=10.5, fontweight="bold",
                     color=ZAPTRAP_PALETTE["ink"], ha="right")

    # ---- (0,2) Layer contribution bar ----
    ax_lay = fig.add_subplot(gs[0, 2])
    if result.layer_contributions:
        layers = list(result.layer_contributions.keys())
        vals = list(result.layer_contributions.values())
        colors = [LAYER_COLORS.get(l, ZAPTRAP_PALETTE["primary"]) for l in layers]
        bars = ax_lay.barh(layers, vals, color=colors, edgecolor="white", linewidth=1.0)
        for bar, v in zip(bars, vals):
            ax_lay.text(v, bar.get_y() + bar.get_height()/2,
                        f"  {v:.3f}", va="center", fontsize=9,
                        color=ZAPTRAP_PALETTE["ink"])
        _decorate_axes(ax_lay,
                       title="Layer share of ε_above (loaded)",
                       xlabel="weighted ε contribution")
        ax_lay.invert_yaxis()

    # ---- (1,0) Readout table ----
    ax_read = fig.add_subplot(gs[1, 0])
    ax_read.axis("off")
    ax_read.text(0.0, 1.0, "Readout response",
                 transform=ax_read.transAxes, fontsize=12, fontweight="bold",
                 color=ZAPTRAP_PALETTE["ink"])
    ax_read.text(0.0, 0.92, "Same physical event; σ = per-measurement noise; LOD = 3σ",
                 transform=ax_read.transAxes, fontsize=9,
                 color=ZAPTRAP_PALETTE["muted"], style="italic")
    rows = [
        ("LC tank (primary)", _fmt_hz(result.delta_f_LC_Hz),
         f"σ_f {result.sigma_f_LC_Hz:.2f} Hz · LOD {result.lod_3sigma_mg_LC:.3f} mg",
         READOUT_COLORS["LC"]),
        ("555 timer (primary)", _fmt_hz(result.delta_f_555_Hz),
         f"σ_f {result.sigma_f_555_Hz:.2f} Hz · LOD {result.lod_3sigma_mg_555:.3f} mg",
         READOUT_COLORS["555"]),
        ("Direct ΔC (reference, no FDC1004)",
         f"{result.delta_C_F*1e12:+.4f} pF",
         f"σ_C {result.noise_sigma_fF/1000.0:.4f} pF · LOD {result.lod_3sigma_mg_C:.3f} mg",
         READOUT_COLORS["dC"]),
    ]
    for i, (name, val, note, color) in enumerate(rows):
        y = 0.76 - i * 0.26
        ax_read.text(0.0, y, name, transform=ax_read.transAxes,
                     fontsize=10, color=ZAPTRAP_PALETTE["muted"])
        ax_read.text(0.0, y - 0.09, val, transform=ax_read.transAxes,
                     fontsize=17, fontweight="bold", color=color,
                     family="monospace")
        ax_read.text(0.0, y - 0.165, note, transform=ax_read.transAxes,
                     fontsize=8.5, color=ZAPTRAP_PALETTE["muted"])

    # ---- (1,1) Noise breakdown (frequency domain, both primary oscillators) ----
    ax_noise = fig.add_subplot(gs[1, 1])
    nb_lc = {k: v for k, v in result.noise_breakdown_Hz_LC.items() if k != "total"}
    nb_555 = {k: v for k, v in result.noise_breakdown_Hz_555.items() if k != "total"}
    sources = sorted(set(nb_lc) | set(nb_555),
                     key=lambda k: -max(nb_lc.get(k, 0.0), nb_555.get(k, 0.0)))
    if sources:
        ypos = np.arange(len(sources))
        h = 0.36
        lc_vals = [nb_lc.get(s, 0.0) for s in sources]
        vals_555 = [nb_555.get(s, 0.0) for s in sources]
        ax_noise.barh(ypos + h/2, lc_vals, height=h, color=READOUT_COLORS["LC"],
                      edgecolor="white", linewidth=1.0, label="LC tank")
        ax_noise.barh(ypos - h/2, vals_555, height=h, color=READOUT_COLORS["555"],
                      edgecolor="white", linewidth=1.0, label="555 timer")
        for yi, v in zip(ypos + h/2, lc_vals):
            ax_noise.text(v, yi, f"  {v:.2g}", va="center", fontsize=8,
                          color=ZAPTRAP_PALETTE["ink"])
        for yi, v in zip(ypos - h/2, vals_555):
            ax_noise.text(v, yi, f"  {v:.2g}", va="center", fontsize=8,
                          color=ZAPTRAP_PALETTE["ink"])
        ax_noise.set_yticks(ypos)
        ax_noise.set_yticklabels(sources)
        ax_noise.axvline(result.sigma_f_LC_Hz, color=READOUT_COLORS["LC"],
                         linewidth=1.3, linestyle="--", alpha=0.8,
                         label=f"σ_f LC = {result.sigma_f_LC_Hz:.1f} Hz")
        ax_noise.axvline(result.sigma_f_555_Hz, color=READOUT_COLORS["555"],
                         linewidth=1.3, linestyle="--", alpha=0.8,
                         label=f"σ_f 555 = {result.sigma_f_555_Hz:.1f} Hz")
        ax_noise.legend(loc="lower right", fontsize=8)
        _decorate_axes(ax_noise, title="Noise budget (frequency domain)",
                       xlabel="σ_f (Hz)")
        ax_noise.invert_yaxis()

    # ---- (1,2) Warnings / notes ----
    ax_warn = fig.add_subplot(gs[1, 2])
    ax_warn.axis("off")
    ax_warn.text(0.0, 0.98, "Diagnostics & warnings",
                 transform=ax_warn.transAxes, fontsize=12, fontweight="bold",
                 color=ZAPTRAP_PALETTE["ink"])
    ax_warn.text(0.0, 0.88,
                 "Frequency-domain noise σ_f (drift + jitter, RSS):\n"
                 f"  LC tank : {result.sigma_f_LC_Hz:.2f} Hz  "
                 f"(drift {result.sigma_f_LC_drift_Hz:.2f}, jitter {result.sigma_f_LC_jitter_Hz:.2f})\n"
                 f"  555     : {result.sigma_f_555_Hz:.2f} Hz  "
                 f"(drift {result.sigma_f_555_drift_Hz:.2f}, jitter {result.sigma_f_555_jitter_Hz:.2f})",
                 transform=ax_warn.transAxes, fontsize=8.5, family="monospace",
                 color=ZAPTRAP_PALETTE["muted"], va="top")
    warn_y0 = 0.62
    if result.warnings:
        for i, w in enumerate(result.warnings):
            ax_warn.text(0.0, warn_y0 - i * 0.16, "⚠ " + w,
                         transform=ax_warn.transAxes,
                         fontsize=9, color=ZAPTRAP_PALETTE["warn"],
                         wrap=True, va="top")
    else:
        ax_warn.text(0.0, warn_y0, "✓ No warnings.",
                     transform=ax_warn.transAxes,
                     fontsize=11, color=ZAPTRAP_PALETTE["ok"], va="top")

    return _save_or_return(fig, save_path)


# Plot: generic 1D sweep (library helper)
def plot_sweep_1d(sweep: SweepResult1D,
                   y_outputs: list[str],
                   labels: Optional[list[str]] = None,
                   x_label: Optional[str] = None,
                   y_label: Optional[str] = None,
                   x_scale: float = 1.0,
                   x_log: bool = False,
                   save_path: Optional[Path] = None,
                   title: str = "",
                   subtitle: str = "") -> Figure:
    """Plot one or more outputs (which must share a unit) vs the swept variable."""
    use_zaptrap_style()
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)

    palette = [ZAPTRAP_PALETTE["primary"], ZAPTRAP_PALETTE["secondary"],
               ZAPTRAP_PALETTE["accent"], ZAPTRAP_PALETTE["ok"]]
    labels = labels or y_outputs

    for i, (out_key, label) in enumerate(zip(y_outputs, labels)):
        y = sweep.outputs[out_key]
        c = palette[i % len(palette)]
        ax.plot(sweep.x * x_scale, y, "o-", color=c, label=label,
                linewidth=2.2, markersize=5, markeredgecolor="white",
                markeredgewidth=0.8)

    if x_log:
        ax.set_xscale("log")
    _decorate_axes(ax, title=title or f"Sweep: {sweep.variable}",
                   xlabel=x_label or sweep.variable,
                   ylabel=y_label or y_outputs[0],
                   subtitle=subtitle)
    ax.legend(loc="best")
    ax.axhline(0, color=ZAPTRAP_PALETTE["muted"], linewidth=0.6, alpha=0.5)
    return _save_or_return(fig, save_path)


# Plot: standard readout sweep (LC df, 555 df) with noise bands
def series_from_sweep(sweep: SweepResult1D, label: str,
                      reference: Optional[SweepResult1D] = None,
                      marker: str = "o", linestyle: str = "-") -> dict:
    """Turn a sweep into plot series, optionally relative to a reference baseline."""
    o = sweep.outputs
    if reference is None:
        df_LC, df_555 = o["delta_f_LC_Hz"], o["delta_f_555_Hz"]
    else:
        r = reference.outputs
        df_LC = o["f_loaded_LC_Hz"] - r["f0_LC_Hz"]
        df_555 = o["f_loaded_555_Hz"] - r["f0_555_Hz"]
    return dict(
        label=label, x=sweep.x, df_LC=df_LC, df_555=df_555,
        sigma_f_LC=o["sigma_f_LC_Hz"], sigma_f_555=o["sigma_f_555_Hz"],
        marker=marker, linestyle=linestyle,
    )


def plot_readout_sweep(series: Sequence[dict],
                       x_label: str,
                       x_scale: float = 1.0,
                       show_noise_band: bool = True,
                       secondary: Optional[dict] = None,
                       save_path: Optional[Path] = None,
                       title: str = "",
                       subtitle: str = "") -> Figure:
    """Stacked LC and 555 frequency-shift panels with optional noise bands."""
    use_zaptrap_style()
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.2), sharex=True,
                             constrained_layout=False)
    fig.subplots_adjust(top=0.885, bottom=0.08, hspace=0.32, left=0.10, right=0.90)

    panels = [
        ("df_LC", "sigma_f_LC", "LC tank oscillator (primary)", "Δf", "Hz", READOUT_COLORS["LC"]),
        ("df_555", "sigma_f_555", "555 astable oscillator (primary)", "Δf", "Hz", READOUT_COLORS["555"]),
    ]
    shades = [1.0, 0.55, 0.3]
    for ax, (ykey, skey, ptitle, sym, base_unit, color) in zip(axes, panels):
        allvals = np.concatenate([np.asarray(s[ykey], dtype=float) for s in series]) if series else np.zeros(1)
        yscale, unit = _auto_unit(allvals, base_unit)
        ylabel = f"{sym} ({unit})"
        for i, s in enumerate(series):
            alpha = shades[i % len(shades)]
            ax.plot(s["x"] * x_scale, np.asarray(s[ykey]) * yscale,
                    s.get("marker", "o") + s.get("linestyle", "-"),
                    color=color, alpha=alpha, markersize=5, markeredgecolor="white",
                    label=s["label"], linewidth=2.2)
        if show_noise_band and series:
            s0 = series[0]
            sig = np.asarray(s0[skey]) * yscale
            ax.fill_between(s0["x"] * x_scale, -sig, sig,
                            color=ZAPTRAP_PALETTE["muted"], alpha=0.14, label="noise ±σ")
            ax.fill_between(s0["x"] * x_scale, -3*sig, 3*sig,
                            color=ZAPTRAP_PALETTE["muted"], alpha=0.08, label="±3σ (LOD band)")
        ax.axhline(0, color=ZAPTRAP_PALETTE["muted"], linewidth=0.6, alpha=0.5)
        _decorate_axes(ax, title=ptitle, ylabel=ylabel)
        ax.legend(loc="best", fontsize=9)

    if secondary is not None:
        ax2 = axes[1].twinx()
        ax2.plot(np.asarray(secondary["x"]) * x_scale, secondary["y"], "--",
                 color=ZAPTRAP_PALETTE["ok"], linewidth=1.8, label=secondary["label"])
        ax2.set_ylabel(secondary["label"], color=ZAPTRAP_PALETTE["ok"])
        ax2.tick_params(axis="y", colors=ZAPTRAP_PALETTE["ok"])
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(ZAPTRAP_PALETTE["ok"])
        ax2.legend(loc="lower right", fontsize=9)

    axes[-1].set_xlabel(x_label)
    _figure_title(fig, title, subtitle)
    return _save_or_return(fig, save_path)


# Plot: calibration curves (LC and 555) with fit and noise bands
def plot_calibration_curve(sweep: SweepResult1D,
                            fit_degree: int = 2,
                            x_label: str = "Microplastic mass (mg)",
                            save_path: Optional[Path] = None,
                            title: str = "Calibration curves",
                            subtitle: str = "Synthetic calibration with polynomial fit") -> Figure:
    """LC and 555 calibration curves with fits, noise bands and the 3-sigma LOD."""
    use_zaptrap_style()
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 9), sharex=True, constrained_layout=False)
    fig.subplots_adjust(top=0.90, bottom=0.07, hspace=0.35, left=0.11, right=0.97)

    x = sweep.x
    panels = [
        ("delta_f_LC_Hz", "sigma_f_LC_Hz", "LC tank oscillator", READOUT_COLORS["LC"]),
        ("delta_f_555_Hz", "sigma_f_555_Hz", "555 astable oscillator", READOUT_COLORS["555"]),
    ]
    for ax, (ykey, skey, ptitle, color) in zip(axes, panels):
        y = sweep.outputs[ykey]
        coeffs = np.polyfit(x, y, fit_degree)
        poly = np.poly1d(coeffs)
        xs_fit = np.linspace(x.min(), x.max(), 200)
        ys_fit = poly(xs_fit)
        sigma_avg = float(np.mean(sweep.outputs[skey]))

        ax.plot(x, y, "o", color=color, markersize=7,
                markeredgecolor="white", markeredgewidth=1.2, zorder=3,
                label="Simulated points")
        ax.plot(xs_fit, ys_fit, "--", color=ZAPTRAP_PALETTE["ink"], alpha=0.7,
                linewidth=1.8, label=f"Polynomial fit (deg {fit_degree})", zorder=2)
        ax.fill_between(xs_fit, ys_fit - sigma_avg, ys_fit + sigma_avg,
                        color=ZAPTRAP_PALETTE["muted"], alpha=0.15,
                        label=f"noise ±σ_f ({sigma_avg:.1f} Hz)")
        ax.axhspan(-3*sigma_avg, 3*sigma_avg,
                   color=ZAPTRAP_PALETTE["muted"], alpha=0.08,
                   label="±3σ_f about blank (LOD band)")

        # LOD: mass at which |fit| first exceeds 3 sigma
        lod_key = "lod_3sigma_mg_LC" if ykey == "delta_f_LC_Hz" else "lod_3sigma_mg_555"
        lod_mass = float(sweep.outputs[lod_key][-1])
        if np.isfinite(lod_mass) and x.min() <= lod_mass <= x.max():
            ax.axvline(lod_mass, color=ZAPTRAP_PALETTE["bad"], linewidth=1.2,
                       linestyle=":", label=f"3σ LOD = {lod_mass*1000:.2f} µg")

        eq_terms = []
        for i, c in enumerate(coeffs):
            pw = fit_degree - i
            eq_terms.append(f"{c:.3g}" + ("" if pw == 0 else "·x" if pw == 1 else f"·x^{pw}"))
        eq = "Δf = " + " + ".join(eq_terms).replace("+ -", "− ")
        ax.text(0.02, 0.05, eq, transform=ax.transAxes,
                fontsize=9.5, color=ZAPTRAP_PALETTE["ink"],
                va="bottom", family="monospace")
        _decorate_axes(ax, title=ptitle, ylabel="Δf (Hz)")
        ax.legend(loc="upper right", fontsize=9)

    axes[-1].set_xlabel(x_label)
    _figure_title(fig, title, subtitle)
    return _save_or_return(fig, save_path)


# Plot: 2D heatmap
def plot_sweep_2d_heatmap(sweep: SweepResult2D,
                           output: str = "snr_f_LC",
                           x_label: Optional[str] = None,
                           y_label: Optional[str] = None,
                           cbar_label: Optional[str] = None,
                           x_scale: float = 1.0,
                           y_scale: float = 1.0,
                           z_scale: float = 1.0,
                           log_color: bool = False,
                           contour_levels: Optional[list[float]] = None,
                           overlay_output: Optional[str] = None,
                           overlay_level: Optional[float] = None,
                           overlay_scale: float = 1.0,
                           overlay_label: str = "",
                           overlay_hatch: bool = True,
                           marker_xy: Optional[tuple[float, float]] = None,
                           marker_label: str = "",
                           ridge: Optional[tuple[np.ndarray, np.ndarray]] = None,
                           ridge_label: str = "",
                           save_path: Optional[Path] = None,
                           title: str = "2D parameter sweep",
                           subtitle: str = "",
                           cmap: str = "viridis",
                           secondary_x: Optional[Callable[[float], float]] = None,
                           secondary_x_label: Optional[str] = None,
                           secondary_x_ticks: Optional[list[float]] = None,
                           secondary_x_fmt: str = "{:.0f}") -> Figure:
    """Heatmap of one 2D sweep output, with optional overlays, marker and ridge line."""
    use_zaptrap_style()
    has_secondary = secondary_x is not None
    if has_secondary:
        fig, ax = plt.subplots(figsize=(9, 7.0), constrained_layout=False)
        fig.subplots_adjust(top=0.80, bottom=0.10, left=0.10, right=0.99)
    else:
        fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)

    z = sweep.outputs[output] * z_scale
    xs = sweep.x * x_scale
    ys = sweep.y * y_scale
    X, Y = np.meshgrid(xs, ys)

    norm = None
    if log_color:
        from matplotlib.colors import LogNorm
        zpos = z[z > 0]
        if zpos.size:
            norm = LogNorm(vmin=max(zpos.min(), zpos.max() * 1e-4), vmax=zpos.max())
    im = ax.pcolormesh(X, Y, z, shading="gouraud", cmap=cmap, norm=norm)
    if contour_levels:
        cs = ax.contour(X, Y, z, levels=contour_levels, colors="white",
                        linewidths=1.0, alpha=0.85)
        ax.clabel(cs, inline=True, fontsize=8, fmt="%g")

    handles = []
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if overlay_output is not None and overlay_level is not None:
        zo = sweep.outputs[overlay_output] * overlay_scale
        if zo.min() < overlay_level < zo.max():
            if overlay_hatch:
                ax.contourf(X, Y, zo, levels=[overlay_level, zo.max() * 1.01],
                            colors="none", hatches=["////"], alpha=0.0)
                handles.append(Patch(facecolor="none", edgecolor=ZAPTRAP_PALETTE["ink"],
                                     hatch="////", label="above limit"))
            ax.contour(X, Y, zo, levels=[overlay_level],
                       colors=[ZAPTRAP_PALETTE["bad"]],
                       linewidths=1.8, linestyles="--")
            if overlay_label:
                handles.insert(0, Line2D([0], [0], color=ZAPTRAP_PALETTE["bad"],
                                         linestyle="--", linewidth=1.8, label=overlay_label))
    if ridge is not None:
        ax.plot(ridge[0], ridge[1], "-", color="white", linewidth=1.6, alpha=0.9)
        handles.append(Line2D([0], [0], color="white", linewidth=1.6,
                              label=ridge_label or "per-row optimum"))
    if marker_xy is not None:
        ax.plot([marker_xy[0]], [marker_xy[1]], marker="*", markersize=16,
                markerfacecolor=ZAPTRAP_PALETTE["warn"], markeredgecolor="white",
                markeredgewidth=1.2, linestyle="none", zorder=5)
        handles.append(Line2D([0], [0], marker="*", markersize=12, linestyle="none",
                              markerfacecolor=ZAPTRAP_PALETTE["warn"], markeredgecolor="white",
                              label=marker_label or "operating point"))
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)

    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.95)
    cbar.set_label(cbar_label or output, fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    ax.grid(False)
    if has_secondary:
        _decorate_axes(ax,
                       xlabel=x_label or sweep.variable_x,
                       ylabel=y_label or sweep.variable_y)
    else:
        _decorate_axes(ax, title=title,
                       xlabel=x_label or sweep.variable_x,
                       ylabel=y_label or sweep.variable_y,
                       subtitle=subtitle)

    if has_secondary:
        ax.set_xlim(xs.min(), xs.max())
        ticks = secondary_x_ticks
        if ticks is None:
            ticks = [t for t in ax.get_xticks() if xs.min() <= t <= xs.max()]
        ticks = [t for t in ticks if xs.min() <= t <= xs.max()]
        ax2 = ax.secondary_xaxis("top")
        ax2.set_xticks(ticks)
        ax2.set_xticklabels([secondary_x_fmt.format(secondary_x(t)) for t in ticks],
                            fontsize=9)
        if secondary_x_label:
            ax2.set_xlabel(secondary_x_label, fontsize=10, labelpad=6,
                           color=ZAPTRAP_PALETTE["muted"])
        ax2.tick_params(colors=ZAPTRAP_PALETTE["muted"])
        for s in ax2.spines.values():
            s.set_color(ZAPTRAP_PALETTE["grid"])
        fig.text(0.10, 0.955, title, ha="left", va="top",
                 fontsize=14, fontweight="bold", color=ZAPTRAP_PALETTE["ink"])
        if subtitle:
            fig.text(0.10, 0.917, subtitle, ha="left", va="top",
                     fontsize=9, style="italic", color=ZAPTRAP_PALETTE["muted"])

    return _save_or_return(fig, save_path)


# Plot: readout comparison (LC, 555, FDC reference)
def plot_readout_comparison(sweep: SweepResult1D,
                             x_label: str = "Microplastic mass (mg)",
                             save_path: Optional[Path] = None,
                             title: str = "Readout topology comparison",
                             subtitle: str = "Same signal, two oscillators") -> Figure:
    use_zaptrap_style()
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.0), sharex=True,
                             constrained_layout=False)
    fig.subplots_adjust(top=0.88, bottom=0.09, hspace=0.45, left=0.10, right=0.96)

    x = sweep.x

    ax = axes[0]
    ax.plot(x, sweep.outputs["delta_f_LC_Hz"], "o-", color=READOUT_COLORS["LC"],
            markersize=5, markeredgecolor="white")
    f0 = float(np.mean(sweep.outputs["f0_LC_Hz"]))
    _decorate_axes(ax, title=f"LC tank oscillator (primary)  —  f₀ ≈ {_fmt_khz(f0)}",
                   ylabel="Δf (Hz)")
    ax.axhline(0, color=ZAPTRAP_PALETTE["muted"], linewidth=0.6, alpha=0.5)
    sig = float(np.mean(sweep.outputs["sigma_f_LC_Hz"]))
    ax.axhspan(-sig, sig, color=ZAPTRAP_PALETTE["muted"], alpha=0.12,
               label=f"±σ_f = {sig:.1f} Hz")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(x, sweep.outputs["delta_f_555_Hz"], "o-", color=READOUT_COLORS["555"],
            markersize=5, markeredgecolor="white")
    f0 = float(np.mean(sweep.outputs["f0_555_Hz"]))
    _decorate_axes(ax, title=f"555 astable oscillator (primary)  —  f₀ ≈ {_fmt_khz(f0)}",
                   ylabel="Δf (Hz)")
    ax.axhline(0, color=ZAPTRAP_PALETTE["muted"], linewidth=0.6, alpha=0.5)
    sig = float(np.mean(sweep.outputs["sigma_f_555_Hz"]))
    ax.axhspan(-sig, sig, color=ZAPTRAP_PALETTE["muted"], alpha=0.12,
               label=f"±σ_f = {sig:.1f} Hz")
    ax.legend(loc="upper right")

    axes[-1].set_xlabel(x_label)
    _figure_title(fig, title, subtitle)
    return _save_or_return(fig, save_path)


# Plot: Monte Carlo distributions
def plot_monte_carlo_histogram(mc: MonteCarloResult,
                                outputs: Sequence[str] = ("delta_f_LC_Hz", "delta_f_555_Hz"),
                                labels: Optional[Sequence[str]] = None,
                                colors: Optional[Sequence[str]] = None,
                                bins: int = 40,
                                save_path: Optional[Path] = None,
                                title: str = "Monte Carlo: prediction distribution",
                                subtitle: str = "") -> Figure:
    use_zaptrap_style()
    n = len(outputs)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 5.2), constrained_layout=False)
    fig.subplots_adjust(top=0.82, bottom=0.13, left=0.07, right=0.98, wspace=0.28)
    if n == 1:
        axes = [axes]
    labels = labels or list(outputs)
    default_colors = [READOUT_COLORS["LC"], READOUT_COLORS["555"], READOUT_COLORS["dC"]]
    colors = colors or default_colors

    for ax, out, lab, col in zip(axes, outputs, labels, colors):
        vals = mc.outputs[out]
        mu, sigma = float(np.mean(vals)), float(np.std(vals))
        p5, p50, p95 = np.percentile(vals, [5, 50, 95])
        ax.hist(vals, bins=bins, color=col, alpha=0.75, edgecolor="white", linewidth=0.8)
        ax.axvline(mu, color=ZAPTRAP_PALETTE["ink"], linewidth=1.8,
                   label=f"mean = {_fmt_num(mu)}")
        ax.axvspan(p5, p95, color=ZAPTRAP_PALETTE["muted"], alpha=0.15,
                   label=f"90% CI [{_fmt_num(p5)}, {_fmt_num(p95)}]")
        _decorate_axes(ax, title=lab, xlabel=lab, ylabel="count",
                       subtitle=f"N = {mc.n}  •  σ = {_fmt_num(sigma)}")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.legend(loc="upper right", fontsize=9)

    _figure_title(fig, title, subtitle)
    return _save_or_return(fig, save_path)


# Plot: layer-contribution stack
def plot_layer_contributions(sweep: SweepResult1D,
                              x_label: str = "x",
                              save_path: Optional[Path] = None,
                              title: str = "Signal decomposition",
                              subtitle: str = "Per-layer contribution to ε_above") -> Figure:
    use_zaptrap_style()
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)

    layers_seen: set[str] = set()
    for r in sweep.results:
        layers_seen.update(r.layer_contributions.keys())
    layers_ordered = ["solder_mask", "air_gap", "electret",
                      "water_film", "particles", "air_above"]
    layers_list = [l for l in layers_ordered if l in layers_seen]

    x = sweep.x
    bottoms = np.zeros_like(x, dtype=float)
    for layer in layers_list:
        vals = np.array([r.layer_contributions.get(layer, 0.0) for r in sweep.results])
        c = LAYER_COLORS.get(layer, ZAPTRAP_PALETTE["muted"])
        ax.fill_between(x, bottoms, bottoms + vals, color=c,
                        alpha=0.85, label=layer.replace("_", " "),
                        edgecolor="white", linewidth=0.5)
        bottoms += vals

    _decorate_axes(ax, title=title, xlabel=x_label,
                   ylabel="contribution to ε_above (unitless)", subtitle=subtitle)
    ax.legend(loc="upper left", ncol=2)
    return _save_or_return(fig, save_path)


# Plot: LOD waterfall and oscillator LOD summary
def plot_lod_waterfall(result: SimulationResult,
                        save_path: Optional[Path] = None,
                        title: str = "LOD noise budget",
                        subtitle: str = "Per-source σ_f, both primary oscillators") -> Figure:
    use_zaptrap_style()
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)

    nb_lc = {k: v for k, v in result.noise_breakdown_Hz_LC.items() if k != "total"}
    nb_555 = {k: v for k, v in result.noise_breakdown_Hz_555.items() if k != "total"}
    sources = sorted(set(nb_lc) | set(nb_555),
                     key=lambda k: -max(nb_lc.get(k, 0.0), nb_555.get(k, 0.0)))
    xpos = np.arange(len(sources))
    w = 0.36
    lc_vals = [nb_lc.get(s, 0.0) for s in sources]
    vals_555 = [nb_555.get(s, 0.0) for s in sources]

    bars_lc = ax.bar(xpos - w/2, lc_vals, width=w, color=READOUT_COLORS["LC"],
                     edgecolor="white", linewidth=1.0, label="LC tank σ_f (Hz)")
    bars_555 = ax.bar(xpos + w/2, vals_555, width=w, color=READOUT_COLORS["555"],
                      edgecolor="white", linewidth=1.0, label="555 timer σ_f (Hz)")
    for b, v in zip(bars_lc, lc_vals):
        ax.text(b.get_x() + b.get_width()/2, v, f"{v:.2g}", ha="center", va="bottom",
                fontsize=8.5, color=ZAPTRAP_PALETTE["ink"])
    for b, v in zip(bars_555, vals_555):
        ax.text(b.get_x() + b.get_width()/2, v, f"{v:.2g}", ha="center", va="bottom",
                fontsize=8.5, color=ZAPTRAP_PALETTE["ink"])

    ax.axhline(result.sigma_f_LC_Hz, color=READOUT_COLORS["LC"], linewidth=1.6,
               linestyle="--", alpha=0.85,
               label=f"LC total σ_f = {result.sigma_f_LC_Hz:.2f} Hz")
    ax.axhline(result.sigma_f_555_Hz, color=READOUT_COLORS["555"], linewidth=1.6,
               linestyle="--", alpha=0.85,
               label=f"555 total σ_f = {result.sigma_f_555_Hz:.2f} Hz")

    ax.set_xticks(xpos)
    ax.set_xticklabels(sources, rotation=15, ha="right")
    _decorate_axes(ax, title=title, ylabel="σ_f (Hz)", subtitle=subtitle)
    ax.set_ylim(0, max(result.sigma_f_LC_Hz, result.sigma_f_555_Hz, 1e-9) * 1.6)
    ax.legend(loc="upper right", fontsize=9)

    # Oscillator-domain summary box (Hz only; direct ΔC/LOD_C stays in the CSV)
    txt = (
        "3σ LOD (mass, forward-model crossing)\n"
        f"LC tank : σ_f = {result.sigma_f_LC_Hz:.2f} Hz "
        f"(drift {result.sigma_f_LC_drift_Hz:.2f}, jitter {result.sigma_f_LC_jitter_Hz:.2f})"
        f"  →  LOD ≈ {result.lod_3sigma_mg_LC:.3f} mg\n"
        f"555     : σ_f = {result.sigma_f_555_Hz:.2f} Hz "
        f"(drift {result.sigma_f_555_drift_Hz:.2f}, jitter {result.sigma_f_555_jitter_Hz:.2f})"
        f"  →  LOD ≈ {result.lod_3sigma_mg_555:.3f} mg"
    )
    ax.text(0.98, 0.80, txt, transform=ax.transAxes, fontsize=9, va="top", ha="right",
            family="monospace", color=ZAPTRAP_PALETTE["ink"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=ZAPTRAP_PALETTE["panel"],
                      edgecolor=ZAPTRAP_PALETTE["grid"]))
    return _save_or_return(fig, save_path)


# Plot: drying time series
def plot_drying_curve(sweep_t: SweepResult1D,
                       save_path: Optional[Path] = None,
                       title: str = "Wet-to-dry transition",
                       subtitle: str = "Oscillator frequency as the electret dries") -> Figure:
    use_zaptrap_style()
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.5), sharex=True, constrained_layout=False)
    fig.subplots_adjust(top=0.87, bottom=0.08, hspace=0.35, left=0.10, right=0.88)
    t_min = sweep_t.x / 60.0  # s -> minutes
    water = sweep_t.outputs["water_film_um"]

    panels = [
        (axes[0], sweep_t.outputs["f_loaded_LC_Hz"] / 1e3, "LC tank oscillator (primary)",
         "f (kHz)", READOUT_COLORS["LC"]),
        (axes[1], sweep_t.outputs["f_loaded_555_Hz"] / 1e3, "555 astable oscillator (primary)",
         "f (kHz)", READOUT_COLORS["555"]),
    ]
    for ax, y, ptitle, ylabel, color in panels:
        ax.plot(t_min, y, "o-", color=color, linewidth=2.2, markersize=4,
                markeredgecolor="white", label=ylabel.replace(" (", " loaded ("))
        _decorate_axes(ax, title=ptitle, ylabel=ylabel)
        ax.legend(loc="upper left")
        ax2 = ax.twinx()
        ax2.plot(t_min, water, "--", color=ZAPTRAP_PALETTE["primary"],
                 linewidth=1.6, label="Water film (µm)")
        ax2.set_ylabel("Water film (µm)", color=ZAPTRAP_PALETTE["primary"])
        ax2.tick_params(axis="y", colors=ZAPTRAP_PALETTE["primary"])
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(ZAPTRAP_PALETTE["primary"])
        ax2.legend(loc="upper right")

    C = sweep_t.outputs["C_loaded_pF"]
    axes[1].set_xlabel("Drying time (min)")
    _figure_title(fig, title,
                  subtitle + f"  •  loaded C: {C.max():.1f} → {C.min():.1f} pF")
    return _save_or_return(fig, save_path)


# Plot: stack illustration
def plot_stack_illustration(result: SimulationResult,
                             save_path: Optional[Path] = None,
                             title: str = "Multilayer stack above IDE",
                             subtitle: str = "Schematic with computed ε values",
                             electret_label: str = "Electret",
                             substrate_label: str = "Substrate") -> Figure:
    use_zaptrap_style()
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 10)
    ax.axis("off")

    layers_info = [
        (substrate_label, "#94A3B8", 1.0),
        ("IDE fingers", "#FBBF24", 0.4),
        (electret_label, "#0B5FFF", 1.5),
    ]
    if result.water_film_um > 0:
        layers_info.append(("Water film", "#06B6D4", 0.5))
    if result.particle_layer_thickness_um > 0:
        layers_info.append(("Particle layer", "#FF6A3D",
                            min(1.5, 0.3 + result.areal_coverage)))
    layers_info.append(("Air", "#F1F5F9", 2.0))

    y = 1.0
    for name, color, height in layers_info:
        rect = mpatches.Rectangle((1.5, y), 7, height, facecolor=color,
                                  edgecolor="white", linewidth=2, alpha=0.85)
        ax.add_patch(rect)
        ax.text(1.4, y + height/2, name, ha="right", va="center",
                fontsize=11, color=ZAPTRAP_PALETTE["ink"], fontweight="bold")
        eps_label = ""
        if name == electret_label:
            eps_label = f"ε = {result.eps_electret_eff:.2f}"
        elif name == "Particle layer":
            eps_label = (f"ε = {result.eps_particle_layer:.2f}, "
                         f"{result.particle_layer_thickness_um:.1f} µm, "
                         f"{result.areal_coverage*100:.1f}% cov.")
        elif name == "Water film":
            eps_label = f"ε ≈ 80, {result.water_film_um:.1f} µm"
        elif name == "IDE fingers":
            eps_label = (f"pitch {result.finger_pitch_um:.0f} µm, "
                         f"{result.n_cells:.0f} cells × {result.n_pairs_per_cell:.0f} pairs\n"
                         f"C₀ = {result.C0_F*1e12:.1f} pF")
        if eps_label:
            ax.text(8.6, y + height/2, eps_label, ha="left", va="center",
                    fontsize=9, color=ZAPTRAP_PALETTE["muted"])
        y += height

    arrow_x = 11.6
    ax.annotate("",
                xy=(arrow_x, 2.0 + 1.5), xytext=(arrow_x, 2.0),
                arrowprops=dict(arrowstyle="<->", color=ZAPTRAP_PALETTE["bad"], lw=1.6))
    ax.text(arrow_x + 0.15, 2.0 + 0.75,
            f"field\npenetration\nh_pen ≈ {result.h_pen_mm*1000:.1f} µm",
            ha="left", va="center",
            fontsize=8, color=ZAPTRAP_PALETTE["bad"])

    ax.text(0.5, 9.5, title, fontsize=14, fontweight="bold")
    ax.text(0.5, 9.1, subtitle, fontsize=10, color=ZAPTRAP_PALETTE["muted"])
    return _save_or_return(fig, save_path)
