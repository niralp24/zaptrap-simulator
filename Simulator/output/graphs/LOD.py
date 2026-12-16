"""Per-source noise budget (Hz) for both oscillators, i.e. what sets the LOD."""

import numpy as np

from _style import (COLORS, FONT_AXIS, header, plt, run_default, save,
                    style_axes)

# 1. DATA -- live model
cfg, res = run_default()

nb_lc = {k: v for k, v in res.noise_breakdown_Hz_LC.items() if k != "total"}
nb_555 = {k: v for k, v in res.noise_breakdown_Hz_555.items() if k != "total"}
sources = sorted(set(nb_lc) | set(nb_555),
                 key=lambda k: -max(nb_lc.get(k, 0.0), nb_555.get(k, 0.0)))

lc_vals = np.array([nb_lc.get(s, 0.0) for s in sources])
vals_555 = np.array([nb_555.get(s, 0.0) for s in sources])

# Cumulative RSS along sorted sources
cum_lc = np.sqrt(np.cumsum(lc_vals ** 2))
cum_555 = np.sqrt(np.cumsum(vals_555 ** 2))

# Clean up label formatting for noise sources (e.g., 'thermal_noise' -> 'Thermal Noise')
clean_sources = [s.replace("_", " ").title() for s in sources]

# 2. PLOT
fig, ax = plt.subplots(figsize=(11, 6.5), dpi=200)
style_axes(ax)

# Use unified header helper from _style.py
header(
    fig,
    title="LOD Noise Origins",
    subtitle="Noise ($\\sigma_f$) for Both Readout Methods, Sorted by Contributions",
    x=0.05,
    y_title=0.965,
    y_sub=0.929
)

x = np.arange(len(sources))
w = 0.38

# Bar plots for per-source contribution
bars_lc = ax.bar(x - w / 2, lc_vals, width=w, color=COLORS["lc"],
                 edgecolor="white", linewidth=1.0, zorder=2,
                 label="LC Tank $\\sigma_f$")
bars_555 = ax.bar(x + w / 2, vals_555, width=w, color=COLORS["555"],
                  edgecolor="white", linewidth=1.0, zorder=2,
                  label="555 Timer $\\sigma_f$")

# Cumulative RSS trend lines
ax.plot(x - w / 2, cum_lc, marker="o", linestyle="-", linewidth=1.8, markersize=6,
        color=COLORS["lc"], alpha=0.55, markeredgecolor="white", zorder=3,
        label=f"Cumulative RSS (LC Tank) = {cum_lc[-1]:.2f} Hz")
ax.plot(x + w / 2, cum_555, marker="o", linestyle="-", linewidth=1.8, markersize=6,
        color=COLORS["555"], alpha=0.55, markeredgecolor="white", zorder=3,
        label=f"Cumulative RSS (555 Timer) = {cum_555[-1]:.2f} Hz")

# Value annotations on individual bars
for bars, vals in ((bars_lc, lc_vals), (bars_555, vals_555)):
    for b, v in zip(bars, vals):
        if v <= 0:
            continue
        ax.annotate(f"{v:.3g} Hz", xy=(b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 6), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, weight="semibold",
                    color=COLORS["text_dark"], zorder=4)

# Total noise floor reference lines
ax.axhline(res.sigma_f_LC_Hz, color=COLORS["lc"], linestyle="--", linewidth=1.4,
           alpha=0.85, label=f"LC Total $\\sigma_f$ = {res.sigma_f_LC_Hz:.2f} Hz")
ax.axhline(res.sigma_f_555_Hz, color=COLORS["555"], linestyle="--", linewidth=1.4,
           alpha=0.85, label=f"555 Total $\\sigma_f$ = {res.sigma_f_555_Hz:.2f} Hz")

# Axis Labels and Formatting
ax.set_xticks(x)
ax.set_xticklabels(clean_sources, rotation=15, ha="right")
ax.set_ylabel("Frequency Noise $\\sigma_f$ (Hz)", labelpad=10, **FONT_AXIS)
ax.set_xlabel("Noise Source (Sorted by Dominance)", labelpad=10, **FONT_AXIS)
ax.set_ylim(0, max(res.sigma_f_LC_Hz, res.sigma_f_555_Hz) * 1.75)

# Summary Box for 3-Sigma LOD Crossing
summary_txt = (
    "3$\\sigma$ LOD Calculations Based on Large Noise Contributions\n"
    f"LC Tank  : $\\sigma_f$ = {res.sigma_f_LC_Hz:.2f} Hz "
    f"(Drift: {res.sigma_f_LC_drift_Hz:.2f}, "
    f"Jitter: {res.sigma_f_LC_jitter_Hz:.2f})"
    f"  $\\rightarrow$  {res.lod_3sigma_mg_LC * 1e3:.2f} $\\mu$g\n"
    f"555 Timer: $\\sigma_f$ = {res.sigma_f_555_Hz:.2f} Hz "
    f"(Drift: {res.sigma_f_555_drift_Hz:.2f}, "
    f"Jitter: {res.sigma_f_555_jitter_Hz:.2f})"
    f"  $\\rightarrow$  {res.lod_3sigma_mg_555 * 1e3:.2f} $\\mu$g"
)

ax.text(0.98, 0.72, summary_txt, transform=ax.transAxes, fontsize=9, va="top", ha="right",
        family="monospace", color=COLORS["text_dark"],
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc",
                  edgecolor=COLORS["grid_color"]))

ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white",
          edgecolor=COLORS["grid_color"], ncol=2)

plt.subplots_adjust(top=0.83, bottom=0.18, left=0.08, right=0.96)
save(fig, "LOD.png")