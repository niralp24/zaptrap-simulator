"""Signal vs. particle size at fixed mass -- smaller particles mean more coverage, more signal."""

import numpy as np

from _style import (COLORS, FONT_AXIS, FONT_SUBTITLE, FONT_TITLE, plt,
                     run_particle_size_sweep, run_default, save, style_axes)

# 1. DATA -- live sweep at fixed mass
sweep = run_particle_size_sweep()
o = sweep.outputs
diam_um = np.asarray(sweep.x)
df_LC = o["delta_f_LC_Hz"]
coverage_pct = o["areal_coverage"] * 100.0
layer_um = o["particle_layer_thickness_um"]
sigma_f_LC = float(o["sigma_f_LC_Hz"][0])

_, res = run_default()
h_pen_um = res.h_pen_mm * 1000.0
mass_mg = float(o["total_particle_mass_mg"][0])

# 2. PLOT
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), dpi=200)
fig.patch.set_facecolor("white")

fig.text(0.05, 0.965, "Effect of particle size at fixed mass", ha="left", **FONT_TITLE)
fig.text(0.05, 0.922,
         f"{mass_mg:.2f} mg of PE on the DropSens 4XIDEAU40 chip: smaller "
         f"particles $\\rightarrow$ more of them $\\rightarrow$ more coverage "
         f"$\\rightarrow$ more signal",
         ha="left", **FONT_SUBTITLE)

# --- Panel 1: signal + coverage on a twin axis ---
ax = axes[0]
style_axes(ax)
ax.axhspan(-3 * sigma_f_LC, 3 * sigma_f_LC, color=COLORS["lc"], alpha=0.10,
           label=f"$\\pm3\\sigma_f$ = $\\pm${3 * sigma_f_LC:.0f} Hz")
ax.plot(diam_um, df_LC, color=COLORS["lc"], marker="o", linestyle="-", linewidth=2,
        markersize=5, markeredgecolor="white", markeredgewidth=0.75, zorder=3,
        label="$\\Delta f$, LC tank")
ax.set_xlabel("Mean particle diameter ($\\mu$m)", labelpad=10, **FONT_AXIS)
ax.set_ylabel("$\\Delta f$ (Hz)", labelpad=10, **FONT_AXIS)
ax.set_title("Signal falls as particles get coarser", loc="left", pad=10,
             fontsize=12, weight="bold", color=COLORS["text_dark"])

ax2 = ax.twinx()
ax2.plot(diam_um, coverage_pct, color="#10b981", linestyle="--", linewidth=2,
         zorder=3, label="areal coverage")
ax2.set_ylabel("Areal coverage (%)", labelpad=10, color="#10b981",
               **{k: v for k, v in FONT_AXIS.items() if k != "color"})
ax2.tick_params(axis="y", colors="#10b981", labelsize=11)
ax2.grid(False)
for spine in ("top",):
    ax2.spines[spine].set_visible(False)

lines, labels = ax.get_legend_handles_labels()
l2, lab2 = ax2.get_legend_handles_labels()
# Mid-right is the empty corridor between the two curves at large diameters.
ax.legend(lines + l2, labels + lab2, loc="center right", fontsize=9, frameon=True,
          facecolor="white", edgecolor=COLORS["grid_color"])

# --- Panel 2: why -- the layer outgrows the field ---
ax = axes[1]
style_axes(ax)
ax.plot(diam_um, layer_um, color=COLORS["particles"], marker="o", linestyle="-",
        linewidth=2, markersize=5, markeredgecolor="white", markeredgewidth=0.75,
        zorder=3, label="particle-layer thickness")
ax.axhline(h_pen_um, color=COLORS["highlight_border"], linestyle="--", linewidth=1.8,
           label=f"$h_{{\\mathrm{{pen}}}}$ = {h_pen_um:.1f} $\\mu$m")

above = diam_um[layer_um > h_pen_um]
if len(above):
    ax.axvspan(above.min(), diam_um.max(), color=COLORS["highlight_fill"],
               alpha=0.45, zorder=0)
    ax.annotate(f"layer thicker than the field\n(above $\\approx${above.min():.0f} "
                f"$\\mu$m the extra plastic is invisible)",
                xy=(above.min(), h_pen_um), xytext=(12, 40),
                textcoords="offset points", fontsize=9, weight="bold",
                color=COLORS["text_dark"],
                arrowprops=dict(arrowstyle="->", color=COLORS["highlight_border"],
                                lw=1.4),
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                          edgecolor=COLORS["highlight_border"], lw=1.2))

ax.set_xlabel("Mean particle diameter ($\\mu$m)", labelpad=10, **FONT_AXIS)
ax.set_ylabel("Particle layer thickness ($\\mu$m)", labelpad=10, **FONT_AXIS)
ax.set_title("Why: coarse particles stand out of the field", loc="left", pad=10,
             fontsize=12, weight="bold", color=COLORS["text_dark"])
ax.legend(loc="upper left", fontsize=9, frameon=True, facecolor="white",
          edgecolor=COLORS["grid_color"])

plt.subplots_adjust(top=0.82, bottom=0.13, left=0.07, right=0.93, wspace=0.32)
save(fig, "Particle_Size.png")
