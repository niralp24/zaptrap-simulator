"""Calibration curves: LC and 555 frequency shift vs. mass, with fits and LOD."""

import numpy as np

from _style import COLORS, FONT_AXIS, FONT_SUBTITLE, FONT_TITLE, col, load_csv, plt, save, style_axes

# 1. DATA
rows = load_csv("03_sweep_1d_loading.csv")
mass_mg = np.array(col(rows, "mass_mg"))
delta_f_LC = np.array(col(rows, "delta_f_LC_Hz"))
delta_f_555 = np.array(col(rows, "delta_f_555_Hz"))

sigma_f_LC = float(rows[-1]["sigma_f_LC_Hz"])
sigma_f_555 = float(rows[-1]["sigma_f_555_Hz"])

# LODs come straight from the simulator's 3-sigma root, not from the plotting fit.
lod_LC = float(rows[-1]["lod_3sigma_mg_LC"])
lod_555 = float(rows[-1]["lod_3sigma_mg_555"])

# Degree 2 polynomial fits: y = a*x^2 + b*x + c
poly_LC = np.polyfit(mass_mg, delta_f_LC, 2)
poly_555 = np.polyfit(mass_mg, delta_f_555, 2)

# 2. PLOT
fig, axes = plt.subplots(2, 1, figsize=(10, 9), dpi=200, sharex=True)
fig.patch.set_facecolor("white")

fig.text(0.05, 0.965, "Calibration Curves (Synthetic)", ha="left", **FONT_TITLE)
fig.text(0.05, 0.939,
         "LC-tank and 555 Frequency Shift vs Mass",
         ha="left", **FONT_SUBTITLE)

panels = [
    (axes[0], delta_f_LC, poly_LC, sigma_f_LC, lod_LC,
     COLORS["lc"], "LC Tank Oscillator"),
    (axes[1], delta_f_555, poly_555, sigma_f_555, lod_555,
     COLORS["555"], "555 Astable Oscillator"),
]

x_dense = np.linspace(0, mass_mg.max(), 200)

for ax, y, poly, sigma, lod, color, title in panels:
    style_axes(ax)

    # Shaded noise bands with dynamic 1-sigma and 3-sigma values.
    ax.axhspan(-sigma, sigma, color=color, alpha=0.15,
               label=f"Noise $\\pm\\sigma_f$ ({sigma:.1f} Hz)")
    ax.axhspan(-3 * sigma, 3 * sigma, color=color, alpha=0.08,
               label=rf"$\pm3\sigma_f$ = {3 * sigma:.0f} Hz")

    # Polynomial fit curve (Degree 2)
    fit_y = np.polyval(poly, x_dense)
    ax.plot(x_dense, fit_y, linestyle="--", linewidth=1.8, color="#4A4A4A",
            zorder=2, label="Polynomial Fit (Deg 2)")

    # Simulated points
    ax.scatter(mass_mg, y, s=40, color=color, edgecolor="white", linewidth=0.5,
               alpha=0.95, zorder=3, label="Simulated Points")

    # LOD vertical line
    ax.axvline(lod, color=COLORS["highlight_border"], linestyle=":", linewidth=1.4, zorder=1)
    
    # Text Annotation on Graph for LOD (positioned nicely next to the red line)
    y_mid = y.min() * 0.45
    ax.annotate(rf"3$\sigma$ LOD = {lod * 1000:.2f} $\mu$g",
                xy=(lod, y_mid),
                xytext=(lod + 0.025, y_mid),
                fontsize=9, weight="bold", color=COLORS["highlight_border"],
                va="center",
                arrowprops=dict(arrowstyle="->", color=COLORS["highlight_border"], lw=1.0))

    # Cleaned polynomial equation text (shifted right to x=0.08 to prevent LOD intersection)
    a, b, c = poly
    eq_str = rf"$\Delta f = {a:.2f} x^2 {b:+.2f} x {c:+.2f}$"
    ax.text(0.08, 0.08, eq_str, transform=ax.transAxes, fontsize=9.5,
            color=COLORS["text_dark"], weight="bold")

    ax.set_title(title, loc="left", pad=10, fontsize=11, weight="bold",
                 color=COLORS["text_dark"])
    ax.set_ylabel("$\\Delta f$ (Hz)", labelpad=8, **FONT_AXIS)
    ax.set_xlim(-0.02, mass_mg.max() + 0.02)
    
    # Custom Legend
    handles, labels = ax.get_legend_handles_labels()
    lod_line = plt.Line2D([0], [0], color=COLORS["highlight_border"], linestyle=":", linewidth=1.4)
    handles.append(lod_line)
    labels.append(rf"3$\sigma$ LOD = {lod * 1000:.2f} $\mu$g")
    
    ax.legend(handles, labels, loc="upper right", fontsize=8.5, frameon=True,
              facecolor="white", edgecolor="none")

axes[1].set_xlabel("Microplastic Mass (mg)", labelpad=10, **FONT_AXIS)

plt.subplots_adjust(top=0.90, bottom=0.08, left=0.08, right=0.95, hspace=0.35)
save(fig, "Calibration_Curve.png")
