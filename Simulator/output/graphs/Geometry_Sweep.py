"""Which Multi-IDE variant to buy: line/gap vs. electret thickness from the 2D sweep."""

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np

from _style import (COLORS, FONT_AXIS, FONT_SUBTITLE, FONT_TITLE, col,
                    dropsens_variants, load_csv, plt, save, style_axes, run_default)

# Variants within this fraction of the best SNR are treated as equivalent:
TOLERANCE = 0.05
cfg, default_result = run_default()
ELECTRET_UM = cfg.electret.thickness_um
default_variant = round(cfg.sensor.finger_gap_mm * 1000)

# 1. DATA
rows = load_csv("07_sweep_2d_geometry.csv")
gap_um = np.array(col(rows, "finger_gap_mm")) * 1000.0
thick_um = np.array(col(rows, "electret_thickness_um"))
thicknesses = sorted(set(thick_um))

# Metrics with Title Case headers
metrics = [
    ("snr_f_LC", r"SNR ($\Delta f / \sigma_f$)", "LC Tank Oscillator SNR (Primary)"),
    ("snr_f_555", r"SNR ($\Delta f / \sigma_f$)", "555 Astable Oscillator SNR (Secondary)"),
    ("delta_f_LC_Hz", r"$\vert{}\Delta f\vert{}$ (Hz)", "LC Tank Frequency Shift"),
]
data = {name: np.array(col(rows, name)) for name, _, _ in metrics}
data["delta_f_LC_Hz"] = np.abs(data["delta_f_LC_Hz"])

# --- Derive the equivalence band restricted strictly to the 30-40 um range ---
at_electret = np.isclose(thick_um, ELECTRET_UM)
variant_snr = {}

# Filter variants strictly to the 30-40 um range
range_variants = [v for v in dropsens_variants() if 30 <= v <= 40]

for v in range_variants:
    sel = at_electret & np.isclose(gap_um, v)
    if sel.any():
        variant_snr[v] = float(data["snr_f_LC"][sel][0])

if variant_snr:
    best_variant = max(variant_snr, key=variant_snr.get)
    best_snr = variant_snr[best_variant]
    equivalent = sorted(v for v, s in variant_snr.items() if s >= (1 - TOLERANCE) * best_snr)
    band_lo, band_hi = 30, 40
else:
    band_lo, band_hi = 30, 40
    best_variant = 40

# 2. PLOT
fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.5), dpi=200, sharex=True)
fig.patch.set_facecolor("white")

# Titles in Title Case
fig.text(0.05, 0.965, "Multi-IDE Geometrical Sweep and Electret Thickness",
         ha="left", **FONT_TITLE)
fig.text(0.05, 0.925,
         f"Fixed 5 mm Cell | 4 cells in Parallel | Line = Gap | Highlighted: 30–40 $\\mu$m Purchasable Variants "
         f"at {ELECTRET_UM:.0f} $\\mu$m Electret Thickness",
         ha="left", **FONT_SUBTITLE)

cmap = cm.viridis
norm = mcolors.Normalize(vmin=min(thicknesses), vmax=max(thicknesses))

for ax, (key, ylabel, title) in zip(axes, metrics):
    style_axes(ax)

    # Highlighted area strictly for 30-40 um range
    ax.axvspan(30, 40, color=COLORS["highlight_fill"], alpha=0.45, zorder=0)
    for edge in (30, 40):
        ax.axvline(edge, color=COLORS["highlight_border"], linestyle="--",
                   linewidth=1.2, alpha=0.7, zorder=1)

    for t in thicknesses:
        sel = np.isclose(thick_um, t)
        order = np.argsort(gap_um[sel])
        ax.plot(gap_um[sel][order], data[key][sel][order], color=cmap(norm(t)),
                marker="o", linestyle="-", linewidth=2, markersize=5,
                markeredgecolor="white", markeredgewidth=0.7, alpha=0.9, zorder=2)

    # Mark the chosen configured variant on the plot
    sel = at_electret & np.isclose(gap_um, default_variant)
    if sel.any():
        ax.plot(default_variant, data[key][sel][0], marker="*", markersize=20,
                color=COLORS["highlight_border"], markeredgecolor="white",
                markeredgewidth=1.2, zorder=5, clip_on=False,
                label=f"Multi-IDE {default_variant} $\\mu$m @ {ELECTRET_UM:.0f} $\\mu$m (Configured)")

    ax.set_title(title, loc="left", pad=10, fontsize=11, weight="bold",
                 color=COLORS["text_dark"])
    ax.set_xlabel(r"Line = Gap ($\mu$m)", labelpad=10, **FONT_AXIS)
    ax.set_ylabel(ylabel, labelpad=10, **FONT_AXIS)

    if ax is axes[0]:
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white",
                  edgecolor=COLORS["grid_color"])

    # Linear scaling for LC Frequency Shift
    if key == "delta_f_LC_Hz":
        ax.set_yscale("linear")
        sigma_f = default_result.sigma_f_LC_Hz
        ax.axhline(3 * sigma_f, color=COLORS["text_muted"], linestyle=":",
                   linewidth=1.4, zorder=1)
        ax.annotate(rf"3$\sigma_f \approx$ {3 * sigma_f:.0f} Hz",
                    xy=(gap_um.max(), 3 * sigma_f), xytext=(-6, 6),
                    textcoords="offset points", ha="right", fontsize=8.5,
                    color=COLORS["text_muted"])

    # Top secondary axis
    top = ax.secondary_xaxis("top")
    top.set_xticks(range_variants)
    top.set_xticklabels([f"{v}" for v in range_variants], fontsize=9)
    for label, side in zip(top.get_xticklabels(), ("right", "left")):
        label.set_ha(side)  # keep the two close labels apart
    top.tick_params(colors=COLORS["text_muted"], width=1.0)
    top.set_xlabel(r"Variants in 30–40 $\mu$m Range ($\mu$m)", labelpad=8,
                   fontsize=9.5, color=COLORS["text_muted"], fontname="sans-serif")

# Footer caption summary
if variant_snr:
    ranking = ", ".join(rf"{v} $\mu$m: {variant_snr[v]:.1f}"
                        for v in sorted(variant_snr, key=variant_snr.get, reverse=True))

plt.subplots_adjust(top=0.78, bottom=0.17, left=0.055, right=0.90, wspace=0.26)

# Colorbar label in Title Case
sm = cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar_ax = fig.add_axes([0.92, 0.17, 0.014, 0.61])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label(r"Electret Thickness ($\mu$m)", labelpad=10, **FONT_AXIS)
cbar.ax.tick_params(colors=COLORS["text_muted"], labelsize=10, width=1.0)
cbar.outline.set_color(COLORS["grid_color"])
cbar.outline.set_linewidth(1.0)

save(fig, "Geometry_Sweep.png")