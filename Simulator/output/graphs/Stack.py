"""Schematic of the layer stack above the IDE, labelled from a live default run."""

import matplotlib.patches as patches

from _style import COLORS, FONT_AXIS, FONT_SUBTITLE, plt, run_default, save

# 1. DATA -- straight from the model
cfg, res = run_default()
from zaptrap.constants import SUBSTRATES  # noqa: E402  (after _style sets sys.path)

substrate_name = SUBSTRATES[cfg.sensor.substrate]["name"]
h_pen_um = res.h_pen_mm * 1000.0

# (y_bottom, height, colour, label, annotation) -- heights are schematic, not to scale.
layers = [
    (0.00, 0.50, COLORS["substrate"], f"Substrate\n({substrate_name})",
     f"$\\varepsilon = {SUBSTRATES[cfg.sensor.substrate]['eps_r']:.1f}$, "
     f"{cfg.sensor.substrate_thickness_mm * 1000:.0f} $\\mu$m"),
    (0.55, 0.20, COLORS["fingers"], "IDE digits (gold)",
     f"{res.finger_pitch_um:.0f} $\\mu$m pitch, {res.n_cells:.0f} cells "
     f"$\\times$ {res.n_pairs_per_cell:.0f} pairs, $C_0$ = {res.C0_F * 1e12:.2f} pF"),
    (0.80, 0.70, COLORS["electret"],
     f"Electret\n({cfg.electret.material}, {cfg.electret.thickness_um:.0f} $\\mu$m)",
     f"$\\varepsilon = {res.eps_electret_eff:.3f}$"),
    (1.55, 0.15, COLORS["particles"], "Particle layer",
     f"$\\varepsilon = {res.eps_particle_layer:.3f}$, "
     f"${res.particle_layer_thickness_um:.1f}\\ \\mu\\mathrm{{m}}$, "
     f"${res.areal_coverage * 100:.2f}\\%$ cov."),
    (1.75, 0.80, COLORS["air"], "Air", "$\\varepsilon \\approx 1.0$"),
]

x_left, x_width = 0, 4.5

# 2. DRAW
fig, ax = plt.subplots(figsize=(7.6, 4.1), dpi=200)
fig.patch.set_facecolor("white")

for y_bot, h, color, label, right_text in layers:
    ax.add_patch(patches.Rectangle((x_left, y_bot), x_width, h,
                                   facecolor=color, edgecolor="none"))
    ax.text(x_left - 0.2, y_bot + h / 2, label, ha="right", va="center",
            fontsize=9, **{k: v for k, v in FONT_AXIS.items() if k != "fontsize"})
    if right_text:
        ax.text(x_left + x_width + 0.15, y_bot + h / 2, right_text, fontsize=8.5,
                color=COLORS["text_muted"], ha="left", va="center")

# h_pen arrow, scaled so the 35 um of real stack spans y = 0.80 -> 1.70.
y_ide = 0.80
y_per_um = (1.70 - y_ide) / (cfg.electret.thickness_um + res.particle_layer_thickness_um)
arrow_x = 9.9
arrow = patches.FancyArrowPatch((arrow_x, y_ide), (arrow_x, y_ide + h_pen_um * y_per_um),
                                arrowstyle="<->", mutation_scale=10,
                                color=COLORS["highlight_border"], linewidth=1.5)
ax.add_patch(arrow)
ax.text(arrow_x + 0.2, y_ide + h_pen_um * y_per_um / 2,
        f"Field\npenetration\n$h_{{\\mathrm{{pen}}}} = "
        f"{h_pen_um:.1f}\\ \\mu\\mathrm{{m}}$",
        fontsize=8, color=COLORS["highlight_border"], ha="left", va="center",
        linespacing=1.2)

# 3. HEADERS + FRAME
ax.text(-2.4, 3.10, "Multilayer stack above the multi-IDE chip", ha="left", va="bottom",
        fontsize=13, weight="bold", color=COLORS["text_dark"], fontname="sans-serif")
ax.text(-2.4, 3.05,
        f"DropSens 4XIDEAU{cfg.sensor.finger_gap_mm * 1000:.0f}, "
        f"{res.n_cells:.0f} cells in parallel; schematic thicknesses, "
        f"computed $\\varepsilon$ annotated",
        ha="left", va="top", **FONT_SUBTITLE)

ax.set_xlim(-2.5, 13.0)
ax.set_ylim(-0.2, 3.3)
ax.axis("off")

save(fig, "Stack.png")
