"""How each layer's share of epsilon_above changes as the loading grows."""

import numpy as np

from _style import (COLORS, FONT_AXIS, FONT_SUBTITLE, FONT_TITLE, plt,
                    run_loading_sweep, save, style_axes)

# 1. DATA -- live sweep, per-layer shares
sweep = run_loading_sweep()
mass = np.asarray(sweep.x)

# Layers from the IDE upward; a missing layer (e.g. particles at 0 mg) counts as zero.
ORDER = ["electret", "particles", "air_above"]
LABELS = {"electret": "Electret", "particles": "Particle layer", "air_above": "Air above"}
FILL = {"electret": COLORS["electret"], "particles": COLORS["particles"],
        "air_above": COLORS["air"]}

bands = {name: np.array([r.layer_contributions.get(name, 0.0) for r in sweep.results])
         for name in ORDER}
eps_above = np.array([r.eps_above_loaded for r in sweep.results])

# 2. PLOT
fig, ax = plt.subplots(figsize=(9, 5.8), dpi=200)
fig.patch.set_facecolor("white")
style_axes(ax)

fig.text(0.07, 0.955,
         "Stack contributions to $\\varepsilon_{\\mathrm{above}}$ as loading grows",
         ha="left", **FONT_TITLE)
fig.text(0.07, 0.910,
         "The particle layer's share grows and air's shrinks; the electret's is "
         "fixed. Bands sum to $\\varepsilon_{\\mathrm{above}}$.",
         ha="left", **FONT_SUBTITLE)

ax.stackplot(mass, *[bands[n] for n in ORDER],
             labels=[LABELS[n] for n in ORDER],
             colors=[FILL[n] for n in ORDER], alpha=1.0, zorder=2)
ax.plot(mass, eps_above, color=COLORS["text_dark"], linewidth=1.8, zorder=3,
        label="$\\varepsilon_{\\mathrm{above}}$ (total)")

ax.set_xlabel("Microplastic mass (mg)", labelpad=8, **FONT_AXIS)
ax.set_ylabel("Contribution to $\\varepsilon_{\\mathrm{above}}$", labelpad=8, **FONT_AXIS)
ax.set_xlim(mass.min(), mass.max())
ax.set_ylim(0, eps_above.max() * 1.22)

ax.annotate(f"air {bands['air_above'][0]:.3f} $\\rightarrow$ "
            f"{bands['air_above'][-1]:.3f}\n"
            f"particles 0 $\\rightarrow$ {bands['particles'][-1]:.3f}",
            xy=(mass[-1], eps_above[-1]), xytext=(-12, 22),
            textcoords="offset points", ha="right", fontsize=9,
            color=COLORS["text_muted"])

legend = ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=10,
                   handletextpad=0.5, columnspacing=1.4)
for text in legend.get_texts():
    text.set_color(COLORS["text_dark"])

plt.subplots_adjust(top=0.86, bottom=0.12, left=0.10, right=0.96)
save(fig, "Layer_Contributions.png")
