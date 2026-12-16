"""LC tank vs. 555 oscillator: frequency shift over a 0-0.5 mg loading sweep."""

import numpy as np

from _style import (COLORS, FONT_AXIS, FONT_SUBTITLE, FONT_TITLE, col,
                    load_csv, plt, save, style_axes)

# 1. Data loading & configuration
rows = load_csv("03_sweep_1d_loading.csv")
mass_mg = np.array(col(rows, "mass_mg"))

panels = [
    {
        "y": np.array(col(rows, "delta_f_LC_Hz")),
        "sigma": float(rows[-1]["sigma_f_LC_Hz"]),
        "slope": float(rows[-1]["sensitivity_Hz_per_mg_LC"]),
        "f0": float(rows[0]["f0_LC_Hz"]),
        "color": COLORS["lc"],
        "title": "LC Tank Oscillator (Primary)",
    },
    {
        "y": np.array(col(rows, "delta_f_555_Hz")),
        "sigma": float(rows[-1]["sigma_f_555_Hz"]),
        "slope": float(rows[-1]["sensitivity_Hz_per_mg_555"]),
        "f0": float(rows[0]["f0_555_Hz"]),
        "color": COLORS["555"],
        "title": "555 Astable Oscillator (Primary)",
    },
]

# 2. Figure setup
fig, axes = plt.subplots(2, 1, figsize=(10, 8), dpi=200, sharex=True)
fig.patch.set_facecolor("white")

# Main Header (Capitalized & Formatted)
fig.text(0.06, 0.955, "Readout Topologies Head-to-Head", ha="left", **FONT_TITLE)
fig.text(
    0.06,
    0.924,
    "Calculations of Resonant Frequency ($f_0$) Using Respective Oscillator Formulas ($\Delta f$ / $\Delta m$) and Sensitivities ($df/dC$) for Both Readout Methods",
    ha="left",
    **FONT_SUBTITLE,
)

# 3. Subplots
for ax, p in zip(axes, panels):
    style_axes(ax)

    # Shaded Noise Bands (Capitalized Legend Labels)
    ax.axhspan(
        -3 * p["sigma"],
        3 * p["sigma"],
        color=p["color"],
        alpha=0.10,
        label=f"$\\pm3\\sigma_f$ = $\\pm${3 * p['sigma']:.0f} Hz",
    )
    ax.axhspan(
        -p["sigma"],
        p["sigma"],
        color=p["color"],
        alpha=0.20,
        label=f"$\\pm\\sigma_f$ = $\\pm${p['sigma']:.1f} Hz",
    )

    # Main Response Curve
    ax.plot(
        mass_mg,
        p["y"],
        color=p["color"],
        marker="o",
        linestyle="-",
        linewidth=2,
        markersize=6,
        markeredgecolor="white",
        markeredgewidth=0.75,
        alpha=0.9,
        zorder=3,
        label=f"$f_0$ = {p['f0'] / 1e3:,.1f} kHz, {p['slope']:,.0f} Hz/mg",
    )

    # Axis Formatting & Styling
    ax.set_title(
        p["title"],
        loc="left",
        pad=10,
        fontsize=12,
        weight="bold",
        color=COLORS.get("text_dark", "#000000"),
    )
    ax.set_ylabel("$\\Delta f$ (Hz)", labelpad=10, **FONT_AXIS)
    ax.set_xlim(0, mass_mg.max())
    ax.legend(
        loc="lower left",
        fontsize=9,
        frameon=True,
        facecolor="white",
        edgecolor=COLORS.get("grid_color", "#cccccc"),
    )

# Common X-Axis Label (Capitalized)
axes[-1].set_xlabel("Microplastic Mass (mg)", labelpad=10, **FONT_AXIS)

# 4. Spacing & output
plt.subplots_adjust(top=0.88, bottom=0.09, left=0.10, right=0.96, hspace=0.32)
save(fig, "Readout_Comparisons.png")