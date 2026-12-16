"""Figures 1-7 and 9 as they appear in the paper.

Run from anywhere:

    python output/graphs/paper_figures.py          # every figure
    python output/graphs/paper_figures.py 5 9      # only Figures 5 and 9

PNGs are written to output/paper_figures/. Figures 3, 4 and 5 read the saved
CSVs in output/ (and stop if those are stale); the others run the model.
Figure 8 shows the prototype hardware, so it is not produced here.
"""

import sys

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as patheffects
import numpy as np

from _style import (CONFIG_DIR, OUTPUT_DIR, col, load_csv, plt, run_default,
                    run_loading_sweep, run_particle_size_sweep)

from zaptrap import Simulator, load_config
from zaptrap.config import as_built_electret, as_built_sensor
from zaptrap.sweep import run_monte_carlo

FIGURE_DIR = OUTPUT_DIR / "paper_figures"

LC, T555 = "#8a3ffc", "#ff6b35"
INK, MUTED, GRID = "#0a1520", "#55637a", "#e2e8f0"
BLUE, RED, GOLD = "#357cf8", "#e8603c", "#ffd23f"

RC = {
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 8, "text.color": INK,
    "axes.labelsize": 8.5, "axes.labelcolor": INK,
    "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.edgecolor": "#b6c0cd", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.fontsize": 7.5, "legend.frameon": False,
}

# Shift, noise and LOD columns for each oscillator in the loading-sweep CSV
READOUTS = [
    ("delta_f_LC_Hz", "sigma_f_LC_Hz", "lod_3sigma_mg_LC", LC, "LC oscillator"),
    ("delta_f_555_Hz", "sigma_f_555_Hz", "lod_3sigma_mg_555", T555,
     "555 oscillator"),
]


def grid_axes(ax):
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def save(fig, number):
    FIGURE_DIR.mkdir(exist_ok=True)
    path = FIGURE_DIR / f"Figure_{number}.png"
    fig.savefig(path, dpi=250, facecolor="white", bbox_inches="tight",
                pad_inches=0.06)
    plt.close(fig)
    print(f"wrote {path}")


def thousands(value, _pos=None):
    """1234 -> '1,234', with a true minus sign."""
    return f"{value:,.0f}".replace("-", "−")


def figure_1():
    """Dielectric stack above the chip (schematic)."""
    cfg, res = run_default()
    electret_um = cfg.electret.thickness_um
    particle_um = res.particle_layer_thickness_um
    # (bottom, height, color, name, description); heights are not to scale
    electret_y, electret_h, particle_y, particle_h = 1.4, 1.05, 2.5, 1.05
    layers = [
        (0, 0.95, "#a6b4c7", "Plastic substrate", "175 µm thick"),
        (1, 0.35, "#f2c230", "Gold fingers", "40 µm wide, 40 µm gaps"),
        (electret_y, electret_h, BLUE, "PTFE electret",
         f"{electret_um:.0f} µm thick, ε = {res.eps_electret_eff:.3f} (effective)"),
        (particle_y, particle_h, "#ff7c5c", "Polyethylene particle layer",
         f"{particle_um:.1f} µm thick, ε = {res.eps_particle_layer:.3f}, "
         f"{res.areal_coverage * 100:.2f}% coverage"),
        (3.6, 1.2, "#e3e8ef", "Air", "ε ≈ 1.0"),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.15)
    for y, h, color, name, text in layers:
        if name == "Gold fingers":
            for i in range(8):
                ax.add_patch(mpatches.Rectangle((2.7 + i * 0.3575, y), 0.18, h,
                                                fc=color, ec="none"))
        else:
            ax.add_patch(mpatches.Rectangle((2.7, y), 2.7, h, fc=color, ec="none"))
        ax.text(2.55, y + h / 2, name, ha="right", va="center", fontsize=8.5,
                weight="bold")
        # The electret text starts further right to clear the decay label
        ax.text(6.75 if name == "PTFE electret" else 6.35, y + h / 2, text,
                ha="left", va="center", fontsize=8, color=MUTED)

    # Field decay length, drawn on the same stretched scale as the layers
    decay_um = res.h_pen_mm * 1e3
    top = particle_y + particle_h * (decay_um - electret_um) / particle_um
    ax.annotate("", (5.65, top), (5.65, electret_y),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2,
                                shrinkA=0, shrinkB=0))
    ax.text(5.78, 2.02, f"{decay_um:.1f} µm\ndecay", fontsize=7, va="center",
            ha="left")
    ax.text(2.7, 4.95, "Schematic, not to scale", fontsize=7, color=MUTED)
    save(fig, 1)


def figure_2():
    """Layer contributions to the effective permittivity."""
    sweep = run_loading_sweep()
    mass = np.asarray(sweep.x)
    bands = [np.array([r.layer_contributions.get(name, 0.0) for r in sweep.results])
             for name in ("electret", "particles", "air_above")]
    total = np.array([r.eps_above_loaded for r in sweep.results])

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    grid_axes(ax)
    ax.stackplot(mass, *bands, colors=[BLUE, "#ff7c5c", "#cfd7e2"],
                 edgecolor="white", linewidth=1, zorder=2)
    ax.plot(mass, total, color=INK, lw=1.6, zorder=3)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("Polyethylene mass (mg)")
    ax.set_ylabel("Contribution to $ε_{above}$")
    line = dict(arrowstyle="-", color=INK, lw=0.8)
    ax.text(0.25, 0.43, f"Electret ({bands[0][0]:.3f})", ha="center",
            color="white", weight="bold")
    ax.text(0.3, 1.06, "Polyethylene layer", ha="center", weight="bold")
    ax.annotate("Displaced air", (0.006, 1.1), (0.045, 1.46), weight="bold",
                va="center", arrowprops=line)
    ax.annotate(f"Total $ε_{{above}}$: {total[0]:.3f} to {total[-1]:.3f}",
                (0.4, np.interp(0.4, mass, total)), (0.4, 1.53), ha="center",
                va="center", arrowprops=line)
    save(fig, 2)


def _loading_panels(number, draw):
    """Two stacked panels (LC, 555) of frequency shift against mass."""
    rows = load_csv("03_sweep_1d_loading.csv")
    mass = np.array(col(rows, "mass_mg"))
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.7), sharex=True)
    for ax, (shift_key, sigma_key, lod_key, color, title) in zip(axes, READOUTS):
        grid_axes(ax)
        draw(ax, mass, np.array(col(rows, shift_key)), float(rows[-1][sigma_key]),
             float(rows[-1][lod_key]), color)
        ax.set_title(title)
        ax.set_ylabel("Δf (Hz)")
        ax.yaxis.set_major_formatter(thousands)
        ax.set_xlim(-0.01, 0.51)
    axes[1].set_xlabel("Polyethylene mass (mg)")
    fig.tight_layout(h_pad=1.2)
    save(fig, number)


def figure_3():
    """Simulated shift against the noise bands."""
    def draw(ax, mass, shift, sigma, _lod, color):
        ax.axhspan(-3 * sigma, 3 * sigma, color=color, alpha=0.15, lw=0,
                   label=f"±3$σ_f$ (±{3 * sigma:.0f} Hz)")
        ax.axhspan(-sigma, sigma, color=color, alpha=0.4, lw=0,
                   label=f"±$σ_f$ (±{sigma:.0f} Hz)")
        ax.plot(mass, shift, color=color, lw=1.8, marker="o", ms=4.5, mec="white",
                mew=0.6, label="Simulated shift")
        ax.annotate(f"{thousands(shift[-1])} Hz", (mass[-1], shift[-1]), (-8, -1),
                    textcoords="offset points", ha="right", va="center")
        ax.legend(loc="lower left")
    _loading_panels(3, draw)


def figure_4():
    """Calibration fit and 3-sigma limit."""
    def draw(ax, mass, shift, _sigma, lod, color):
        a, b, c = np.polyfit(mass, shift, 2)
        x = np.linspace(0, 0.5, 200)
        ax.plot(x, np.polyval((a, b, c), x), color=INK, lw=1.3, ls="--",
                label="Second-degree fit", zorder=2)
        ax.scatter(mass, shift, s=22, color=color, ec="white", lw=0.5, zorder=3,
                   label="Simulated points")
        ax.axvline(lod, color=INK, lw=1, ls=":")
        ax.annotate(f"3σ limit: {lod * 1e3:.2f} µg", (lod, shift.min() * 0.62),
                    (8, 0), textcoords="offset points", va="center")
        sign = "−" if b < 0 else "+"
        equation = f"Δf = {a:,.2f}$m^2$ {sign} {abs(b):,.2f}$m$ + {c:.2f}"
        ax.text(0.065, 0.07, equation.replace("-", "−"), transform=ax.transAxes)
        ax.legend(loc="upper right")
    _loading_panels(4, draw)


def figure_5():
    """Frequency shift and SNR over finger gap and electret thickness."""
    rows = load_csv("07_sweep_2d_geometry.csv")
    gap = np.round(np.array(col(rows, "finger_gap_mm")) * 1e3)
    thickness = np.array(col(rows, "electret_thickness_um"))
    gaps, thicknesses = sorted(set(gap)), sorted(set(thickness))

    def to_grid(key):
        z = np.zeros((len(thicknesses), len(gaps)))
        for g, t, v in zip(gap, thickness, np.abs(np.nan_to_num(col(rows, key)))):
            z[thicknesses.index(t), gaps.index(g)] = v
        return z

    shift, snr = to_grid("delta_f_LC_Hz"), to_grid("snr_f_LC")
    row_50 = thicknesses.index(50)
    best_gap_50 = gaps[int(np.argmax(snr[row_50]))]
    assert best_gap_50 == gaps[int(np.argmax(shift[row_50]))]
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "purple", ["#f6f1ff", "#cdb0ff", "#9a5cfb", "#5f1fc4", "#250552"])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.35), sharey=True)

    def best_gaps(z):
        """Gap with the largest value per thickness, where it lies inside the sweep."""
        best = [(gaps[int(np.argmax(row))], t) for row, t in zip(z, thicknesses)]
        return zip(*[(g, t) for g, t in best if g < gaps[-1]])

    def panel(ax, z, norm, extend, title, bar_label):
        image = ax.pcolormesh(gaps, thicknesses, z, cmap=cmap, norm=norm,
                              shading="nearest")
        bar = fig.colorbar(image, ax=ax, pad=0.03, extend=extend)
        bar.outline.set_visible(False)
        bar.set_label(bar_label)
        ax.plot(*best_gaps(z), color=INK, lw=1.3, zorder=4,
                label="Best gap at each thickness",
                path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
        ax.set_title(title)
        ax.set_xlabel("Finger width = gap (µm)")
        ax.set_xticks([10, 100, 200, 300])
        ax.tick_params(length=3)
        for g, t, marker, size, name in (
                (40, 5, "*", 8, "Highest SNR"), (40, 10, "o", 4.5, "Modeled chip"),
                (best_gap_50, 50, "D", 5, "Best for 50 µm electret")):
            value = snr[thicknesses.index(t), gaps.index(g)]
            ax.plot(g, t, marker, ms=size, mfc=GOLD, mec=INK, mew=0.6,
                    clip_on=False, zorder=5, label=f"{name}, {value:.0f}")
        return bar

    bar = panel(axes[0], np.clip(shift, 10, None), mcolors.LogNorm(10, 1.1e4), "min",
                "Frequency shift, |Δf|", "|Δf| (Hz, log scale)")
    bar.set_ticks([10, 100, 1000, 10000])
    bar.set_ticklabels(["≤10", "100", "1,000", "10,000"])
    bar.ax.minorticks_off()
    panel(axes[1], snr, mcolors.Normalize(0, 70.5), "neither",
          "Signal-to-noise ratio", "SNR (|Δf|/$σ_f$)")
    axes[1].legend(loc="upper right", fontsize=7.5, handletextpad=0.4)
    axes[0].set_ylabel("Electret thickness (µm)")
    fig.tight_layout(w_pad=1)
    save(fig, 5)


def figure_6():
    """Frequency shift against particle diameter at fixed mass."""
    sweep = run_particle_size_sweep()
    diameter = np.asarray(sweep.x)
    shift = sweep.outputs["delta_f_LC_Hz"]
    sigma = float(sweep.outputs["sigma_f_LC_Hz"][0])

    fig, ax = plt.subplots(figsize=(6.5, 3))
    grid_axes(ax)
    ax.axhspan(-3 * sigma, 0, color=LC, alpha=0.13, lw=0)
    ax.plot(diameter, shift, color=LC, lw=1.8, marker="o", ms=5, mec="white", mew=0.6)
    ax.set_ylim(-6000, 0)
    ax.set_xlim(0, 308)
    ax.text(8, -3 * sigma / 2, f"Within 3$σ_f$ noise ({3 * sigma:.0f} Hz)",
            va="center", fontsize=7.5)
    ax.annotate(f"{thousands(shift[0])} Hz at 5 µm", (5, shift[0]), (9, 0),
                textcoords="offset points", va="center")
    ax.annotate(f"{thousands(shift[-1])} Hz at 300 µm", (300, shift[-1]), (0, -26),
                textcoords="offset points", ha="right",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    ax.set_xlabel("Mean particle diameter (µm)")
    ax.set_ylabel("LC frequency shift, Δf (Hz)")
    ax.yaxis.set_major_formatter(thousands)
    save(fig, 6)


def figure_7():
    """Mean noise from each source over the Monte Carlo runs."""
    cfg = load_config(CONFIG_DIR / "monte_carlo_lod.yaml")
    mc = cfg.sweep.monte_carlo
    runs = run_monte_carlo(cfg, mc.n, mc.randomize, mc.seed)
    sources = [("humidity", "Humidity"), ("temperature", "Temperature"),
               ("vibration", "Vibration"), ("lc_phase_noise", "LC phase noise"),
               ("timer_jitter", "555 timing jitter")]

    def means(attribute):
        return np.array([np.mean([getattr(r, attribute).get(key, 0.0)
                                  for r in runs.results]) for key, _ in sources])

    lc, t555 = means("noise_breakdown_Hz_LC"), means("noise_breakdown_Hz_555")
    lc_total = runs.outputs["sigma_f_LC_Hz"].mean()
    t555_total = runs.outputs["sigma_f_555_Hz"].mean()

    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    grid_axes(ax)
    ax.grid(False, axis="x")
    x, width = np.arange(len(sources)), 0.36
    for offset, values, color, label in (
            (-width / 2 - 0.01, lc, LC, "LC oscillator"),
            (width / 2 + 0.01, t555, T555, "555 oscillator")):
        ax.bar(x + offset, values, width, color=color, label=label)
        for i, value in enumerate(values):
            if value > 0:
                # The last label sits inside its bar to clear the 555 total line
                y = value - 8 if i == len(sources) - 1 else value + 3
                ax.text(i + offset, y, f"{value:.2f}", ha="center", fontsize=7.5)
    # The 555 timing jitter does not affect the LC readout, so stop before it
    ax.plot(x[:4], np.sqrt(np.cumsum(lc ** 2))[:4], color=INK, lw=1.3, marker="o",
            ms=4.5, mec="white", mew=0.6, label="LC cumulative root-sum-square")
    ax.text(3.15, lc_total, f"LC total {lc_total:.0f} Hz", va="center")
    ax.axhline(t555_total, color=T555, lw=1.1, ls="--", zorder=1)
    ax.text(2.5, t555_total + 3, f"555 total {t555_total:.0f} Hz", ha="center")
    ax.set_xticks(x, [label for _, label in sources])
    ax.set_ylabel("Noise standard deviation, $σ_f$ (Hz)")
    ax.set_ylim(0, 185)
    ax.legend(loc="upper right", ncol=3, columnspacing=1.2)
    save(fig, 7)


def run_prototype(electret_um, mass_mg):
    """As-built PCB sensor read out with the FDC1004."""
    cfg = load_config(CONFIG_DIR / "default.yaml")
    cfg.sensor = as_built_sensor()
    cfg.electret = as_built_electret()
    cfg.electret.thickness_um = electret_um
    cfg.particles[0].loading.value_mg = mass_mg
    cfg.readout.mode = "fdc1004"
    return Simulator(cfg).run()


def figure_9():
    """Predicted capacitance change of the prototype."""
    def delta_c(electret_um, masses):
        return [run_prototype(electret_um, m).delta_C_F * 1e15 for m in masses]

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    grid_axes(ax)
    threshold = 3 * run_prototype(200, 2).noise_sigma_fF
    ax.axhline(threshold, color=INK, lw=1.1, ls="--", zorder=2)
    ax.text(24.5, threshold * 1.07, f"3σ noise threshold, {threshold:.0f} fF",
            ha="right", va="bottom", fontsize=7.5)
    for electret_um, masses, max_mass, color, marker in (
            (50, [2], 5, BLUE, "o"), (200, [0.5, 2, 5, 10, 20], 24, RED, "s")):
        curve = np.geomspace(0.25, max_mass, 45)
        ax.plot(curve, delta_c(electret_um, curve), color=color, lw=1.8, zorder=3)
        points = delta_c(electret_um, masses)
        ax.plot(masses, points, marker, color=color, ms=6.5, mec="white", mew=0.8,
                zorder=4, label=f"{electret_um} µm electret")
        lod = run_prototype(electret_um, 2).lod_3sigma_mg_C
        ax.plot([lod, lod], [1, threshold], color=MUTED, lw=0.9, ls=":")
        ax.plot(lod, threshold, "D", ms=5, mfc="white", mec=INK, zorder=5)
        ax.text(lod * 1.05, 1.35, f"{lod:.2f} mg" if lod < 1 else f"{lod:.1f} mg",
                fontsize=8)
        for mass, value in zip(masses, points):
            below = mass == 0.5
            ax.annotate(f"{value:.0f}", (mass, value), (7, -9) if below else (-5, 7),
                        textcoords="offset points", fontsize=7.5,
                        ha="left" if below else "right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.25, 25)
    ax.set_ylim(1, 600)
    ax.minorticks_off()
    ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.set_yticks([1, 10, 100], ["1", "10", "100"])
    ax.set_xlabel("Polyethylene mass (mg, log scale)")
    ax.set_ylabel("Capacitance change, ΔC (fF, log scale)")
    ax.legend(loc="upper left")
    save(fig, 9)


FIGURES = {1: figure_1, 2: figure_2, 3: figure_3, 4: figure_4, 5: figure_5,
           6: figure_6, 7: figure_7, 9: figure_9}


def main(arguments):
    try:
        numbers = [int(a) for a in arguments] or list(FIGURES)
        selected = [FIGURES[n] for n in numbers]
    except (KeyError, ValueError):
        sys.exit(f"usage: paper_figures.py [figure ...], from {list(FIGURES)}")
    with plt.rc_context(RC):
        for draw in selected:
            draw()


if __name__ == "__main__":
    main(sys.argv[1:])
