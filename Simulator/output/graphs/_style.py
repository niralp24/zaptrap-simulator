"""Shared style and data helpers so the paper figures always pull live model numbers."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

# Force Agg before pyplot loads -- GUI probing can hang for minutes on WSL2.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Paths: SIM_DIR is the Simulator/ folder two levels up
GRAPHS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = GRAPHS_DIR.parent
SIM_DIR = OUTPUT_DIR.parent
CONFIG_DIR = SIM_DIR / "configs"

# Make `import zaptrap` work no matter where the script was launched from.
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))


# Design tokens shared by every figure here
COLORS = {
    "text_dark": "#0a1520",
    "text_muted": "#64748b",
    "grid_color": "#e2e8f0",
    "highlight_fill": "#ffedd5",
    "highlight_border": "#f97316",
    # Readout identities -- kept consistent with zaptrap/plotting.py
    "lc": "#8a3ffc",        # LC tank oscillator (primary)
    "555": "#ff6b35",       # 555 astable (primary)
    "dc": "#0066ff",        # direct dC (reference; text only, never plotted)
    "rss_line": "#1d1e2c",
    # Stack layers
    "substrate": "#a6b4c7",
    "fingers": "#fcd14d",
    "electret": "#357cf8",
    "particles": "#ff7c5c",
    "air": "#e9ecf1",
}

FONT_TITLE = {"fontname": "sans-serif", "weight": "bold",
              "color": COLORS["text_dark"], "fontsize": 18}
FONT_SUBTITLE = {"fontname": "sans-serif", "color": COLORS["text_muted"],
                 "fontsize": 12}
FONT_AXIS = {"fontname": "sans-serif", "weight": "bold",
             "color": COLORS["text_dark"], "fontsize": 12}
FONT_PANEL = {"fontname": "sans-serif", "weight": "bold",
              "color": COLORS["text_dark"], "fontsize": 12}


def style_axes(ax) -> None:
    """Grid, ticks and spines, identical on every panel."""
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="-", color=COLORS["grid_color"], linewidth=1.0,
            which="both", alpha=0.7)
    ax.tick_params(colors=COLORS["text_muted"], labelsize=11, width=1.0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLORS["grid_color"])
        ax.spines[spine].set_linewidth(1.0)


def header(fig, title: str, subtitle: str, x: float = 0.05,
           y_title: float = 0.955, y_sub: float = 0.915) -> None:
    fig.text(x, y_title, title, ha="left", **FONT_TITLE)
    fig.text(x, y_sub, subtitle, ha="left", **FONT_SUBTITLE)


def save(fig, name: str) -> Path:
    """Save next to this script and report the path."""
    path = GRAPHS_DIR / name
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return path


# Data sources: the live model (preferred) or the committed CSVs
def load_csv(name: str) -> list[dict]:
    """Read one of the committed CSVs in ``output/`` as a list of dict rows."""
    from zaptrap.provenance import verify_output
    verify_output(SIM_DIR, OUTPUT_DIR / name)
    with open(OUTPUT_DIR / name, newline="") as f:
        return list(csv.DictReader(f))


def col(rows: list[dict], key: str) -> list[float]:
    """One numeric column out of ``load_csv`` rows."""
    return [float(r[key]) for r in rows]


def run_default():
    """Default operating point: 4XIDEAU40 chip, 10 um PTFE, 0.1 mg of 20 um PE."""
    from zaptrap import load_config, Simulator
    cfg = load_config(CONFIG_DIR / "default.yaml")
    return cfg, Simulator(cfg).run()


def run_loading_sweep():
    """The 0-0.5 mg calibration sweep (configs/sweep_1d_loading.yaml)."""
    from zaptrap import load_config
    from zaptrap.sweep import run_sweep_1d
    cfg = load_config(CONFIG_DIR / "sweep_1d_loading.yaml")
    return run_sweep_1d(cfg, cfg.sweep.variable, cfg.sweep.range)


def run_particle_size_sweep():
    """Mean diameter 5-300 um at 0.05 mg, exactly as run_all_demos does it."""
    from zaptrap import load_config
    from zaptrap.sweep import run_sweep_1d, SweepRange
    cfg = load_config(CONFIG_DIR / "default.yaml")
    cfg.particles[0].loading.value_mg = 0.05
    cfg.particles[0].size_distribution.max_um = 1000.0
    cfg.particles[0].size_distribution.min_um = 1.0
    return run_sweep_1d(cfg, "particles[0].size_distribution.mean_diameter_um",
                        SweepRange(start=5.0, stop=300.0, steps=25))


def dropsens_variants() -> tuple[int, ...]:
    """Line/gap (um) of the purchasable DropSens 4XIDEAU multi-IDE parts."""
    return (20, 30, 40, 50, 60, 70)
