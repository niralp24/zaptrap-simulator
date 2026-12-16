"""Sweep engine: 1D, 2D, Monte Carlo runs."""

from __future__ import annotations
from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any, Callable
import numpy as np

from .config import Config, SweepRange, MonteCarloRandomize
from .simulator import Simulator, SimulationResult


@dataclass
class SweepResult1D:
    variable: str
    x: np.ndarray
    results: list[SimulationResult]
    outputs: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class SweepResult2D:
    variable_x: str
    variable_y: str
    x: np.ndarray
    y: np.ndarray
    results: list[list[SimulationResult]]
    outputs: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class MonteCarloResult:
    n: int
    results: list[SimulationResult]
    samples: dict[str, np.ndarray] = field(default_factory=dict)
    outputs: dict[str, np.ndarray] = field(default_factory=dict)


# Set cfg fields by dotted path, e.g. "particles[0].loading.value_mg"
def set_path(obj: Any, path: str, value: Any) -> None:
    parts = _parse_path(path)
    target = obj
    for p in parts[:-1]:
        target = _get(target, p)
    _set(target, parts[-1], value)


def get_path(obj: Any, path: str) -> Any:
    parts = _parse_path(path)
    target = obj
    for p in parts:
        target = _get(target, p)
    return target


def _parse_path(path: str) -> list:
    """Parse a dotted+bracket path into a list of (attr_name or int index)."""
    parts: list = []
    buf = ""
    i = 0
    while i < len(path):
        c = path[i]
        if c == ".":
            if buf:
                parts.append(buf)
                buf = ""
        elif c == "[":
            if buf:
                parts.append(buf)
                buf = ""
            j = path.index("]", i)
            parts.append(int(path[i+1:j]))
            i = j
        else:
            buf += c
        i += 1
    if buf:
        parts.append(buf)
    return parts


def _get(obj: Any, p: Any) -> Any:
    if isinstance(p, int):
        return obj[p]
    return getattr(obj, p)


def _set(obj: Any, p: Any, value: Any) -> None:
    if isinstance(p, int):
        obj[p] = value
    else:
        setattr(obj, p, value)


# Range generators
def make_range(r: SweepRange) -> np.ndarray:
    if r.log:
        return np.logspace(np.log10(r.start), np.log10(r.stop), r.steps)
    return np.linspace(r.start, r.stop, r.steps)


# 1D sweep
def run_sweep_1d(base_cfg: Config, variable: str, sweep_range: SweepRange) -> SweepResult1D:
    xs = make_range(sweep_range)
    results = []
    for x in xs:
        cfg = deepcopy(base_cfg)
        set_path(cfg, variable, float(x))
        res = Simulator(cfg).run()
        results.append(res)

    outputs = _collect_outputs(results)
    return SweepResult1D(variable=variable, x=xs, results=results, outputs=outputs)


# 2D sweep
def run_sweep_2d(base_cfg: Config, var_x: str, range_x: SweepRange,
                  var_y: str, range_y: SweepRange) -> SweepResult2D:
    xs = make_range(range_x)
    ys = make_range(range_y)
    grid = []
    for y in ys:
        row = []
        for x in xs:
            cfg = deepcopy(base_cfg)
            set_path(cfg, var_x, float(x))
            set_path(cfg, var_y, float(y))
            res = Simulator(cfg).run()
            row.append(res)
        grid.append(row)

    outputs = _collect_outputs_2d(grid)
    return SweepResult2D(variable_x=var_x, variable_y=var_y, x=xs, y=ys,
                          results=grid, outputs=outputs)


# Monte Carlo
def run_monte_carlo(
    base_cfg: Config, n: int,
    randomize: list[MonteCarloRandomize],
    seed: int = 42,
) -> MonteCarloResult:
    rng = np.random.default_rng(seed)
    results: list[SimulationResult] = []
    samples: dict[str, list[float]] = {r.path: [] for r in randomize}

    for _ in range(n):
        cfg = deepcopy(base_cfg)
        for r in randomize:
            if r.dist == "normal":
                v = rng.normal(r.mean, r.std)
            elif r.dist == "uniform":
                v = rng.uniform(r.min, r.max)
            elif r.dist == "lognormal":
                v = rng.lognormal(np.log(max(r.mean, 1e-12)), max(r.std, 1e-6))
            else:
                v = r.mean
            set_path(cfg, r.path, float(v))
            samples[r.path].append(float(v))
        res = Simulator(cfg).run()
        results.append(res)

    outputs = _collect_outputs(results)
    return MonteCarloResult(
        n=n, results=results,
        samples={k: np.asarray(v) for k, v in samples.items()},
        outputs=outputs,
    )


# Helpers
_SCALAR_FIELDS = [
    "blank_C_F", "particle_delta_C_F", "particle_delta_f_LC_Hz", "particle_delta_f_555_Hz",
    "readout_valid_LC", "readout_valid_555", "loaded_Q_LC",
    "C0_F", "C_loaded_F", "delta_C_F",
    "f0_555_Hz", "f_loaded_555_Hz", "delta_f_555_Hz",
    "f0_LC_Hz", "f_loaded_LC_Hz", "delta_f_LC_Hz",
    "fdc_reading_fF", "fdc_delta_fF", "fdc_in_range",
    "snr", "noise_sigma_fF", "sigma_C_common_fF",
    "snr_f_555", "sigma_f_555_Hz", "sigma_f_555_drift_Hz", "sigma_f_555_jitter_Hz",
    "snr_f_LC", "sigma_f_LC_Hz", "sigma_f_LC_drift_Hz", "sigma_f_LC_jitter_Hz",
    "sensitivity_Hz_per_mg_555", "sensitivity_Hz_per_mg_LC",
    "lod_3sigma_mg_C", "lod_3sigma_mg_555", "lod_3sigma_mg_LC",
    "eps_above_baseline", "eps_above_loaded",
    "eps_electret_eff", "eps_particle_layer",
    "particle_layer_thickness_um", "areal_coverage",
    "total_particle_count", "total_particle_mass_mg",
    "water_film_um", "salt_conductance_S",
    "sigma_s_aged_uC_per_m2", "sensitivity_fF_per_mg",
    # Pair count is derived from pitch, so report it as an output.
    "n_pairs_effective", "n_pairs_per_cell", "n_cells",
    "finger_pitch_um", "active_area_mm2", "cell_area_mm2",
]


def _collect_outputs(results: list[SimulationResult]) -> dict[str, np.ndarray]:
    out = {}
    for f in _SCALAR_FIELDS:
        out[f] = np.array([getattr(r, f) for r in results], dtype=float)
    _add_unit_aliases(out)
    return out


def _collect_outputs_2d(grid: list[list[SimulationResult]]) -> dict[str, np.ndarray]:
    nrows = len(grid)
    ncols = len(grid[0]) if nrows else 0
    out: dict[str, np.ndarray] = {}
    for f in _SCALAR_FIELDS:
        arr = np.zeros((nrows, ncols))
        for i in range(nrows):
            for j in range(ncols):
                arr[i, j] = getattr(grid[i][j], f)
        out[f] = arr
    _add_unit_aliases(out)
    return out


def _add_unit_aliases(out: dict[str, np.ndarray]) -> None:
    """Units: capacitance in pF, frequency shifts in Hz."""
    out["C0_pF"] = out["C0_F"] * 1e12
    out["C_loaded_pF"] = out["C_loaded_F"] * 1e12
    out["delta_C_pF"] = out["delta_C_F"] * 1e12
    out["sensitivity_pF_per_mg"] = out["sensitivity_fF_per_mg"] / 1000.0
