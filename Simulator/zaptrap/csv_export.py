"""CSV writers for single runs, 1D/2D sweeps and Monte Carlo results."""

from __future__ import annotations
import csv
from pathlib import Path
from dataclasses import asdict
from typing import Any

from .simulator import SimulationResult
from .sweep import SweepResult1D, SweepResult2D, MonteCarloResult, _SCALAR_FIELDS


# CSV column order, most important first; capacitance in F and pF, frequencies in Hz.
CSV_FIELD_ORDER = [
    "blank_C_F", "particle_delta_C_F", "particle_delta_f_LC_Hz", "particle_delta_f_555_Hz",
    "readout_valid_LC", "readout_valid_555", "loaded_Q_LC",
    # capacitance
    "C0_F", "C0_pF",
    "C_loaded_F", "C_loaded_pF",
    "delta_C_F", "delta_C_pF",
    # PRIMARY readouts: LC tank and 555 oscillators
    "f0_LC_Hz", "f_loaded_LC_Hz", "delta_f_LC_Hz",
    "f0_555_Hz", "f_loaded_555_Hz", "delta_f_555_Hz",
    # reference readout
    "fdc_reading_fF", "fdc_delta_fF", "fdc_in_range",
    # frequency-domain noise / SNR / LOD (oscillators)
    "snr_f_LC", "sigma_f_LC_Hz", "sigma_f_LC_drift_Hz", "sigma_f_LC_jitter_Hz",
    "snr_f_555", "sigma_f_555_Hz", "sigma_f_555_drift_Hz", "sigma_f_555_jitter_Hz",
    "sensitivity_Hz_per_mg_LC", "sensitivity_Hz_per_mg_555",
    "lod_3sigma_mg_LC", "lod_3sigma_mg_555",
    # capacitance-domain quality (for readout.mode); direct ΔC sensitivity in pF
    "snr", "noise_sigma_fF", "sigma_C_common_fF",
    "sensitivity_pF_per_mg", "lod_3sigma_mg_C",
    # derived IDE geometry (N is computed from pitch in fixed-footprint mode)
    "n_pairs_effective", "n_pairs_per_cell", "n_cells",
    "finger_pitch_um", "active_area_mm2", "cell_area_mm2",
    # physics diagnostics
    "eps_above_baseline", "eps_above_loaded",
    "eps_electret_eff", "eps_particle_layer",
    "particle_layer_thickness_um", "areal_coverage",
    "total_particle_count", "total_particle_mass_mg",
    "water_film_um", "salt_conductance_S",
    "sigma_s_aged_uC_per_m2",
]


def _flatten_result(result: SimulationResult) -> dict[str, Any]:
    """Flatten a SimulationResult's scalars into a dict, adding pF copies of the capacitances."""
    row: dict[str, Any] = {}
    for key in ("blank_C_F", "particle_delta_C_F", "particle_delta_f_LC_Hz", "particle_delta_f_555_Hz",
                "readout_valid_LC", "readout_valid_555", "loaded_Q_LC"):
        row[key] = getattr(result, key)
    row["C0_F"] = result.C0_F
    row["C0_pF"] = result.C0_F * 1e12
    row["C_loaded_F"] = result.C_loaded_F
    row["C_loaded_pF"] = result.C_loaded_F * 1e12
    row["delta_C_F"] = result.delta_C_F
    row["delta_C_pF"] = result.delta_C_F * 1e12
    row["f0_555_Hz"] = result.f0_555_Hz
    row["f_loaded_555_Hz"] = result.f_loaded_555_Hz
    row["delta_f_555_Hz"] = result.delta_f_555_Hz
    row["f0_LC_Hz"] = result.f0_LC_Hz
    row["f_loaded_LC_Hz"] = result.f_loaded_LC_Hz
    row["delta_f_LC_Hz"] = result.delta_f_LC_Hz
    row["fdc_reading_fF"] = result.fdc_reading_fF
    row["fdc_delta_fF"] = result.fdc_delta_fF
    row["fdc_in_range"] = result.fdc_in_range
    row["snr"] = result.snr
    row["noise_sigma_fF"] = result.noise_sigma_fF
    row["sigma_C_common_fF"] = result.sigma_C_common_fF
    row["sensitivity_pF_per_mg"] = result.sensitivity_fF_per_mg / 1000.0
    row["lod_3sigma_mg_C"] = result.lod_3sigma_mg_C
    row["snr_f_555"] = result.snr_f_555
    row["sigma_f_555_Hz"] = result.sigma_f_555_Hz
    row["sigma_f_555_drift_Hz"] = result.sigma_f_555_drift_Hz
    row["sigma_f_555_jitter_Hz"] = result.sigma_f_555_jitter_Hz
    row["snr_f_LC"] = result.snr_f_LC
    row["sigma_f_LC_Hz"] = result.sigma_f_LC_Hz
    row["sigma_f_LC_drift_Hz"] = result.sigma_f_LC_drift_Hz
    row["sigma_f_LC_jitter_Hz"] = result.sigma_f_LC_jitter_Hz
    row["sensitivity_Hz_per_mg_555"] = result.sensitivity_Hz_per_mg_555
    row["sensitivity_Hz_per_mg_LC"] = result.sensitivity_Hz_per_mg_LC
    row["lod_3sigma_mg_555"] = result.lod_3sigma_mg_555
    row["lod_3sigma_mg_LC"] = result.lod_3sigma_mg_LC
    row["n_pairs_effective"] = result.n_pairs_effective
    row["n_pairs_per_cell"] = result.n_pairs_per_cell
    row["n_cells"] = result.n_cells
    row["finger_pitch_um"] = result.finger_pitch_um
    row["active_area_mm2"] = result.active_area_mm2
    row["cell_area_mm2"] = result.cell_area_mm2
    row["eps_above_baseline"] = result.eps_above_baseline
    row["eps_above_loaded"] = result.eps_above_loaded
    row["eps_electret_eff"] = result.eps_electret_eff
    row["eps_particle_layer"] = result.eps_particle_layer
    row["particle_layer_thickness_um"] = result.particle_layer_thickness_um
    row["areal_coverage"] = result.areal_coverage
    row["total_particle_count"] = result.total_particle_count
    row["total_particle_mass_mg"] = result.total_particle_mass_mg
    row["water_film_um"] = result.water_film_um
    row["salt_conductance_S"] = result.salt_conductance_S
    row["sigma_s_aged_uC_per_m2"] = result.sigma_s_aged_uC_per_m2
    return row


def write_single_run_csv(result: SimulationResult, path: str | Path) -> Path:
    """Write one SimulationResult as a single-row CSV and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = _flatten_result(result)

    # Flatten the noise breakdown too, in fF and in Hz for both oscillators.
    for k, v in (result.noise_breakdown or {}).items():
        row[f"noise_{k}_fF"] = v
    for k, v in (result.noise_breakdown_Hz_LC or {}).items():
        row[f"noise_{k}_Hz_LC"] = v
    for k, v in (result.noise_breakdown_Hz_555 or {}).items():
        row[f"noise_{k}_Hz_555"] = v
    # Layer contributions
    for k, v in (result.layer_contributions or {}).items():
        row[f"layer_{k}_eps_contrib"] = v

    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(list(row.keys()))
        w.writerow([_format(v) for v in row.values()])

    return path.resolve()


def write_sweep_1d_csv(
    sweep: SweepResult1D,
    path: str | Path,
    variable_label: str | None = None,
) -> Path:
    """Write a 1D sweep as a long-format CSV, one row per point."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    var_col = variable_label or sweep.variable

    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        header = [var_col] + CSV_FIELD_ORDER + [
            "warnings",
        ]
        w.writerow(header)

        for x, res in zip(sweep.x, sweep.results):
            row = _flatten_result(res)
            warnings_combined = " | ".join(res.warnings) if res.warnings else ""
            w.writerow(
                [_format(x)] +
                [_format(row.get(k, "")) for k in CSV_FIELD_ORDER] +
                [warnings_combined]
            )

    return path.resolve()


def write_sweep_2d_csv(
    sweep: SweepResult2D,
    path: str | Path,
    variable_x_label: str | None = None,
    variable_y_label: str | None = None,
) -> Path:
    """Write a 2D sweep as a long-format CSV, one row per grid cell."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xc = variable_x_label or sweep.variable_x
    yc = variable_y_label or sweep.variable_y

    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        header = [xc, yc] + CSV_FIELD_ORDER + ["warnings"]
        w.writerow(header)

        # results is grid[row_y][col_x]
        for iy, y in enumerate(sweep.y):
            for ix, x in enumerate(sweep.x):
                res = sweep.results[iy][ix]
                row = _flatten_result(res)
                w.writerow(
                    [_format(x), _format(y)] +
                    [_format(row.get(k, "")) for k in CSV_FIELD_ORDER] + [" | ".join(res.warnings)]
                )

    return path.resolve()


def write_monte_carlo_csv(
    mc: MonteCarloResult,
    path: str | Path,
) -> Path:
    """Write a Monte Carlo run as a long-format CSV, one row per sample."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    randomized_paths = list(mc.samples.keys())

    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        header = ["sample_idx"] + randomized_paths + CSV_FIELD_ORDER + ["warnings"]
        w.writerow(header)

        for i, res in enumerate(mc.results):
            row = _flatten_result(res)
            sample_vals = [_format(mc.samples[p][i]) for p in randomized_paths]
            w.writerow(
                [i] + sample_vals +
                [_format(row.get(k, "")) for k in CSV_FIELD_ORDER] + [" | ".join(res.warnings)]
            )

    return path.resolve()


def _format(v: Any) -> str:
    """Format a value for CSV. Floats get reasonable precision; strings pass through."""
    if isinstance(v, float):
        if v == 0:
            return "0"
        # Use shorter format for big or small numbers
        absv = abs(v)
        if absv < 1e-9 or absv > 1e9:
            return f"{v:.12e}"
        return f"{v:.12g}"
    return str(v)
