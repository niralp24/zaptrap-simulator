#!/usr/bin/env python3
"""Registry of ZapTrap demo simulations; run with --list, --run NAME or no args for all."""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Callable
import numpy as np

# Make `import zaptrap` work when run from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from zaptrap import load_config, Config, Simulator, csv_export
from zaptrap.constants import SUBSTRATES
from zaptrap.sweep import (
    run_sweep_1d, run_sweep_2d, run_monte_carlo, SweepRange, SweepResult2D,
)
from zaptrap import plotting
from zaptrap.plotting import series_from_sweep


# Simulation registry
@dataclass
class Simulation:
    """One named simulation."""
    name: str
    description: str
    runner: Callable[[Path], list[Path]]   # returns list of files written

    def run(self, out_dir: Path) -> list[Path]:
        return self.runner(out_dir)


SIMULATIONS: list[Simulation] = []


def register(name: str, description: str):
    """Decorator: register a function as a named simulation."""
    def deco(fn: Callable[[Path], list[Path]]):
        SIMULATIONS.append(Simulation(name=name, description=description, runner=fn))
        return fn
    return deco


def _print_operating_point(cfg: Config, res) -> None:
    print(f"    C0 = {res.C0_F*1e12:.2f} pF, ΔC = {res.delta_C_F*1e12:+.4f} pF  |  "
          f"LC: f0 = {res.f0_LC_Hz/1e3:.1f} kHz, Δf = {res.delta_f_LC_Hz:+.1f} Hz, "
          f"σ_f = {res.sigma_f_LC_Hz:.2f} Hz, SNR = {res.snr_f_LC:.1f}  |  "
          f"555: f0 = {res.f0_555_Hz/1e3:.1f} kHz, Δf = {res.delta_f_555_Hz:+.1f} Hz, "
          f"σ_f = {res.sigma_f_555_Hz:.2f} Hz, SNR = {res.snr_f_555:.1f}")
    print(f"    geometry: w/g = {cfg.sensor.finger_width_mm*1000:.0f}/"
          f"{cfg.sensor.finger_gap_mm*1000:.0f} µm, {res.n_cells:.0f} cells × "
          f"{res.n_pairs_per_cell:.1f} pairs (N = {res.n_pairs_effective:.0f} total), "
          f"active area = {res.active_area_mm2:.0f} mm², h_pen = {res.h_pen_mm*1000:.1f} µm; "
          f"electret {cfg.electret.material} {cfg.electret.thickness_um:.0f} µm")


# Individual simulations
@register(
    "single-run",
    "Default operating point (configs/default.yaml): single simulation -> "
    "6-panel dashboard (oscillator readouts first) + stack-layer schematic + "
    "CSV with every diagnostic field.",
)
def sim_single_run(out: Path) -> list[Path]:
    cfg = load_config("configs/default.yaml")
    res = Simulator(cfg).run()

    plot_path = out / "01_single_run_summary.png"
    stack_path = out / "02_stack_illustration.png"
    csv_path = out / "01_single_run_summary.csv"

    plotting.plot_single_run_summary(
        res, save_path=plot_path,
        title="ZapTrap: Default Configuration Summary",
    )
    plotting.plot_stack_illustration(
        res, save_path=stack_path,
        subtitle="Layer thicknesses schematic (not to scale); computed ε values annotated",
        electret_label=f"Electret ({cfg.electret.material}, {cfg.electret.thickness_um:.0f} µm)",
        substrate_label=f"Substrate ({SUBSTRATES[cfg.sensor.substrate]['name']})",
    )
    csv_export.write_single_run_csv(res, csv_path)
    _print_operating_point(cfg, res)
    return [plot_path, stack_path, csv_path]


@register(
    "loading-sweep",
    "1D sweep of microplastic mass (0-0.5 mg) -> LC and 555 frequency-shift "
    "calibration curves with polynomial fits, ±σ_f noise bands and the ±3σ "
    "LOD band; readout comparison; layer decomposition.",
)
def sim_loading_sweep(out: Path) -> list[Path]:
    cfg = load_config("configs/sweep_1d_loading.yaml")
    sweep = run_sweep_1d(cfg, cfg.sweep.variable, cfg.sweep.range)
    o = sweep.outputs
    print(f"    {len(sweep.x)} points; Δf_LC {o['delta_f_LC_Hz'].min():.1f}..0 Hz, "
          f"Δf_555 {o['delta_f_555_Hz'].min():.1f}..0 Hz, "
          f"ΔC 0..{o['delta_C_pF'].max():.4f} pF")
    # linear sensitivity from the last point
    m = sweep.x[-1]
    print(f"    sensitivity: {o['delta_f_LC_Hz'][-1]/m:.1f} Hz/mg (LC), "
          f"{o['delta_f_555_Hz'][-1]/m:.1f} Hz/mg (555), {o['delta_C_pF'][-1]/m:.4f} pF/mg; "
          f"3σ LOD ≈ {o['lod_3sigma_mg_LC'][-1]:.3f} mg (LC), {o['lod_3sigma_mg_555'][-1]:.3f} mg (555)")

    files: list[Path] = []

    p = out / "03_sweep_1d_loading.png"
    plotting.plot_readout_sweep(
        [series_from_sweep(sweep, "simulated")],
        x_label="Microplastic mass (mg)",
        title="ZapTrap: Loading sweep",
        subtitle="Oscillator frequency shift vs particle mass, with per-readout noise floor and ±3σ LOD band",
        save_path=p,
    )
    files.append(p)

    p = out / "04_calibration_curve.png"
    plotting.plot_calibration_curve(
        sweep, fit_degree=2,
        title="Calibration curves (synthetic)",
        subtitle="LC-tank and 555 frequency shift vs mass; polynomial fit, ±σ_f and ±3σ_f LOD band",
        save_path=p,
    )
    files.append(p)

    p = out / "05_readout_comparison.png"
    plotting.plot_readout_comparison(
        sweep, x_label="Microplastic mass (mg)",
        title="Readout topologies head-to-head",
        subtitle="Same physical signal: two primary oscillators (FDC1004 and direct ΔC are reference-only, not plotted)",
        save_path=p,
    )
    files.append(p)

    p = out / "06_layer_contributions.png"
    plotting.plot_layer_contributions(
        sweep, x_label="Microplastic mass (mg)",
        title="Stack contributions to ε_above as loading grows",
        subtitle="The particle layer's share grows; air's share shrinks.",
        save_path=p,
    )
    files.append(p)

    csv_path = out / "03_sweep_1d_loading.csv"
    csv_export.write_sweep_1d_csv(sweep, csv_path, variable_label="mass_mg")
    files.append(csv_path)
    return files


def geometry_optimum(sweep: SweepResult2D, thickness_um: float,
                     metric: str = "snr_f_LC") -> tuple[float, float, float]:
    """Best (gap_mm, pairs_per_cell, metric) on the sweep row nearest thickness_um."""
    iy = int(np.argmin(np.abs(sweep.y - thickness_um)))
    row = sweep.outputs[metric][iy]
    ix = int(np.argmax(row))
    return float(sweep.x[ix]), float(sweep.outputs["n_pairs_per_cell"][iy][ix]), float(row[ix])


def electret_optimum(sweep: SweepResult2D, gap_mm: float,
                     metric: str = "snr_f_LC") -> tuple[float, float]:
    """Best (thickness_um, metric) on the sweep column nearest gap_mm."""
    ix = int(np.argmin(np.abs(sweep.x - gap_mm)))
    col = sweep.outputs[metric][:, ix]
    iy = int(np.argmax(col))
    return float(sweep.y[iy]), float(col[iy])


@register(
    "geometry-2d",
    "2D sweep over the two COUPLED design parameters -- IDE line/gap and "
    "electret thickness -- on the fixed DropSens cell footprint (N per cell "
    "derived from pitch). Ranks the 4XIDEAU line/gap variants: reports the "
    "LC-SNR optimum and the raw-ΔC optimum per electret thickness, the best "
    "electret for the configured part, and compares default.yaml with the "
    "predicted optimum. Heatmaps: LC SNR, 555 SNR, |Δf_LC|, baseline f0_LC.",
)
def sim_geometry_2d(out: Path) -> list[Path]:
    cfg = load_config("configs/sweep_2d_geometry.yaml")
    default_cfg = load_config("configs/default.yaml")
    cell_w = cfg.sensor.cell_width_mm
    n_cells = cfg.sensor.n_cells
    sweep = run_sweep_2d(
        cfg,
        cfg.sweep.variable, cfg.sweep.range,
        cfg.sweep.variable2, cfg.sweep.range2,
    )
    dC = sweep.outputs["delta_C_pF"]
    snrLC = sweep.outputs["snr_f_LC"]
    snr555 = sweep.outputs["snr_f_555"]
    C0 = sweep.outputs["C0_pF"]
    npairs = sweep.outputs["n_pairs_per_cell"]
    print(f"    {len(sweep.x)}x{len(sweep.y)} grid; ΔC {dC.min():.4f}..{dC.max():.3f} pF; "
          f"C0 {C0.min():.0f}..{C0.max():.0f} pF; SNR_LC up to {snrLC.max():.1f}")
    print(f"    derived N_pairs per cell {npairs.min():.0f}..{npairs.max():.0f} "
          f"(N = {cell_w:.1f} mm / (4 x gap), fixed {cell_w:.1f} mm cell, w = g; "
          f"{n_cells} cells in parallel)")

    # Optimum per electret thickness, by the PRIMARY readout's SNR and by raw dC
    print(f"    {'electret um':>11} | {'LC-SNR opt gap':>14} {'N':>5} {'SNR':>6} "
          f"| {'raw-dC opt gap':>14} {'N':>5} {'dC pF':>8}")
    ridge_x, ridge_y = [], []
    for iy, t_um in enumerate(sweep.y):
        ixs = int(np.argmax(snrLC[iy]))
        ixd = int(np.argmax(dC[iy]))
        ridge_x.append(sweep.x[ixs] * 1000.0)
        ridge_y.append(t_um)
        if abs(t_um - round(t_um / 5) * 5) < 1e-9 and (int(round(t_um)) % 20 == 0
                                                       or abs(t_um - default_cfg.electret.thickness_um) < 1e-9):
            print(f"    {t_um:>11.0f} | {sweep.x[ixs]*1000:>14.0f} {npairs[iy][ixs]:>5.0f} {snrLC[iy][ixs]:>6.1f} "
                  f"| {sweep.x[ixd]*1000:>14.0f} {npairs[iy][ixd]:>5.0f} {dC[iy][ixd]:>8.3f}")

    # Compare the part we can actually buy against the optimum at its electret thickness.
    t_def = default_cfg.electret.thickness_um
    gap_opt, n_opt, snr_opt = geometry_optimum(sweep, t_def, "snr_f_LC")
    gap_def = default_cfg.sensor.finger_gap_mm
    step = float(sweep.x[1] - sweep.x[0])
    match = abs(gap_opt - gap_def) <= step / 2 + 1e-9
    print(f"    >>> Optimum line/gap for the {t_def:.0f} µm {default_cfg.electret.material} electret (LC SNR): "
          f"{gap_opt*1000:.0f} µm (N/cell = {n_opt:.0f}, SNR = {snr_opt:.1f})")
    print(f"    >>> configs/default.yaml uses the 4XIDEAU{gap_def*1000:.0f} part "
          f"(line = gap = {gap_def*1000:.0f} µm, {default_cfg.sensor.n_cells} × "
          f"{default_cfg.sensor.n_pairs_per_cell:.0f} pairs) "
          f"-> {'MATCHES the sweep optimum' if match else 'DIFFERS from the sweep optimum'}")
    ix_def = int(np.argmin(np.abs(sweep.x - gap_def)))
    snr_def = float(snrLC[int(np.argmin(np.abs(sweep.y - t_def)))][ix_def])
    t_opt, snr_t = electret_optimum(sweep, gap_def, "snr_f_LC")
    print(f"    >>> For the {gap_def*1000:.0f} µm part: SNR = {snr_def:.1f} at {t_def:.0f} µm electret; "
          f"best electret = {t_opt:.0f} µm (SNR = {snr_t:.1f})")
    variants = [20, 30, 40, 50, 60, 70]
    iy_def = int(np.argmin(np.abs(sweep.y - t_def)))
    ranked = sorted(((float(snrLC[iy_def][int(np.argmin(np.abs(sweep.x*1000 - v)))]), v)
                     for v in variants), reverse=True)
    print("    >>> 4XIDEAU variants ranked by LC SNR at "
          f"{t_def:.0f} µm electret: " + ", ".join(f"{v} µm -> {s:.1f}" for s, v in ranked))

    def gap_um_to_n_pairs(gap_um: float) -> float:
        return float("nan") if gap_um <= 0 else cell_w / (4.0 * gap_um * 1e-3)

    n_axis = dict(
        secondary_x=gap_um_to_n_pairs,
        secondary_x_label=f"Derived digit pairs per cell (fixed {cell_w:.0f} mm cell, w = g; "
                          f"{n_cells} cells in parallel)",
        secondary_x_ticks=[10, 15, 20, 30, 40, 60, 125],
    )
    marker = dict(
        marker_xy=(gap_def * 1000.0, t_def),
        marker_label=f"default.yaml ({gap_def*1000:.0f} µm, {t_def:.0f} µm)",
    )
    ridge = dict(ridge=(np.array(ridge_x), np.array(ridge_y)),
                 ridge_label="LC-SNR optimum per thickness")
    common = dict(x_label="Line = gap (µm)  [4XIDEAU20…70 variants]",
                  y_label="Electret thickness (µm)", x_scale=1000.0)

    files: list[Path] = []
    p = out / "07_sweep_2d_heatmap.png"
    plotting.plot_sweep_2d_heatmap(
        sweep, output="delta_f_LC_Hz", z_scale=-1.0, **n_axis, **marker, **common,
        cbar_label="|Δf|, LC-tank oscillator (Hz), log scale", log_color=True,
        title="Design space: LC-oscillator |Δf| vs finger gap × electret thickness",
        subtitle="Grows toward fine pitch because C₀ ∝ 1/pitch; the oscillator SNR (next figure) also divides by the drift noise, which is fractional too",
        save_path=p,
    )
    files.append(p)

    p = out / "07b_sweep_2d_snr.png"
    plotting.plot_sweep_2d_heatmap(
        sweep, output="snr_f_LC", **n_axis, **marker, **ridge, **common,
        cbar_label="SNR, LC-tank oscillator (Δf / σ_f)", log_color=False,
        contour_levels=[3, 10, 20, 30, 40],
        title="Design space: LC-oscillator SNR (primary readout)",
        subtitle="Star: configured 40 µm hardware / 10 µm electret; ridge: conditional model optimum",
        save_path=p,
    )
    files.append(p)

    p = out / "07c_sweep_2d_snr_555.png"
    plotting.plot_sweep_2d_heatmap(
        sweep, output="snr_f_555", **n_axis, **marker, **common,
        cbar_label="SNR, 555 oscillator (Δf / σ_f)", log_color=False,
        contour_levels=[3, 10, 20],
        title="Design space: 555-oscillator SNR (primary readout)",
        subtitle="Conditional model prediction with the assumed 555 jitter and drift noise",
        save_path=p,
    )
    files.append(p)

    p = out / "08_sweep_2d_baseline.png"
    plotting.plot_sweep_2d_heatmap(
        sweep, output="f0_LC_Hz", z_scale=1e-3, **n_axis, **marker, **common,
        cbar_label="Baseline LC-tank frequency f0 (kHz)", log_color=False, cmap="plasma",
        title="Baseline oscillator frequency across the design space",
        subtitle="Ideal LC resonance; actual inductor self-resonance and amplifier bandwidth are not modeled",
        save_path=p,
    )
    files.append(p)

    csv_path = out / "07_sweep_2d_geometry.csv"
    csv_export.write_sweep_2d_csv(
        sweep, csv_path,
        variable_x_label="finger_gap_mm",
        variable_y_label="electret_thickness_um",
    )
    files.append(csv_path)
    return files


@register(
    "monte-carlo",
    "500-run Monte Carlo at the default operating point with random temperature "
    "(±2 °C), humidity (±5 %RH), PTFE porosity (±0.05) and particle-size "
    "variability. Histograms of LC/555 Δf and SNR + CSV of every sample.",
)
def sim_monte_carlo(out: Path) -> list[Path]:
    cfg = load_config("configs/monte_carlo_lod.yaml")
    mc = run_monte_carlo(
        cfg, cfg.sweep.monte_carlo.n,
        cfg.sweep.monte_carlo.randomize,
        cfg.sweep.monte_carlo.seed,
    )
    o = mc.outputs
    print(f"    N={mc.n}, Δf_LC: {o['delta_f_LC_Hz'].mean():.1f} ± {o['delta_f_LC_Hz'].std():.1f} Hz, "
          f"Δf_555: {o['delta_f_555_Hz'].mean():.1f} ± {o['delta_f_555_Hz'].std():.1f} Hz, "
          f"ΔC: {o['delta_C_pF'].mean():.4f} ± {o['delta_C_pF'].std():.4f} pF, "
          f"SNR_LC {o['snr_f_LC'].mean():.1f}, SNR_555 {o['snr_f_555'].mean():.1f}")

    files: list[Path] = []
    p = out / "09_monte_carlo_df.png"
    plotting.plot_monte_carlo_histogram(
        mc, outputs=("delta_f_LC_Hz", "delta_f_555_Hz"),
        labels=("Δf LC tank (Hz)", "Δf 555 timer (Hz)"), bins=40,
        title="Predicted signal distribution under random conditions",
        subtitle=f"{mc.n} runs varying T, RH, PTFE porosity and particle size at the default operating point",
        save_path=p,
    )
    files.append(p)

    p = out / "10_monte_carlo_snr.png"
    plotting.plot_monte_carlo_histogram(
        mc, outputs=("snr_f_LC", "snr_f_555"),
        labels=("SNR, LC tank", "SNR, 555 timer"), bins=40,
        title="Predicted SNR distribution under random conditions",
        subtitle=f"{mc.n} runs varying T, RH, PTFE porosity and particle size",
        save_path=p,
    )
    files.append(p)

    csv_path = out / "09_monte_carlo.csv"
    csv_export.write_monte_carlo_csv(mc, csv_path)
    files.append(csv_path)
    return files


@register(
    "wet-vs-dry",
    "Loading sweeps (0-0.5 mg) with a dry electret and with a wet one (0.5 µm "
    "residual water film, 15% pore saturation), both measured against the DRY "
    "baseline so the water-induced baseline offset is visible next to the "
    "particle signal.",
)
def sim_wet_vs_dry(out: Path) -> list[Path]:
    cfg_dry = load_config("configs/sweep_1d_loading.yaml")
    cfg_dry.environment.wet_mode = False
    sweep_dry = run_sweep_1d(
        cfg_dry, "particles[0].loading.value_mg",
        SweepRange(start=0.0, stop=0.5, steps=11),
    )

    cfg_wet = load_config("configs/sweep_1d_loading.yaml")
    cfg_wet.environment.wet_mode = True
    cfg_wet.environment.water_film_um = 0.5
    cfg_wet.environment.water_saturation = 0.15
    cfg_wet.environment.drying_time_s = 0.0   # measure BEFORE the film evaporates
    sweep_wet = run_sweep_1d(
        cfg_wet, "particles[0].loading.value_mg",
        SweepRange(start=0.0, stop=0.5, steps=11),
    )
    od, ow = sweep_dry.outputs, sweep_wet.outputs
    print(f"    dry C0 = {od['C0_pF'][0]:.2f} pF, wet C0 = {ow['C0_pF'][0]:.2f} pF "
          f"(offset {(ow['C0_pF'][0]-od['C0_pF'][0]):+.4f} pF = "
          f"{(ow['f0_LC_Hz'][0]-od['f0_LC_Hz'][0]):+.0f} Hz on the LC tank); "
          f"dry particle signal at {sweep_dry.x[1]:.2f} mg = {od['delta_C_pF'][1]:.4f} pF = {od['delta_f_LC_Hz'][1]:.0f} Hz")

    files: list[Path] = []
    p = out / "11_wet_vs_dry.png"
    plotting.plot_readout_sweep(
        [series_from_sweep(sweep_dry, "Dry electret"),
         series_from_sweep(sweep_wet, "Wet electret (0.5 µm film, 15% pore saturation)",
                           reference=sweep_dry, marker="s")],
        x_label="Microplastic mass (mg)",
        show_noise_band=True,
        title="Dry vs wet electret",
        subtitle="Ideal capacitive predictions relative to the dry reference; matched-water particle shifts are separate CSV columns",
        save_path=p,
    )
    files.append(p)

    files.append(csv_export.write_sweep_1d_csv(
        sweep_dry, out / "11_wet_vs_dry_DRY.csv", variable_label="mass_mg"))
    files.append(csv_export.write_sweep_1d_csv(
        sweep_wet, out / "11_wet_vs_dry_WET.csv", variable_label="mass_mg"))
    return files


@register(
    "lod-waterfall",
    "Noise budget for the LOD at the default operating point: per-source σ "
    "(temperature drift, humidity drift, vibration, oscillator jitter) with the "
    "cumulative RSS, plus the frequency-domain σ_f and 3σ LOD for each oscillator.",
)
def sim_lod_waterfall(out: Path) -> list[Path]:
    cfg = load_config("configs/default.yaml")
    res = Simulator(cfg).run()
    print(f"    σ_C = {res.noise_sigma_fF:.2f} fF; σ_f LC = {res.sigma_f_LC_Hz:.2f} Hz, "
          f"555 = {res.sigma_f_555_Hz:.2f} Hz; 3σ LOD ≈ {res.lod_3sigma_mg_LC:.3f} mg (LC), "
          f"{res.lod_3sigma_mg_555:.3f} mg (555)")

    files: list[Path] = []
    p = out / "12_lod_waterfall.png"
    plotting.plot_lod_waterfall(
        res,
        title="LOD noise budget: where the floor comes from",
        subtitle="Per-source σ_f (Hz), both primary oscillators, sorted by dominance",
        save_path=p,
    )
    files.append(p)

    csv_path = out / "12_lod_waterfall.csv"
    import csv as _csv
    with open(csv_path, "w", newline="") as f:
        w = _csv.writer(f, lineterminator="\n")
        w.writerow(["source", "sigma_Hz_LC", "sigma_Hz_555", "sigma_fF"])
        sources = sorted(set(res.noise_breakdown_Hz_LC) | set(res.noise_breakdown_Hz_555)
                         | set(res.noise_breakdown), key=lambda k: (k == "total", k))
        for k in sources:
            w.writerow([k,
                       f"{res.noise_breakdown_Hz_LC.get(k, 0.0):.6g}",
                       f"{res.noise_breakdown_Hz_555.get(k, 0.0):.6g}",
                       f"{res.noise_breakdown.get(k, 0.0):.6g}"])
        w.writerow(["sigma_f_LC_drift_Hz", f"{res.sigma_f_LC_drift_Hz:.6g}", "", ""])
        w.writerow(["sigma_f_LC_jitter_Hz", f"{res.sigma_f_LC_jitter_Hz:.6g}", "", ""])
        w.writerow(["sigma_f_555_drift_Hz", "", f"{res.sigma_f_555_drift_Hz:.6g}", ""])
        w.writerow(["sigma_f_555_jitter_Hz", "", f"{res.sigma_f_555_jitter_Hz:.6g}", ""])
        w.writerow(["lod_3sigma_mg_LC", f"{res.lod_3sigma_mg_LC:.6g}", "", ""])
        w.writerow(["lod_3sigma_mg_555", "", f"{res.lod_3sigma_mg_555:.6g}", ""])
        w.writerow(["lod_3sigma_mg_C", "", "", f"{res.lod_3sigma_mg_C:.6g}"])
    files.append(csv_path)
    return files


@register(
    "drying-curve",
    "Time-series of oscillator frequency and water-film thickness during "
    "electret drying (0-600 s, 5 µm initial film). Shows how the baseline "
    "settles to its dry value.",
)
def sim_drying_curve(out: Path) -> list[Path]:
    cfg = load_config("configs/wet_seawater.yaml")
    cfg.environment.water_film_um = 5.0
    cfg.environment.water_saturation = 0.5
    sweep = run_sweep_1d(
        cfg, "environment.drying_time_s",
        SweepRange(start=0.0, stop=600.0, steps=25),
    )
    o = sweep.outputs
    print(f"    loaded C {o['C_loaded_pF'].max():.1f} -> {o['C_loaded_pF'].min():.1f} pF; "
          f"f_LC {o['f_loaded_LC_Hz'].min()/1e3:.1f} -> {o['f_loaded_LC_Hz'].max()/1e3:.1f} kHz "
          f"over {sweep.x.max()/60:.0f} min")

    files: list[Path] = []
    p = out / "13_drying_curve.png"
    plotting.plot_drying_curve(
        sweep,
        title="Wet-to-dry transition",
        subtitle="Ideal capacitive prediction during drying; saline leakage validity is reported in the CSV",
        save_path=p,
    )
    files.append(p)
    files.append(csv_export.write_sweep_1d_csv(
        sweep, out / "13_drying_curve.csv", variable_label="drying_time_s"))
    return files


@register(
    "mediterranean-mix",
    "Realistic Mediterranean surface-water sample: 54.5% PE, 16.5% PP, 9.7% PS, "
    "19.3% PET mixture at 0.05 mg total, on the default sensor. Dashboard + CSV.",
)
def sim_mediterranean(out: Path) -> list[Path]:
    cfg = load_config("configs/mediterranean_mix.yaml")
    res = Simulator(cfg).run()
    _print_operating_point(cfg, res)

    files: list[Path] = []
    p = out / "14_mediterranean_mix.png"
    plotting.plot_single_run_summary(
        res, save_path=p,
        title="Mediterranean realistic polymer mixture (0.05 mg)",
    )
    files.append(p)
    files.append(csv_export.write_single_run_csv(
        res, out / "14_mediterranean_mix.csv"))
    return files


@register(
    "electret-thickness",
    "Sensitivity sweep: oscillator Δf and ΔC vs electret thickness from 5 to "
    "200 µm at 0.1 mg. Shows the exponential field-attenuation trend that "
    "motivates the thin (10 µm) electret.",
)
def sim_electret_thickness(out: Path) -> list[Path]:
    cfg = load_config("configs/default.yaml")
    cfg.particles[0].loading.value_mg = 0.1
    sweep = run_sweep_1d(
        cfg, "electret.thickness_um",
        SweepRange(start=5.0, stop=200.0, steps=40),
    )
    o = sweep.outputs
    i10 = int(np.argmin(np.abs(sweep.x - 10.0)))
    print(f"    Δf_LC {o['delta_f_LC_Hz'][0]:.0f} Hz (5 µm) -> {o['delta_f_LC_Hz'][i10]:.0f} Hz (10 µm) "
          f"-> {o['delta_f_LC_Hz'][-1]:.0f} Hz (200 µm); ΔC {o['delta_C_pF'][0]:.4f} -> "
          f"{o['delta_C_pF'][i10]:.4f} -> {o['delta_C_pF'][-1]:.4f} pF")

    files: list[Path] = []
    p = out / "15_electret_thickness_sensitivity.png"
    plotting.plot_readout_sweep(
        [series_from_sweep(sweep, "0.1 mg of 20 µm PE")],
        x_label="Electret thickness (µm)",
        show_noise_band=True,
        title="Sensitivity vs electret thickness",
        subtitle=f"Thinner electret = larger signal; the project uses {load_config('configs/default.yaml').electret.thickness_um:.0f} µm PTFE",
        save_path=p,
    )
    files.append(p)
    files.append(csv_export.write_sweep_1d_csv(
        sweep, out / "15_electret_thickness.csv", variable_label="electret_thickness_um"))
    return files


@register(
    "particle-size",
    "Sensitivity sweep: oscillator Δf and ΔC vs mean particle diameter from 5 "
    "to 300 µm at fixed mass (0.05 mg). Smaller particles give more coverage and "
    "a bigger signal; coverage is drawn on its own (unitless) axis.",
)
def sim_particle_size(out: Path) -> list[Path]:
    cfg = load_config("configs/default.yaml")
    cfg.particles[0].loading.value_mg = 0.05
    # Do not let the default distribution's 100 um clip distort the sweep
    cfg.particles[0].size_distribution.max_um = 1000.0
    cfg.particles[0].size_distribution.min_um = 1.0
    sweep = run_sweep_1d(
        cfg, "particles[0].size_distribution.mean_diameter_um",
        SweepRange(start=5.0, stop=300.0, steps=25),
    )
    o = sweep.outputs
    print(f"    Δf_LC {o['delta_f_LC_Hz'][0]:.0f} Hz (5 µm) -> {o['delta_f_LC_Hz'][-1]:.0f} Hz (300 µm); "
          f"coverage {o['areal_coverage'][0]*100:.1f}% -> {o['areal_coverage'][-1]*100:.2f}%")

    files: list[Path] = []
    p = out / "16_particle_size_sensitivity.png"
    plotting.plot_readout_sweep(
        [series_from_sweep(sweep, "0.05 mg PE")],
        x_label="Mean particle diameter (µm)",
        show_noise_band=True,
        secondary=dict(x=sweep.x, y=o["areal_coverage"] * 100.0, label="Areal coverage (%)"),
        title="Effect of particle size on signal",
        subtitle="Smaller particles -> more particles -> more coverage at fixed mass",
        save_path=p,
    )
    files.append(p)
    files.append(csv_export.write_sweep_1d_csv(
        sweep, out / "16_particle_size.csv", variable_label="mean_diameter_um"))
    return files


# Runner
def list_simulations() -> None:
    """Print the simulation registry to stdout."""
    print()
    print(f"{'NAME':<22}  DESCRIPTION")
    print("-" * 92)
    for sim in SIMULATIONS:
        desc = sim.description.replace("\n", " ")
        words = desc.split()
        line = ""
        first = True
        for w in words:
            if len(line) + len(w) + 1 > 68:
                if first:
                    print(f"{sim.name:<22}  {line}")
                    first = False
                else:
                    print(f"{'':<22}  {line}")
                line = w
            else:
                line += " " + w if line else w
        if line:
            if first:
                print(f"{sim.name:<22}  {line}")
            else:
                print(f"{'':<22}  {line}")
        print()


def run_named(name: str, out_dir: Path) -> None:
    """Run one simulation by name."""
    sim = next((s for s in SIMULATIONS if s.name == name), None)
    if sim is None:
        print(f"ERROR: unknown simulation '{name}'")
        print(f"Available: {', '.join(s.name for s in SIMULATIONS)}")
        sys.exit(2)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[--- {sim.name} ---]")
    files = sim.run(out_dir)
    from zaptrap.provenance import record_outputs
    record_outputs(Path(__file__).resolve().parent.parent, out_dir, files)
    elapsed = time.time() - t0
    print(f"[done] {sim.name} ({elapsed:.1f}s, {len(files)} files)")
    for f in files:
        print(f"  {f}")


def run_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plotting.use_zaptrap_style()
    t0 = time.time()
    total_files = 0
    for sim in SIMULATIONS:
        print(f"\n[--- {sim.name} ---]")
        files = sim.run(out_dir)
        from zaptrap.provenance import record_outputs
        record_outputs(Path(__file__).resolve().parent.parent, out_dir, files)
        total_files += len(files)
    elapsed = time.time() - t0
    print(f"\n[done] all simulations: {elapsed:.1f}s, {total_files} files in {out_dir.resolve()}")


def main() -> int:
    p = argparse.ArgumentParser(description="ZapTrap simulation runner")
    p.add_argument("--list", action="store_true", help="list available simulations")
    p.add_argument("--run", type=str, default=None, help="run one simulation by name")
    p.add_argument("--output", type=str, default="output", help="output directory")
    args = p.parse_args()

    out = Path(args.output)
    plotting.use_zaptrap_style()

    if args.list:
        list_simulations()
        return 0
    elif args.run:
        run_named(args.run, out)
    else:
        run_all(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
