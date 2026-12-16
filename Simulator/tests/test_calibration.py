"""Smoke tests pinning the simulator's calibration and key invariants."""

from copy import deepcopy
import pathlib

import numpy as np
import pytest

from zaptrap import Config, Simulator, load_config
from zaptrap.config import (
    SensorConfig, as_built_sensor, as_built_electret, BENCH_ANCHOR_C0_pF,
)
from zaptrap.physics.ide_geometry import baseline_capacitance
from zaptrap.physics.wet import water_film_thickness_at_time


CONFIG_DIR = pathlib.Path("configs")
ALL_CONFIGS = sorted(CONFIG_DIR.glob("*.yaml"))


# Bench anchor (as-built board, 200 um PP electret)
def test_bench_anchor():
    """The as-built prototype PCB should reproduce the 108.85 pF bench C0 within 0.1%."""
    cfg = load_config("configs/default.yaml")
    cfg.sensor = as_built_sensor()          # carries its own empirical geometry_scale
    cfg.electret = as_built_electret()
    cfg.particles[0].loading.value_mg = 0.0
    res = Simulator(cfg).run()
    assert abs(res.C0_F * 1e12 - BENCH_ANCHOR_C0_pF) < 0.1, \
        f"C0 = {res.C0_F*1e12:.3f} pF, expected ~{BENCH_ANCHOR_C0_pF} pF"
    assert res.n_pairs_effective == 50
    # The chip itself is unscaled: thin-film gold is the Igreja-Dias ideal.
    assert load_config("configs/default.yaml").sensor.geometry_scale == 1.0
    assert cfg.sensor.geometry_scale == pytest.approx(1.1151870252014833)


def test_anchor_warning_only_on_as_built_geometry():
    """The bench-anchor warning shouldn't fire for the default DropSens chip."""
    res = Simulator(load_config("configs/default.yaml")).run()
    assert not any("bench anchor" in w for w in res.warnings), res.warnings


# Project decisions: PTFE 10 um everywhere, one shared IDE chip, LC primary
def test_all_configs_load():
    """Every shipped config must load and validate."""
    assert ALL_CONFIGS, "no configs found"
    for path in ALL_CONFIGS:
        cfg = load_config(path)
        cfg.validate()


def test_all_configs_share_default_sensor_and_electret():
    """Every config shares default.yaml's IDE and electret (the 2D sweep may link w = g)."""
    base = load_config("configs/default.yaml")
    assert base.electret.material == "PTFE"
    assert base.electret.thickness_um == 10.0
    for path in ALL_CONFIGS:
        cfg = load_config(path)
        assert cfg.electret.material == "PTFE", path
        assert cfg.electret.thickness_um == 10.0, path
        for f in ("finger_width_mm", "finger_gap_mm", "finger_length_mm",
                  "cell_width_mm", "n_cells", "fixed_footprint", "substrate",
                  "geometry_scale"):
            assert getattr(cfg.sensor, f) == getattr(base.sensor, f), (path, f)
        assert cfg.readout.mode in ("lc_tank", "timer_555"), path


def test_extends_overrides_only_named_keys(tmp_path):
    """Child configs override only what they name, and never inherit `name`."""
    child = tmp_path / "child.yaml"
    parent = tmp_path / "default.yaml"
    parent.write_text(pathlib.Path("configs/default.yaml").read_text())
    child.write_text("extends: default.yaml\nname: child\nelectret:\n  age_days: 99\n")
    cfg = load_config(child)
    base = load_config("configs/default.yaml")
    assert cfg.name == "child"
    assert cfg.electret.age_days == 99
    assert cfg.electret.material == base.electret.material
    assert cfg.electret.thickness_um == base.electret.thickness_um
    assert cfg.sensor.finger_gap_mm == base.sensor.finger_gap_mm


DROPSENS_4XIDEAU_LINE_GAP_UM = (20, 30, 40, 50, 60, 70)


def test_default_is_the_dropsens_multi_ide_chip():
    """default.yaml should match the real 4XIDEAU part (4 cells, line = gap, no ground)."""
    s = load_config("configs/default.yaml").sensor
    assert s.n_cells == 4
    assert s.substrate == "White Plastic"
    assert s.ground_plane is False
    assert s.finger_width_mm == s.finger_gap_mm
    assert round(s.finger_gap_mm * 1000) in DROPSENS_4XIDEAU_LINE_GAP_UM
    assert s.fixed_footprint
    assert s.n_pairs_per_cell == int(s.cell_width_mm / (2.0 * s.pitch_mm))
    assert abs(s.effective_n_pairs - 4 * s.n_pairs_per_cell) < 1e-9
    assert abs(s.active_area_mm2 - 4 * s.cell_area_mm2) < 1e-9


def test_configured_variant_and_predicted_optimum_are_distinct():
    """An input hardware choice must not be silently replaced by a model optimum."""
    base = load_config("configs/default.yaml")
    sweep_cfg = load_config("configs/sweep_2d_geometry.yaml")
    gaps = np.linspace(sweep_cfg.sweep.range.start, sweep_cfg.sweep.range.stop,
                       sweep_cfg.sweep.range.steps)
    snr = {}
    for g in gaps:
        c = deepcopy(sweep_cfg)
        c.sensor.finger_gap_mm = float(g)
        c.electret.thickness_um = base.electret.thickness_um
        snr[round(float(g) * 1000)] = Simulator(c).run().snr_f_LC
    best = max(snr.values())
    g_def = round(base.sensor.finger_gap_mm * 1000)
    # The hardware is an input -- physics fixes may move the optimum, but not swap the part.
    assert g_def == 40
    assert 0 < snr[g_def] <= best
    best_variant = max(DROPSENS_4XIDEAU_LINE_GAP_UM, key=lambda v: snr[v])
    assert snr[best_variant] == max(snr[v] for v in DROPSENS_4XIDEAU_LINE_GAP_UM)


# Physics invariants
def test_monotonic_with_loading():
    """dC (and |df|) must increase monotonically with particle mass."""
    cfg = load_config("configs/default.yaml")
    masses = [0.0, 0.025, 0.05, 0.1, 0.25]
    dC, df = [], []
    for m in masses:
        cfg.particles[0].loading.value_mg = m
        res = Simulator(cfg).run()
        dC.append(res.delta_C_F)
        df.append(abs(res.delta_f_LC_Hz))
    for i in range(1, len(masses)):
        assert dC[i] > dC[i-1], f"Non-monotonic dC at {masses[i]} mg"
        assert df[i] > df[i-1], f"Non-monotonic df at {masses[i]} mg"


def test_zero_loading_zero_signal():
    """With no particles, dC and df must be 0."""
    cfg = load_config("configs/default.yaml")
    cfg.particles[0].loading.value_mg = 0.0
    res = Simulator(cfg).run()
    assert abs(res.delta_C_F * 1e15) < 1e-9
    assert abs(res.delta_f_LC_Hz) < 1e-9
    assert abs(res.delta_f_555_Hz) < 1e-9


def test_thinner_electret_bigger_signal():
    """Thinner electret -> larger dC at fixed loading."""
    cfg = load_config("configs/default.yaml")
    cfg.particles[0].loading.value_mg = 0.1
    cfg.electret.thickness_um = 100.0
    res100 = Simulator(cfg).run()
    cfg.electret.thickness_um = 10.0
    res10 = Simulator(cfg).run()
    assert res10.delta_C_F > res100.delta_C_F


def test_active_area_matches_hardware_spec():
    """A finger pair spans two pitches; check active area for both the PCB and the DropSens chip."""
    s = as_built_sensor()
    area_cm2 = s.active_area_mm2 / 100.0
    assert 15.0 < area_cm2 < 15.5, f"active area {area_cm2:.1f} cm^2, expected ~15.2"
    d = load_config("configs/default.yaml").sensor
    assert abs(d.active_area_mm2 - 100.0) < 1e-6, d.active_area_mm2
    assert abs(d.cell_area_mm2 - 25.0) < 1e-6


def test_fixed_footprint_derives_pair_count():
    """Pair counts: 50 on the 40 mm prototype, 31 per cell (124 total) on the DropSens chip."""
    assert abs(as_built_sensor().effective_n_pairs - 50.0) < 1e-9
    d = load_config("configs/default.yaml").sensor
    assert d.n_pairs_per_cell == 31
    assert d.effective_n_pairs == 124


def test_cells_add_in_parallel():
    """More parallel cells scale C0 and dC together, so dC/C0 and SNR stay put."""
    cfg = load_config("configs/default.yaml")
    one = deepcopy(cfg); one.sensor.n_cells = 1
    one.particles[0].loading.value_mg = cfg.particles[0].loading.value_mg / 4
    r1 = Simulator(one).run()
    r4 = Simulator(deepcopy(cfg)).run()
    assert abs(r4.C0_F / r1.C0_F - 4.0) < 1e-6
    assert abs(r4.active_area_mm2 / r1.active_area_mm2 - 4.0) < 1e-9
    assert abs(r4.delta_C_F / r1.delta_C_F - 4.0) < 1e-3
    assert abs(r4.delta_C_F / r4.C0_F - r1.delta_C_F / r1.C0_F) < 1e-9


def test_optimal_gap_tracks_electret_thickness():
    """The best finger gap should move to coarser pitch as the electret gets thicker."""
    def best_gap(t_um):
        cfg = load_config("configs/sweep_2d_geometry.yaml")
        cfg.electret.thickness_um = t_um
        best = (-1.0, None)
        for gap_um in np.arange(10.0, 310.0, 10.0):
            c = deepcopy(cfg)
            c.sensor.finger_gap_mm = gap_um / 1000.0
            v = Simulator(c).run().snr_f_LC
            if v > best[0]:
                best = (v, gap_um)
        return best[1]

    g10 = best_gap(10.0)
    g60 = best_gap(60.0)
    assert 10.0 < g10 < 300.0 and 10.0 < g60 < 300.0
    assert g60 > g10, f"optimum did not move: {g10} vs {g60} um"


# Readouts and noise
def test_frequency_snr_includes_capacitance_drift():
    """Oscillator noise has to include drift through df/dC, not just jitter."""
    cfg = load_config("configs/default.yaml")
    res = Simulator(cfg).run()
    assert res.sigma_f_LC_drift_Hz > 5 * res.sigma_f_LC_jitter_Hz
    assert abs(res.sigma_f_LC_Hz - np.hypot(res.sigma_f_LC_drift_Hz,
                                            res.sigma_f_LC_jitter_Hz)) < 1e-9
    cfg.noise.humidity_drift_ppm_per_pctRH = 0.0
    cfg.noise.temperature_drift_ppm_per_C = 0.0
    quiet = Simulator(cfg).run()
    assert quiet.snr_f_LC > 5 * res.snr_f_LC


def test_capacitance_and_frequency_snr_agree_for_selected_oscillator():
    """Capacitance-domain and frequency-domain SNR should roughly agree."""
    for mode, attr in (("lc_tank", "snr_f_LC"), ("timer_555", "snr_f_555")):
        cfg = load_config("configs/default.yaml")
        cfg.readout.mode = mode
        res = Simulator(cfg).run()
        assert abs(res.snr - getattr(res, attr)) / res.snr < 0.02, (mode, res.snr, getattr(res, attr))


def test_hz_noise_breakdown_matches_sigma_f():
    """The per-source Hz breakdown must RSS back to sigma_f for both oscillators."""
    res = Simulator(load_config("configs/default.yaml")).run()
    lc_total = float(np.sqrt(sum(
        v**2 for k, v in res.noise_breakdown_Hz_LC.items() if k != "total")))
    v555_total = float(np.sqrt(sum(
        v**2 for k, v in res.noise_breakdown_Hz_555.items() if k != "total")))
    assert abs(lc_total - res.sigma_f_LC_Hz) < 1e-6
    assert abs(v555_total - res.sigma_f_555_Hz) < 1e-6
    assert res.noise_breakdown_Hz_LC["total"] == res.sigma_f_LC_Hz
    assert res.noise_breakdown_Hz_555["total"] == res.sigma_f_555_Hz


def test_lc_has_lower_noise_than_555():
    """Lower jitter and half the fractional sensitivity: LC SNR > 555 SNR."""
    res = Simulator(load_config("configs/default.yaml")).run()
    assert res.snr_f_LC > res.snr_f_555 > 3.0


def test_lod_consistent_with_sensitivity():
    """LOD is the 3-sigma crossing of the nonlinear forward model."""
    cfg = load_config("configs/default.yaml")
    res = Simulator(cfg).run()
    cfg.particles[0].loading.value_mg = res.lod_3sigma_mg_LC
    at_lod = Simulator(cfg).run(compute_lod=False)
    assert abs(at_lod.particle_delta_f_LC_Hz) == pytest.approx(3 * at_lod.sigma_f_LC_Hz, rel=1e-8)
    assert 0.0 < res.lod_3sigma_mg_LC < 1.0


def test_humidity_noise_scales_with_C0():
    """Humidity drift is relative to C0, so a bigger sensor drifts more in fF."""
    cfg = load_config("configs/default.yaml")
    small = Simulator(deepcopy(cfg)).run()
    cfg.sensor.cell_width_mm *= 2.0      # doubles N per cell on the fixed footprint
    big = Simulator(deepcopy(cfg)).run()
    assert big.noise_breakdown["humidity"] > 1.5 * small.noise_breakdown["humidity"]


def test_fdc_reference_flag_without_warning():
    """FDC1004 range flags are right for both chips; only warn when it's selected."""
    cfg = load_config("configs/default.yaml")
    res = Simulator(cfg).run()
    assert res.fdc_in_range == 1.0
    assert not any("FDC1004" in w for w in res.warnings)
    cfg.sensor = as_built_sensor()
    cfg.electret = as_built_electret()
    res1 = Simulator(cfg).run()
    assert res1.fdc_in_range == 0.0
    assert not any("FDC1004" in w for w in res1.warnings)
    cfg.readout.mode = "fdc1004"
    res2 = Simulator(cfg).run()
    assert any("FDC1004" in w for w in res2.warnings)


def test_units_in_csv_row():
    """CSV rows carry C0 and direct dC in pF (never fF), and agree with the farads."""
    from zaptrap.csv_export import _flatten_result
    res = Simulator(load_config("configs/default.yaml")).run()
    row = _flatten_result(res)
    assert abs(row["C0_pF"] - res.C0_F * 1e12) < 1e-9
    assert abs(row["delta_C_pF"] - res.delta_C_F * 1e12) < 1e-9
    assert "C0_fF" not in row and "C0_pF" in row
    assert "delta_C_fF" not in row and "delta_C_pF" in row


def test_dry_electret_takes_up_negligible_water():
    """PTFE barely absorbs water, so dry electret eps should stay within 0.1% at 45 %RH."""
    from zaptrap.physics.effective_medium import porous_electret_eps
    res = Simulator(load_config("configs/default.yaml")).run()
    dry = porous_electret_eps(2.1, 0.40, eps_pore_fluid=1.0006)
    assert abs(res.eps_electret_eff - dry) / dry < 1e-3, (res.eps_electret_eff, dry)


def test_wet_pores_dry_out_with_the_film():
    """Wet pores dry with the film, so a long drying time brings C0 back to dry."""
    from zaptrap.physics.wet import water_saturation_at_time
    assert water_saturation_at_time(0.5, 0.0) == 0.5
    assert water_saturation_at_time(0.5, 600.0) < 0.5
    cfg = load_config("configs/wet_seawater.yaml")
    cfg.environment.drying_time_s = 0.0
    wet0 = Simulator(deepcopy(cfg)).run()
    cfg.environment.drying_time_s = 1e6
    dried = Simulator(deepcopy(cfg)).run()
    dry = Simulator(load_config("configs/default.yaml")).run()
    assert wet0.C0_F > dried.C0_F
    assert abs(dried.C0_F - dry.C0_F) / dry.C0_F < 0.01


def test_salt_conductance_uses_gap_edge_length():
    """G = sigma * t_film * L_edge / g; 1 S/m, 1 um, 1 m, 40 um gives 0.025 S."""
    from zaptrap.physics.wet import conductance_from_salt_film
    # Pick salt so the 1 um film is 1/12 M NaCl, i.e. sigma = 1 S/m.
    G = conductance_from_salt_film(58.44 / 12 * 1e-4, 1.0, 1.0, 40e-6,
                                   gap_edge_length_m=1.0)
    assert abs(G - 0.025) / 0.025 < 1e-6, G


def test_drying_film_starts_at_initial_thickness():
    """At t = 0 nothing has evaporated: the film must equal its initial value."""
    assert water_film_thickness_at_time(5.0, 0.0) == 5.0
    assert water_film_thickness_at_time(5.0, 600.0) < 5.0
    assert water_film_thickness_at_time(0.0, 0.0) == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
