"""Regression checks for the numerical and provenance audit corrections."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

from zaptrap import Config, Simulator, load_config
from zaptrap.constants import eps_air, eps_water, T_REF
from zaptrap.physics.particles import compute_loading_geometry
from zaptrap.physics.multilayer import StackLayer, effective_eps_above
from zaptrap.physics.ide_geometry import igreja_dias_capacitance_per_length
from zaptrap.provenance import record_outputs, verify_output
from zaptrap.sweep import run_sweep_1d


def test_python_defaults_match_yaml_operating_point():
    python = Config()
    yaml = load_config("configs/default.yaml")
    for name in ("sensor", "electret", "particles", "environment", "readout", "noise"):
        assert asdict(python)[name] == asdict(yaml)[name], name
    a, b = Simulator(python).run(), Simulator(yaml).run()
    assert a.C0_F == b.C0_F
    assert a.delta_f_LC_Hz == b.delta_f_LC_Hz
    assert a.delta_f_555_Hz == b.delta_f_555_Hz


@pytest.mark.parametrize("shape", ["sphere", "fragment", "fiber"])
@pytest.mark.parametrize("mass", [0, 0.01, 0.1, 2, 10])
def test_particle_slab_conserves_mass(shape, mass):
    cfg = Config()
    p = cfg.particles[0]
    p.shape = shape
    p.loading.value_mg = mass
    g = compute_loading_geometry([p.resolve()], 1e-4)
    modeled_volume = 1e-4 * g["layer_thickness_m"] * g["solid_vol_frac_in_layer"]
    assert modeled_volume == pytest.approx(mass * 1e-6 / 950, rel=1e-12, abs=1e-24)
    assert 0 <= g["solid_vol_frac_in_layer"] <= p.packing_fraction + 1e-12


def test_slab_is_continuous_at_packing_transition():
    cfg = Config()
    p = cfg.particles[0]
    p.size_distribution.type = "monodisperse"
    # 20 um * 1 cm² * 0.55 * 950 kg/m³ = transition mass.
    transition = 20e-6 * 1e-4 * 0.55 * 950 * 1e6
    results = []
    for mass in (transition * (1 - 1e-6), transition, transition * (1 + 1e-6)):
        c = deepcopy(cfg)
        c.particles[0].loading.value_mg = mass
        results.append(Simulator(c).run(compute_lod=False).delta_C_F)
    assert results[0] < results[1] < results[2]
    assert np.ptp(results) / results[1] < 1e-5


def test_energy_length_and_layer_integrals():
    cfg = Config()
    length = cfg.sensor.penetration_depth_mm * 1e-3
    assert length == pytest.approx(80e-6 / (2 * np.pi))
    layers = [StackLayer("near", length, 2), StackLayer("far", 20 * length, 1)]
    eps, contributions = effective_eps_above(layers, length)
    assert contributions["near"] == pytest.approx(2 * (1 - np.exp(-1)), rel=1e-8)
    assert sum(contributions.values()) == pytest.approx(eps)


def test_water_fit_matches_original_paper():
    assert eps_water(0) == 87.740
    assert eps_water(25) == pytest.approx(78.30334375)
    assert eps_air(22, 45) == pytest.approx(1.00059)
    assert eps_air(22, 45, 202.6) - 1 == pytest.approx(2 * (eps_air(22, 45) - 1))


def test_two_finger_limit_and_independent_cell_edges():
    # ke=2*sqrt(.5)/1.5, reference K ratio independently evaluated.
    from scipy.special import ellipk
    from zaptrap.constants import EPS_0
    ke2 = 8 / 9
    ce = EPS_0 * 3.5 * ellipk(ke2) / ellipk(1 - ke2)
    assert igreja_dias_capacitance_per_length(.5, 1, 2.5, 1) == pytest.approx(ce / 2)
    cfg = Config()
    a = Simulator(cfg).run(compute_lod=False)
    cfg.sensor.n_cells = 1
    cfg.particles[0].loading.value_mg /= 4
    b = Simulator(cfg).run(compute_lod=False)
    assert a.C0_F == pytest.approx(4 * b.C0_F, rel=1e-12)


def test_lod_independent_of_operating_mass_and_plot_sampling():
    c = load_config("configs/sweep_1d_loading.yaml")
    c.sweep.range.steps = 3
    sweep = run_sweep_1d(c, c.sweep.variable, c.sweep.range)
    for kind in ("LC", "555"):
        lods = sweep.outputs[f"lod_3sigma_mg_{kind}"]
        assert np.ptp(lods) < 1e-10
        c.particles[0].loading.value_mg = lods[0]
        r = Simulator(c).run(compute_lod=False)
        assert abs(getattr(r, f"particle_delta_f_{kind}_Hz")) == pytest.approx(3 * getattr(r, f"sigma_f_{kind}_Hz"), rel=1e-8)


def test_wet_blank_removes_water_signal_and_saline_readout_is_invalid():
    c = load_config("configs/wet_seawater.yaml")
    c.particles[0].loading.value_mg = 0
    r = Simulator(c).run()
    assert r.delta_f_LC_Hz != 0
    assert r.particle_delta_C_F == pytest.approx(0, abs=1e-24)
    assert r.particle_delta_f_LC_Hz == pytest.approx(0)
    assert not r.readout_valid_LC and not r.readout_valid_555
    assert np.isnan(r.snr_f_LC) and np.isnan(r.snr_f_555)
    assert np.isnan(r.lod_3sigma_mg_LC) and np.isnan(r.lod_3sigma_mg_555)
    # Salinity is used when no explicit residual salt mass is supplied.
    c.environment.residual_salt_mg_per_cm2 = 0
    r = Simulator(c).run(compute_lod=False)
    assert r.salt_conductance_S > 0


def test_partial_deposit_layer_diagnostics_sum_to_sensor_epsilon():
    c = Config()
    c.particles[0].loading.deposit_area_mm2 = 25
    r = Simulator(c).run(compute_lod=False)
    assert sum(r.layer_contributions.values()) == pytest.approx(r.eps_above_loaded)


def test_mixture_mass_matches_declared_total():
    c = load_config("configs/mediterranean_mix.yaml")
    assert sum(p.loading.value_mg for p in c.particles) == pytest.approx(.05)
    for p in c.particles:
        assert p.loading.value_mg / .05 == pytest.approx(p.fraction_of_total)


def test_stale_csv_is_rejected(tmp_path):
    sim_dir = Path.cwd()
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("x,y\n0,1\n")
    record_outputs(sim_dir, tmp_path, [csv_path])
    verify_output(sim_dir, csv_path)
    csv_path.write_text("x,y\n0,2\n")
    with pytest.raises(ValueError, match="Stale"):
        verify_output(sim_dir, csv_path)


def test_graph_formatting_does_not_invalidate_numeric_data(tmp_path):
    from zaptrap.provenance import source_digest
    for directory in ("zaptrap", "configs", "examples"):
        (tmp_path / directory).mkdir()
    model = tmp_path / "zaptrap/simulator.py"
    model.write_text("model version 1")
    (tmp_path / "examples/run_all_demos.py").write_text("export version 1")
    plotting = tmp_path / "zaptrap/plotting.py"
    plotting.write_text("style version 1")
    before = source_digest(tmp_path)
    plotting.write_text("style version 2")
    assert source_digest(tmp_path) == before
    model.write_text("model version 2")
    assert source_digest(tmp_path) != before


def test_monte_carlo_cli_saves_samples_and_results(tmp_path, monkeypatch):
    import sys
    import yaml
    from zaptrap.cli import main
    config = tmp_path / "mc.yaml"
    config.write_text(yaml.safe_dump({
        "extends": str(Path("configs/monte_carlo_lod.yaml").resolve()),
        "sweep": {"monte_carlo": {"n": 3}},
    }))
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["zaptrap", "run", str(config), "-o", str(output)])
    assert main() == 0
    data = json.loads((output / "results.json").read_text())
    assert data["n"] == 3
    assert len(data["delta_f_LC_Hz"]) == 3
    assert len(data["samples"]["environment.temperature_C"]) == 3


@pytest.mark.parametrize("path,value", [("finger_length_mm", 0), ("finger_gap_mm", -1), ("geometry_scale", float("nan"))])
def test_invalid_sensor_values_are_rejected(path, value):
    c = Config()
    setattr(c.sensor, path, value)
    with pytest.raises(ValueError):
        Simulator(c).run()


def test_substrate_thickness_and_ground_boundary_affect_capacitance():
    c = Config()
    thick = Simulator(deepcopy(c)).run(compute_lod=False)
    c.sensor.substrate_thickness_mm = .005
    air_backed = Simulator(deepcopy(c)).run(compute_lod=False)
    c.sensor.ground_plane = True
    grounded = Simulator(c).run(compute_lod=False)
    assert air_backed.C0_F < thick.C0_F < grounded.C0_F


def test_unavailable_results_are_valid_json_null():
    from zaptrap.cli import _json_safe
    data = _json_safe({"invalid": float("nan"), "infinite": [float("inf")], "signal": 2.5})
    assert json.loads(json.dumps(data, allow_nan=False)) == {"invalid": None, "infinite": [None], "signal": 2.5}


def test_calibration_plot_uses_model_root_without_plot_grid_rounding():
    from zaptrap.plotting import plot_calibration_curve, plt
    c = load_config("configs/sweep_1d_loading.yaml")
    c.sweep.range.steps = 3
    s = run_sweep_1d(c, c.sweep.variable, c.sweep.range)
    fig = plot_calibration_curve(s)
    for axis,kind in zip(fig.axes, ("LC", "555")):
        line = next(line for line in axis.lines if line.get_label().startswith("3σ LOD"))
        assert line.get_xdata()[0] == s.outputs[f"lod_3sigma_mg_{kind}"][-1]
    plt.close(fig)
