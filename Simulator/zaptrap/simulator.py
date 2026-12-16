"""Forward simulator: charge decay, drying, mixing, layer stack, capacitance, readout, noise."""

from __future__ import annotations
from dataclasses import dataclass, field, asdict, replace
from typing import Any
import numpy as np

from .config import Config, sensor_matches_as_built, BENCH_ANCHOR_C0_pF
from .constants import (
    EPS_0, SUBSTRATES, ELECTRETS, POLYMERS,
    eps_water, eps_air, water_conductivity,
)
from .physics.ide_geometry import baseline_capacitance
from .physics.effective_medium import (
    porous_electret_eps, particle_layer_eps,
)
from .physics.multilayer import StackLayer, effective_eps_above, stack_loss_tangent
from .physics.particles import compute_loading_geometry
from .physics.wet import (
    electret_charge_at_age, water_film_thickness_at_time,
    water_saturation_at_time, conductance_from_salt_film,
)
from .readout import timer_555, lc_tank, fdc1004
from .noise import measurement_sigma_fF, common_sigma_fF, frequency_snr


@dataclass
class SimulationResult:
    # Capacitances
    C0_F: float = 0.0                # baseline (clean electret on IDE)
    C_loaded_F: float = 0.0          # with particles + wet effects
    delta_C_F: float = 0.0
    # Frequencies (each readout mode computed)
    f0_555_Hz: float = 0.0
    f_loaded_555_Hz: float = 0.0
    delta_f_555_Hz: float = 0.0
    f0_LC_Hz: float = 0.0
    f_loaded_LC_Hz: float = 0.0
    delta_f_LC_Hz: float = 0.0
    blank_C_F: float = 0.0
    particle_delta_C_F: float = 0.0
    particle_delta_f_LC_Hz: float = 0.0
    particle_delta_f_555_Hz: float = 0.0
    readout_valid_LC: float = 1.0
    readout_valid_555: float = 1.0
    loaded_Q_LC: float = 0.0
    # FDC reading
    fdc_reading_fF: float = 0.0
    fdc_delta_fF: float = 0.0
    fdc_in_range: float = 1.0        # 1 if C0 and C_loaded fit in the FDC1004 window
    # Quality metrics
    snr: float = 0.0                 # capacitance-domain SNR (ΔC / σ_C)
    noise_sigma_fF: float = 0.0
    noise_breakdown: dict[str, float] = field(default_factory=dict)
    # Same noise budget in Hz for each oscillator; RSS of these equals sigma_f.
    noise_breakdown_Hz_LC: dict[str, float] = field(default_factory=dict)
    noise_breakdown_Hz_555: dict[str, float] = field(default_factory=dict)
    # Frequency noise and SNR for the two oscillator readouts.
    snr_f_555: float = 0.0
    snr_f_LC: float = 0.0
    sigma_f_555_Hz: float = 0.0
    sigma_f_LC_Hz: float = 0.0
    sigma_f_555_drift_Hz: float = 0.0
    sigma_f_555_jitter_Hz: float = 0.0
    sigma_f_LC_drift_Hz: float = 0.0
    sigma_f_LC_jitter_Hz: float = 0.0
    # Common (readout-independent) capacitance drift, fF
    sigma_C_common_fF: float = 0.0
    # Diagnostics
    eps_above_baseline: float = 1.0
    eps_above_loaded: float = 1.0
    eps_electret_eff: float = 1.0
    eps_particle_layer: float = 1.0
    h_pen_mm: float = 0.0
    # Derived pair counts (total and per cell), since fixed-footprint mode computes them.
    n_pairs_effective: float = 0.0
    n_pairs_per_cell: float = 0.0
    n_cells: float = 1.0
    finger_pitch_um: float = 0.0
    active_area_mm2: float = 0.0
    cell_area_mm2: float = 0.0
    particle_layer_thickness_um: float = 0.0
    areal_coverage: float = 0.0
    total_particle_count: float = 0.0
    total_particle_mass_mg: float = 0.0
    water_film_um: float = 0.0
    salt_conductance_S: float = 0.0
    sigma_s_aged_uC_per_m2: float = 0.0
    layer_contributions: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    # Sensitivities per mg and 3-sigma LODs from the forward model.
    sensitivity_fF_per_mg: float = 0.0
    sensitivity_Hz_per_mg_555: float = 0.0
    sensitivity_Hz_per_mg_LC: float = 0.0
    lod_3sigma_mg_C: float = float("nan")
    lod_3sigma_mg_555: float = float("nan")
    lod_3sigma_mg_LC: float = float("nan")


class Simulator:
    """Forward simulator: Config -> SimulationResult."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._rng = np.random.default_rng(cfg.sweep.monte_carlo.seed)

    # ------------------------------------------------------------------
    def run(self, *, compute_lod: bool = True) -> SimulationResult:
        cfg = self.cfg
        res = SimulationResult()

        # ---- Resolve linked geometry first; pitch, area and h_pen depend on it ----
        if cfg.sensor.link_width_to_gap:
            cfg.sensor.finger_width_mm = cfg.sensor.finger_gap_mm
        cfg.validate()

        # ---- Environment ----
        T = cfg.environment.temperature_C
        RH = cfg.environment.relative_humidity_pct
        P = cfg.environment.pressure_kPa
        eps_a = eps_air(T, RH, P)
        eps_w = eps_water(T)

        # ---- Sensor geometry ----
        sensor = cfg.sensor
        h_pen_m = sensor.penetration_depth_mm * 1e-3
        res.h_pen_mm = sensor.penetration_depth_mm
        res.n_pairs_effective = sensor.effective_n_pairs
        res.n_pairs_per_cell = sensor.n_pairs_per_cell
        res.n_cells = float(sensor.n_cells)
        res.finger_pitch_um = sensor.pitch_mm * 1000.0
        res.active_area_mm2 = sensor.active_area_mm2
        res.cell_area_mm2 = sensor.cell_area_mm2
        active_area_m2 = sensor.active_area_mm2 * 1e-6

        # ---- Electret ----
        e_res = cfg.electret.resolve()
        # Charge decay (affects capture, not C directly, but reported)
        sigma_s_aged = electret_charge_at_age(
            e_res["sigma_s_uC_per_m2"],
            e_res["age_days"],
            e_res["tau_q_days"],
            beta=e_res["beta_stretched"],
            rh_pct=RH,
        )
        res.sigma_s_aged_uC_per_m2 = float(sigma_s_aged)

        # Wet mode: pores start at water_saturation and dry along with the surface film.
        if cfg.environment.wet_mode:
            sat = water_saturation_at_time(
                cfg.environment.water_saturation,
                cfg.environment.drying_time_s,
                cfg.environment.drying_rate_const_per_s,
                rh_pct=RH,
            )
        else:
            # Dry mode: convert the polymer's RH-driven water uptake (wt%) into pore saturation.
            wt_frac_water = e_res["k_RH"] * RH / 100.0
            v_water_per_solid = wt_frac_water * e_res["rho_solid"] / 1000.0
            porosity = max(e_res["porosity"], 1e-6)
            sat = min(v_water_per_solid * (1.0 - porosity) / porosity, 0.3)

        eps_electret = porous_electret_eps(
            eps_solid=e_res["eps_r_solid"],
            porosity=e_res["porosity"],
            eps_pore_fluid=eps_a,
            saturation=sat,
            eps_water=eps_w,
        )
        res.eps_electret_eff = float(eps_electret)

        # Water film thickness after drying
        if cfg.environment.wet_mode:
            water_film_um = water_film_thickness_at_time(
                cfg.environment.water_film_um,
                cfg.environment.drying_time_s,
                cfg.environment.drying_rate_const_per_s,
                rh_pct=RH,
            )
        else:
            water_film_um = 0.0
        res.water_film_um = float(water_film_um)

        # ---- Particles ----
        particle_resolved = [p.resolve() for p in cfg.particles]
        # Inject packing fraction from config
        for pr, pc in zip(particle_resolved, cfg.particles):
            pr["packing_fraction"] = pc.packing_fraction

        # Use the smallest deposit area any population gives, if any.
        deposit_areas = [p.loading.deposit_area_mm2 for p in cfg.particles
                         if p.loading.deposit_area_mm2 is not None]
        if deposit_areas:
            deposit_area_m2 = min(deposit_areas) * 1e-6
        else:
            # Default: the sample covers every cell, so deposit area = active area.
            deposit_area_m2 = active_area_m2

        # Cap at active area (can't deposit outside the sensor)
        deposit_area_m2 = min(deposit_area_m2, active_area_m2)

        loading = compute_loading_geometry(
            particle_resolved, active_area_m2,
            deposit_area_m2=deposit_area_m2,
            rng=self._rng,
        )
        res.particle_layer_thickness_um = loading["layer_thickness_m"] * 1e6
        res.areal_coverage = loading["areal_coverage"]
        res.total_particle_count = loading["total_count"]
        res.total_particle_mass_mg = loading["total_mass_kg"] * 1e6

        # Effective particle layer eps (mix all polymers + air at packing fraction)
        if loading["layer_thickness_m"] > 0:
            polymers_for_emt = [
                {"eps_r": pp["eps_r"], "volume_fraction": pp["volume_fraction"]}
                for pp in loading["per_polymer"]
            ]
            eps_particle, _ = particle_layer_eps(
                polymers_for_emt, eps_air=eps_a,
                packing_fraction=loading["solid_vol_frac_in_layer"],
                is_submonolayer=loading["is_submonolayer"],
            )
        else:
            eps_particle = eps_a
        res.eps_particle_layer = float(eps_particle)

        # ---- Build layer stacks (baseline is just electret on IDE) ----
        baseline_stack = self._build_baseline_stack(
            cfg, e_res, eps_electret, eps_a, h_pen_m,
        )
        # Loaded stack (inside the deposit area): electret + water film + particles
        loaded_stack = self._build_loaded_stack(
            cfg, e_res, eps_electret, water_film_um, eps_w,
            loading["layer_thickness_m"], eps_particle, eps_a, h_pen_m,
        )
        blank_stack = self._build_loaded_stack(
            cfg, e_res, eps_electret, water_film_um, eps_w,
            0.0, eps_a, eps_a, h_pen_m,
        )

        eps_above_baseline, baseline_contrib = effective_eps_above(baseline_stack, h_pen_m)
        eps_above_inside_deposit, loaded_contrib = effective_eps_above(loaded_stack, h_pen_m)

        # Inside and outside the deposit add in parallel, so area-weight eps_above.
        deposit_frac = loading["deposit_fraction"]
        eps_above_loaded = (deposit_frac * eps_above_inside_deposit +
                            (1.0 - deposit_frac) * eps_above_baseline)
        res.eps_above_baseline = float(eps_above_baseline)
        res.eps_above_loaded = float(eps_above_loaded)
        res.layer_contributions = loaded_contrib
        # Diagnostics must describe the sensor-wide area average too.
        if deposit_frac < 1:
            res.layer_contributions = {
                name: deposit_frac * loaded_contrib.get(name, 0.0)
                      + (1 - deposit_frac) * baseline_contrib.get(name, 0.0)
                for name in set(loaded_contrib) | set(baseline_contrib)
            }

        # ---- Capacitance ----
        eps_below = SUBSTRATES[sensor.substrate]["eps_r"]
        C0 = baseline_capacitance(sensor, eps_above=eps_above_baseline, eps_below=eps_below)
        C_loaded = baseline_capacitance(sensor, eps_above=eps_above_loaded, eps_below=eps_below)
        res.C0_F = float(C0)
        res.C_loaded_F = float(C_loaded)
        res.delta_C_F = float(C_loaded - C0)
        blank_eps, _ = effective_eps_above(blank_stack, h_pen_m)
        blank_eps = deposit_frac * blank_eps + (1 - deposit_frac) * eps_above_baseline
        res.blank_C_F = baseline_capacitance(sensor, blank_eps, eps_below)
        res.particle_delta_C_F = C_loaded - res.blank_C_F

        # ---- Readouts ----
        res.f0_555_Hz = timer_555.frequency(C0, cfg.readout.timer_555)
        res.f_loaded_555_Hz = timer_555.frequency(C_loaded, cfg.readout.timer_555)
        res.delta_f_555_Hz = res.f_loaded_555_Hz - res.f0_555_Hz

        res.f0_LC_Hz = lc_tank.frequency(C0, cfg.readout.lc_tank)
        res.f_loaded_LC_Hz = lc_tank.frequency(C_loaded, cfg.readout.lc_tank)
        res.delta_f_LC_Hz = res.f_loaded_LC_Hz - res.f0_LC_Hz
        fblank_LC = lc_tank.frequency(res.blank_C_F, cfg.readout.lc_tank)
        fblank_555 = timer_555.frequency(res.blank_C_F, cfg.readout.timer_555)
        res.particle_delta_f_LC_Hz = res.f_loaded_LC_Hz - fblank_LC
        res.particle_delta_f_555_Hz = res.f_loaded_555_Hz - fblank_555

        res.fdc_reading_fF = fdc1004.digital_code_fF(C_loaded, cfg.readout.fdc1004)
        fdc0 = fdc1004.digital_code_fF(C0, cfg.readout.fdc1004)
        res.fdc_delta_fF = res.fdc_reading_fF - fdc0
        fdc_cfg = cfg.readout.fdc1004
        fdc_lo = (fdc_cfg.capdac_offset_pF - fdc_cfg.full_scale_pF) * 1e-12
        fdc_hi = fdc_cfg.max_readable_pF * 1e-12
        res.fdc_in_range = float(fdc_lo <= min(C0, C_loaded) and
                                 max(C0, C_loaded) <= fdc_hi)

        # ---- Noise + SNR ----
        C0_fF = res.blank_C_F * 1e15
        nb = measurement_sigma_fF(
            C0_fF=C0_fF,
            noise=cfg.noise,
            env=cfg.environment,
            readout=cfg.readout,
        )
        res.noise_sigma_fF = float(nb["total"])
        res.noise_breakdown = nb
        delta_C_fF = res.particle_delta_C_F * 1e15
        res.snr = float(abs(delta_C_fF) / max(nb["total"], 1e-12))

        # Common drift every readout sees; oscillators map it to Hz via df/dC.
        common = common_sigma_fF(C0_fF, cfg.noise, cfg.readout.averaging_samples)
        res.sigma_C_common_fF = float(common["common"])

        dfdC_555_Hz_per_F = timer_555.sensitivity_Hz_per_F(res.blank_C_F, cfg.readout.timer_555)
        dfdC_LC_Hz_per_F = lc_tank.sensitivity_Hz_per_F(res.blank_C_F, cfg.readout.lc_tank)

        fb_555 = frequency_snr(
            f0_Hz=fblank_555,
            delta_f_Hz=res.particle_delta_f_555_Hz,
            dfdC_Hz_per_F=dfdC_555_Hz_per_F,
            sigma_C_common_fF=res.sigma_C_common_fF,
            readout_kind="timer_555",
            noise=cfg.noise,
            averaging_samples=cfg.readout.averaging_samples,
        )
        res.snr_f_555 = float(fb_555["snr_f"])
        res.sigma_f_555_Hz = float(fb_555["sigma_f_Hz"])
        res.sigma_f_555_drift_Hz = float(fb_555["drift_Hz"])
        res.sigma_f_555_jitter_Hz = float(fb_555["jitter_Hz"])

        fb_LC = frequency_snr(
            f0_Hz=fblank_LC,
            delta_f_Hz=res.particle_delta_f_LC_Hz,
            dfdC_Hz_per_F=dfdC_LC_Hz_per_F,
            sigma_C_common_fF=res.sigma_C_common_fF,
            readout_kind="lc_tank",
            noise=cfg.noise,
            averaging_samples=cfg.readout.averaging_samples,
        )
        res.snr_f_LC = float(fb_LC["snr_f"])
        res.sigma_f_LC_Hz = float(fb_LC["sigma_f_Hz"])
        res.sigma_f_LC_drift_Hz = float(fb_LC["drift_Hz"])
        res.sigma_f_LC_jitter_Hz = float(fb_LC["jitter_Hz"])

        # Per-source noise in Hz for each oscillator.
        nb_555_fF = measurement_sigma_fF(
            C0_fF=C0_fF, noise=cfg.noise, env=cfg.environment,
            readout=replace(cfg.readout, mode="timer_555"),
        )
        nb_LC_fF = measurement_sigma_fF(
            C0_fF=C0_fF, noise=cfg.noise, env=cfg.environment,
            readout=replace(cfg.readout, mode="lc_tank"),
        )
        res.noise_breakdown_Hz_555 = {
            k: abs(v * 1e-15 * dfdC_555_Hz_per_F) for k, v in nb_555_fF.items() if k != "total"
        }
        res.noise_breakdown_Hz_555["total"] = res.sigma_f_555_Hz
        res.noise_breakdown_Hz_LC = {
            k: abs(v * 1e-15 * dfdC_LC_Hz_per_F) for k, v in nb_LC_fF.items() if k != "total"
        }
        res.noise_breakdown_Hz_LC["total"] = res.sigma_f_LC_Hz

        # ---- Operating-point secant sensitivities (not differential slopes) ----
        m = res.total_particle_mass_mg
        if m > 0:
            res.sensitivity_fF_per_mg = delta_C_fF / m
            res.sensitivity_Hz_per_mg_555 = res.particle_delta_f_555_Hz / m
            res.sensitivity_Hz_per_mg_LC = res.particle_delta_f_LC_Hz / m

        # ---- Sanity warnings ----
        if res.particle_layer_thickness_um > sensor.penetration_depth_mm * 1000:
            res.warnings.append(
                f"Particle layer thickness ({res.particle_layer_thickness_um:.0f} um) "
                f"exceeds field penetration depth ({sensor.penetration_depth_mm*1000:.0f} um); "
                f"sensor approaching saturation."
            )
        if water_film_um > 0.1 and abs(res.delta_C_F) > 0:
            # Estimate water-only contribution
            water_contrib = loaded_contrib.get("water_film", 0.0)
            particle_contrib = loaded_contrib.get("particles", 0.0)
            if water_contrib > 3 * abs(particle_contrib):
                res.warnings.append(
                    f"Water film contribution ({water_contrib:.3f}) exceeds particle "
                    f"contribution ({particle_contrib:.3f}); wet drift dominates signal."
                )
        if res.fdc_in_range == 0.0 and cfg.readout.mode == "fdc1004":
            res.warnings.append(
                f"Reference FDC1004 readout out of range: C0 = {C0*1e12:.1f} pF "
                f"vs window {fdc_lo*1e12:.1f}-{fdc_hi*1e12:.1f} pF (CAPDAC "
                f"{fdc_cfg.capdac_offset_pF:.3f} pF). Oscillator readouts unaffected."
            )
        # Only compare against the 108.85 pF bench anchor on the prototype PCB geometry.
        if (sensor_matches_as_built(sensor)
                and abs(C0 * 1e12 - BENCH_ANCHOR_C0_pF) / BENCH_ANCHOR_C0_pF > 0.20):
            res.warnings.append(
                f"Baseline C0 = {C0*1e12:.2f} pF deviates >20% from the bench anchor "
                f"({BENCH_ANCHOR_C0_pF} pF, as-built prototype PCB with 200 um PP electret); "
                f"expected if the electret stack differs, otherwise check geometry_scale."
            )

        # ---- Salt film conductance and ideal-readout validity ----
        if cfg.environment.wet_mode:
            # Film bridges every gap: (2N-1) gaps per cell x cells x finger length.
            G = conductance_from_salt_film(
                cfg.environment.residual_salt_mg_per_cm2,
                water_film_um,
                sensor.active_area_mm2 * deposit_frac / 100.0,  # mm^2 -> cm^2
                sensor.finger_gap_mm * 1e-3,
                gap_edge_length_m=(2.0 * sensor.n_pairs_per_cell - 1) * sensor.n_cells
                                  * sensor.finger_length_mm * 1e-3 * deposit_frac,
                salinity_mM=cfg.environment.salinity_mM,
                temperature_C=T,
            )
            res.salt_conductance_S = float(G)

        # Conservative leakage checks on the ideal oscillators.
        G = res.salt_conductance_S
        omega_C = 2 * np.pi * res.f_loaded_LC_Hz * (C_loaded + cfg.readout.lc_tank.stray_pF * 1e-12)
        res.loaded_Q_LC = 1 / (1 / cfg.readout.lc_tank.Q + G / omega_C)
        res.readout_valid_LC = float(res.loaded_Q_LC >= 0.5 and G / omega_C <= 0.01)
        res.readout_valid_555 = float(G * (cfg.readout.timer_555.R1_ohm + cfg.readout.timer_555.R2_ohm) <= 0.01)
        for kind in ("LC", "555"):
            if not getattr(res, f"readout_valid_{kind}"):
                setattr(res, f"snr_f_{kind}", float("nan"))
                res.warnings.append(f"{kind} readout invalid under the ideal capacitive model: salt-film leakage is significant; frequencies are ideal-only predictions.")
        if (cfg.readout.mode == "lc_tank" and not res.readout_valid_LC
                or cfg.readout.mode == "timer_555" and not res.readout_valid_555):
            res.snr = float("nan")
        if sensor.ground_plane:
            res.warnings.append("Ground-plane boundary uses a first-harmonic substrate approximation; geometry_scale is an empirical baseline fit only.")
        if sensor.substrate_thickness_mm < 5 * sensor.penetration_depth_mm:
            res.warnings.append("Thin substrate: finite-thickness correction is a first-harmonic approximation, not the full finite multilayer IDE solution.")
        if compute_lod:
            from .calibration import solve_lod_mg
            for kind in ("C", "LC", "555"):
                setattr(res, f"lod_3sigma_mg_{kind}", solve_lod_mg(cfg, kind, max(m, 0.01)))
        else:
            res.lod_3sigma_mg_C = res.lod_3sigma_mg_LC = res.lod_3sigma_mg_555 = float("nan")

        return res

    # Stack building
    def _build_baseline_stack(
        self, cfg: Config, e_res: dict, eps_electret: float, eps_a: float,
        h_pen_m: float,
    ) -> list[StackLayer]:
        """Baseline = electret only, no particles, no water film."""
        layers: list[StackLayer] = []
        # Optional solder mask
        if cfg.sensor.solder_mask:
            layers.append(StackLayer(
                name="solder_mask",
                thickness_m=cfg.sensor.solder_mask_thickness_um * 1e-6,
                eps_r=cfg.sensor.solder_mask_eps_r,
                tan_d=0.02,
            ))
        # Optional air gap
        if e_res["air_gap_m"] > 0:
            layers.append(StackLayer(
                name="air_gap", thickness_m=e_res["air_gap_m"], eps_r=eps_a,
            ))
        # Electret
        layers.append(StackLayer(
            name="electret",
            thickness_m=e_res["thickness_m"],
            eps_r=eps_electret,
            tan_d=e_res["tan_d"],
        ))
        # Semi-infinite air
        layers.append(StackLayer(
            name="air_above",
            thickness_m=20 * h_pen_m,
            eps_r=eps_a,
        ))
        return layers

    def _build_loaded_stack(
        self, cfg: Config, e_res: dict, eps_electret: float,
        water_film_um: float, eps_w: float,
        layer_thickness_m: float, eps_particle: float,
        eps_a: float, h_pen_m: float,
    ) -> list[StackLayer]:
        layers: list[StackLayer] = []
        if cfg.sensor.solder_mask:
            layers.append(StackLayer(
                name="solder_mask",
                thickness_m=cfg.sensor.solder_mask_thickness_um * 1e-6,
                eps_r=cfg.sensor.solder_mask_eps_r,
                tan_d=0.02,
            ))
        if e_res["air_gap_m"] > 0:
            layers.append(StackLayer(
                name="air_gap", thickness_m=e_res["air_gap_m"], eps_r=eps_a,
            ))
        layers.append(StackLayer(
            name="electret",
            thickness_m=e_res["thickness_m"],
            eps_r=eps_electret,
            tan_d=e_res["tan_d"],
        ))
        if water_film_um > 0:
            layers.append(StackLayer(
                name="water_film",
                thickness_m=water_film_um * 1e-6,
                eps_r=eps_w,
                tan_d=0.05,
            ))
        if layer_thickness_m > 0:
            layers.append(StackLayer(
                name="particles",
                thickness_m=layer_thickness_m,
                eps_r=eps_particle,
                tan_d=1e-3,
            ))
        layers.append(StackLayer(
            name="air_above",
            thickness_m=20 * h_pen_m,
            eps_r=eps_a,
        ))
        return layers
