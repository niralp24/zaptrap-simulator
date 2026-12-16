"""Config dataclasses and the YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional
from pathlib import Path
import yaml

from .constants import POLYMERS, ELECTRETS, SUBSTRATES


# Sensor (IDE) config
@dataclass
class SensorConfig:
    """Four-cell DropSens geometry; defaults match configs/default.yaml."""
    finger_width_mm: float = 0.04
    finger_gap_mm: float = 0.04
    finger_length_mm: float = 5.0
    # Only used when fixed_footprint is False; otherwise pairs come from cell width and pitch.
    n_pairs: int = 31
    # Number of IDE cells wired in parallel -- C, area and capture all scale with it.
    n_cells: int = 4
    bus_bar_width_mm: float = 0.5
    metal_thickness_um: float = 0.15          # thin-film gold
    substrate: str = "White Plastic"
    substrate_thickness_mm: float = 0.175
    solder_mask: bool = False
    solder_mask_thickness_um: float = 25.0
    solder_mask_eps_r: float = 3.8
    ground_plane: bool = False
    edge_model: str = "Igreja-Dias"   # "parallel-plate", "Igreja-Dias"
    # Patterned width of one cell (mm); with fixed_footprint the pair count follows from pitch.
    cell_width_mm: float = 5.0
    fixed_footprint: bool = True
    # Force width = gap so a gap sweep changes pitch at fixed eta = 0.5, like the real parts.
    link_width_to_gap: bool = False
    # Baseline empirical scale only; it cannot validate delta C sensitivity.
    geometry_scale: float = 1.0

    @property
    def pitch_mm(self) -> float:
        """Center-to-center spacing of adjacent fingers (mm)."""
        return self.finger_width_mm + self.finger_gap_mm

    @property
    def n_pairs_per_cell(self) -> float:
        """Complete pairs per cell: floor(cell_width / (2 * pitch))."""
        if self.fixed_footprint:
            # Only complete pairs fit; fractional fingers are not physical.
            return float(int(self.cell_width_mm / (2.0 * self.pitch_mm) + 1e-12))
        return float(self.n_pairs)

    @property
    def effective_n_pairs(self) -> float:
        """Total finger pairs seen by the readout: n_cells cells in parallel."""
        return self.n_cells * self.n_pairs_per_cell

    @property
    def cell_area_mm2(self) -> float:
        """Patterned area of ONE cell (mm^2): pairs * 2 * pitch * finger length."""
        width = self.cell_width_mm if self.fixed_footprint else self.n_pairs_per_cell * 2.0 * self.pitch_mm
        return width * self.finger_length_mm

    @property
    def active_area_mm2(self) -> float:
        """Total active area (mm^2) over all cells; a finger pair spans two pitches."""
        return self.n_cells * self.cell_area_mm2

    @property
    def metallization_ratio(self) -> float:
        """eta = w / (w + g), 0 < eta < 1."""
        return self.finger_width_mm / (self.finger_width_mm + self.finger_gap_mm)

    @property
    def penetration_depth_mm(self) -> float:
        """Field-energy decay length, pitch/(2*pi) -- first-harmonic approximation."""
        return self.pitch_mm / (2.0 * 3.14159265358979)



# Prototype baseline fit, kept separate from the commercial chip.
BENCH_ANCHOR_C0_pF = 108.85
AS_BUILT_SENSOR = dict(
    finger_width_mm=0.2, finger_gap_mm=0.2, finger_length_mm=38.0,
    n_pairs=50, n_cells=1, cell_width_mm=40.0, fixed_footprint=True,
    link_width_to_gap=False, substrate="FR4_Tg135",
    substrate_thickness_mm=1.6, ground_plane=True, metal_thickness_um=35.0,
    # Empirically refitted after energy-decay/finite-edge corrections.
    geometry_scale=1.1151870252014833,
)
AS_BUILT_ELECTRET = dict(material="PP_meltblown", thickness_um=200.0, porosity=0.65)


def as_built_sensor(**overrides) -> "SensorConfig":
    """SensorConfig for the bench-measured prototype board."""
    kw = dict(AS_BUILT_SENSOR)
    kw.update(overrides)
    return SensorConfig(**kw)


def as_built_electret(**overrides) -> "ElectretConfig":
    """ElectretConfig for the electret the bench anchor was measured with."""
    kw = dict(AS_BUILT_ELECTRET)
    kw.update(overrides)
    return ElectretConfig(**kw)


def sensor_matches_as_built(sensor: "SensorConfig", tol: float = 1e-6) -> bool:
    """True if this is the as-built prototype PCB, where the bench anchor applies."""
    ref = as_built_sensor()
    return (abs(sensor.finger_width_mm - ref.finger_width_mm) < tol
            and abs(sensor.finger_gap_mm - ref.finger_gap_mm) < tol
            and abs(sensor.finger_length_mm - ref.finger_length_mm) < tol
            and sensor.n_cells == ref.n_cells
            and abs(sensor.effective_n_pairs - ref.effective_n_pairs) < 1e-3
            and sensor.substrate == ref.substrate)


# Electret config
@dataclass
class ElectretConfig:
    """Electret film on the IDE; the project standard is 10 um PTFE."""
    material: str = "PTFE"
    thickness_um: float = 10.0
    porosity: Optional[float] = None   # if None use default for material
    surface_charge_density_uC_per_m2: Optional[float] = None  # if None, material default
    charge_decay_days: Optional[float] = None  # tau_q, override material default
    age_days: float = 7.0
    k_RH: Optional[float] = None
    air_gap_to_ide_um: float = 0.0
    pinhole_density_per_cm2: float = 0.0

    def resolve(self) -> dict[str, Any]:
        """Fill in defaults from the materials table."""
        mat = ELECTRETS[self.material].copy()
        p = self.porosity if self.porosity is not None else mat["porosity_default"]
        sigma_s = (self.surface_charge_density_uC_per_m2
                   if self.surface_charge_density_uC_per_m2 is not None
                   else mat["sigma_s_uC_per_m2"])
        tau_q = (self.charge_decay_days if self.charge_decay_days is not None
                 else mat["tau_q_days"])
        k_rh = self.k_RH if self.k_RH is not None else mat["k_RH"]
        return {
            "eps_r_solid": mat["eps_r_solid"],
            "tan_d": mat["tan_d"],
            "rho_solid": mat["rho_solid"],
            "porosity": p,
            "sigma_s_uC_per_m2": sigma_s,
            "tau_q_days": tau_q,
            "beta_stretched": mat["beta_stretched"],
            "k_RH": k_rh,
            "contact_angle_deg": mat["contact_angle_deg"],
            "thickness_m": self.thickness_um * 1e-6,
            "age_days": self.age_days,
            "air_gap_m": self.air_gap_to_ide_um * 1e-6,
        }


# Particle population
@dataclass
class SizeDistribution:
    type: str = "lognormal"        # "lognormal", "normal", "uniform", "monodisperse"
    mean_diameter_um: float = 20.0
    sigma_g: float = 1.3            # geometric stddev (lognormal) or stddev (normal)
    min_um: float = 5.0
    max_um: float = 100.0


@dataclass
class LoadingSpec:
    mode: str = "mass"   # "mass", "count", "surface_coverage", "volume_fraction"
    value_mg: float = 0.1
    value_count: float = 0.0
    value_coverage: float = 0.0   # 0-1 areal coverage
    value_volume_fraction: float = 0.0
    # Deposit area (mm^2); None means spread over the whole IDE, capped at the active area.
    deposit_area_mm2: Optional[float] = None


@dataclass
class ParticlePopulation:
    polymer: str = "PE"
    size_distribution: SizeDistribution = field(default_factory=SizeDistribution)
    shape: str = "fragment"
    loading: LoadingSpec = field(default_factory=LoadingSpec)
    fraction_of_total: float = 1.0   # for mixture composition
    packing_fraction: float = 0.55    # assumed maximum solid volume fraction

    def resolve(self) -> dict[str, Any]:
        mat = POLYMERS[self.polymer]
        return {
            "polymer": self.polymer,
            "eps_r": mat["eps_r"],
            "tan_d": mat["tan_d"],
            "rho": mat["rho"],
            "size": asdict(self.size_distribution),
            "shape": self.shape,
            "loading": asdict(self.loading),
            "fraction_of_total": self.fraction_of_total,
            "packing_fraction": self.packing_fraction,
        }


# Environment
@dataclass
class EnvironmentConfig:
    temperature_C: float = 22.0
    relative_humidity_pct: float = 45.0
    pressure_kPa: float = 101.3
    wet_mode: bool = False
    water_film_um: float = 0.0
    water_saturation: float = 0.0  # 0-1, fraction of pore volume filled
    residual_salt_mg_per_cm2: float = 0.0
    salinity_mM: float = 0.0
    drying_time_s: float = 1e9   # default: fully dry
    drying_rate_const_per_s: float = 0.01
    sample_matrix: str = "freshwater"


# Readout circuits
@dataclass
class Timer555Config:
    R1_ohm: float = 100_000.0
    R2_ohm: float = 100_000.0
    Vcc: float = 5.0
    stray_pF: float = 5.0


@dataclass
class LCTankConfig:
    L_uH: float = 100.0
    Q: float = 80.0
    stray_pF: float = 3.0


@dataclass
class FDC1004Config:
    resolution_fF: float = 0.5
    full_scale_pF: float = 15.0
    sample_rate_Hz: float = 100.0
    # Default CAPDAC of 21.875 pF centres the ~21 pF chip in the FDC1004 window (reference only).
    capdac_offset_pF: float = 21.875
    capdac_max_pF: float = 96.875

    @property
    def max_readable_pF(self) -> float:
        return min(self.capdac_offset_pF, self.capdac_max_pF) + self.full_scale_pF


@dataclass
class ReadoutConfig:
    """Readout settings; both oscillators always run, `mode` picks which drives snr."""
    mode: str = "lc_tank"   # "lc_tank", "timer_555", "fdc1004" (reference)
    timer_555: Timer555Config = field(default_factory=Timer555Config)
    lc_tank: LCTankConfig = field(default_factory=LCTankConfig)
    fdc1004: FDC1004Config = field(default_factory=FDC1004Config)
    averaging_samples: int = 64
    replicates: int = 5


# Noise model
@dataclass
class NoiseConfig:
    temperature_drift_ppm_per_C: float = 50.0
    # Humidity drift is relative to C0; ~200 ppm/%RH is a placeholder until we have bench data.
    humidity_drift_ppm_per_pctRH: float = 200.0
    humidity_drift_fF_per_pctRH: float = 0.0
    vibration_sigma_fF: float = 0.5
    # Per-reading jitter as a fraction of f0 (555 ~0.1%, LC ~10 ppm) before averaging.
    timer_555_jitter_frac: float = 0.001
    lc_jitter_frac: float = 1e-5
    fdc1004_resolution_fF: float = 0.5
    lc_phase_noise_dBc_per_Hz: float = -110.0
    enable: bool = True


# Sweep
@dataclass
class SweepRange:
    start: float = 0.0
    stop: float = 1.0
    steps: int = 21
    log: bool = False


@dataclass
class MonteCarloRandomize:
    path: str = ""
    dist: str = "normal"        # "normal", "uniform", "lognormal"
    mean: float = 0.0
    std: float = 1.0
    min: float = 0.0
    max: float = 1.0


@dataclass
class MonteCarloConfig:
    enabled: bool = False
    n: int = 500
    seed: int = 42
    randomize: list[MonteCarloRandomize] = field(default_factory=list)


@dataclass
class SweepConfig:
    mode: str = "none"          # "none", "1d", "2d", "monte_carlo"
    variable: Optional[str] = None
    variable2: Optional[str] = None
    range: SweepRange = field(default_factory=SweepRange)
    range2: SweepRange = field(default_factory=SweepRange)
    outputs: list[str] = field(default_factory=lambda: ["delta_C_pF", "delta_f_LC_Hz", "snr"])
    monte_carlo: MonteCarloConfig = field(default_factory=MonteCarloConfig)


# Top-level config
@dataclass
class Config:
    sensor: SensorConfig = field(default_factory=SensorConfig)
    electret: ElectretConfig = field(default_factory=ElectretConfig)
    particles: list[ParticlePopulation] = field(default_factory=lambda: [ParticlePopulation()])
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    readout: ReadoutConfig = field(default_factory=ReadoutConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    name: str = "default"
    description: str = ""

    def validate(self) -> None:
        """Run basic sanity checks; raise ValueError on failures."""
        import math
        for name in ("finger_width_mm", "finger_gap_mm", "finger_length_mm",
                     "cell_width_mm", "substrate_thickness_mm", "geometry_scale"):
            value = getattr(self.sensor, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"sensor.{name} must be finite and > 0")
        if self.sensor.n_pairs_per_cell < 1:
            raise ValueError("at least one complete finger pair must fit per cell")
        if self.sensor.n_pairs_per_cell != int(self.sensor.n_pairs_per_cell):
            raise ValueError("finger pairs must be an integer")
        if self.sensor.n_cells != int(self.sensor.n_cells):
            raise ValueError("sensor.n_cells must be an integer")
        env = self.environment
        if not math.isfinite(env.temperature_C) or env.temperature_C <= -273.15:
            raise ValueError("temperature must exceed absolute zero")
        if env.wet_mode and not 0 <= env.temperature_C <= 100:
            raise ValueError("wet-mode water dielectric fit is valid only at 0-100 C")
        if not math.isfinite(env.pressure_kPa) or env.pressure_kPa <= 0:
            raise ValueError("pressure must be finite and > 0")
        if not math.isfinite(env.relative_humidity_pct):
            raise ValueError("relative humidity must be finite")
        if not 0 <= env.water_saturation <= 1:
            raise ValueError("water saturation must be in [0, 1]")
        for name in ("water_film_um", "salinity_mM", "residual_salt_mg_per_cm2", "drying_time_s", "drying_rate_const_per_s"):
            value = getattr(env, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"environment.{name} must be finite and >= 0")
        if self.electret.age_days < 0 or self.electret.air_gap_to_ide_um < 0:
            raise ValueError("electret age and air gap must be >= 0")
        if self.electret.porosity is not None and not 0 <= self.electret.porosity < 1:
            raise ValueError("electret porosity must be in [0, 1)")
        if self.electret.charge_decay_days is not None and self.electret.charge_decay_days <= 0:
            raise ValueError("electret charge decay time must be > 0")
        for name in ("temperature_drift_ppm_per_C", "humidity_drift_ppm_per_pctRH",
                     "humidity_drift_fF_per_pctRH", "vibration_sigma_fF",
                     "timer_555_jitter_frac", "lc_jitter_frac"):
            value = getattr(self.noise, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"noise.{name} must be finite and >= 0")
        for p in self.particles:
            if not 0 < p.packing_fraction <= 1:
                raise ValueError("packing_fraction must be in (0, 1]")
            if p.loading.mode not in ("mass", "count", "surface_coverage", "volume_fraction"):
                raise ValueError("unknown loading mode")
            for name in ("value_mg", "value_count", "value_coverage", "value_volume_fraction"):
                value = getattr(p.loading, name)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"loading.{name} must be finite and >= 0")
            if p.size_distribution.mean_diameter_um <= 0 or p.size_distribution.min_um <= 0:
                raise ValueError("particle diameters must be > 0")
            if p.size_distribution.max_um < p.size_distribution.min_um:
                raise ValueError("particle size bounds are reversed")
            if p.size_distribution.sigma_g < 1 and p.size_distribution.type == "lognormal":
                raise ValueError("lognormal sigma_g must be >= 1")
            if p.loading.deposit_area_mm2 is not None and p.loading.deposit_area_mm2 <= 0:
                raise ValueError("deposit_area_mm2 must be > 0")
        for value in (self.readout.lc_tank.L_uH, self.readout.lc_tank.Q,
                      self.readout.timer_555.R1_ohm, self.readout.timer_555.R2_ohm,
                      self.readout.timer_555.Vcc, self.readout.averaging_samples,
                      self.readout.replicates):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("readout parameters must be finite and > 0")
        if min(self.readout.lc_tank.stray_pF, self.readout.timer_555.stray_pF) < 0:
            raise ValueError("stray capacitance must be >= 0")
        if self.sensor.substrate not in SUBSTRATES:
            raise ValueError(f"Unknown substrate '{self.sensor.substrate}'. "
                             f"Options: {list(SUBSTRATES.keys())}")
        if self.electret.material not in ELECTRETS:
            raise ValueError(f"Unknown electret '{self.electret.material}'. "
                             f"Options: {list(ELECTRETS.keys())}")
        for i, p in enumerate(self.particles):
            if p.polymer not in POLYMERS:
                raise ValueError(f"Particle pop {i}: unknown polymer '{p.polymer}'. "
                                 f"Options: {list(POLYMERS.keys())}")
        if self.sensor.metallization_ratio <= 0 or self.sensor.metallization_ratio >= 1:
            raise ValueError("metallization ratio out of range (0,1)")
        if self.environment.relative_humidity_pct < 0 or self.environment.relative_humidity_pct > 100:
            raise ValueError("relative humidity must be 0-100 %")
        if self.readout.mode not in ("lc_tank", "timer_555", "fdc1004"):
            raise ValueError(f"Unknown readout mode '{self.readout.mode}'. "
                             f"Options: lc_tank, timer_555, fdc1004")
        if self.electret.thickness_um <= 0:
            raise ValueError("electret thickness must be > 0 um")
        if self.sensor.n_cells < 1:
            raise ValueError("sensor.n_cells must be >= 1")


# YAML loader
def _dict_to_dataclass(cls, data):
    """Recursively turn a dict into the right dataclass."""
    if data is None:
        return cls()

    if cls is SensorConfig:
        return SensorConfig(**data)
    if cls is ElectretConfig:
        return ElectretConfig(**data)
    if cls is EnvironmentConfig:
        return EnvironmentConfig(**data)
    if cls is NoiseConfig:
        return NoiseConfig(**data)

    if cls is ReadoutConfig:
        return ReadoutConfig(
            mode=data.get("mode", "lc_tank"),
            timer_555=Timer555Config(**data.get("timer_555", {})),
            lc_tank=LCTankConfig(**data.get("lc_tank", {})),
            fdc1004=FDC1004Config(**data.get("fdc1004", {})),
            averaging_samples=data.get("averaging_samples", 64),
            replicates=data.get("replicates", 5),
        )

    if cls is SweepConfig:
        mc_data = data.get("monte_carlo", {})
        randomize_list = [MonteCarloRandomize(**r) for r in mc_data.get("randomize", [])]
        return SweepConfig(
            mode=data.get("mode", "none"),
            variable=data.get("variable"),
            variable2=data.get("variable2"),
            range=SweepRange(**data.get("range", {})),
            range2=SweepRange(**data.get("range2", {})),
            outputs=data.get("outputs", ["delta_C_pF", "delta_f_LC_Hz", "snr"]),
            monte_carlo=MonteCarloConfig(
                enabled=mc_data.get("enabled", False),
                n=mc_data.get("n", 500),
                seed=mc_data.get("seed", 42),
                randomize=randomize_list,
            ),
        )

    if cls is ParticlePopulation:
        sd = SizeDistribution(**data.get("size_distribution", {}))
        loading = LoadingSpec(**data.get("loading", {}))
        return ParticlePopulation(
            polymer=data.get("polymer", "PE"),
            size_distribution=sd,
            shape=data.get("shape", "fragment"),
            loading=loading,
            fraction_of_total=data.get("fraction_of_total", 1.0),
            packing_fraction=data.get("packing_fraction", 0.60),
        )

    raise TypeError(f"Unhandled dataclass {cls}")


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override into a copy of base; dicts merge, everything else replaces."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml_with_extends(path: str | Path, _seen: tuple = ()) -> dict:
    """Load a YAML config, layering it on top of whatever `extends:` points at."""
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"Circular 'extends' chain at {path}")
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    base_name = data.pop("extends", None)
    if base_name:
        base = load_yaml_with_extends(path.parent / base_name, _seen + (path,))
        # `name`/`description` are per-file identity, never inherited.
        base.pop("name", None)
        base.pop("description", None)
        data = _deep_merge(base, data)
    return data


def load_config(path: str | Path) -> Config:
    """Load a Config from a YAML file (honouring `extends:`)."""
    path = Path(path)
    data = load_yaml_with_extends(path)

    particle_data = data.get("particles", [{}])
    particles = [_dict_to_dataclass(ParticlePopulation, p) for p in particle_data]

    cfg = Config(
        sensor=_dict_to_dataclass(SensorConfig, data.get("sensor", {})),
        electret=_dict_to_dataclass(ElectretConfig, data.get("electret", {})),
        particles=particles,
        environment=_dict_to_dataclass(EnvironmentConfig, data.get("environment", {})),
        readout=_dict_to_dataclass(ReadoutConfig, data.get("readout", {})),
        noise=_dict_to_dataclass(NoiseConfig, data.get("noise", {})),
        sweep=_dict_to_dataclass(SweepConfig, data.get("sweep", {})),
        name=data.get("name", path.stem),
        description=data.get("description", ""),
    )
    cfg.validate()
    return cfg


def config_to_dict(cfg: Config) -> dict:
    """Reverse direction for manifest output."""
    return asdict(cfg)
