"""One 3-sigma LOD definition: a root of the blank-corrected forward model."""

from copy import deepcopy
import numpy as np
from scipy.optimize import brentq


def solve_lod_mg(cfg, kind: str, reference_mass_mg: float = 0.1) -> float:
    """Find the mass where the blank-corrected signal hits 3 sigma; NaN if it never does."""
    from .simulator import Simulator

    base = deepcopy(cfg)
    reference = Simulator(deepcopy(base)).run(compute_lod=False)
    # Resolve count/coverage modes into masses before varying the total mass.
    resolved = [p.resolve() for p in base.particles]
    from .physics.particles import compute_loading_geometry
    areas = [p.loading.deposit_area_mm2 for p in base.particles
             if p.loading.deposit_area_mm2 is not None]
    geometry = compute_loading_geometry(
        resolved, base.sensor.active_area_mm2 * 1e-6,
        min(areas) * 1e-6 if areas else None,
        rng=np.random.default_rng(base.sweep.monte_carlo.seed),
    )
    masses = np.array([p["mass_kg"] for p in geometry["per_polymer"]])
    if masses.sum() > 0:
        fractions = masses / masses.sum()
    else:
        fractions = np.array([p.fraction_of_total for p in base.particles], dtype=float)
        if fractions.sum() <= 0:
            return float("nan")
        fractions /= fractions.sum()
    if not base.noise.enable:
        return float("nan")
    if kind in ("LC", "555") and not getattr(reference, f"readout_valid_{kind}"):
        return float("nan")
    if kind == "C" and (base.readout.mode == "lc_tank" and not reference.readout_valid_LC
                        or base.readout.mode == "timer_555" and not reference.readout_valid_555):
        return float("nan")

    def residual(mass):
        trial = deepcopy(base)
        for p, fraction in zip(trial.particles, fractions):
            p.loading.mode = "mass"
            p.loading.value_mg = mass * fraction
        result = Simulator(trial).run(compute_lod=False)
        if kind == "C":
            return abs(result.particle_delta_C_F) * 1e15 - 3 * result.noise_sigma_fF
        return abs(getattr(result, f"particle_delta_f_{kind}_Hz")) - 3 * getattr(result, f"sigma_f_{kind}_Hz")

    upper = max(reference_mass_mg, 0.01)
    while upper < 100 and residual(upper) < 0:
        upper = min(100.0, upper * 2)
    if residual(upper) < 0:
        return float("nan")
    return float(brentq(residual, 0.0, upper, xtol=1e-12))
