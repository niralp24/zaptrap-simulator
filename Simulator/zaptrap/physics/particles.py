"""Turn a particle loading and size distribution into layer geometry."""

from __future__ import annotations
import numpy as np
from typing import Any

from ..constants import shape_factor


def _sample_diameter_distribution(size_spec: dict, n_samples: int = 10_000,
                                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample particle diameters [m] from a size distribution spec."""
    if rng is None:
        rng = np.random.default_rng(0)

    dtype = size_spec.get("type", "lognormal")
    d_mean_m = size_spec["mean_diameter_um"] * 1e-6
    sigma_g = size_spec.get("sigma_g", 1.3)
    d_min = size_spec.get("min_um", 0.1) * 1e-6
    d_max = size_spec.get("max_um", 1000.0) * 1e-6

    if dtype == "monodisperse":
        return np.full(n_samples, d_mean_m)
    elif dtype == "uniform":
        return rng.uniform(d_min, d_max, n_samples)
    elif dtype == "normal":
        d = rng.normal(d_mean_m, sigma_g * 1e-6, n_samples)
        return np.clip(d, d_min, d_max)
    else:  # lognormal default
        # Arithmetic mean is d_mean_m; geometric standard deviation is sigma_g.
        ln_sigma = np.log(sigma_g)
        ln_mu = np.log(d_mean_m) - 0.5 * ln_sigma**2
        d = rng.lognormal(ln_mu, ln_sigma, n_samples)
        return np.clip(d, d_min, d_max)


def compute_loading_geometry(
    particle_pops: list[dict],
    active_area_m2: float,
    deposit_area_m2: float | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Layer thickness, coverage, counts and per-polymer volume fractions for a loading."""
    if rng is None:
        rng = np.random.default_rng(42)

    # Resolve deposit area: default = full active area (backward-compatible)
    if deposit_area_m2 is None or deposit_area_m2 > active_area_m2:
        deposit_area_m2 = active_area_m2
    if deposit_area_m2 <= 0:
        deposit_area_m2 = active_area_m2
    deposit_fraction = deposit_area_m2 / active_area_m2 if active_area_m2 > 0 else 1.0

    per_polymer = []
    total_solid_volume_m3 = 0.0
    total_mass_kg = 0.0
    total_count = 0.0
    total_projected_area_m2 = 0.0

    for p in particle_pops:
        rho = p["rho"]
        loading = p["loading"]
        size = p["size"]
        sh_fac = shape_factor(p["shape"])

        # Sample sizes to get mean particle volume and projected area
        ds = _sample_diameter_distribution(size, n_samples=5000, rng=rng)
        mean_volume = np.mean((np.pi / 6.0) * ds**3)
        mean_proj_area = np.mean(sh_fac * (np.pi / 4.0) * ds**2)

        # Resolve loading mode -> mass
        if loading["mode"] == "mass":
            mass_kg = loading["value_mg"] * 1e-6
            count = mass_kg / (rho * mean_volume) if mean_volume > 0 else 0
        elif loading["mode"] == "count":
            count = loading["value_count"]
            mass_kg = count * rho * mean_volume
        elif loading["mode"] == "surface_coverage":
            # Coverage is over the deposit area, not the whole IDE
            phi_areal = loading["value_coverage"]
            count = phi_areal * deposit_area_m2 / mean_proj_area if mean_proj_area > 0 else 0
            mass_kg = count * rho * mean_volume
        else:  # volume_fraction
            phi_v = loading["value_volume_fraction"]
            # Assumes a layer thickness equal to mean diameter, over deposit area
            layer_v = deposit_area_m2 * np.mean(ds)
            mass_kg = phi_v * layer_v * rho
            count = mass_kg / (rho * mean_volume) if mean_volume > 0 else 0

        proj_area = count * mean_proj_area
        solid_volume = count * mean_volume

        per_polymer.append({
            "polymer": p["polymer"],
            "eps_r": p["eps_r"],
            "rho": rho,
            "mass_kg": mass_kg,
            "count": count,
            "mean_d_m": float(np.mean(ds)),
            "median_d_m": float(np.median(ds)),
            "solid_volume_m3": solid_volume,
            "projected_area_m2": proj_area,
        })

        total_solid_volume_m3 += solid_volume
        total_mass_kg += mass_kg
        total_count += count
        total_projected_area_m2 += proj_area

    # Areal coverage fraction (of the *deposit* area, not the whole IDE)
    areal_coverage = (total_projected_area_m2 / deposit_area_m2) if deposit_area_m2 > 0 else 0.0

    # Nominal particle height; volume fraction and packed height follow below.
    if total_count > 0:
        weighted_d = sum(pp["count"] * pp["mean_d_m"] for pp in per_polymer) / total_count
    else:
        weighted_d = 0.0

    # Keep solid volume conserved and grow the slab smoothly once it hits the packing limit.
    if total_solid_volume_m3 > 0:
        avg_packing = sum(
            pp["solid_volume_m3"] * p.get("packing_fraction", 0.55)
            for pp, p in zip(per_polymer, particle_pops)
        ) / total_solid_volume_m3
        packed_height = total_solid_volume_m3 / (deposit_area_m2 * avg_packing)
        layer_thickness = max(weighted_d, packed_height)
        solid_vol_frac_in_layer = total_solid_volume_m3 / (deposit_area_m2 * layer_thickness)
        is_submonolayer = packed_height <= weighted_d
    else:
        layer_thickness = solid_vol_frac_in_layer = 0.0
        is_submonolayer = True

    # Conserved 3D volume fractions per polymer within the equivalent slab.
    if total_solid_volume_m3 > 0:
        for pp in per_polymer:
            # Polymer's share of total solid volume * total solid fill in layer
            pp["volume_fraction"] = (pp["solid_volume_m3"] / total_solid_volume_m3) \
                                     * solid_vol_frac_in_layer
    else:
        for pp in per_polymer:
            pp["volume_fraction"] = 0.0

    return {
        "layer_thickness_m": float(layer_thickness),
        "areal_coverage": float(areal_coverage),
        "solid_vol_frac_in_layer": float(np.clip(solid_vol_frac_in_layer, 0.0, 1.0)),
        "is_submonolayer": bool(is_submonolayer),
        "total_count": float(total_count),
        "total_mass_kg": float(total_mass_kg),
        "weighted_mean_diameter_m": float(weighted_d),
        "deposit_area_m2": float(deposit_area_m2),
        "deposit_fraction": float(deposit_fraction),
        "per_polymer": per_polymer,
    }
