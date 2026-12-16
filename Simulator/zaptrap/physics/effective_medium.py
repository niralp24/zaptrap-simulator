"""Effective-medium mixing rules for porous electrets and particle layers."""

from __future__ import annotations
import numpy as np
from scipy.optimize import brentq


def linear_mix(eps_list: list[float], frac_list: list[float]) -> float:
    """Wiener upper bound: plain volume-weighted average."""
    eps = np.asarray(eps_list, dtype=float)
    f = np.asarray(frac_list, dtype=float)
    return float(np.sum(eps * f) / np.sum(f))


def maxwell_garnett(eps_host: float, eps_inclusion: float, phi: float) -> float:
    """Maxwell-Garnett mixing for sparse spherical inclusions (phi < ~0.3)."""
    phi = float(np.clip(phi, 0.0, 0.999))
    num = eps_inclusion + 2 * eps_host + 2 * phi * (eps_inclusion - eps_host)
    den = eps_inclusion + 2 * eps_host - phi * (eps_inclusion - eps_host)
    return eps_host * num / den


def bruggeman_two_phase(eps_a: float, eps_b: float, phi_a: float) -> float:
    """Two-phase Bruggeman mixing for spherical inclusions."""
    phi_a = float(np.clip(phi_a, 0.0, 1.0))
    phi_b = 1.0 - phi_a

    # Closed form of the Bruggeman quadratic: (B + sqrt(B^2 + 8*eps_a*eps_b)) / 4.
    B = (3.0 * phi_a - 1.0) * eps_a + (3.0 * phi_b - 1.0) * eps_b
    disc = B**2 + 8.0 * eps_a * eps_b
    return float((B + np.sqrt(disc)) / 4.0)


def bruggeman_n_phase(eps_list: list[float], phi_list: list[float],
                      depolarization: float = 1.0 / 3.0) -> float:
    """N-phase Bruggeman mixing, solved with Brent's method."""
    eps_arr = np.asarray(eps_list, dtype=float)
    phi_arr = np.asarray(phi_list, dtype=float)
    phi_arr = phi_arr / phi_arr.sum()
    L = depolarization

    def f(eps_eff):
        return np.sum(phi_arr * (eps_arr - eps_eff) /
                      (eps_eff + L * (eps_arr - eps_eff)))

    lo = float(min(eps_arr)) * 0.99
    hi = float(max(eps_arr)) * 1.01
    # Handle edge case: all phases identical
    if hi - lo < 1e-9:
        return float(eps_arr.mean())
    return float(brentq(f, lo, hi, xtol=1e-9))


def porous_electret_eps(
    eps_solid: float,
    porosity: float,
    eps_pore_fluid: float = 1.0,
    saturation: float = 0.0,
    eps_water: float = 80.1,
) -> float:
    """Porous electret eps: air/water pore fluid mixed in, then mixed with the polymer."""
    porosity = float(np.clip(porosity, 0.0, 0.99))
    saturation = float(np.clip(saturation, 0.0, 1.0))

    # Pore fluid effective eps
    if saturation > 0.0:
        eps_pore = bruggeman_two_phase(eps_water, eps_pore_fluid, saturation)
    else:
        eps_pore = eps_pore_fluid

    # Now mix solid + pore via Bruggeman
    eps_eff = bruggeman_two_phase(eps_solid, eps_pore, 1.0 - porosity)
    return eps_eff


def particle_layer_eps(
    polymers: list[dict],
    eps_air: float = 1.000,
    packing_fraction: float = 0.60,
    mixing_rule: str = "bruggeman",
    is_submonolayer: bool = False,
) -> tuple[float, float]:
    """Particle-layer eps and its solid volume fraction."""
    eps_solids = [p["eps_r"] for p in polymers]
    fracs = [p["volume_fraction"] for p in polymers]
    f_sum = sum(fracs)
    if f_sum <= 0:
        return eps_air, 0.0
    fracs_norm = [f / f_sum for f in fracs]

    # First, blend polymers into a single equivalent solid
    eps_solid_eq = bruggeman_n_phase(eps_solids, fracs_norm) if len(eps_solids) > 1 \
        else eps_solids[0]

    # Mix using the actual solid volume fraction, not projected coverage.
    if mixing_rule == "linear":
        eps_eff = linear_mix([eps_solid_eq, eps_air],
                              [packing_fraction, 1.0 - packing_fraction])
    elif mixing_rule == "maxwell_garnett":
        eps_eff = maxwell_garnett(eps_air, eps_solid_eq, packing_fraction)
    else:  # bruggeman default
        eps_eff = bruggeman_two_phase(eps_solid_eq, eps_air, packing_fraction)

    return float(eps_eff), float(packing_fraction)
