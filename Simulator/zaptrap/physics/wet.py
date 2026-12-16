"""Time-dependent and environmental physics: charge decay, drying."""

from __future__ import annotations
import numpy as np


def electret_charge_at_age(
    sigma0_uC_per_m2: float,
    age_days: float,
    tau_q_days: float,
    beta: float = 1.0,
    rh_pct: float = 45.0,
    rh_acceleration_factor: float = 0.02,
) -> float:
    """Electret surface charge after aging (stretched exponential, faster at high RH)."""
    if age_days <= 0:
        return sigma0_uC_per_m2
    tau_eff = tau_q_days / (1.0 + rh_acceleration_factor * max(rh_pct - 45.0, 0.0))
    return sigma0_uC_per_m2 * np.exp(-((age_days / tau_eff) ** beta))


def water_film_thickness_at_time(
    initial_film_um: float,
    drying_time_s: float,
    k_dry_per_s: float = 0.01,
    rh_pct: float = 45.0,
) -> float:
    """Remaining water film (um) after drying for t; humid air dries slower."""
    if initial_film_um <= 0:
        return 0.0
    if drying_time_s <= 0:
        return initial_film_um      # nothing has evaporated yet
    dry_strength = max(0.05, 1.0 - rh_pct / 100.0)  # never zero, even at saturation
    return initial_film_um * np.exp(-k_dry_per_s * drying_time_s * dry_strength)


def water_saturation_at_time(
    initial_saturation: float,
    drying_time_s: float,
    k_dry_per_s: float = 0.01,
    rh_pct: float = 45.0,
) -> float:
    """Fraction of pore volume still wet after time t; dries with the surface film."""
    if initial_saturation <= 0:
        return 0.0
    if drying_time_s <= 0:
        return float(np.clip(initial_saturation, 0.0, 1.0))
    dry_strength = max(0.05, 1.0 - rh_pct / 100.0)
    return float(np.clip(initial_saturation * np.exp(-k_dry_per_s * drying_time_s * dry_strength),
                         0.0, 1.0))


def conductance_from_salt_film(
    salt_mass_mg_per_cm2: float,
    water_film_um: float,
    sensor_area_cm2: float,
    finger_gap_m: float,
    gap_edge_length_m: float | None = None,
    *,
    salinity_mM: float = 0.0,
    temperature_C: float = 25.0,
) -> float:
    """Salt-film parallel conductance G = sigma * t_film * L_edge / g."""
    if water_film_um <= 0:
        return 0.0
    # Salt concentration (mol/L) = salt mass / water volume
    salt_g = salt_mass_mg_per_cm2 * 1e-3 * sensor_area_cm2  # g
    water_vol_L = water_film_um * 1e-4 * sensor_area_cm2 * 1e-3  # L
    if water_vol_L <= 0:
        return 0.0
    salt_molL = (salt_g / 58.44) / water_vol_L
    # ~12 S/m per mol/L NaCl; explicit residual mass wins over salinity.
    from ..constants import water_conductivity
    concentration_mM = salt_molL * 1000 if salt_mass_mg_per_cm2 > 0 else salinity_mM
    sigma_water = min(20.0, water_conductivity(concentration_mM, temperature_C))
    if gap_edge_length_m is None:
        gap_edge_length_m = (sensor_area_cm2 * 1e-4) / (2.0 * finger_gap_m)
    G = sigma_water * (water_film_um * 1e-6) * gap_edge_length_m / finger_gap_m
    return G
