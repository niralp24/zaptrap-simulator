"""Physical constants and material property lookup tables."""

import numpy as np

# Physical constants (SI)
EPS_0 = 8.8541878128e-12      # F/m, vacuum permittivity
K_B = 1.380649e-23             # J/K, Boltzmann
T_REF = 295.15                 # K (22 °C) reference temperature
ELEM_CHARGE = 1.602176634e-19  # C
N_AVOGADRO = 6.02214076e23     # mol^-1

# Polymer table (microplastic candidates): eps_r at ~1 MHz, density at 20 C
POLYMERS = {
    "PE":  {"eps_r": 2.30, "tan_d": 4e-4, "rho": 950.0,  "name": "Polyethylene"},
    "PP":  {"eps_r": 2.40, "tan_d": 5e-4, "rho": 905.0,  "name": "Polypropylene"},
    "PS":  {"eps_r": 2.70, "tan_d": 2e-4, "rho": 1050.0, "name": "Polystyrene"},
    "PET": {"eps_r": 3.00, "tan_d": 2e-3, "rho": 1380.0, "name": "Polyethylene Terephthalate"},
    "PVC": {"eps_r": 3.40, "tan_d": 1.5e-2, "rho": 1380.0, "name": "Polyvinyl Chloride"},
}

# Substrate table
SUBSTRATES = {
    "FR4_Tg135": {"eps_r": 4.5,  "tan_d": 0.018,  "name": "FR-4 (Tg=135 C)"},
    "FR4_Tg170": {"eps_r": 4.3,  "tan_d": 0.015,  "name": "FR-4 (Tg=170 C)"},
    "Polyimide": {"eps_r": 3.5,  "tan_d": 0.008,  "name": "Polyimide (Kapton)"},
    "Glass":     {"eps_r": 5.5,  "tan_d": 0.005,  "name": "Borosilicate glass"},
    "PET":       {"eps_r": 3.0,  "tan_d": 0.002,  "name": "PET film"},
    "Alumina":   {"eps_r": 9.8,  "tan_d": 0.0001, "name": "96% alumina ceramic"},
    "White Plastic": {"eps_r": 2.5, "tan_d": 0.01, "name": "White Plastic"},
}

# Electret table: tau_q is charge decay (days), k_RH is wt% water per %RH
ELECTRETS = {
    "PP_meltblown": {
        "eps_r_solid": 2.2,
        "tan_d": 5e-4,
        "rho_solid": 905.0,
        "porosity_default": 0.65,
        "sigma_s_uC_per_m2": 30.0,
        "tau_q_days": 90.0,
        "beta_stretched": 0.7,
        "k_RH": 5e-3,
        "contact_angle_deg": 110.0,
        "name": "Polypropylene meltblown (N95 layer)",
    },
    "PTFE": {
        "eps_r_solid": 2.1,
        "tan_d": 2e-4,
        "rho_solid": 2200.0,
        "porosity_default": 0.40,
        "sigma_s_uC_per_m2": 50.0,
        "tau_q_days": 365.0,
        "beta_stretched": 0.85,
        "k_RH": 5e-4,
        "contact_angle_deg": 108.0,
        "name": "Polytetrafluoroethylene (porous)",
    },
    "FEP": {
        "eps_r_solid": 2.05,
        "tan_d": 3e-4,
        "rho_solid": 2150.0,
        "porosity_default": 0.0,
        "sigma_s_uC_per_m2": 40.0,
        "tau_q_days": 300.0,
        "beta_stretched": 0.8,
        "k_RH": 5e-4,
        "contact_angle_deg": 105.0,
        "name": "Fluorinated ethylene propylene",
    },
    "PVDF": {
        "eps_r_solid": 8.0,
        "tan_d": 0.02,
        "rho_solid": 1780.0,
        "porosity_default": 0.0,
        "sigma_s_uC_per_m2": 200.0,
        "tau_q_days": 180.0,
        "beta_stretched": 0.75,
        "k_RH": 2e-3,
        "contact_angle_deg": 90.0,
        "name": "Polyvinylidene fluoride",
    },
}

# Helpers for environment-dependent properties

def eps_water(T_C: float) -> float:
    """Water's static dielectric constant vs. temperature (Malmberg & Maryott 1956)."""
    return 87.740 - 0.40008 * T_C + 9.398e-4 * T_C**2 - 1.410e-6 * T_C**3


def eps_air(T_C: float, RH_pct: float, P_kPa: float = 101.3) -> float:
    """Moist-air dielectric constant via simple density scaling; RH is ignored."""
    T_K = T_C + 273.15
    return 1.0 + 5.9e-4 * (P_kPa / 101.3) * (T_REF / T_K)


def water_conductivity(salinity_mM: float, T_C: float = 22.0) -> float:
    """NaCl conductivity in S/m: ~0.012 S/m per mM, +2%/C above 25 C."""
    sigma_25 = 0.012 * salinity_mM  # S/m
    return sigma_25 * (1.0 + 0.02 * (T_C - 25.0))


def shape_factor(shape: str) -> float:
    """Projected-area shape factor: 1.0 sphere, 0.7 fragment, 0.3 fiber."""
    return {"sphere": 1.0, "fragment": 0.7, "irregular": 0.7, "fiber": 0.3}.get(
        shape, 0.7
    )
