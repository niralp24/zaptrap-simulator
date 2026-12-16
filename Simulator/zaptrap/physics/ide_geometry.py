"""IDE baseline capacitance: parallel-plate check and Igreja-Dias (the default)."""

from __future__ import annotations
import numpy as np
from scipy.special import ellipk

from ..constants import EPS_0, SUBSTRATES
from ..config import SensorConfig


def _elliptic_ratio(k: float) -> float:
    """K(k) / K(k'), using scipy's ellipk (which takes m = k^2)."""
    k = float(np.clip(k, 1e-12, 1.0 - 1e-12))
    kp = np.sqrt(1.0 - k**2)
    return float(ellipk(k**2) / ellipk(kp**2))


def igreja_dias_capacitance_per_length(
    eta: float,
    eps_above: float,
    eps_below: float,
    n_pairs: int,
) -> float:
    """Igreja-Dias finite-strip capacitance per unit length, per cell."""
    k0 = np.sin(np.pi * eta / 2.0)
    ratio = _elliptic_ratio(k0)
    C_per_pair_per_m = EPS_0 * (eps_above + eps_below) * ratio
    # Combine interior and exterior terms per cell so each cell keeps its edges.
    n_fingers = 2 * n_pairs
    k_e = 2.0 * np.sqrt(eta) / (1.0 + eta)
    C_e = EPS_0 * (eps_above + eps_below) * _elliptic_ratio(k_e)
    if n_fingers == 2:
        return C_e / 2.0
    return (n_fingers - 3) * C_per_pair_per_m / 2.0 + 2.0 * C_per_pair_per_m * C_e / (C_per_pair_per_m + C_e)


def parallel_plate_capacitance_per_length(
    w_m: float, g_m: float, t_m: float,
    eps_above: float, eps_below: float,
    n_pairs: int,
) -> float:
    """Parallel-plate C = eps*A/d -- only good as a sanity check."""
    # Treat each gap as a parallel plate with width = metal_thickness, sep = g
    eps_eff = 0.5 * (eps_above + eps_below)
    C_per_pair_per_m = EPS_0 * eps_eff * t_m / g_m
    return n_pairs * C_per_pair_per_m


def baseline_capacitance(
    sensor: SensorConfig,
    eps_above: float,
    eps_below: float | None = None,
) -> float:
    """IDE baseline capacitance in farads."""
    if eps_below is None:
        eps_below = SUBSTRATES[sensor.substrate]["eps_r"]

    # First-harmonic correction for a finite substrate, air-backed or grounded.
    k_t = np.pi * sensor.substrate_thickness_mm / sensor.pitch_mm
    u = np.tanh(k_t)
    if sensor.ground_plane:
        eps_below = eps_below / u
    else:
        eps_back = 1.00059  # nominal backside air
        eps_below = eps_below * (eps_back + eps_below * u) / (eps_below + eps_back * u)

    eta = sensor.metallization_ratio
    L_m = sensor.finger_length_mm * 1e-3
    # Use the derived pair count so fixed-footprint mode flows through.
    n_pairs = sensor.n_pairs_per_cell

    if sensor.edge_model == "parallel-plate":
        w_m = sensor.finger_width_mm * 1e-3
        g_m = sensor.finger_gap_mm * 1e-3
        t_m = sensor.metal_thickness_um * 1e-6
        C_per_m = parallel_plate_capacitance_per_length(
            w_m, g_m, t_m, eps_above, eps_below, n_pairs
        )
    else:  # Igreja-Dias default
        C_per_m = igreja_dias_capacitance_per_length(
            eta, eps_above, eps_below, n_pairs
        )

    C = C_per_m * L_m * sensor.geometry_scale * sensor.n_cells
    return C
