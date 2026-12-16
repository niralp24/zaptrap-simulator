"""555 astable oscillator: f = 1.44 / ((R1 + 2*R2) * C_total)."""

from __future__ import annotations
from ..config import Timer555Config


def frequency(C_F: float, cfg: Timer555Config) -> float:
    """555 astable frequency (Hz), with stray capacitance added to the sensor."""
    C_total = C_F + cfg.stray_pF * 1e-12
    if C_total <= 0:
        return float("inf")
    return 1.44 / ((cfg.R1_ohm + 2 * cfg.R2_ohm) * C_total)


def sensitivity_Hz_per_F(C_F: float, cfg: Timer555Config) -> float:
    """df/dC at the operating point, useful for SNR calculations."""
    C_total = C_F + cfg.stray_pF * 1e-12
    if C_total <= 0:
        return 0.0
    return -1.44 / ((cfg.R1_ohm + 2 * cfg.R2_ohm) * C_total**2)
