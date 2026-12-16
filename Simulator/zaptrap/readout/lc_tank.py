"""LC tank oscillator: f = 1 / (2*pi*sqrt(L*C))."""

from __future__ import annotations
import numpy as np
from ..config import LCTankConfig


def frequency(C_F: float, cfg: LCTankConfig) -> float:
    C_total = C_F + cfg.stray_pF * 1e-12
    L_H = cfg.L_uH * 1e-6
    if C_total <= 0:
        return float("inf")
    return 1.0 / (2.0 * np.pi * np.sqrt(L_H * C_total))


def sensitivity_Hz_per_F(C_F: float, cfg: LCTankConfig) -> float:
    """df/dC = -f / (2C)."""
    f = frequency(C_F, cfg)
    C_total = C_F + cfg.stray_pF * 1e-12
    if C_total <= 0:
        return 0.0
    return -f / (2.0 * C_total)
