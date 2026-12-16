"""FDC1004 direct capacitance readout: quantized digital value."""

from __future__ import annotations
import numpy as np
from ..config import FDC1004Config


def digital_code_fF(C_F: float, cfg: FDC1004Config) -> float:
    """FDC1004 reading in fF after the CAPDAC offset, quantized to 0.5 fF."""
    C_fF = C_F * 1e15
    offset_fF = cfg.capdac_offset_pF * 1000.0
    reading_fF = C_fF - offset_fF
    # Quantize
    reading_fF = np.round(reading_fF / cfg.resolution_fF) * cfg.resolution_fF
    # Clip to range
    full_scale_fF = cfg.full_scale_pF * 1000.0
    reading_fF = np.clip(reading_fF, -full_scale_fF, full_scale_fF)
    return float(reading_fF)
