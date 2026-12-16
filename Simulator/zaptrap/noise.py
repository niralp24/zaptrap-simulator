"""Noise model: common capacitance drift plus readout-specific jitter or quantization."""

from __future__ import annotations
import numpy as np

from .config import NoiseConfig, EnvironmentConfig, ReadoutConfig

# Assumed environmental fluctuation during one measurement window (~5 min).
DELTA_T_C_PER_MEASUREMENT = 0.2
DELTA_RH_PCT_PER_MEASUREMENT = 0.5


def common_sigma_fF(C0_fF: float, noise: NoiseConfig,
                    averaging_samples: int = 64) -> dict[str, float]:
    """Common capacitance noise (fF); drift doesn't average down, vibration does."""
    contributions: dict[str, float] = {}
    if not noise.enable:
        contributions["common"] = 0.0
        return contributions

    contributions["temperature"] = abs(
        C0_fF * noise.temperature_drift_ppm_per_C * 1e-6 * DELTA_T_C_PER_MEASUREMENT)
    contributions["humidity"] = abs(
        (C0_fF * noise.humidity_drift_ppm_per_pctRH * 1e-6
         + noise.humidity_drift_fF_per_pctRH) * DELTA_RH_PCT_PER_MEASUREMENT)
    avg = max(1, averaging_samples)
    contributions["vibration"] = float(noise.vibration_sigma_fF) / np.sqrt(avg)
    contributions["common"] = float(np.sqrt(sum(v**2 for v in contributions.values())))
    return contributions


def measurement_sigma_fF(
    C0_fF: float,
    noise: NoiseConfig,
    env: EnvironmentConfig,
    readout: ReadoutConfig,
    stray_fF: float | None = None,
) -> dict[str, float]:
    """Capacitance-domain noise budget (fF) for the selected readout mode."""
    if not noise.enable:
        return {"total": 0.0}

    avg = max(1, readout.averaging_samples)
    contributions = common_sigma_fF(C0_fF, noise, avg)
    contributions.pop("common")

    if readout.mode == "fdc1004":
        # Quantization sigma = LSB / sqrt(12) for uniform distribution
        contributions["quantization"] = (readout.fdc1004.resolution_fF
                                         / np.sqrt(12.0) / np.sqrt(avg))
    elif readout.mode == "timer_555":
        C_total = C0_fF + (stray_fF if stray_fF is not None
                           else readout.timer_555.stray_pF * 1000.0)
        # dC/C = -df/f for the 555, so C-equivalent = C_total x jitter
        contributions["timer_jitter"] = float(
            C_total * noise.timer_555_jitter_frac / np.sqrt(avg))
    elif readout.mode == "lc_tank":
        C_total = C0_fF + (stray_fF if stray_fF is not None
                           else readout.lc_tank.stray_pF * 1000.0)
        # dC/C = -2 df/f for the LC tank, so C-equivalent = 2 x C_total x jitter
        contributions["lc_phase_noise"] = float(
            2.0 * C_total * noise.lc_jitter_frac / np.sqrt(avg))

    total = float(np.sqrt(sum(c**2 for c in contributions.values())))
    contributions["total"] = total
    return contributions


def frequency_sigma_Hz(
    f0_Hz: float,
    dfdC_Hz_per_F: float,
    sigma_C_common_fF: float,
    readout_kind: str,
    noise: NoiseConfig,
    averaging_samples: int = 64,
) -> dict[str, float]:
    """Oscillator frequency noise (Hz): drift through df/dC plus jitter, combined RSS."""
    if not noise.enable:
        return {"drift_Hz": 0.0, "jitter_Hz": 0.0, "sigma_f_Hz": 0.0}

    if readout_kind == "timer_555":
        jitter_frac = noise.timer_555_jitter_frac
    elif readout_kind == "lc_tank":
        jitter_frac = noise.lc_jitter_frac
    else:
        jitter_frac = 1e-4   # fallback: 100 ppm

    avg = max(1, averaging_samples)
    drift_Hz = abs(dfdC_Hz_per_F) * sigma_C_common_fF * 1e-15
    jitter_Hz = abs(f0_Hz) * jitter_frac / np.sqrt(avg)
    sigma_f = float(np.sqrt(drift_Hz**2 + jitter_Hz**2))
    return {"drift_Hz": float(drift_Hz), "jitter_Hz": float(jitter_Hz),
            "sigma_f_Hz": sigma_f}


def frequency_snr(
    f0_Hz: float,
    delta_f_Hz: float,
    dfdC_Hz_per_F: float,
    sigma_C_common_fF: float,
    readout_kind: str,
    noise: NoiseConfig,
    averaging_samples: int = 64,
) -> dict[str, float]:
    """Frequency-domain SNR |delta_f| / sigma_f; depends on dC/C0, not sensor size."""
    if not noise.enable:
        return {"sigma_f_Hz": 0.0, "drift_Hz": 0.0, "jitter_Hz": 0.0,
                "snr_f": float("inf"), "f0_Hz": f0_Hz, "delta_f_Hz": delta_f_Hz}

    fs = frequency_sigma_Hz(f0_Hz, dfdC_Hz_per_F, sigma_C_common_fF,
                            readout_kind, noise, averaging_samples)
    sigma_f = fs["sigma_f_Hz"]
    snr = abs(delta_f_Hz) / sigma_f if sigma_f > 0 else float("inf")
    return {
        "sigma_f_Hz": sigma_f,
        "drift_Hz": fs["drift_Hz"],
        "jitter_Hz": fs["jitter_Hz"],
        "snr_f": float(snr),
        "f0_Hz": float(f0_Hz),
        "delta_f_Hz": float(delta_f_Hz),
    }
