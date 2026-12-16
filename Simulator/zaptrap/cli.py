"""Command line entry point: zaptrap run config.yaml [-o output_dir]."""

from __future__ import annotations
import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from . import load_config, Simulator
from .sweep import (
    run_sweep_1d, run_sweep_2d, run_monte_carlo,
)


def _result_to_dict(res) -> dict:
    return {k: v for k, v in asdict(res).items()
            if not k.startswith("_")}


def _json_safe(value):
    """Use null for unavailable/invalid values; never emit nonstandard NaN."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> int:
    p = argparse.ArgumentParser(prog="zaptrap")
    sub = p.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run a simulation from config")
    run_p.add_argument("config", type=str, help="Path to YAML config")
    run_p.add_argument("-o", "--output", type=str, default="output",
                       help="Output directory (default: output/)")

    args = p.parse_args()

    if args.cmd == "run":
        cfg_path = Path(args.config)
        cfg = load_config(cfg_path)
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)

        if cfg.sweep.mode == "1d":
            sweep = run_sweep_1d(cfg, cfg.sweep.variable, cfg.sweep.range)
            print(f"1D sweep complete: {len(sweep.x)} points.")
            data = {k: v.tolist() for k, v in sweep.outputs.items()}
            data["x"] = sweep.x.tolist()
            with open(out_dir / "results.json", "w") as f:
                json.dump(_json_safe(data), f, indent=2, allow_nan=False)
        elif cfg.sweep.mode == "2d":
            sweep = run_sweep_2d(cfg, cfg.sweep.variable, cfg.sweep.range,
                                  cfg.sweep.variable2, cfg.sweep.range2)
            print(f"2D sweep complete: {len(sweep.x)} x {len(sweep.y)} points.")
            data = {k: v.tolist() for k, v in sweep.outputs.items()}
            data["x"] = sweep.x.tolist()
            data["y"] = sweep.y.tolist()
            with open(out_dir / "results.json", "w") as f:
                json.dump(_json_safe(data), f, indent=2, allow_nan=False)
        elif cfg.sweep.mode == "monte_carlo":
            mc = run_monte_carlo(cfg, cfg.sweep.monte_carlo.n,
                                  cfg.sweep.monte_carlo.randomize,
                                  cfg.sweep.monte_carlo.seed)
            print(f"Monte Carlo complete: {mc.n} samples.")
            data = {k: v.tolist() for k, v in mc.outputs.items()}
            data["n"] = mc.n
            data["samples"] = {k: v.tolist() for k, v in mc.samples.items()}
            with open(out_dir / "results.json", "w") as f:
                json.dump(_json_safe(data), f, indent=2, allow_nan=False)
        else:
            sim = Simulator(cfg)
            res = sim.run()
            print(f"Baseline C0    = {res.C0_F*1e12:.3f} pF")
            print(f"Loaded C       = {res.C_loaded_F*1e12:.3f} pF")
            print(f"ΔC (direct)    = {res.delta_C_F*1e12:+.4f} pF")
            print(f"LC tank:  f0 = {res.f0_LC_Hz/1e3:.3f} kHz, Δf = {res.delta_f_LC_Hz:+.1f} Hz, "
                  f"σ_f = {res.sigma_f_LC_Hz:.2f} Hz, SNR = {res.snr_f_LC:.2f}")
            print(f"555 timer: f0 = {res.f0_555_Hz/1e3:.3f} kHz, Δf = {res.delta_f_555_Hz:+.1f} Hz, "
                  f"σ_f = {res.sigma_f_555_Hz:.2f} Hz, SNR = {res.snr_f_555:.2f}")
            print(f"FDC1004 (reference): Δ = {res.fdc_delta_fF:+.1f} fF, in range = {bool(res.fdc_in_range)}")
            for w in res.warnings:
                print(f"  ! {w}")
            with open(out_dir / "results.json", "w") as f:
                json.dump(_json_safe(_result_to_dict(res)), f, indent=2, allow_nan=False)

        with open(out_dir / "manifest.yaml", "w") as f:
            yaml.dump({"config_path": str(cfg_path), "name": cfg.name}, f)

        print(f"Output written to: {out_dir.resolve()}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
