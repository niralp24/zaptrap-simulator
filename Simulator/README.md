# ZapTrap simulator

Predicts capacitance and ideal LC/555 oscillator response to captured
microplastic on a four-cell Metrohm DropSens DRP-PW-4XIDEAU40-U50
interdigitated-electrode (IDE) chip with a 10 micrometer porous PTFE electret.
These are model predictions; no chip-specific calibration, capture efficiency
or measured noise dataset is included.

## Install

Requires Python 3.10+.

```sh
python -m pip install -e '.[dev]'
```

Or run `make setup` (host user-site install) or `make setup-venv`. `make help`
lists all targets.

## Run

```sh
python -m pytest -q                                      # test suite
python -m examples.run_all_demos --list                  # list simulations
python -m examples.run_all_demos --run loading-sweep     # one simulation
python -m examples.run_all_demos                         # all simulations
python -m examples.check_values                          # verify CSVs, write REFERENCE_VALUES.md
python output/graphs/paper_figures.py                    # paper Figures 1-7 and 9
```

The generic CLI runs any config and writes JSON:

```sh
zaptrap run configs/sweep_1d_loading.yaml -o out/
```

## Configuration

`configs/default.yaml` defines the shared chip, electret, particle,
environment, readout and noise parameters. Other scenarios inherit it with
`extends: default.yaml` and override only what changes. Python dataclass
defaults match the default YAML operating point, and a test enforces this.

## Outputs

Each demo writes CSVs and PNGs under `output/`.
`output/graphs/paper_figures.py` draws Figures 1-7 and 9 of the paper into
`output/paper_figures/`. The other scripts in `output/graphs/` draw alternative
versions of these plots. All of them use the model or the saved CSVs.
`output/provenance.json` records hashes of the source, configs and CSVs; the
figure scripts reject stale CSVs, so re-run the demos after changing the
physics or configs. A representative operating point is in
[REFERENCE_VALUES.md](REFERENCE_VALUES.md).

Column suffixes give units: capacitance in `_F`/`_pF`, frequencies and shifts
in `_Hz`, sensitivities in `_Hz_per_mg`, and LOD in `_mg`. Key fields:

| Field | Meaning |
|---|---|
| `C0_F` | Electret baseline, without particles or surface film |
| `C_loaded_F` | Loaded stack, including any surface water |
| `delta_C_F`, `delta_f_*_Hz` | Total shift from the baseline (`f_loaded - f_baseline`; added capacitance gives a negative shift) |
| `particle_delta_*` | Shift from a matched, same-environment water blank |
| `sigma_f_*_Hz` | Modeled single-window uncertainty |
| `snr_f_*` | Blank-corrected particle shift divided by sigma |
| `lod_3sigma_mg_*` | Mass at which the forward model's signal reaches 3 sigma |
| `readout_valid_*` | Ideal oscillator still valid under the salt-leakage screen |

NaN LOD means noise disabled, invalid readout, or no threshold crossing up to
100 mg. It does not mean a zero detection limit.

## Limitations

- Material properties, cell dimensions, porosity, stray capacitance and noise
  are assumptions that need bench measurement.
- The IDE model uses conformal-mapping strip terms with first-harmonic layer
  weighting and substrate corrections. It is not a full FEM solution, and it
  warns about thin or grounded substrates.
- Oscillators are ideal (Thomson LC resonance, datasheet 555 formula). Active
  circuit behavior, parasitics and phase noise are not simulated.
- Capture efficiency, particle trajectories and inversion from measured
  frequency are not modeled. The configured particle mass is the captured
  mass.

[THEORY_AND_PROVENANCE.md](THEORY_AND_PROVENANCE.md) gives the formulas, input
sources and uncertainty for each model step.

## License

MIT. See [LICENSE](../LICENSE).
