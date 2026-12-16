# Theory, provenance and uncertainty

The formulas below distinguish physical laws from model approximations.
Reproducing a CSV verifies implementation consistency, not hardware accuracy.

## Constants

EPS_0 = 8.8541878128e-12 F/m (CODATA 2018). Boltzmann constant
1.380649e-23 J/K, elementary charge 1.602176634e-19 C and Avogadro constant
6.02214076e23 mol^-1 use the exact SI definitions. Reference temperature is
295.15 K (22 C), a selected operating condition. SI conversions are 1 pF=1e-12 F,
1 fF=1e-15 F, 1 mg=1e-6 kg, 1 micrometer=1e-6 m and 1 mm²=1e-6 m².

## Particle slab and dielectric mixing

Equivalent spherical particle volume is `(pi/6)*d³`; projected area is
`shape_factor*(pi/4)*d²`. Shape factors sphere=1, fragment=0.7 and fiber=0.3
are placeholders, not validated fragment/fiber geometry. Count and total solid
volume use polymer density; this volume is conserved by the equivalent slab.

Slab height is `max(mean_particle_height, V/(area*packing_limit))`. Solid fill
is `V/(area*height)`; projected coverage is independent. This continuous slab
does not reconstruct sphere cross sections or a measured vertical distribution.
Density and dimensions require measurement for quantitative inference.

Bruggeman mixing solves `sum(phi_i*(eps_i-eps)/(eps_i+2*eps))=0` for isotropic
phases. It is an effective-medium approximation. Linear volume mixing is the
Wiener upper bound and is available explicitly, not described as exact for
particles in a fringing field. Multi-polymer fractions are volume fractions;
the declared Mediterranean mass fractions sum to an exact 0.05 mg loading.

## Field and capacitance

For alternating fingers the first spatial harmonic has period `2*pitch`.
Amplitude decays as `exp(-pi*z/pitch)`; squared field energy decays twice as
fast, giving `h_energy=pitch/(2*pi)`. A layer contributes
`exp(-bottom/h_energy)-exp(-top/h_energy)`. This first-harmonic approximation
does not solve dielectric-interface boundary conditions or higher harmonics.

The finite IDE strip uses interior/exterior conformal-mapping terms:

```
eta = w/(w+g)
ki = sin(pi*eta/2); ke = 2*sqrt(eta)/(1+eta)
CI = eps0*(eps_above+eps_below)*K(ki)/K(ki')
CE = eps0*(eps_above+eps_below)*K(ke)/K(ke')
C/length = (n_fingers-3)*CI/2 + 2*CI*CE/(CI+CE)
```

The two-finger limit is CE/2. Each cell has its own exterior terms; cells add
in parallel. SciPy `ellipk` takes squared modulus. Complete pairs are floored
to fit the estimated footprint; no fractional fingers are fabricated by the model.
See [official qpdk model documentation](https://gdsfactory.github.io/quantum-rf-pdk/_modules/qpdk/models/capacitor.html)
for the finite-strip combination and [Igreja–Dias publication record](https://novaresearch.unl.pt/en/publications/analytical-evaluation-of-the-interdigital-electrodes-capacitance--2/).

**This implementation is not the full Igreja–Dias finite multilayer solution.**
Approximate upper-layer weighting remains. Substrate thickness and backside
boundary use a derived first-harmonic slab input admittance. With
`u=tanh(pi*t/pitch)`, an air-backed slab has effective below epsilon
`eps_sub*(eps_air+eps_sub*u)/(eps_sub+eps_air*u)`; a grounded slab uses
`eps_sub/u`. These recover the air-backed zero-thickness and substrate
infinite-thickness limits. They are not a full finite-strip multilayer solution.
A ground plane or substrate thinner than five energy lengths produces an
approximation warning. The 5 mm cell dimensions,
metal thickness and substrate epsilon are estimates, so an optimum is conditional.

The prototype PCB baseline scale is empirically refitted to the user-supplied
108.85 pF anchor after model corrections. It has no independent sidewall/lead
decomposition, no supplied raw bench trace, and does not validate delta C.
The commercial chip stays unscaled because it has no bench anchor.

## Environmental equations

Water uses the original [Malmberg–Maryott NBS equation](https://nvlpubs.nist.gov/nistpubs/jres/56/jresv56n1p1_A1b.pdf):
`eps=87.740-0.40008*T+9.398e-4*T²-1.410e-6*T³`, for 0–100 C.
This is static permittivity, not a saline complex RF dielectric model.

Air uses density scaling of the nominal susceptibility 0.00059 at 22 C,
101.3 kPa. Humidity is not modeled separately in this approximation. Humidity
effects in electret uptake and the noise budget remain separate assumptions.

Humidity uptake is expressed in **weight percent**, divided by 100 before
converting water mass to pore-volume saturation. Pore saturation and surface
film thickness dry with the same assumed first-order law. The humidity factor
has a floor of 0.05; behavior at saturated humidity is an approximation.
Charge decay follows an assumed stretched exponential; reported charge does
not calculate capture efficiency. Loading means already captured plastic.

## Oscillators, noise and LOD

LC: `f=1/(2*pi*sqrt(L*(C+stray)))`. 555:
`f=1.44/((R1+2*R2)*(C+stray))`, following the
[TI LMC555 datasheet](https://www.ti.com/lit/gpn/LMC555).
Their small-signal fractional sensitivities are approximately
`-delta_C/(2*C_total)` and `-delta_C/C_total` respectively; these are not
exact finite-change identities, and C_total includes stray.

Common capacitance drift and jitter combine in Hz by RSS. Noise coefficients,
measurement-window environmental fluctuations and independent-jitter averaging
are assumptions. A phase-noise density alone is insufficient to determine
integrated oscillator jitter without its spectrum and measurement filter.

LOD solves the nonlinear blank-corrected forward model at three sigma; no
plotting-grid approximation or endpoint sensitivity extrapolation is used.
Disabled noise, invalid wet circuits or unreachable crossings return NaN.
FDC1004 step size alone neither rejects nor validates it for this application;
real noise, bandwidth and repeatability need separate evaluation.

## Input provenance register

| Inputs | Provenance/status |
|---|---|
| Four gold IDE cells; 40 micrometer line/gap | Confirmed by Metrohm product page |
| 16×16 mm chip; 0.175 mm thickness | Current product-page value; brochure instead says 0.2 mm |
| Cell width/digit length 5×5 mm; 0.15 micrometer metal | Estimates, not supplier-confirmed here |
| All POLYMERS epsilon/loss/density entries | Nominal engineering values; no per-entry measurement/source supplied |
| All SUBSTRATES epsilon/loss entries | Nominal engineering values; white-plastic epsilon 2.5 is a placeholder |
| All ELECTRETS epsilon/loss/density/porosity/charge/decay/uptake/contact-angle entries | Nominal or assumed values; none validated for the actual film |
| 10 micrometer PTFE; age 7 days; packing 0.55 | Selected operating inputs; film porosity assumed |
| Inductance/resistance, Q, lead strays | Design assumptions; require actual component/lead characterization |
| Temperature/humidity drift, vibration and oscillator jitter | Unmeasured noise assumptions, no fabricated confidence bounds |
| 108.85 pF prototype baseline | User-supplied anchor; raw bench data absent |
| Mediterranean mixture fractions | Scenario inputs; environmental representativeness not established by the simulation |

No numeric uncertainty intervals are assigned without evidence. Results are
conditional predictions, not experimentally validated calibration constants.
Resolve supplier thickness using the purchased part's specification; the chosen
0.175 mm follows the [current Metrohm page](https://www.metrohm.com/zh_cn/products/d/rp-p/drp-pw-4xideau40-u50.html), while the
[technical brochure](https://www.metrohm.com/content/dam/metrohm/shared/documents/brochures/8000/80005422EN.pdf)
provides the conflicting nominal thickness.
