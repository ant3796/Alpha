# Alpha V2 — Step 19: Static mass sequences and critical scale

Date: 30 November 2026

## Status and provenance

PASS — 15,340/15,340 checks, 2,330 records, five critical configurations and 15 critical fits. Script SHA-256: `69d6272dfd546157f7649ce03ad39e132f8f97d3493564693a0140a9bd7e64b4`. The [summary](paso19_evolucion_masa_summary.json) records all 18 upstream input hashes (Steps 16–18). The validated Windows environment is Python 3.14.5, NumPy 2.4.6, SciPy 1.17.1, SymPy 1.14.0 and Matplotlib 3.10.9.

## Method and scale choices

Define r_s=2GM/c², ell=(12 r_s²/K_alpha)^(1/6), L=ell/r_s, and L_c=max C(z), with f=1−C(z)/L. At fixed K_alpha=K0>0,

$$M_c=\frac{c^2}{2G}\left(\frac{12}{K_0L_c^6}\right)^{1/4},\qquad x=M/M_c,\qquad L=L_c x^{-2/3},\qquad \epsilon=x^2-1.$$

For fixed shape, K_alpha∝M^-4 and L is constant, here anchored at epsilon=10^-4. The mass M_c on this latter path is only a plotting reference. At fixed K0, x>1 has two horizons, x=1 a degenerate horizon, x<1 no horizons. No horizon temperature is assigned to the horizonless branch. The extremal value T=0 denotes the limit from the nonextremal branch. The five-point derivative check and stationary-point isolation test temperature extrema; the response is C=d(Mc²)/dT along the chosen path.

The illustrative threshold K0=9.459355499449133e-18 m^-4 is chosen so that C2 D4 has M_c=10 solar masses. It is not an observational or fundamental calibration.

## Critical configurations

| Profile | M_c/M_sun | M_T/M_c | T_max (K) | x at exact exterior horizon | K_max/K0 |
|---|---:|---:|---:|---:|---:|
| C2 D1 | 10.924060 | 1.033376 | 5.453669e-9 | 1.040238 | 3154.21 |
| C2 D2 | 10.564438 | 1.056426 | 5.495971e-9 | 1.075648 | 2928.53 |
| C2 D4 | 10.000000 | 1.085505 | 5.604264e-9 | 1.136362 | 3848.25 |
| C3 D4 | 9.859601 | 1.077671 | 5.718857e-9 | 1.152543 | 3893.39 |
| C2 D8 | 9.219429 | 1.112986 | 5.847391e-9 | 1.232573 | 6451.36 |

Each fixed-K0 profile has one temperature maximum in the transition, before L reaches 1. For x>=L_c^(3/2), the outer horizon lies in the exactly Schwarzschild region and its radius and temperature coincide with Schwarzschild. On the fixed-K0 path, C>0 for 1<x<x_T, C has a pole at x_T and C<0 above x_T. The recorded classifications are 591 positive, 529 negative, five poles, five extremal limit-only rows and 35 horizonless rows; all 1,165 autosimilar records have negative capacity.

At fixed K0, using delta_M=x−1, the fitted exponents are 0.497459–0.497862 for T, 0.500001–0.500015 for width/r_s, and 0.504311–0.505163 for positive C; minimum R²=0.999978225. These are consistent with square-root scaling from a nondegenerate double root. In particular T→0 and C→0+ as M→M_c+; C is a path response rather than a proof of thermal or dynamical stability.

The curvature maximum is proportional to K0 for fixed profile and fixed trigger, but exceeds it by factors listed above. K_alpha is a trigger, not a strict upper bound equal to K_alpha. In the autosimilar family K_max∝M^-4. M_c∝K0^-1/4 follows analytically; the absolute mass cannot be fixed without a physical scale prescription.

## Reproduction

```sh
python -u V2/paso19_evolucion_masa.py --reference V2/paso18_primera_ley_resultados.csv --output audit/step19 --plots
# Optional independent scale test; do not overwrite validated outputs:
python -u V2/paso19_evolucion_masa.py --reference V2/paso18_primera_ley_resultados.csv --K0 1e-14 --output audit/step19_K0_alt
```

[Results](paso19_evolucion_masa_resultados.csv) · [Critical configurations](paso19_evolucion_masa_criticos.csv) · [Fits](paso19_evolucion_masa_ajustes.csv) · [Checks](paso19_evolucion_masa_checks.csv).

![Temperature](paso19_evolucion_masa_temperature.png)

![Heat capacity](paso19_evolucion_masa_heat_capacity.png)

![Horizons](paso19_evolucion_masa_horizons.png)

![Curvature](paso19_evolucion_masa_curvature.png)

## Scope

This establishes extremal static candidates at finite mass with zero limiting temperature under a fixed trigger, not the formation of stable remnants. There is no time-dependent flux, greybody calculation, evaporation law, backreaction or stability demonstration. A Planck-scale extrapolation is not semiclassically controlled. The plot's x=1 reference applies to the fixed-K0 path only; the autosimilar horizons persist across that reference mass. Floating-point check identifiers may differ between platforms; compare numerical diagnostics, not the textual representation of sampled floats.
