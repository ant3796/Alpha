# Alpha V2 — Step 17: Static thermodynamics

Date: 30 November 2026

## Status and provenance

PASS — 7,038/7,038 checks, 732 rows, 56 fits, 15 benchmark rows. Script SHA-256: `4517daa826959c6d651790c8551e15648b8d8b2da2ec7f3d69f8e077d0a4c19e`. The Step 16 inputs and the exact validated Step 16 script are recorded in the [summary](paso17_termodinamica_estatica_summary.json). The 182 geometries/protocol records are evaluated at 1, 10, 10^6 and 10^9 solar masses, with four Schwarzschild controls. Derivatives of the metric are evaluated independently of Step 16.

## Definitions and assumptions

For the static metric ds²=−f c²dt²+dr²/f+r²dΩ² with time normalized at infinity, the outer Killing-horizon acceleration is kappa_+=c² f'(r_+)/2. The standard semiclassical temperature is T_H=hbar*kappa_+/(2*pi*c*k_B). Schwarzschild has T_S=hbar*c³/(8*pi*G*M*k_B). Thus T_H/T_S=kappa_+/kappa_S. Conditional area entropy is S_BH=k_B*c³*A/(4*G*hbar), A=4*pi*r_+², so S_BH/S_S=y_+².

At fixed dimensionless shape parameters, T_H∝M^-1, S_BH∝M² and the path-specific response C=d(Mc²)/dT_H=−Mc²/T_H. Both C and its Schwarzschild counterpart are negative; their plotted ratio is positive. This is not a fixed physical regularization scale or an evaporation path.

## Benchmark: equal depth, 10 solar masses, epsilon_alpha=10^-4

| Model | T (K) | T/T_S | S_BH/S_S | C/C_S |
|---|---:|---:|---:|---:|
| C2 D1 | 4.393827e-10 | .0712119 | .983314 | 14.0426 |
| C2 D2 | 3.450570e-10 | .0559243 | .970848 | 17.8813 |
| C2 D4 | 2.864554e-10 | .0464266 | .954194 | 21.5394 |
| C3 D4 | 3.123822e-10 | .0506286 | .960626 | 19.7517 |
| C2 D8 | 2.522764e-10 | .0408871 | .936086 | 24.4576 |
| Hayward | 1.060477e-10 | .0171874 | .449581 | 58.1820 |
| Bardeen | 1.059483e-10 | .0171713 | .300500 | 58.2367 |
| Schwarzschild | 6.170074e-9 | 1 | 1 | 1 |

Alpha retains near-Schwarzschild area while its temperature is strongly suppressed on these near-critical branches. Hayward and Bardeen have lower temperatures still at equal depth. Fitted temperature exponents 0.493948–0.496925 (minimum R² 0.999965834) reproduce the outer surface-gravity scaling from Step 16, as required by proportionality; T→0 as epsilon→0+ at fixed mass. The fixed-shape response diverges negatively in that comparison, not along a fixed-curvature mass trajectory.

The simple work-free ADM first-law diagnostic at fixed shape is F=T_H*dS_BH/d(Mc²)=(T_H/T_S)*(S_BH/S_S). For C2 D4, F≈0.04430, versus 1 for Schwarzschild. This is investigated in Step 18.

## Reproduction

```sh
python -u V2/paso17_termodinamica_estatica.py --reference V2/paso16_comparador_definitivo_resultados.csv --output audit/step17 --plots
```

[Results](paso17_termodinamica_estatica_resultados.csv) · [Benchmark](paso17_termodinamica_estatica_benchmark.csv) · [Fits](paso17_termodinamica_estatica_ajustes.csv) · [Checks](paso17_termodinamica_estatica_checks.csv).

![Temperature](paso17_termodinamica_estatica_equal_depth_T_ratio.png)

![Area entropy](paso17_termodinamica_estatica_equal_depth_S_BH_ratio.png)

![Heat capacity ratio](paso17_termodinamica_estatica_equal_depth_C_fixed_dimensionless_ratio_to_Schw.png)

Equal-parameter counterparts: [temperature](paso17_termodinamica_estatica_equal_parameter_T_ratio.png), [entropy](paso17_termodinamica_estatica_equal_parameter_S_BH_ratio.png), [capacity](paso17_termodinamica_estatica_equal_parameter_C_fixed_dimensionless_ratio_to_Schw.png).

## Scope

The area law is an assumption, not a Wald entropy derivation. No flux, greybody factors, first-law closure, backreaction, evaporation trajectory or stable remnant has been established by this step.
