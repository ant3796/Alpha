# Alpha V2 — Step 16: Definitive static comparison

Date: 30 November 2026

## Status and provenance

PASS — 1,393/1,393 implemented checks, zero failures. Validated Windows run: Python 3.14.5, NumPy 2.4.6, SciPy 1.17.1, SymPy 1.14.0. Script SHA-256: `f35d59f82e7097beb8dbc64ef11ed9bf2fcaf542811c7b0e52dd4491d3691778`. This is a reconstructed and extended comparator, not a byte-identical recovery of the historical Step 16.

The initial run failed 40 coverage checks because its logarithmic grid did not match Step 15. The corrected implementation reads the reference grid, checks its completeness, and preserves the numerical tolerances. The validated grid is 1, 2, 5 times each power of ten from 10^-6 through 10^-2 (13 points). The 390 reference checks against Step 15 passed. See the [checks](paso16_comparador_definitivo_checks.csv) and [summary](paso16_comparador_definitivo_summary.json).

## Method

Use y=r/r_s, z=y/L, L=L_alpha/r_s, xi=1. For the Alpha profiles define C(z)=(1-chi)/z+chi*z^2 and f=1-C/L, with the C2/C3 polynomial transition; L_c=max C. Set L=L_c(1+epsilon)^(-1/3). The compared profiles are C2 Delta=1,2,4,8 and C3 Delta=4, with Hayward and Bardeen controls. Compare at equal relative critical parameter and equal metric-minimum depth. The latter uses epsilon_H=1-(1+epsilon_alpha)^(-1/2), epsilon_B=1-(1+epsilon_alpha)^(-1/3) in the implemented conventions. Compare global and common-window curvature and effective energy conditions. Curvature uses analytic derivatives; stationary points are isolated and evaluated numerically, not certified interval bounds.

182 rows represent 117 distinct geometries (Alpha rows repeat across protocols), 260 pairwise comparisons, 520 window comparisons and 56 critical fits. Width is the difference of areal-radius coordinates divided by r_s, not a proper spatial thickness.

## Benchmark: equal depth, epsilon_alpha=10^-4

| Profile | Width/r_s | abs(kappa_-)/kappa_S | K_max r_s^4 | WEC-violating radial length/r_s |
|---|---:|---:|---:|---:|
| C2 D1 | .00184503 | .0733084 | 32331.7 | .0283520 |
| C2 D2 | .00235297 | .0574037 | 26256.5 | .0378255 |
| C2 D4 | .00283602 | .0476010 | 27699.1 | .0452043 |
| C3 D4 | .00259710 | .0520498 | 26483.0 | .0523578 |
| C2 D8 | .00322068 | .0419117 | 33548.2 | .0499229 |
| Hayward | .00769769 | .0174541 | 1093.72 | 0 |
| Bardeen | .00769769 | .0174707 | 7382.60 | 0 |

Alpha has narrower trapped regions in the tested comparisons, but larger inner surface gravity and larger global peak curvature. Alpha's maximum lies in the transition; the reference models' maxima lie at the center in the benchmark. A finite-radius exactly Schwarzschild exterior is a distinctive feature. The effective NEC/WEC violation in Alpha is not removed by optimizing the transition. A relative WEC fraction should not be confused with the absolute extent of its violating region. D2 reduces peak curvature relative to D1; D4 reduces inner gravity further while retaining lower peak curvature than D1. No universal optimum is claimed.

## Critical behavior

Fits give width exponents 0.499956–0.500071, inner gravity 0.503042–0.506029, outer gravity 0.493948–0.496925 and minimum-depth magnitude 0.999964–1.000108 (minimum R² 0.999965834). A nondegenerate quadratic minimum f≈−d+b(y−y_c)^2 explains w≈2 sqrt(d/b) and kappa_hat≈2 sqrt(bd): w*kappa_hat≈4d. This is a generic double-root relation, not a new Alpha-specific universality class.

## Reproduction

From repository root, use a separate output directory:

```sh
python -u V2/paso16_comparador_definitivo.py --reference V2/paso15_optimizacion_transicion_resultados.csv --output audit/step16 --plots
```

[Results](paso16_comparador_definitivo_resultados.csv) · [Benchmark](paso16_comparador_definitivo_benchmark.csv) · [Ratios](paso16_comparador_definitivo_ratios.csv) · [Windows](paso16_comparador_definitivo_ventanas.csv) · [Fits](paso16_comparador_definitivo_ajustes.csv).

![Equal depth width](paso16_comparador_definitivo_equal_depth_width.png)

![Equal depth inner gravity](paso16_comparador_definitivo_equal_depth_kappa_minus.png)

![Equal depth curvature](paso16_comparador_definitivo_equal_depth_K_max.png)

Equal-parameter counterparts: [width](paso16_comparador_definitivo_equal_parameter_width.png), [inner gravity](paso16_comparador_definitivo_equal_parameter_kappa_minus.png), [curvature](paso16_comparador_definitivo_equal_parameter_K_max.png).

## Scope

Static effective geometry and finite-grid regression only. No proof of dynamical stability, suppression of mass inflation, or fundamental field equations. The numerical count describes implementation checks, not independent physical observations.
