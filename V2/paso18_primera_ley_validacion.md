# Alpha V2 — Step 18: Conditional first-law diagnostics

Date: 30 November 2026

## Status and provenance

PASS — 21,553/21,553 checks, 1,980 records, 39 benchmark rows, 182 scale-variation records, 14 integrability contours. Script SHA-256: `935dd559b4dc4e73464c545a6b40d34ce6a31f66a97561e9419dcf1508f4df78`. The [summary](paso18_primera_ley_summary.json) records the Step 16/17 inputs. Polynomial mass fractions, analytic derivatives, exterior quadrature and five-point finite differences with step refinement are used. The maximum absolute normalized analytic ADM balance residual in the supplied results is 3.411e-13.

## Effective horizon identity

Assume Einstein effective stress tensor and conditional area entropy. With f=1−2Gm(r)/(c²r), at the outer horizon E_H=m(r_+)c²=c⁴r_+/(2G). Let E_ext=Mc²−E_H be the exterior Misner–Sharp mass difference, not a proper-volume energy integral. With V_H=4*pi*r_+³/3, the effective radial pressure is p_r=c⁴(r_+f'−1)/(8*pi*G*r_+²). Hence

$$dE_H=T_HdS_{BH}-p_r dV_H,$$

$$dE_{ADM}=T_HdS_{BH}-p_r dV_H+dE_{ext}.$$

The second identity follows by adding dE_ext to the first. It is not an independent covariant phase-space or action-derived first law. No new parameter has been fitted to close the balance.

## Scale paths

For a fixed profile with physical regularization length ell, let p=d ln ell/d ln M and y=r_+/r_s. The tested paths are p=1 (fixed dimensionless shape), p=0 (fixed physical length), and p=1/3 (fixed Alpha trigger curvature, Alpha only). Differentiating the horizon condition gives

$$F_p=\frac{T_HdS_{BH}}{dE_{ADM}}=(1-p)y+p\widehat\kappa_+y^2.$$

### Equal depth, 10 solar masses, epsilon_alpha=10^-4

| Profile | F (p=1) | F (p=0) | F (p=1/3) |
|---|---:|---:|---:|
| C2 D1 | .070024 | .991622 | .684422 |
| C2 D2 | .054294 | .985316 | .674975 |
| C2 D4 | .044300 | .976828 | .665986 |
| C3 D4 | .048635 | .980115 | .669622 |
| C2 D8 | .038274 | .967515 | .657768 |
| Hayward | .007727 | .670508 | — |
| Bardeen | .005160 | .548178 | — |

For C2 D4 at p=1, normalized terms are 0.04429994 (thermal), 0.93252841 (radial work), and 0.02317165 (exterior differential), summing to one. At p=0 they are approximately 0.97683, +20.56256 and −20.53939. Large opposite terms reflect sensitivity of the horizon radius close to extremality, not divergent stored energy. A closer value of F to one is not physical justification for selecting a scale path.

## Integrability

On the two-parameter static family (M,epsilon), T=a(epsilon)/M. Then dE/T=(Mc²/a(epsilon))dM, and its exterior derivative is generally nonzero when a' is nonzero. The 14 regular-geometry rectangular contours from M0 to 1.1 M0 and epsilon=10^-5 to 10^-4 all have nonzero normalized integrals, whereas the Schwarzschild control is zero. A work-free entropy obtained by integrating dE/T along one path is therefore not a general state function on the tested family. This does not exclude other thermodynamic formulations with physically derived charges and work terms.

## Reproduction

```sh
python -u V2/paso18_primera_ley.py --reference V2/paso17_termodinamica_estatica_resultados.csv --output audit/step18 --plots
```

[Results](paso18_primera_ley_resultados.csv) · [Benchmark](paso18_primera_ley_benchmark.csv) · [Scale variation](paso18_primera_ley_variacion_escala.csv) · [Integrability](paso18_primera_ley_integrabilidad.csv) · [Checks](paso18_primera_ley_checks.csv).

![Balance](paso18_primera_ley_balance.png)

![Fixed dimensionless](paso18_primera_ley_fixed_dimensionless.png)

![Fixed physical scale](paso18_primera_ley_fixed_physical_scale.png)

![Fixed trigger](paso18_primera_ley_fixed_K_alpha.png)

## Scope

The ADM work-free law does not close under the tested assumptions; the geometric horizon identity and ADM decomposition do close. No fundamental action, physical work-charge identification, Wald entropy or dynamical evolution is derived.
