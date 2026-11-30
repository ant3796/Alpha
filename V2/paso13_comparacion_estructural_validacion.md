# Alpha V2 — Step 13: Structural comparison

**Date:** 2026-11-30  
**Status:** PASS — 31/31 implemented numerical checks; repository publication pending.  
**Baseline:** `762b0a0` (Step 12 structural benchmark).  
**Scope:** Alpha C2, Hayward and Bardeen; static effective geometries.

## 1. Provenance and environment

Step 13 is a reproducible reconstruction, not a byte-identical recovery of the historical Step 13. The script imports the existing metric functions from `paso10_comparacion_modelos_regulares.py` without modifying earlier files. The historical spurious curvature peaks are not deliberately reproduced. The author executed `python -u .\V2\paso13_comparacion_estructural.py --plots` under Windows, Python 3.14.5, from the repository at commit `762b0a0`. NumPy, SciPy and Matplotlib are required; their precise versions were not printed in this execution. The uploaded script matches the previously supplied script byte-for-byte (SHA-256 `cdeefd6c0fcf9381fc6f1acdc174d5795f044819f225aaa1da2e76d612dc812f`). The original PNG was generated locally; a WebP rendering was supplied for review.

## 2. Methodology

Use y=r/rs, rs=2GM/c². For Alpha C2, Delta=xi=1, k_c=26.819100568477552 and k=k_c(1+epsilon). For Hayward and Bardeen, p_c=2/(3 sqrt(3)) in the Step 10 conventions and p=p_c(1-epsilon). Hayward has f=1-y²/(y³+p²); Bardeen has f=1-y²/(y²+p²)^(3/2). Alpha uses the compact quintic mass profile of Step 10.

The 13 epsilon values are 1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3 and 1e-2. There are 39 model/epsilon pairs. Equal relative parameter distance is a convention, not an invariant physical distance from extremality.

For Alpha, the minimum is found by bounded minimization inside the transition. For Hayward and Bardeen the minimum location is analytic. Roots are bracketed on either side of the minimum and solved with Brent's method. Slopes at the roots use the centered five-point stencil with h=1e-6; kappa/kappa_Schw=|df/dy|. A sampled sign check on [1e-4,6] supplements the root checks.

At each epsilon the common comparison window is the Alpha transition, excluding 3h at both ends, with h=1e-4 and 20,000 uniformly spaced samples in y. All three models use that identical interval, spacing and five-point stencil. The window changes with epsilon. Curvature is Khat=K rs^4=f_yy²+4(f_y/y)²+4((1-f)/y²)². Energy conditions use the effective eigenvalues rho=(1-f-y f_y)/y², p_r=-rho, p_t=f_y/y+f_yy/2, up to a common positive factor. Fractions are point-count fractions, not proper-volume fractions. Radial NEC is saturated by construction. The full sampled Alpha estimate combines analytic core and exterior values, transition samples and additional samples near the joins. For Hayward and Bardeen stable analytic curvature is sampled on [0,6] with 60,001 uniform points augmented with common-window samples. The exterior deviation is max |f-(1-1/y)| sampled over [L_alpha/rs,5] with 20,000 points for each model.

## 3. Benchmark at epsilon=1e-4

| Metric | Alpha C2 | Hayward | Bardeen |
|---|---:|---:|---:|
| Critical y | 0.990725487427 | 0.666666666667 | 0.544331053952 |
| y_minus | 0.989776641720 | 0.661208576457 | 0.537659986962 |
| y_plus | 0.991621667168 | 0.672095126973 | 0.550993048686 |
| Width / rs | 0.001845025448 | 0.010886550516 | 0.013333061725 |
| kappa_minus / kappa_Schw | 0.073308372585 | 0.024764153376 | 0.030454694479 |
| kappa_plus / kappa_Schw | 0.071211907926 | 0.024230767809 | 0.029556417943 |
| Khat max common window | 32331.722779 | 6.289275 | 5.451289 |
| Khat max sampled full | 32331.722779 | 1093.937509 | 7385.555225 |
| y of full sampled maximum | 0.924546134171 | 0 | 0 |
| Tangential NEC fraction | 0.748200 | 1 | 1 |
| WEC fraction | 0.748200 | 1 | 1 |
| DEC fraction | 0.020150 | 0 | 0 |
| SEC fraction | 0.738300 | 1 | 1 |
| Exterior deviation | 0 | 0.117289787 | 0.174374353 |

Common window: [0.9149091278477897, 1.0263140350464792]. Alpha core curvature is approximately 20.50067 and the exact Schwarzschild curvature at the outer join is approximately 10.25034, from Step 12. The largest sampled curvature is in the transition, not the core.

## 4. Near-critical fits

Fit log10(quantity)=p log10(epsilon)+log10(C) for the ten points in [1e-6,1e-3]. Use absolute f_min.

| Model | p_width | p_kappa_minus | p_abs_f_min |
|---|---:|---:|---:|
| Alpha C2 | 0.5000707302 | 0.5054953300 | 0.9999639249 |
| Hayward | 0.4999929818 | 0.5043762331 | 1.0000902524 |
| Bardeen | 0.4999779424 | 0.5060290352 | 1.0001083053 |

All nine R² values exceed 0.99996. The behavior is consistent with the generic splitting of a nondegenerate double root, not a unique prediction of Alpha. The amplitudes and finite-epsilon corrections differ.

## 5. Numerical acceptance and additional CSV audit

The local run reported 31/31 PASS: seven checks for each model (critical residual, horizonless-side sample, 13 horizon pairs, finite curvature and energy fractions in range, three exponents), nine Step 12 regression checks, and one sampled exterior equality check for Alpha across the sweep. Exponent tolerances are 0.02 for width and abs(f_min), 0.03 for kappa_minus, with R²>0.999. The largest root residual among the 39 cases is 4.440892098500626e-16. All sampled sign flags are true. The Alpha critical residual is +3.4416913763379853e-15.

A separate review of the uploaded CSV files verified 39 unique model/epsilon pairs, 31 PASS entries, exact agreement of the three benchmark records with the results CSV, identical window parameters per epsilon across all models, and independently recalculated all nine fits (exponents, prefactors and R² agreed within 1e-12 relative/absolute numerical tolerance). This is a data-level audit, not an independent rerun of the complete metric computation.

## 6. Comparative interpretation

At epsilon=1e-4 Alpha's width is approximately 5.90 times smaller than Hayward's and 7.23 times smaller than Bardeen's. Alpha has approximately 2.96 times Hayward's inner surface gravity and 2.41 times Bardeen's. These orderings hold at all 13 sampled epsilon values. Alpha's full sampled curvature is approximately 29.56 times Hayward's and 4.38 times Bardeen's at the benchmark. Alpha has the higher maximum in both the common window and full sampled comparison across all 13 epsilon values. Its sampled full maximum ranges from 32325.32 to 32974.99. The WEC fractions remain 0.7482, 1 and 1 respectively throughout the sweep. Alpha preserves exact Schwarzschild exterior by construction and zero sampled deviation in all 13 cases.

The comparison identifies a trade-off: compact localization and exact exterior in Alpha coexist with higher transition curvature, higher inner surface gravity and local WEC violations. This motivates a later transition optimization, without establishing global superiority or dynamical stability.

## 7. Limitations and next step

- Equal epsilon is parameterization dependent. A future complementary comparison at equal invariant compactness excess (max(C)-1=|f_min| in spherical symmetry) or equal normalized width or surface gravity would answer different questions.
- The common window is outside the outer horizons of Hayward and Bardeen at all sampled cases, but spans the transition and both horizons of Alpha. It is not an equivalent physical transition zone in all three geometries. Do not extrapolate energy fractions to the whole spacetime or equate them with proper-volume fractions. The historical Step 13 window was not fully recovered; historical WEC and local curvature values are not directly comparable.
- The recorded full-domain maxima are sampled estimates, not certified global bounds. The Alpha finite-difference estimates near joins need an independent piecewise analytic audit. The historical 1e9–1e11 numerical peaks are not acceptance targets.
- Surface gravity is a kinematic diagnostic, not a demonstration or refutation of mass inflation. Neither dynamical formation nor stability nor a fundamental action is established by this test.
- PASS confirms implemented numerical checks only; no observational or independent physical validation is claimed. No repository changes are made by this report itself.

Step 14: independent analytic derivative and curvature audit, including center and both joins, comparison with stencil convergence, and check of the sampled maximum location and magnitude. Do not start Step 15 before Step 14 is validated.

## 8. Files

- `paso13_comparacion_estructural.py`
- `paso13_comparacion_estructural_resultados.csv`
- `paso13_comparacion_estructural_ajustes.csv`
- `paso13_comparacion_estructural_benchmark.csv`
- `paso13_comparacion_estructural_checks.csv`
- `paso13_comparacion_estructural.png`
- `paso13_comparacion_estructural_validacion.md` (this report)
