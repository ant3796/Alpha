# Alpha V2 — Step 15: Multiobjective transition optimization

Date: 30 November 2026

## Status and provenance

PASS — 131/131 implemented checks; 156/156 configurations. The supplied console reports Python 3.14.5, NumPy 2.4.6, SciPy 1.17.1, SymPy 1.14.0 and Matplotlib 3.10.9. Parent commit: `3067cd4`. The script is a reconstruction and extension of the historical Step 15, not a byte-identical recovery of historical source. The returned script is byte-identical to the distributed reconstruction.

SHA-256: `79ba9c869693a0efec4d5b7e2e3943b88b90c45958215cd480cc3fb4723939e1`

## Method

Use y=r/r_s, z=y/L, L=L_alpha/r_s, xi=1, and compact polynomial smoothsteps C2, C3, C4 with Delta in {1,2,4,8}. For each shape C(z)=(1-chi)/z+chi*z^2, f=1-C/L. The core is de Sitter, the exterior exactly Schwarzschild for y>=L, with the stated matching smoothness. The critical L is max(C), and k_c=16*pi/(sqrt(3)*L_c^3). For k=k_c*(1+epsilon), L=L_c*(1+epsilon)^(-1/3), hence f_min=1-(1+epsilon)^(1/3). The 13 epsilon values span 1e-6 to 1e-2. This gives the same minimum depth across Alpha profiles at fixed epsilon.

With t=z^3, the script isolates stationary roots of rational expressions for C and Q=L^6*Khat. It includes the endpoints and exact core/exterior values. Objective values are evaluated numerically at isolated candidates; they are not certified interval bounds. Energy signs are partitioned using rational polynomial roots and evaluated between roots. WEC fraction is the coordinate radial length fraction of the complete transition, not proper length, volume or violation magnitude. Pareto objectives: minimize width, kappa_minus/kappa_S, Khat_max; maximize WEC fraction. No scalar score is used.

## Benchmark (epsilon=1e-4)

| Profile | Delta | width/r_s | kappa_minus/kappa_S | Khat_max | WEC fraction | Kmax/Kalpha | L/r_s | WEC-violating radial length/r_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C2 | 1 | 0.0018450254 | 0.0733083726 | 32331.722788 | 0.74686796 | 3154.2113 | 1.026614035 | 0.028352031 |
| C2 | 2 | 0.0023529652 | 0.0574036544 | 26256.482734 | 0.78464940 | 2928.5267 | 1.049781657 | 0.037825499 |
| C2 | 4 | 0.0028360182 | 0.0476010298 | 27699.062335 | 0.82355628 | 3848.2497 | 1.088921492 | 0.045204273 |
| C2 | 8 | 0.0032206758 | 0.0419117495 | 33548.186848 | 0.85837308 | 6451.3584 | 1.149548310 | 0.049922927 |
| C3 | 1 | 0.0017027660 | 0.0796224752 | 34553.836561 | 0.71151848 | 3441.3975 | 1.030156725 | 0.032422848 |
| C3 | 2 | 0.0021632461 | 0.0625483019 | 26472.171173 | 0.75354812 | 3060.0029 | 1.056052688 | 0.043546908 |
| C3 | 4 | 0.0025970997 | 0.0520497640 | 26482.971752 | 0.79755179 | 3893.3866 | 1.099234481 | 0.052357754 |
| C3 | 8 | 0.0029406000 | 0.0459524556 | 30748.489949 | 0.83740998 | 6409.5854 | 1.165103656 | 0.058087871 |
| C4 | 1 | 0.0015990366 | 0.0849478629 | 42084.396324 | 0.68981658 | 4257.4728 | 1.032845444 | 0.034952945 |
| C4 | 2 | 0.0020259338 | 0.0668826529 | 30907.031331 | 0.73428778 | 3669.5211 | 1.060772428 | 0.047159953 |
| C4 | 4 | 0.0024252602 | 0.0557994769 | 29728.198938 | 0.78134872 | 4556.8149 | 1.106910074 | 0.056943098 |
| C4 | 8 | 0.0027395905 | 0.0493689142 | 33451.166932 | 0.82432013 | 7393.7097 | 1.176536472 | 0.063380317 |

## Supplementary CSV audit

The six uploaded CSVs contain 156 result rows (156 distinct profile/Delta/epsilon keys), 12 benchmark rows, 12 benchmark Pareto rows, 120 stationary/join candidate rows (72 interior stationary candidates, 48 joins), 48 energy intervals and 131 PASS checks. Independent pairwise dominance comparison reproduces all 156 nondominated classifications when grouped by epsilon. The Pareto CSV contains only the benchmark slice; its equality to the benchmark file is expected. Maximum root residual 1.3323e-15; sampled exterior deviation 2.2204e-16; minimum-depth discrepancy 6.6613e-16; relative dense-grid maximum discrepancy 1.5444e-7. Recomputing WEC radial fractions from the energy intervals agrees within 9.9921e-16. This is a data audit, not a second full execution of the scientific solver.

## Interpretation

C2/Delta=2 minimizes Khat_max and Kmax/Kalpha within the tested grid. Relative to C2/Delta=1: Khat_max decreases 18.79%, kappa_minus decreases 21.70%, width grows 27.53%, and WEC fraction rises 3.7781 percentage points. C2/Delta=4 reduces kappa_minus by 35.07%, Khat_max by 14.33%, increases width by 53.71%, and improves WEC fraction by 7.6688 percentage points. C3/Delta=4 is a useful alternative. C2/Delta=8 minimizes kappa_minus and maximizes WEC fraction but increases Khat_max by 3.76%. C4/Delta=1 minimizes width at the cost of other objectives. No candidate dominates another at any tested epsilon. This is a finite-grid result, not a continuous global optimum.

The WEC fraction improves as Delta increases, but the absolute coordinate radial length of the violating region grows for every nonbaseline candidate in this benchmark. For C2 Delta=2,4,8 it increases by 33.41%, 59.44%, 76.08%, respectively. Neither fraction nor coordinate length alone quantifies violation severity. All configurations have Kmax/Kalpha >> 1: the trigger is not a hard curvature bound.

## Supplementary analytical observations (not part of the 131 checks)

Near a nondegenerate double root, f approximately equals -d+b*(y-y_c)^2, with d=abs(f_min)>0, b>0. Therefore w*kappa_minus_hat approximately equals 4*d. The CSV ratios w*kappa_minus_hat/(4*d) range from 1.001238 to 1.001882 at epsilon=1e-6 and 1.012415 to 1.018795 at epsilon=1e-4. Using the mean of inner and outer absolute slopes reduces the leading asymmetry: the maximum absolute relative deviation of w*(kappa_minus_hat+kappa_plus_hat)/(8*d) from unity is 5.324e-7 at epsilon=1e-6, 5.319e-5 at epsilon=1e-4, and 5.254e-3 at epsilon=1e-2. This is asymptotic, not an exact identity.

### Conditional obstruction to global NEC at xi=1

Assume the static spherical one-function metric f=1-mu/y, with effective stress tensor defined through Einstein equations, a de Sitter core of density rho_hat=3*xi/L^3, a C2 metric with exact Schwarzschild exterior beginning at L, mu(0)=0 and mu(L)=1. Then rho_hat=mu_prime/y^2, p_r_hat=-rho_hat, and p_t_hat=-rho_hat-(y/2)*rho_hat_prime wherever derivatives exist. In piecewise smooth profiles, continuity of rho_hat permits the same monotonicity argument across joins. Tangential NEC everywhere would imply rho_hat_prime<=0 and hence rho_hat<=3*xi/L^3. Integrating gives 1=mu(L)=integral_0^L rho_hat*y^2 dy < xi, since rho_hat(L)=0 by smooth vacuum matching and the central density is positive. Thus xi>1 is necessary (not sufficient) for global NEC within these hypotheses. At xi=1 a smooth compact transition must violate tangential NEC somewhere; global WEC is also impossible. This is a conditional analytical deduction, not a numerical fit, a new fundamental field equation, or a universal theorem about all regular black holes. It does not rule out changing xi or the metric ansatz.

## Proposed Step 16 comparison

Keep C2/Delta=1 as control; promote C2/Delta=2 as the principal curvature-oriented candidate and C2/Delta=4 as a horizon-slope-oriented alternative. Retain C3/Delta=4 as an additional comparator; optionally use C2/Delta=8 as an extreme trade-off control. Compare with Hayward and Bardeen both at equal relative parameter distance (historical convention) and at equal minimum depth. For the Step 10 metric conventions, f_min,H=1-(1-epsilon_H)^(-2/3) and f_min,B=1-(1-epsilon_B)^(-1). Matching the Alpha depth requires epsilon_H=1-(1+epsilon_A)^(-1/2), epsilon_B=1-(1+epsilon_A)^(-1/3). This is a proposed analysis, not a completed Step 16. Include absolute violating radial length and comparable radial windows; preserve separate global curvature maxima.

## Reproduction and limitations

Run from the repository root: `python -u V2/paso15_optimizacion_transicion.py --reference V2/paso14_auditoria_curvatura_resultados.csv --plots`. Requires the Step 14 CSV and scientific libraries. The 131 checks are implemented regression and consistency tests, not independent physical validation. No stability, mass inflation suppression, thermodynamic consistency, or fundamental action is established. The study fixes xi=1 and only samples 12 shapes; all comparisons use the given static ansatz. Exterior matching radii vary by shape.

### Reproduce the supplementary CSV checks

```python
from pathlib import Path
import csv
import itertools
import math

p = Path("V2")
prefix = "paso15_optimizacion_transicion_"
def load(s):
    with (p / (prefix + s + ".csv")).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
r = load("resultados")
b = load("benchmark")
e = load("energia")
c = load("checks")
assert len(r) == len({(x["profile"], x["Delta"], x["epsilon"]) for x in r}) == 156
assert len(c) == 131 and all(x["status"] == "PASS" for x in c)
def objective(x):
    return tuple(float(x[k]) for k in ("width", "kappa_minus", "K_max")) + (-float(x["WEC_fraction"]),)
def dominates(a, b):
    return all(i <= j for i, j in zip(a, b)) and any(i < j for i, j in zip(a, b))
for eps, group in itertools.groupby(sorted(r, key=lambda x: float(x["epsilon"])), key=lambda x: float(x["epsilon"])):
    group = list(group)
    assert len(group) == 12
    assert all(not any(dominates(objective(y), objective(x)) for y in group) for x in group)
for x in b:
    seg = [s for s in e if (s["profile"], s["Delta"]) == (x["profile"], x["Delta"])]
    lengths = [float(s["z_right"]) - float(s["z_left"]) for s in seg]
    frac = sum(l for l,s in zip(lengths,seg) if s["WEC"].lower() == "true") / sum(lengths)
    assert math.isclose(frac, float(x["WEC_fraction"]), abs_tol=1e-12)
    viol = (float(x["L_over_rs"])-float(x["y_inner"]))*(1-frac)
    print(x["profile"], x["Delta"], "WEC violating length/r_s:", viol)
print("Supplementary CSV audit PASS")
```
