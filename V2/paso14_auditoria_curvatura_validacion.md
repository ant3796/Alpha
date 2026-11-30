# Alpha V2 — Step 14: Analytic curvature audit

## Status and provenance

PASS — 112/112 numerical checks, 13/13 configurations.
User execution: 30 November 2026, Windows, Python 3.14.5,
NumPy 2.4.6, SciPy 1.17.1, SymPy 1.14.0, Matplotlib 3.10.9.
Parent commit: `1d928fe` (Step 13, published).
This is a reconstructed and extended Step 14, not a byte-identical
recovery of the historical Step 14. The returned source matches the
distributed reconstruction byte-for-byte.

SHA-256 of the returned source:
`51559344c863a92d86bd4972f551cf6f56d365ea899043bd8c80e20a58749889`

## Configuration and method

Alpha C2 quintic, Delta=xi=1, k_c=26.819100568477552.
13 epsilon values from 1e-6 to 1e-2, with k=k_c(1+epsilon).
y=r/r_s, ell=L_alpha/r_s=(256*pi^2/(3*k^2))^(1/6), z=y/ell.
In the transition, s=z^(-6)-1, chi=6*s^5-15*s^4+10*s^3,
C=(1-chi)/z+chi*z^2. The core has C=z^2; the exterior C=1/z.
f=1-C/ell, f_y=-C'/ell^2, f_yy=-C''/ell^3.
K_hat=Q(z)/ell^6, Q=C''^2+4*(C'/z)^2+4*(C/z^2)^2.
The exact rational derivative Q'=P60(z)/z^67 is exported.
Core Q=24; exterior Q=12/z^6. The joins are C2.
The chain-rule implementation agrees with symbolic rational derivatives
at the tested points (normalized error 3.430e-14 in the user log).

## Benchmark (epsilon=1e-4)

| Quantity | Value |
|---|---:|
| k | 26.8217824785344 |
| ell | 1.0266140350464792 |
| y_inner | 0.9146091278477897 |
| y_minus | 0.9897766417199259 |
| y_plus | 0.9916216671680825 |
| kappa_minus/kappa_Schw | 0.07330837259957657 |
| kappa_plus/kappa_Schw | 0.0712119078854725 |
| K_hat core | 20.5006701472303 |
| K_hat exterior join | 10.25033507361515 |
| K_hat Step 13 sampled | 32331.722778617746 |
| K_hat analytic maximum | 32331.72278762224 |
| y at maximum | 0.9245464470243766 |
| Relative change vs Step 13 | 2.7850322048550424e-10 |

Across all 13 rows the largest absolute relative curvature regression
error is 3.5318696856023735e-9. The largest normalized errors in f,
f_y, f_yy and K_hat are respectively 1.5543122344752192e-15,
4.4855099457596504e-10, 2.6482991542629268e-9 and
4.843700210105254e-9. These are max absolute differences normalized
by max(1, max absolute analytic reference), not pointwise relative errors.

## Stationary candidates and global maximum

| Candidate | z | Q |
|---|---:|---:|
| inner join | 0.890898718140 | 24 |
| stationary | 0.900578421356 | 37850.535681526 |
| stationary | 0.918685203296 | 130.810683969 |
| stationary | 0.942610888907 | 21800.966087416 |
| stationary | 0.994941460699 | 8.220012317 |
| stationary | 0.999884228773 | 12.004168160 |
| outer join | 1 | 12 |

Additional independent post-run audit: reconstructed P from C and Q
symbolically, matched the exported polynomial exactly, and isolated
18 distinct real roots, five within 2^(-1/6)<z<1, all simple.
The five rational isolation intervals at epsilon=1e-4 exactly match
the supplied CSV. Termwise rational interval evaluation of the Laurent
polynomial Q certifies 37850.5356815258 < Q_max < 37850.5356815261.
All four competing stationary candidates have upper bounds below 21801.
The two joins and exact core/exterior pieces cannot exceed the winner.
This certifies the winning interval and bounds Q_max for this family;
the printed physical-coordinate and K_hat values remain numerical
approximations. This supplementary check is not part of the 112 original
checks; it was run during review, not on the user's workstation.

Reproduce the supplementary check with SymPy (from V2):

```python
import csv
from pathlib import Path
import sympy as s

z = s.symbols("z")
t = z**(-6)-1
chi = 6*t**5-15*t**4+10*t**3
C = s.expand((1-chi)/z+chi*z**2)
Q = s.expand(s.diff(C,z,2)**2 + 4*(s.diff(C,z)/z)**2 + 4*(C/z**2)**2)
P = s.Poly(s.expand(z**67*s.diff(Q,z)), z)
text = Path("paso14_auditoria_curvatura_polinomio.txt").read_text()
assert P == s.Poly(s.sympify(text.splitlines()[1].split(" = ")[1]), z)
roots = P.intervals(eps=s.Rational(1,10**24))
assert len(roots) == 18 and all(m == 1 for _,m in roots)
inside = []
for (a,b),m in roots:
    if b <= 0 or (b < 1 and 2*b**6 < 1) or a > 1:
        continue
    assert a > 0 and 2*a**6 > 1 and b < 1
    inside.append((a,b))
assert len(inside) == 5
with open("paso14_auditoria_curvatura_estacionarios.csv", newline="", encoding="utf-8") as f:
    reported = [r for r in csv.DictReader(f)
                if float(r["epsilon"]) == 1e-4 and r["kind"] == "stationary"]
assert inside == [(s.Rational(r["z_lower"]),s.Rational(r["z_upper"])) for r in reported]

def bounds(a,b):
    lo = hi = s.S(0)
    for term in Q.as_ordered_terms():
        c,e = term.as_coeff_exponent(z)
        v,w = sorted((c*a**e,c*b**e))
        lo += v
        hi += w
    return lo,hi

L,U = bounds(*inside[0])
assert L > s.Rational("37850.5356815258")
assert U < s.Rational("37850.5356815261")
assert all(bounds(a,b)[1] < 21801 for a,b in inside[1:])
print("Supplementary rational interval audit: PASS")
```

## Exact scale relations

For fixed profile, Delta and xi, Q and its maximizing z are independent
of k. Consequently K_hat_max=(3*Q_max/(256*pi^2))*k^2 and
y_max=z_max*ell proportional to k^(-1/3).
For k=k_c*(1+epsilon), K_hat_max(epsilon)=K_hat_max(0)*(1+epsilon)^2.
All 13 CSV rows reproduce the normalized K_hat and y relations to
within 7.78e-16 and 2.23e-16 respectively in the post-run audit.
The curvature peak persists at extremality.
The physical invariant is K=K_hat/r_s^4, not a universal mass-independent
curvature limit. Since K_Sch(L_alpha)=K_alpha, the ratio of the actual
maximum to the activation threshold is Q_max/12 = approximately 3154.21.
The current threshold is an activation scale, not a hard upper bound.

## Numerical convergence and gradient artifact

| h | Normalized max K error |
|---:|---:|
| 1e-3 | 3.5967691414720233e-6 |
| 5e-4 | 2.248060804044767e-7 |
| 2.5e-4 | 1.4475499993927566e-8 |
| 1e-4 | 3.496635013986918e-9 |
| 5e-5 | 1.4839228648445131e-8 |
| 1e-5 | 3.723843551636519e-7 |

Fourth-order truncation behavior is visible before roundoff dominates.
h=1e-4 is the best tested step for K_hat in this interior window,
not a universal optimum and not a statement about join convergence.
The mixed-grid gradient gives 1.558735133472717e16 at y=0.27256238919950904,
where analytic K_hat=20.5006701472303, an inflation factor of
7.603337463011211e14. Reconstructing the mixed grid during review
revealed adjacent coordinates separated by 5.551115123125783e-17
near this peak. Unique sorting does not eliminate near-duplicates.
The exact magnitude is platform/grid dependent; it is not a physical
singularity nor an acceptance criterion.

## Effective energy conditions and limits

In the uniform y transition window (20,000 points, margin 3e-4),
all 13 configurations report NEC_t=WEC=0.7482, DEC=0.02015,
SEC=0.7383. These are sampled radial fractions, not volume or time
fractions. The radial NEC is algebraically saturated. At fixed z
the stress components scale with the same positive ell^(-3) factor,
so the sign structure is invariant under k changes at fixed profile.
The finite absolute margin changes the sampled normalized window slightly.

The 112 tests are numerical regression and internal consistency checks,
not independent physical validation. The extra interval audit establishes
the global curvature maximum only within the specified static family.
No result establishes stability under perturbations, mass inflation
suppression, dynamical formation, geodesic completeness of a maximal
extension, a fundamental action, or a universal limiting curvature.
No prior script or CSV was modified.

## Next step

Step 15: optimize the compact transition with a reproducible comparison
of widths, surface gravities, global curvature maxima, energy violations,
and exact exterior behavior. Retain the baseline and expose trade-offs;
do not optimize a single arbitrary score without reporting Pareto
alternatives and the matching convention for distance to extremality.
