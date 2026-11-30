# Alpha Model

**Effective geometric regularization of Schwarzschild black-hole interiors**

This repository contains the numerical development and validation code for the **Alpha model**, an effective geometric framework designed to explore regular black-hole interiors while preserving the classical Schwarzschild exterior.

## Scientific scope

The mature formulation is based on an effective mass profile

$$
M_{\mathrm{eff}}(r)=M\,\mu_\alpha(r),
$$

with

$$
\mu_\alpha(r)\rightarrow 1
$$

in the exterior and

$$
\mu_\alpha(r)=O(r^3)
$$

toward the center.

This construction produces a regular de Sitter-like core while allowing the causal structure of the geometry to be studied numerically.

The project investigates, among other topics:

- regularity of the central geometry;
- de Sitter-like core behaviour;
- horizon structure;
- horizonless, extremal and double-horizon branches;
- critical horizon formation;
- near-critical scaling laws;
- internal surface gravity;
- mass-inflation diagnostics;
- robustness under changes of the transition profile;
- causal compactness and trapped surfaces;
- comparison with regular black-hole geometries.

## Repository structure

### `V1/`

Historical and exploratory development of the Alpha model.

This directory contains early numerical experiments, heuristic formulations, curvature studies, geodesic calculations, effective stress-energy analysis and intermediate versions of the model.

It is retained for scientific traceability.

### `V2/`

Development of the mature Alpha formulation and its numerical validation.

The currently tracked sequence includes:

1. de Sitter core validation;
2. radial causal structure and horizons;
3. horizon parameter sweep;
4. critical boundary search;
5. extremality verification;
6. robust causal classification;
7. mass-inflation diagnostics;
8. critical scaling law;
9. scaling-law robustness;
10. comparison with regular black-hole models;
11. trapped-surface / compactness activation analysis;
12. structural benchmark of the reference Alpha C2 configuration;
13. structural comparison with Hayward and Bardeen;
14. analytic curvature audit.

Each validated stage from Step 12 onward ships with a validation report (`*_validacion.md`) next to its script and result tables. Later validated stages will be incorporated progressively.

#### Step 12: structural benchmark

`paso12_benchmark_estructural.py` fixes a reproducible baseline for the reference Alpha C2 configuration (Delta = xi = 1, epsilon = 1e-4), reusing the validated Step 10 functions. It records the near-extremal causal geometry (inner and outer horizons, trapped width of about 1.8e-3 r_s, both surface gravities suppressed to about 7% of Schwarzschild), the transition curvature maximum (K r_s^4 of about 32332, against 20.5 in the de Sitter core), sampled energy-condition fractions and the exact Schwarzschild exterior.

Status: PASS, 9/9 reference checks. The script is a reconstruction of the historical Step 12, not a byte-identical recovery. The historical curvature estimate of about 64595 is kept only for traceability.

#### Step 13: structural comparison

`paso13_comparacion_estructural.py` compares Alpha C2 with the Hayward and Bardeen regular geometries over 13 values of epsilon from 1e-6 to 1e-2, using the same comparison window, sampling and stencil for all three. All models show the generic near-critical exponents of a splitting double root (width and inner surface gravity close to epsilon^(1/2), |f_min| close to epsilon), so these exponents are not a unique prediction of Alpha.

The comparison exposes a trade-off: Alpha has a much narrower trapped region (about 6 to 7 times smaller at epsilon = 1e-4) and an exactly Schwarzschild exterior, at the cost of higher transition curvature, higher inner surface gravity and local WEC violations.

Status: PASS, 31/31 numerical checks.

#### Step 14: analytic curvature audit

`paso14_auditoria_curvatura.py` replaces finite differences with analytic derivatives of the compact quintic profile, including the center and both C2 joins, and checks the curvature reported in Steps 12 and 13. The global maximum of the dimensionless invariant Q = K r_s^4 ell^6 lies inside the transition, at z of about 0.9006, with Q_max of about 37850.54; a supplementary rational interval audit certifies this maximum for the static family. Because Q does not depend on k, the maximum scales exactly as K r_s^4 proportional to k^2 and persists at extremality. The maximum is about 3154 times the activation threshold, so that threshold is an activation scale, not a curvature bound.

The audit also shows fourth-order convergence of the five-point stencil (best tested step h = 1e-4) and identifies the historical gradient peaks of order 1e16 as near-duplicate grid points, not a physical singularity.

Status: PASS, 112/112 numerical checks across 13 configurations.

#### Reproducing Steps 12 to 14

From the repository root:

    python V2/paso12_benchmark_estructural.py
    python V2/paso13_comparacion_estructural.py --plots
    python V2/paso14_auditoria_curvatura.py --plots

All three scripts require NumPy, SciPy and Matplotlib (imported by the shared Step 10 module); Step 14 also requires SymPy. The reports were produced with Python 3.14.5, NumPy 2.4.6, SciPy 1.17.1, SymPy 1.14.0 and Matplotlib 3.10.9.

These PASS results are numerical regression and internal-consistency checks, not independent physical validation. Stability, mass-inflation suppression, dynamical formation and a fundamental action remain open. The next planned stage (Step 15) is an optimization of the compact transition that reports the trade-offs rather than a single score.

## Current status

The Alpha model should currently be interpreted as an **effective geometric research model**, not as a fundamental theory of gravity.

Results obtained within the model include a regular central core, an organized causal phase structure and a numerically validated extremal critical transition.

Open problems include thermodynamic consistency, semiclassical evaporation, dynamical stability, backreaction and the possible existence of an underlying covariant action.

## Preprint

Initial preprint:

**Modelo α de colapso geométrico: Regularización efectiva de la curvatura y estructura interna regular en agujeros negros**

DOI: `10.5281/zenodo.20039312`

A revised version incorporating the later causal and critical results is under development.

## Reproducibility

The repository preserves both scripts and generated numerical result tables whenever they are part of a validated analysis step.

The project is being reorganized progressively so that later calculations can be reproduced from a clean scientific workflow.

## Author

Antonio Rodríguez Membrive

## Disclaimer

This repository contains ongoing independent theoretical and numerical research. Interpretative or speculative extensions should not be confused with results demonstrated by the numerical model.

