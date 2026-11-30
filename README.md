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
11. trapped-surface / compactness activation analysis.

Later validated stages will be incorporated progressively.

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

### Environment and regression tests

`requirements.txt` pins the library versions used to produce the committed V2 reports (Python 3.11 or newer):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

The test suite in `tests/` runs the V2 step scripts in a temporary directory (the committed reports are never overwritten) and checks that they finish, that their own PASS/FAIL checks pass, and that the regenerated CSV tables agree with the committed ones:

```bash
pytest              # fast steps, about 35 seconds
pytest --runslow    # also steps 3, 4 and 6, about 5 minutes more
```

## Author

Antonio Rodríguez Membrive

## Disclaimer

This repository contains ongoing independent theoretical and numerical research. Interpretative or speculative extensions should not be confused with results demonstrated by the numerical model.

