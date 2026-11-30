# Alpha V2 - Step 12: Structural benchmark

## Status

PASS - 9/9 numerical reference checks.

## Provenance

This script is a reconstruction of the historical Step 12,
not a byte-identical recovery of the original source code.

It reuses the validated Step 10 implementation and incorporates
the curvature reference established by the later numerical audit.

## Execution environment

- Python: 3.14.5
- NumPy: 2.4.6
- SciPy: 1.17.1
- Matplotlib: 3.10.9
- SymPy: 1.14.0

## Configuration

- Model: Alpha C2
- Delta: 1
- Xi: 1
- Epsilon: 1e-4
- Radial transition samples: 20000
- Five-point derivative stencil: h = 1e-4

## Critical and causal results

| Quantity | Value |
|---|---:|
| kcrit | 26.81910056847755 |
| ycrit | 0.9907254840900954 |
| fcrit | 3.441691376337985e-15 |
| k | 26.82178247853440 |
| y_min | 0.9906924643456920 |
| f_min | -3.333222228052435e-5 |
| r_minus / rs | 0.9897766417199452 |
| r_plus / rs | 0.9916216671680824 |
| Trapped width / rs | 0.001845025448137250 |
| Kappa_minus / Kappa_Schw | 0.07330837265007162 |
| Kappa_plus / Kappa_Schw | 0.07121190780575344 |

## Transition geometry

| Quantity | Value |
|---|---:|
| L_alpha / rs | 1.026614035046479 |
| Fully activated transition boundary | 0.9146091278477897 |
| Exterior transition boundary | 1.026614035046479 |

## Curvature

All curvature quantities are dimensionless: K_hat = K * rs^4.

| Quantity | Value |
|---|---:|
| Maximum sampled transition curvature | 32331.72277928 |
| Radius of maximum sampled curvature | 0.9245461341708 |
| De Sitter core curvature | 20.50067014723 |
| Exterior curvature at L_alpha | 10.25033507362 |

The historical curvature estimate of approximately 64595
is retained only for traceability and is not accepted as
the current validated reference.

## Energy conditions

Fractions measured using a uniform radial grid within the
transition, excluding small margins around its boundaries.

| Condition | Satisfied fraction |
|---|---:|
| Tangential NEC | 0.748200 |
| WEC | 0.748200 |
| DEC | 0.020150 |
| SEC | 0.738300 |

The radial NEC is algebraically saturated because pr = -rho.

These fractions depend on the sampling protocol and are not
invariant spacetime-volume fractions.

They are not treated as exact historical validation anchors.

## Exterior geometry

Maximum sampled absolute deviation from Schwarzschild:

0.0

The exterior is exactly Schwarzschild by construction.

## Validation checks

- k: PASS
- ycrit: PASS
- r_minus: PASS
- r_plus: PASS
- width: PASS
- kappa_minus: PASS
- kappa_plus: PASS
- Khat_max: PASS
- exterior_exact: PASS

GLOBAL RESULT: PASS

## Scientific interpretation

The reconstructed benchmark reproduces the reference
near-extremal causal geometry and curvature estimate.

The trapped region is narrow in the selected near-critical
configuration. Both horizon surface gravities are suppressed
relative to Schwarzschild.

The regular de Sitter core is preserved.

Energy-condition violations remain present in the transition,
particularly for the dominant energy condition.

## Limitations

- The critical parameter is inherited from Step 10.
- This is a regression test using shared model functions,
  not an independent numerical implementation.
- The transition curvature maximum is a numerical estimate.
- The energy-condition fractions depend on radial sampling.
- Inner-horizon dynamical stability is not established.
- Mass inflation is not resolved by this benchmark.
- Thermodynamic consistency remains an open problem.
- No fundamental covariant action is established.
- Cosmogenesis is not demonstrated.

## Reproduction

From the repository root:

    python V2/paso12_benchmark_estructural.py

## Conclusion

Step 12 reconstruction accepted as a reproducible numerical
benchmark for the reference Alpha C2 configuration.

The result provides a documented baseline for subsequent
comparative and curvature-audit studies.
