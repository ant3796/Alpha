# Alpha V2 — Closure of the main numerical block

Date: 30 November 2026. Steps 1–19 constitute the main numerical roadmap; this closure records the newly validated Steps 16–19. It does not certify the physical model or assert that all older steps have been independently rerun.

| Step | Documentation | Implemented checks passed | Records |
|---|---|---:|---:|
| 15 | [Multiobjective transition](paso15_optimizacion_transicion_validacion.md) | 131 | 156 |
| 16 | [Definitive comparator](paso16_comparador_definitivo_validacion.md) | 1393 | 182 |
| 17 | [Static thermodynamics](paso17_termodinamica_estatica_validacion.md) | 7038 | 732 |
| 18 | [First law and integrability](paso18_primera_ley_validacion.md) | 21553 | 1980 |
| 19 | [Mass sequences](paso19_evolucion_masa_validacion.md) | 15340 | 2330 |

45,324 implemented checks in Steps 16–19; 45,455 including Step 15. Counts are regression, consistency and numerical checks, not independent physical experiments. The [publication manifest](pasos16_19_manifest.json) records the SHA-256 of the 47 original artifacts and these validation documents. Exact bytes must be preserved: cross-step manifests hash CSVs as stored, including CRLF. New experiments should write to separate output directories and never regenerate reference CSVs simply to make a regression pass.

## Scientific conclusions and open problems

Alpha is a static effective geometric regularization with a de Sitter core, exact finite-radius Schwarzschild exterior, double-root extremality and a compact transition. The sampled profiles retain narrow trapped coordinate regions and low central curvature relative to Hayward and Bardeen, at the cost of higher peak transition curvature, larger inner surface gravity and effective energy-condition violations. The area-law and Killing-temperature diagnostics exhibit a path-dependent ADM first-law deficit; the effective horizon pressure identity and exterior Misner–Sharp differential account for it, without establishing an action-derived first law. At fixed trigger curvature the static family has finite-mass extremal candidates and a cooling branch; at fixed dimensionless shape no mass-driven approach to extremality occurs. Trigger curvature is not a hard bound of the same magnitude. Dynamical stability, mass inflation, action/matter-sector justification, entropy derivation, backreaction and physical calibration remain open.

## Roadmap after the main block (not completed)

### Step 20 — Photon sphere and shadow

For the static spherical metric, solve r f'(r)−2 f(r)=0 for null circular orbits; determine stability from the effective potential f/r². For an unstable accessible orbit the critical impact parameter is b=r/sqrt(f). If the Schwarzschild exterior begins below 1.5 r_s, the Schwarzschild orbit at 1.5 r_s and its b=3 sqrt(3) r_s/2 exist exactly. Establish whether it controls capture by checking all relevant exterior null-potential extrema and global accessibility; do not infer equality of the observable shadow solely from one local root. Scan conservative and extended-transition configurations, including xi≠1 only after defining the actual metric. Compare with Schwarzschild and use observations as parameter constraints only with an explicit observation model. Report horizonless configurations separately; they need not have an absorbing shadow. Deliver root classification, impact parameters, parameter sweep, analytic controls, tests and figures. Status: planned, no new data.

### Step 21 — Literature and scientific positioning

Build a verified bibliography with primary sources on regular black holes (Hayward/Bardeen), energy conditions, inner-horizon instability/mass inflation, horizon thermodynamics, first-law work terms, Wald entropy, evaporation/backreaction, limiting curvature and photon spheres. Identify overlap with known results (especially the generic square-root law), assumptions, limitations and the actual novel comparison questions. Do not equate references or numerical PASS counts with peer-review validation. Deliver a source-to-claim matrix, bibliography and related-work draft. Status: planned.

### Step 22 — Revised Alpha V2 preprint

Write the manuscript around a fixed set of profile definitions and reproducible results: geometric construction, causal structure, critical scaling, comparison and energy conditions, conditional thermodynamics, mass sequences and Step 20 if validated. Explicitly distinguish analytic identities, numerical evidence, physical assumptions and speculative extensions. Include data/code availability, commit identifier, exact environment, manifest, uncertainty/limitations and unresolved stability. Review independently before release. Status: planned.

## Repository coordination

Use sanitized main as the base; never push the old history. Keep scientific changes in a separate branch and PR. Do not merge Claude's existing PRs or modify the root README while the overlapping README PRs are open. Run the existing full regression suite and the Step 16–19 scripts against frozen references in an isolated output directory before publishing; the known Step 11 plotting xfail is a documented outstanding issue, not a passed plot test. The regression suite in PR #4 is not assumed to be already merged. Secret rotation and full historical secret audit are separate security tasks. Do not add credentials or .env files.
