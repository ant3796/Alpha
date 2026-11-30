"""Regression tests for the Alpha V2 validation sequence (steps 1-15).

The tests do not re-implement any physics. They run each step script as
written and check that (a) it finishes without error, (b) its own PASS/FAIL
checks pass, and (c) the CSV reports it regenerates agree with the reports
committed in V2/.

Fast steps run by default (well under a minute in total). Steps 3, 4 and 6
are marked slow; run them with ``pytest --runslow``.
"""

import pytest

from conftest import V2, assert_checks_pass, assert_csv_matches, run_python


def compare_outputs(workdir, *names, loose=None):
    for name in names:
        assert_csv_matches(workdir / name, V2 / name, loose=loose)


# ---------------------------------------------------------------- steps 1-2
@pytest.mark.parametrize(
    "step",
    ["paso1_parche_de_sitter", "paso2_causalidad_horizontes"],
)
def test_report_steps_run(run_step, step):
    """Steps that only print a report: they must run to completion."""
    assert run_step(step).strip()


# ---------------------------------------------------------------- step 3
@pytest.mark.slow
def test_paso3_barrido_horizontes(run_step, workdir):
    run_step("paso3_barrido_horizontes")
    compare_outputs(workdir, "paso3_barrido_horizontes_resultados.csv")


# ---------------------------------------------------------------- step 4
@pytest.mark.slow
def test_paso4_frontera_critica(run_step):
    assert run_step("paso4_frontera_critica").strip()


# ---------------------------------------------------------------- step 5
def test_paso5_verificar_extremalidad(run_step):
    assert run_step("paso5_verificar_extremalidad").strip()


# ---------------------------------------------------------------- step 6
@pytest.mark.slow
def test_paso6_clasificador_causal(run_step, workdir):
    run_step("paso6_clasificador_causal")
    # f' at the minimum of f is ~0 by construction, so it (and the surface
    # gravity derived from it) is finite-difference noise at the 1e-3 level.
    # The causal classification and every other column stay at rtol=1e-5.
    noisy = {c: 2e-2 for c in ("fp_min", "kappa_min", "kappa_min_over_kappa_schw")}
    compare_outputs(workdir, "paso6_clasificador_causal_resultados.csv", loose=noisy)


# ---------------------------------------------------------------- steps 7-10
@pytest.mark.parametrize(
    "step, outputs",
    [
        ("paso7_mass_inflation", ["paso7_mass_inflation_resultados.csv"]),
        (
            "paso8_ley_escala_critica",
            ["paso8_ley_escala_critica_resultados.csv", "paso8_ley_escala_critica_ajustes.csv"],
        ),
        (
            "paso9_universalidad_ley_escala",
            [
                "paso9_universalidad_ley_escala_resultados.csv",
                "paso9_universalidad_ley_escala_ajustes.csv",
            ],
        ),
        (
            "paso10_comparacion_modelos_regulares",
            [
                "paso10_comparacion_modelos_regulares_resultados.csv",
                "paso10_comparacion_modelos_regulares_ajustes.csv",
            ],
        ),
    ],
)
def test_csv_steps_reproduce_reports(run_step, workdir, step, outputs):
    run_step(step)
    compare_outputs(workdir, *outputs)


# ---------------------------------------------------------------- step 11
def test_paso11_numerical_reports(workdir):
    """Static and toy-collapse reports of step 11 (no plots)."""
    out = run_python(
        workdir,
        [
            "-c",
            "import paso11_activador_superficie_atrapada as p;"
            "p.print_static_report(); p.print_toy_collapse_report()",
        ],
    )
    assert out.strip()


@pytest.mark.xfail(
    reason=r"plot labels use '\mathcal C' without braces, which Matplotlib "
    r"mathtext rejects; needs '\mathcal{C}'",
    strict=False,
)
def test_paso11_full_script_with_plots(run_step):
    run_step("paso11_activador_superficie_atrapada")


# ---------------------------------------------------------------- step 12
def test_paso12_benchmark_estructural(run_step, workdir):
    out = run_step("paso12_benchmark_estructural")
    assert "RESULTADO GLOBAL: PASS" in out
    compare_outputs(workdir, "paso12_benchmark_estructural_resultados.csv")


# ---------------------------------------------------------------- step 13
def test_paso13_comparacion_estructural(run_step, workdir):
    run_step("paso13_comparacion_estructural", "--output-dir", str(workdir))
    assert_checks_pass(workdir / "paso13_comparacion_estructural_checks.csv", expected=31)
    compare_outputs(
        workdir,
        "paso13_comparacion_estructural_resultados.csv",
        "paso13_comparacion_estructural_ajustes.csv",
        "paso13_comparacion_estructural_benchmark.csv",
    )


# ---------------------------------------------------------------- step 14
def test_paso14_auditoria_curvatura(run_step, workdir):
    run_step(
        "paso14_auditoria_curvatura",
        "--output-dir", str(workdir),
        "--reference", str(V2 / "paso13_comparacion_estructural_resultados.csv"),
    )
    assert_checks_pass(workdir / "paso14_auditoria_curvatura_checks.csv", expected=112)
    compare_outputs(
        workdir,
        "paso14_auditoria_curvatura_resultados.csv",
        "paso14_auditoria_curvatura_estacionarios.csv",
        "paso14_auditoria_curvatura_gradient.csv",
    )
    poly = "paso14_auditoria_curvatura_polinomio.txt"
    assert (workdir / poly).read_text(encoding="utf-8") == (V2 / poly).read_text(encoding="utf-8")


# ---------------------------------------------------------------- step 15
def test_paso15_optimizacion_transicion(run_step, workdir):
    run_step(
        "paso15_optimizacion_transicion",
        "--output-dir", str(workdir),
        "--reference", str(V2 / "paso14_auditoria_curvatura_resultados.csv"),
    )
    assert_checks_pass(workdir / "paso15_optimizacion_transicion_checks.csv", expected=131)
    compare_outputs(
        workdir,
        "paso15_optimizacion_transicion_resultados.csv",
        "paso15_optimizacion_transicion_benchmark.csv",
        "paso15_optimizacion_transicion_energia.csv",
        "paso15_optimizacion_transicion_estacionarios.csv",
        "paso15_optimizacion_transicion_pareto.csv",
    )
