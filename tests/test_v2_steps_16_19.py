"""Regression tests for Alpha V2 steps 16-19 (comparison and thermodynamics).

Same approach as ``test_v2_steps.py``: no physics is re-implemented. Each
step runs as written in a temporary directory, reading its upstream inputs
from the committed V2/ files (exactly as the validation documents
prescribe), and the test checks that

(a) the script exits with status 0 and its summary reports PASS,
(b) every check in its checks CSV passes, with the same check names, in the
    same order, as the committed checks CSV,
(c) the data CSVs it regenerates agree with the committed reports, and
(d) the requested figures are written.

Steps 17-19 verify the SHA-256 of their upstream inputs themselves, so they
also fail if a committed reference file is altered. ``test_manifest_sha256``
checks every hash in ``pasos16_19_manifest.json`` directly.

The committed reports are never written to: outputs go to the temp dir.
"""

import hashlib
import json
import re

import pytest

from conftest import V2, ROOT, _read_rows, assert_checks_pass, assert_csv_matches


# Steps 16-19 reproduce their committed tables to ~1e-7 relative or better
# (finite-difference columns) and ~1e-10 elsewhere, so they are compared
# more tightly than the default: rtol=1e-6 and a column-scaled absolute
# floor of 1e-12. The default floor (1e-6 of the column maximum) would let
# small entries of log-spaced columns, such as epsilon=1e-6 in a column
# reaching 1e-2, drift by about 1%.
RTOL = 1e-6
COL_ATOL = 1e-12


def compare_outputs(workdir, *names):
    for name in names:
        assert_csv_matches(workdir / name, V2 / name, rtol=RTOL, col_atol=COL_ATOL)


_FLOAT = re.compile(r"-?\d+\.\d+(?:[eE][-+]?\d+)?")


def _check_key(name):
    # Some check names embed a computed abscissa (e.g. a mass ratio); round
    # it to 10 significant digits so last-ulp differences between platforms
    # do not count as a different check.
    return _FLOAT.sub(lambda m: f"{float(m.group()):.10g}", name)


def assert_checks_match_reference(workdir, name, expected):
    """All checks PASS and the check list is the committed one."""
    assert_checks_pass(workdir / name, expected=expected)
    new = [_check_key(r["check"]) for r in _read_rows(workdir / name)]
    ref = [_check_key(r["check"]) for r in _read_rows(V2 / name)]
    assert new == ref, f"{name}: check names/order differ from the committed report"


def assert_summary(workdir, name, **expected):
    new = json.loads((workdir / name).read_text(encoding="utf-8"))
    ref = json.loads((V2 / name).read_text(encoding="utf-8-sig"))
    assert new["status"] == "PASS" and new["failed"] == 0, f"{name}: {new['status']}"
    for key, value in expected.items():
        assert new[key] == value, f"{name}: {key}={new[key]!r}, expected {value!r}"
        assert ref[key] == value, f"committed {name}: {key}={ref[key]!r}, expected {value!r}"


def assert_plots(workdir, prefix, suffixes):
    missing = [s for s in suffixes if not (workdir / f"{prefix}{s}.png").is_file()]
    assert not missing, f"{prefix}: missing figures {missing}"


MODES = ("equal_depth", "equal_parameter")


# ---------------------------------------------------------------- manifest
def test_manifest_sha256():
    """Every artifact listed in the step 16-19 manifest has its recorded bytes."""
    manifest = json.loads((V2 / "pasos16_19_manifest.json").read_text(encoding="utf-8-sig"))
    artifacts = manifest["artifacts"]
    assert len(artifacts) >= manifest["original_artifact_count"]
    bad = []
    for rel, meta in artifacts.items():
        data = (ROOT / rel).read_bytes()
        if len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            bad.append(rel)
    assert not bad, (
        f"files differ from pasos16_19_manifest.json: {bad} "
        "(check .gitattributes / line-ending conversion before anything else)"
    )


# ---------------------------------------------------------------- step 16
def test_paso16_comparador_definitivo(run_step, workdir):
    run_step(
        "paso16_comparador_definitivo",
        "--reference", str(V2 / "paso15_optimizacion_transicion_resultados.csv"),
        "--output", str(workdir),
        "--plots",
    )
    p = "paso16_comparador_definitivo_"
    assert_summary(workdir, p + "summary.json", checks=1393, rows=182)
    assert_checks_match_reference(workdir, p + "checks.csv", expected=1393)
    compare_outputs(
        workdir,
        *(p + s + ".csv" for s in ("resultados", "benchmark", "ratios", "ventanas", "ajustes")),
    )
    assert_plots(workdir, p, [f"{m}_{f}" for m in MODES for f in ("width", "kappa_minus", "K_max")])


# ---------------------------------------------------------------- step 17
def test_paso17_termodinamica_estatica(run_step, workdir):
    run_step(
        "paso17_termodinamica_estatica",
        "--reference", str(V2 / "paso16_comparador_definitivo_resultados.csv"),
        "--output", str(workdir),
        "--plots",
    )
    p = "paso17_termodinamica_estatica_"
    assert_summary(workdir, p + "summary.json", checks=7038, rows=732)
    assert_checks_match_reference(workdir, p + "checks.csv", expected=7038)
    compare_outputs(workdir, *(p + s + ".csv" for s in ("resultados", "benchmark", "ajustes")))
    assert_plots(
        workdir, p,
        [f"{m}_{f}" for m in MODES
         for f in ("T_ratio", "S_BH_ratio", "C_fixed_dimensionless_ratio_to_Schw")],
    )


# ---------------------------------------------------------------- step 18
def test_paso18_primera_ley(run_step, workdir):
    run_step(
        "paso18_primera_ley",
        "--reference", str(V2 / "paso17_termodinamica_estatica_resultados.csv"),
        "--output", str(workdir),
        "--plots",
    )
    p = "paso18_primera_ley_"
    assert_summary(workdir, p + "summary.json", checks=21553, rows=1980)
    assert_checks_match_reference(workdir, p + "checks.csv", expected=21553)
    compare_outputs(
        workdir,
        *(p + s + ".csv" for s in ("resultados", "benchmark", "variacion_escala", "integrabilidad")),
    )
    assert_plots(
        workdir, p,
        ["balance", "fixed_K_alpha", "fixed_dimensionless", "fixed_physical_scale"],
    )


# ---------------------------------------------------------------- step 19
def test_paso19_evolucion_masa(run_step, workdir):
    run_step(
        "paso19_evolucion_masa",
        "--reference", str(V2 / "paso18_primera_ley_resultados.csv"),
        "--output", str(workdir),
        "--plots",
    )
    p = "paso19_evolucion_masa_"
    assert_summary(workdir, p + "summary.json", checks=15340, rows=2330)
    assert_checks_match_reference(workdir, p + "checks.csv", expected=15340)
    compare_outputs(workdir, *(p + s + ".csv" for s in ("resultados", "criticos", "ajustes")))
    assert_plots(workdir, p, ["horizons", "temperature", "heat_capacity", "curvature"])


@pytest.mark.parametrize("k0", ["1e-14"])
def test_paso19_alternative_trigger(run_step, workdir, k0):
    """Alternative trigger curvature from the step 19 validation document.

    There is no committed reference for this run, so only the script's own
    checks are asserted.
    """
    run_step(
        "paso19_evolucion_masa",
        "--reference", str(V2 / "paso18_primera_ley_resultados.csv"),
        "--K0", k0,
        "--output", str(workdir),
    )
    p = "paso19_evolucion_masa_"
    assert_checks_pass(workdir / (p + "checks.csv"), expected=15340)
    summary = json.loads((workdir / (p + "summary.json")).read_text(encoding="utf-8"))
    assert summary["status"] == "PASS" and summary["K0_choice"] == "user input"
