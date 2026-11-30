"""Shared helpers for the Alpha V2 regression suite.

Each test copies the V2 step scripts into a fresh temporary directory and
runs them there, so the committed CSV/markdown reports are never touched.
The freshly generated outputs are then compared against the committed
reports, which act as the reference values.
"""

import csv
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "V2"

# Columns that hold numerical-error diagnostics (finite-difference noise,
# residuals of order machine epsilon). They are validated by the scripts'
# own PASS/FAIL checks, not by value-for-value comparison.
NOISE_COLUMNS = re.compile(r"(_error$|residual|relative_change)")


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="also run the long validation steps (3, 4 and 6, about 5 minutes)",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="slow step: use --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def workdir(tmp_path):
    """Temporary directory holding a copy of every V2 step script."""
    for script in V2.glob("paso*.py"):
        shutil.copy2(script, tmp_path / script.name)
    return tmp_path


def run_python(workdir, args, timeout=900):
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, *args],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"{' '.join(args)} exited with {proc.returncode}\n"
        f"--- stdout (tail) ---\n{proc.stdout[-3000:]}\n"
        f"--- stderr (tail) ---\n{proc.stderr[-3000:]}"
    )
    return proc.stdout


@pytest.fixture
def run_step(workdir):
    """Run ``V2/<name>.py`` inside the temporary workdir and return stdout."""

    def _run(name, *extra):
        return run_python(workdir, [f"{name}.py", *extra])

    return _run


def _read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def assert_csv_matches(new_path, ref_path, rtol=1e-5, col_atol=1e-6, loose=None):
    """Compare a regenerated CSV with the committed reference.

    Numbers must agree to ``rtol`` relative tolerance, with an absolute floor
    of ``col_atol`` times the largest magnitude in that column (so values that
    are tiny compared with the rest of the column, e.g. near-critical slopes,
    are not held to an unrealistic relative precision). Text cells must match
    exactly. Error-diagnostic columns (see NOISE_COLUMNS) are skipped.
    ``loose`` maps column names to a looser relative tolerance, for quantities
    that are intrinsically ill-conditioned (e.g. f' evaluated at a minimum).
    """
    loose = loose or {}
    new_rows = _read_rows(new_path)
    ref_rows = _read_rows(ref_path)
    assert len(new_rows) == len(ref_rows), (
        f"{new_path.name}: {len(new_rows)} rows, reference has {len(ref_rows)}"
    )
    assert new_rows and list(new_rows[0]) == list(ref_rows[0]), (
        f"{new_path.name}: columns differ from the reference"
    )

    columns = [c for c in ref_rows[0] if not NOISE_COLUMNS.search(c)]
    scale = {}
    for col in columns:
        mags = [abs(v) for v in (_as_float(r[col]) for r in ref_rows)
                if v is not None and math.isfinite(v)]
        scale[col] = max(mags, default=0.0)

    problems = []
    for i, (new, ref) in enumerate(zip(new_rows, ref_rows)):
        for col in columns:
            a, b = _as_float(new[col]), _as_float(ref[col])
            if a is None or b is None:
                if new[col] != ref[col]:
                    problems.append(f"row {i} {col}: {new[col]!r} != {ref[col]!r}")
                continue
            if math.isnan(a) and math.isnan(b):
                continue
            if not math.isclose(a, b, rel_tol=loose.get(col, rtol), abs_tol=col_atol * scale[col]):
                problems.append(f"row {i} {col}: {a!r} vs reference {b!r}")

    assert not problems, (
        f"{new_path.name}: {len(problems)} value(s) outside tolerance\n"
        + "\n".join(problems[:20])
    )


def assert_checks_pass(path, expected=None):
    rows = _read_rows(path)
    failed = [r["check"] for r in rows if r["status"] != "PASS"]
    assert not failed, f"{path.name}: failing checks: {failed}"
    if expected is not None:
        assert len(rows) == expected, f"{path.name}: {len(rows)} checks, expected {expected}"
