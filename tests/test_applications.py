"""The Python applications under applications/ run, and say what is true.

CI's ecosystem lane runs each script, but it checks only the exit status, and
the scripts printed misleading results with status 0 (#259): a table that
compared a pairwise float32 sum with a sequential posit sum, "Did not
converge" after converging, zero-force truss members labelled "Compress.".
These tests run each script in a child process and check the lines that
carry its conclusion, on every platform the test suite runs on.

Each runs from a temporary directory: the --plot branches write their PNG to
the working directory, and from the repository root the source tree's
`mtl5/` would shadow an installed package.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

APPS = Path(__file__).resolve().parent.parent / "applications"


def load_app(name: str):
    """Import applications/<name>.py, without running its main()."""
    spec = importlib.util.spec_from_file_location(name, APPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(
    script: str,
    *args: str,
    cwd: Path,
    expect: int = 0,
    env_extra: dict | None = None,
    stderr: bool = False,
) -> str:
    """Run an application script; return its stdout, followed by its stderr
    when `stderr` is set (argparse writes its usage errors there)."""
    env = dict(os.environ)
    env.update(env_extra or {})
    # The scripts print α, ₂ and κ: without this, a Windows child writing to
    # a pipe uses the ANSI code page and raises UnicodeEncodeError.
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLBACKEND"] = "Agg"  # plt.show() is then a no-op
    proc = subprocess.run(
        [sys.executable, str(APPS / script), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert proc.returncode == expect, (
        f"{script} {' '.join(args)} exited {proc.returncode}, expected {expect}:\n"
        f"{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    )
    return proc.stdout + proc.stderr if stderr else proc.stdout


_FLOAT = re.compile(r"[-+]?(?:\d+\.\d+(?:e[-+]?\d+)?|nan|inf)", re.IGNORECASE)


def table_row(out: str, name: str, count: int) -> list[float]:
    """The `count` decimal numbers on the first line that starts with `name`.

    nan and inf are parsed, not skipped: a row of nan would otherwise yield
    no numbers, and a check that they are all finite would pass vacuously.
    Integer fields (a bit width) are not matched.
    """
    m = re.search(rf"^\s*{re.escape(name)}\s+(.*)$", out, re.MULTILINE)
    assert m, f"no row for {name!r} in:\n{out}"
    values = [float(v) for v in _FLOAT.findall(m.group(1))]
    assert len(values) == count, f"row {name!r}: expected {count} numbers, got {m.group(0)!r}"
    return values


def blocked_mpmath(tmp_path: Path) -> dict:
    """An environment in which `import mpmath` fails, as on CI's lanes without it."""
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    (stub / "mpmath.py").write_text("raise ImportError('blocked by the test')\n")
    return {"PYTHONPATH": os.pathsep.join([str(stub), os.environ.get("PYTHONPATH", "")])}


def section(out: str, title: str) -> str:
    start = out.index(title)
    end = out.find("\n\n\n", start)
    return out[start:] if end < 0 else out[start:end]


class TestTableRow:
    def test_a_nonfinite_row_is_parsed_not_dropped(self):
        # CodeRabbit on #261: the number pattern skipped nan, so a row of nan
        # parsed as [] and all(math.isfinite(v) for v in []) passed.
        out = "  f32             32             nan             inf        1.00x\n"
        values = table_row(out, "f32", 3)
        assert math.isnan(values[0]) and math.isinf(values[1])
        with pytest.raises(AssertionError, match="expected 4 numbers"):
            table_row(out, "f32", 4)


class TestPrecisionShowcase:
    def test_the_harmonic_sums_are_compared_in_the_same_order(self, tmp_path):
        # #259: f32 was summed pairwise (np.sum) and the posits sequentially,
        # so posit32 (2.5e-08) looked worse than float32 (5.4e-09). Summed
        # sequentially like the posits, float32's error is 5.8e-05.
        out = section(run("precision_showcase.py", cwd=tmp_path), "Harmonic Series")
        f32_fwd, f32_bwd = table_row(out, "f32", 2)
        p32_fwd, _ = table_row(out, "posit32", 2)
        assert p32_fwd < f32_fwd / 100
        # Backward summation is the more accurate order for float32.
        assert f32_bwd < f32_fwd

    def test_the_observations_follow_the_run(self, tmp_path):
        # CodeRabbit on #261: with --harmonic-terms 2 every format sums 1 + 0.5
        # exactly, yet the closing remarks said posit32 was far more accurate.
        short = run("precision_showcase.py", "--harmonic-terms", "2", cwd=tmp_path)
        assert "more\n  accurate than float32's here" not in short
        assert "no more accurate" in short
        full = run("precision_showcase.py", cwd=tmp_path)
        assert re.search(r"forward harmonic sum is \d+x more", full)

    def test_posit64_beats_f64_on_the_hilbert_solve(self, tmp_path):
        out = section(run("precision_showcase.py", cwd=tmp_path), "Hilbert Matrix")
        f64_rel, _ = table_row(out, "f64", 2)
        p64_rel, _ = table_row(out, "posit64", 2)
        assert p64_rel < f64_rel

    @pytest.mark.parametrize("mpmath", ["available", "blocked"])
    def test_the_hilbert_reference_is_the_rounded_system(self, mpmath, tmp_path):
        # #259: measured against x = ones, posit64's error (7.0e-08) was
        # mostly the rounding of H and b to double (7.0e-08 on its own).
        # Against the rounded system's exact solution it is about 7.4e-10.
        # CodeRabbit on #261: without mpmath the reference fell back to ones,
        # so it must not depend on mpmath; "blocked" shadows it with a module
        # whose import fails, the path CI's lanes without mpmath take.
        env_extra = blocked_mpmath(tmp_path) if mpmath == "blocked" else None
        out = section(
            run("precision_showcase.py", cwd=tmp_path, env_extra=env_extra), "Hilbert Matrix"
        )
        p64_rel, _ = table_row(out, "posit64", 2)
        assert p64_rel < 1e-8

    @pytest.mark.parametrize("option", ["--harmonic-terms", "--n"])
    @pytest.mark.parametrize("value", ["0", "-3"])
    def test_a_size_below_one_is_a_usage_error(self, option, value, tmp_path):
        # #300: --harmonic-terms 0 raised IndexError, and --n 0 LinAlgError,
        # from deep inside the run. argparse refuses them, with exit status 2.
        out = run("precision_showcase.py", option, value, cwd=tmp_path, expect=2, stderr=True)
        assert f"argument {option}: must be at least 1, got {value}" in out
        assert "Traceback" not in out

    def test_the_docstring_names_the_fallback_reference(self):
        # #300: it said "a long-double sum", which #269 replaced by math.fsum.
        doc = load_app("precision_showcase").__doc__
        assert "math.fsum" in doc and "long-double" not in doc

    def test_the_harmonic_reference_does_not_depend_on_mpmath_or_long_double(self, tmp_path):
        # #269: without mpmath the reference was a long double sum, which is
        # a double sum on MSVC and macOS arm64: 12.090146129863433, 6 ulps
        # from H_100000 rounded. math.fsum of the float64 terms gives the
        # correctly rounded value everywhere.
        out = run("precision_showcase.py", cwd=tmp_path, env_extra=blocked_mpmath(tmp_path))
        assert "Reference H_100000 ≈ 12.090146129863427" in out


class TestIterativeRefinement:
    def test_converging_on_the_last_allowed_step_is_converged(self, tmp_path):
        # #259: with the test at the top of the loop, meeting tol on step
        # max_iter printed "Did not converge after 3 iterations (... = 0.00e+00)".
        out = run("iterative_refinement.py", "--max-iter", "3", cwd=tmp_path)
        assert "Converged after 3 refinement steps." in out
        assert "Did not converge" not in out

    def test_not_converging_exits_nonzero(self, tmp_path):
        out = run("iterative_refinement.py", "--max-iter", "2", cwd=tmp_path, expect=1)
        assert "Did not converge after 2 iterations" in out

    def test_an_initial_solve_that_meets_tol_needs_no_steps(self, tmp_path):
        # A 2x2 diagonally dominant system: the fp16 solve is already exact.
        out = run("iterative_refinement.py", "--size", "2", "--max-iter", "0", cwd=tmp_path)
        assert "Converged after 0 refinement steps." in out

    def test_refinement_reaches_f64_accuracy(self, tmp_path):
        out = run("iterative_refinement.py", cwd=tmp_path)
        assert "Refinement recovered full f64 machine precision from fp16." in out


class TestTruss:
    def test_zero_force_members_are_labelled_zero(self, tmp_path):
        # #259: members 1-6 and 6-3 carry no load, and printed as
        # "0.000 Compress." and "-0.000 Compress.".
        out = run("truss_analysis_2d.py", cwd=tmp_path)
        assert "8 nodes, 14 members" in out
        zero = [line for line in out.splitlines() if line.rstrip().endswith("Zero")]
        assert len(zero) == 2, out
        assert "-0.000" not in out
        assert not re.search(r"\s0\.000\s.*(Tension|Compress)", out)

    def test_the_results_are_pinned(self, tmp_path):
        # #300: only the labels were checked. The Warren truss is statically
        # determinate, so its forces are exact: 20 kN in the top chord.
        out = run("truss_analysis_2d.py", cwd=tmp_path)
        assert "Max |stress| = 20.00 MPa" in out
        assert "Max |displacement| = 1.8039 mm" in out
        assert re.search(r"7\s+5-1\s+11\.180\s+11\.18\s+Tension", out), out
        assert re.search(r"6\s+0\.3000\s+-1\.4053", out), out

    def test_the_plot_colours_zero_members_by_the_tables_tolerance(self):
        # #300: the plot coloured by forces[idx] > 0, so a zero-force member
        # of -1e-12 N was drawn red, in compression, which the table calls Zero.
        member_color = load_app("truss_analysis_2d").member_color
        assert member_color(-1e-12, 1e-5) == member_color(1e-12, 1e-5) == "gray"
        assert member_color(0.0, 1e-5) == "gray"
        assert member_color(2e4, 1e-5) == "blue" and member_color(-2e4, 1e-5) == "red"

    def test_the_drawn_zero_members_are_gray(self, tmp_path, monkeypatch, capsys):
        """The plot path itself (#313): member_color alone was tested, so the
        drawing code going back to the sign test would have passed. The
        deformed panel's member lines are drawn first, one per member."""
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_hex

        app = load_app("truss_analysis_2d")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["truss_analysis_2d.py", "--plot"])
        figures = []
        monkeypatch.setattr(plt, "show", lambda *a, **k: figures.append(plt.gcf()))
        app.main()
        out = capsys.readouterr().out
        zero = [int(line.split()[0]) for line in out.splitlines() if line.rstrip().endswith("Zero")]
        assert len(zero) == 2
        (fig,) = figures
        deformed = fig.axes[1]
        members = deformed.lines[:14]
        colours = [to_hex(line.get_color()) for line in members]
        assert all(colours[i] == to_hex("gray") for i in zero), colours
        others = [c for i, c in enumerate(colours) if i not in zero]
        assert set(others) == {to_hex("blue"), to_hex("red")}
        plt.close(fig)


# The largest RMSE each type may have, relative to f64's (see below).
QUANTIZED_BOUNDS = {
    "f32": 1.0001,
    "f64": 1.0001,
    "posit32": 1.0001,
    "lns32": 1.0001,
    "posit16": 1.01,
    "lns16": 1.05,
    "fixpnt16": 1.1,
    "fixpnt8": 1.9,
    "posit8": 5.6,
}


class TestQuantizedInference:
    def test_every_listed_type_is_evaluated_and_finite(self, tmp_path):
        # #259: lns16 and lns32 were listed as available but never evaluated.
        out = section(run("quantized_inference.py", cwd=tmp_path), "Inference Accuracy")
        for name in QUANTIZED_BOUNDS:
            assert all(math.isfinite(v) for v in table_row(out, name, 3)), name

    def test_each_type_stays_within_its_measured_rmse(self, tmp_path):
        # #269: the test checked only isfinite, and rmse < 0.1 for lns. The
        # data are seeded, so each type's RMSE relative to f64 is pinned:
        # measured 1.00x for the 32-bit types, 1.00x to 1.03x for the 16-bit
        # ones, 1.71x for fixpnt8 and 5.10x for posit8. The bounds leave about
        # 10% headroom over those.
        out = section(run("quantized_inference.py", cwd=tmp_path), "Inference Accuracy")
        f64 = table_row(out, "f64", 3)[0]
        assert f64 == pytest.approx(5.333056e-02, rel=1e-5)
        for name, bound in QUANTIZED_BOUNDS.items():
            ratio = table_row(out, name, 3)[0] / f64
            assert ratio < bound, (name, ratio)


class TestHeatEquation:
    def test_the_rod_cools(self, tmp_path):
        out = run("heat_equation_1d.py", cwd=tmp_path)
        m = re.search(r"Max temperature: (\S+) \(started at (\S+)\)", out)
        assert m, out
        assert 0 < float(m.group(1)) < float(m.group(2))

    def test_the_printed_result_is_pinned(self, tmp_path):
        # #269: #261 moved the time loop to one lu() and lu.solve per step;
        # pinning the printed values holds any later change to the same output.
        out = run("heat_equation_1d.py", cwd=tmp_path)
        m = re.search(r"Max temperature: (\S+) \(started at (\S+)\)", out)
        assert float(m.group(1)) == pytest.approx(5.774917e-01, rel=1e-6)
        assert float(m.group(2)) == pytest.approx(9.948074e-01, rel=1e-6)
        final = re.search(r"Final \|\|T\|\|₂ = (\S+)", out)
        assert final, out
        assert float(final.group(1)) == pytest.approx(2.239809e00, rel=1e-6)


class TestPandasSensorAnalysis:
    def test_groupby_runs_on_the_posit16_columns(self, tmp_path):
        # #259: the columns were converted to float64 before groupby, so the
        # claim that groupby works on the ExtensionDtype was never exercised.
        pytest.importorskip("pandas")
        out = run("pandas_sensor_analysis.py", cwd=tmp_path)
        assert "aggregate dtypes: ['posit16']" in out

    def test_the_grouped_sum_runs_and_is_compared_with_float64(self, tmp_path):
        # #300: the closing remarks said groupby sum works on posit16, and the
        # script never ran it. The posit16 sum is rounded at the sum's
        # magnitude, about 1.6e4, where posit16's spacing is 64.
        pytest.importorskip("pandas")
        out = run("pandas_sensor_analysis.py", cwd=tmp_path)
        header = next(line for line in out.splitlines() if "hum_sum_f64" in line).split()
        row = next(line for line in out.splitlines() if line.startswith("sensor-00")).split()
        values = dict(zip(header, map(float, row[1:])))
        assert values["hum_sum"] == pytest.approx(16384.0)
        assert values["hum_sum_f64"] == pytest.approx(16372.562, abs=1e-3)
        assert abs(values["hum_sum"] - values["hum_sum_f64"]) <= 64
        assert values["temp_mean"] == pytest.approx(21.641, abs=1e-3)


class TestSklearnPipeline:
    def test_runs(self, tmp_path):
        pytest.importorskip("sklearn")
        out = run("sklearn_pipeline.py", cwd=tmp_path)
        # #300: only the exit status was checked. The rows are seeded.
        rows = {
            line.split()[0]: [float(v) for v in line.split()[1:]]
            for line in out.splitlines()
            if line.split() and line.split()[0] in {"f64", "f32", "posit16", "fp16"}
        }
        assert set(rows) == {"f64", "f32", "posit16", "fp16"}, out
        assert rows["f64"][2] == pytest.approx(1.0553e-02, rel=1e-4)
        assert rows["f64"][3] == pytest.approx(0.9995293, abs=1e-7)
        # Each 16-bit format's rounding stays under the noise, so it costs
        # less than 0.1% of the MSE, which stays above the noise floor 1e-2.
        for name in ("f32", "posit16", "fp16"):
            assert rows[name][2] == pytest.approx(rows["f64"][2], rel=1e-3), name
            assert rows[name][2] > 1e-2
        assert rows["posit16"][1] < rows["fp16"][1] < 1e-2  # max |rounding|


@pytest.mark.parametrize(
    ("script", "png"),
    [
        ("heat_equation_1d.py", "heat_equation_1d.png"),
        ("iterative_refinement.py", "iterative_refinement.png"),
        ("truss_analysis_2d.py", "truss_analysis_2d.png"),
    ],
)
def test_the_plot_branch_writes_its_figure(script, png, tmp_path):
    pytest.importorskip("matplotlib")
    run(script, "--plot", cwd=tmp_path)
    assert (tmp_path / png).stat().st_size > 0


def test_every_application_script_is_run_by_a_test():
    """The tests name their scripts, so a new applications/*.py would be run by
    none of them (#269). Each must appear in a run(...) call in this file."""
    source = Path(__file__).read_text(encoding="utf-8")
    run_by_a_test = set(re.findall(r"""run\(\s*["']([\w.]+\.py)["']""", source))
    run_by_a_test |= set(
        re.findall(r"""\(\s*["']([\w.]+\.py)["'],\s*["'][\w.]+\.png["']\)""", source)
    )
    scripts = {p.name for p in APPS.glob("*.py")}
    assert scripts, APPS
    missing = scripts - run_by_a_test
    assert not missing, f"no test runs {sorted(missing)}"
