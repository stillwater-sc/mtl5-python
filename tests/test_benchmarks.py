"""Smoke tests for benchmarks/bench_blas.py.

The harness is not run in anger by CI — a timing sweep on a shared runner is
noise. What CI must catch is the harness going stale: a renamed binding, a
dtype dropped from the list, a kernel whose entry point moved. So these run the
real code path at the smallest possible sizes and assert on structure, never on
timing.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

import mtl5

BENCH = Path(__file__).resolve().parent.parent / "benchmarks" / "bench_blas.py"

pytestmark = pytest.mark.skipif(not BENCH.exists(), reason="benchmarks/ not present")


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("bench_blas", BENCH)
    mod = importlib.util.module_from_spec(spec)
    # Register before exec: the harness uses `from __future__ import
    # annotations`, so @dataclass resolves its field annotations by looking the
    # defining module up in sys.modules. Loading it out-of-band without this
    # leaves that lookup returning None and every dataclass raises.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_every_default_dtype_is_bound(bench):
    """The sweep list must not drift from what the extension actually has."""
    available = set(mtl5.dtypes())
    missing = [d for d in bench.DEFAULT_DTYPES if d not in available]
    assert not missing, f"benchmark lists unbound dtypes: {missing}"


def test_aliases_resolve_to_bound_dtypes(bench):
    available = set(mtl5.dtypes())
    for alias, canonical in bench.DTYPE_ALIASES.items():
        assert canonical in available, f"alias {alias} -> {canonical} is not bound"


def test_every_kernel_has_a_flop_count_and_sizes(bench):
    for k in bench.KERNELS:
        assert k in bench.FLOPS, f"{k} has no FLOP count"
        assert k in bench.DEFAULT_SIZES, f"{k} has no default sizes"
        assert k in bench.QUICK_SIZES, f"{k} has no quick sizes"
        assert bench.FLOPS[k](8) > 0


def test_operands_and_call_resolve_for_every_kernel_and_dtype(bench):
    """The part most likely to rot: entry points differ per kernel AND per
    dtype family, so exercise every combination at n=4 rather than trusting
    that the dispatch in _make_call still matches the bindings."""
    for kernel in bench.KERNELS:
        for dtype in bench.DEFAULT_DTYPES:
            operands = bench._make_operands(kernel, dtype, 4)
            fn = bench._make_call(kernel, dtype, operands)
            # Every kernel now resolves for every swept dtype: lu and qr gained
            # Universal instantiations in #69, so the sweep has no holes left.
            assert fn() is not None, f"{kernel}/{dtype} produced nothing"


def test_end_to_end_quick_run(bench, tmp_path):
    out = tmp_path / "bench.json"
    rc = bench.main(
        [
            "--quick",
            "--dtypes",
            "f64",
            "posit32",
            "--kernels",
            "dot",
            "gemm",
            "--min-time",
            "0.001",
            "--repeat",
            "1",
            "--json",
            str(out),
        ]
    )
    assert rc == 0

    report = json.loads(out.read_text())
    assert report["meta"]["baseline_dtype"] == "f64"
    assert "build_info" in report["meta"]
    assert set(report["meta"]["call_floor_s"]) == {"dot", "gemm"}

    rows = report["results"]
    assert rows, "no results produced"
    assert {r["dtype"] for r in rows} == {"f64", "posit32"}

    baseline_rows = [r for r in rows if r["dtype"] == "f64" and r["status"] == "ok"]
    assert baseline_rows, "baseline produced no successful row"
    for r in baseline_rows:
        assert r["slowdown_vs_baseline"] == pytest.approx(1.0)

    # Structure only, deliberately: that the ratio was computed and attached at
    # all is what can break (a missed baseline key leaves it None). Asserting
    # posit32 > 1.0 would be true by a factor of ~10^3 and so not flaky in
    # practice, but it would make a correctness test depend on host
    # performance, and this file promises not to do that.
    for r in rows:
        if r["status"] == "ok":
            assert r["slowdown_vs_baseline"] is not None
            assert r["slowdown_vs_baseline"] > 0.0
            assert r["seconds_per_op"] > 0.0


def test_unavailable_is_reported_not_raised(bench, monkeypatch):
    """A kernel a dtype lacks must land as a row, not an exception — a sweep
    that aborts on the first gap is useless for exactly the types we care about.

    Driven through an injected TypeError rather than a real gap: since #69 gave
    lu and qr their Universal instantiations, no swept combination is
    unavailable any more. The guarantee still has to hold for the next dtype
    added ahead of its kernels, so it is tested at the mechanism rather than
    deleted along with the gap that used to demonstrate it.
    """

    class Args:
        seed = 0
        min_time = 0.001
        repeat = 1
        max_op_seconds = 2.0

    def _raise(*_a, **_k):
        raise TypeError("qr is not available for dtype 'posit32' — it supports ...")

    monkeypatch.setattr(bench, "_make_call", _raise)

    r = bench._measure("qr", "posit32", 8, Args())
    assert r.status == "unavailable"
    assert r.seconds_per_op is None
    assert r.detail


# ---------------------------------------------------------------------------
# The accumulator axis (#73 item 2)
# ---------------------------------------------------------------------------


def test_accumulator_defaults_to_the_element_precision_only(bench):
    """Without --accumulators the sweep must be exactly what it always was, so
    the axis cannot silently multiply everyone's run time."""
    assert bench.DEFAULT_ACC == "default"

    class Args:
        accumulators = [bench.DEFAULT_ACC]

    for kernel in bench.KERNELS:
        assert bench._accumulators_for(kernel, "posit32", Args()) == [bench.DEFAULT_ACC]


def test_accumulators_are_read_off_the_extension_not_hardcoded(bench):
    """A quire exists only for the families Universal ships an fdp.hpp for.

    The harness must ask mtl5.mixed.accumulators() rather than carry its own
    list, or it drifts the moment a type is added — which is exactly how
    accumulators() itself once came to advertise a quire that dot() rejected.
    """

    class Args:
        accumulators = ["quire"]

    # posit32 and, since Universal 5.8.0, f64 have one; takum32 does not.
    assert "quire" in bench._accumulators_for("dot", "posit32", Args())
    assert "quire" in bench._accumulators_for("dot", "f64", Args())
    assert "quire" not in bench._accumulators_for("dot", "takum32", Args())


def test_the_default_is_always_swept_and_always_first(bench):
    """Every other row's ratio is measured against it, so it cannot be
    omitted, and it must be measured before the rows that reference it."""

    class Args:
        accumulators = ["quire", "f64"]

    accs = bench._accumulators_for("dot", "posit32", Args())
    assert accs[0] == bench.DEFAULT_ACC
    assert set(accs) == {bench.DEFAULT_ACC, "quire", "f64"}


def test_lu_and_qr_have_no_accumulator_axis(bench):
    """They take no such parameter; sweeping them would invent an axis."""

    class Args:
        accumulators = ["quire", "f64"]

    for kernel in ("lu", "qr"):
        assert bench._accumulators_for(kernel, "posit32", Args()) == [bench.DEFAULT_ACC]
    for kernel in bench.ACC_KERNELS:
        assert len(bench._accumulators_for(kernel, "posit32", Args())) > 1


def test_native_gemm_reports_an_accumulator_as_unavailable(bench):
    """mtl5.matmul has no accumulator parameter, unlike mixed.matmul. That must
    land as an `unavailable` row rather than crashing the sweep or, worse,
    silently timing the default under another label."""

    class Args:
        seed = 0
        min_time = 0.001
        repeat = 1
        max_op_seconds = 2.0

    r = bench._measure("gemm", "f64", 8, Args(), "f64")
    assert r.status == "unavailable"
    assert r.accumulator == "f64"
    assert "accumulator" in r.detail


def test_accumulator_sweep_end_to_end(bench, tmp_path):
    # f64 is included because the harness refuses to report a sweep whose
    # baseline produced nothing — a posit32-only run exits 1 by design. f64 has
    # a quire too since Universal 5.8.0, so both dtypes come back with a quire
    # row; the dtype-without-one half of the axis is covered above with
    # takum32.
    out = tmp_path / "acc.json"
    rc = bench.main(
        [
            "--kernels",
            "dot",
            "--dtypes",
            "f64",
            "posit32",
            "--accumulators",
            "quire",
            "--sizes",
            "512",
            "--min-time",
            "0.001",
            "--repeat",
            "1",
            "--json",
            str(out),
        ]
    )
    assert rc == 0

    rows = json.loads(out.read_text())["results"]
    # rc == 0 needs only the f64 baseline, so check the quire row ran too.
    f64_rows = [r for r in rows if r["dtype"] == "f64"]
    assert {r["accumulator"] for r in f64_rows} == {"default", "quire"}
    assert {r["status"] for r in f64_rows} == {"ok"}

    by_acc = {r["accumulator"]: r for r in rows if r["status"] == "ok" and r["dtype"] == "posit32"}
    assert set(by_acc) == {"default", "quire"}

    # The default row is the reference for the ratio, so it carries none.
    assert by_acc["default"]["slowdown_vs_default_accumulator"] == pytest.approx(1.0)
    # The quire row must carry a ratio against it — structure, not magnitude.
    assert by_acc["quire"]["slowdown_vs_default_accumulator"] is not None
    assert by_acc["quire"]["slowdown_vs_default_accumulator"] > 0.0


# --- print_table (#293) -----------------------------------------------------
# No test read the table before #293. The ratios and labels are what a reader
# takes away from a run, so each case pins the column a row prints.


def _report(bench, *rows):
    from dataclasses import asdict

    meta = {
        "build_info": {"blas": True, "build_isa": "AVX2"},
        "mtl5_version": "0.0.0",
        "system_info": {"cpu_brand": "test cpu", "cpu_simd": "AVX2"},
        "platform": {"machine": "x86_64"},
        "num_threads": 1,
    }
    return bench.Report(meta=meta, results=[asdict(bench.Result(**r)) for r in rows])


def _ok(dtype, seconds, slow=None, acc="default", vs_def=None, dominated=False, n=32):
    return {
        "kernel": "dot", "dtype": dtype, "n": n, "status": "ok", "accumulator": acc,
        "seconds_per_op": seconds, "gflops": 2 * n / seconds / 1e9,
        "slowdown_vs_baseline": slow, "slowdown_vs_default_accumulator": vs_def,
        "baseline_overhead_dominated": dominated,
    }  # fmt: skip


def _lines(bench, capsys, *rows):
    """The printed rows of a table without an accumulator sweep, by dtype."""
    bench.print_table(_report(bench, *rows))
    out = capsys.readouterr().out.splitlines()
    return {ln.split()[0]: ln for ln in out if ln.split()[:1] in (["f64"], ["f32"], ["posit32"])}


def test_a_row_without_a_reference_is_not_the_baseline(bench, capsys):
    """The sweep's lone posit32 row (no f64 in --dtypes) printed 'baseline'."""
    line = _lines(bench, capsys, _ok("posit32", 1e-3))["posit32"]
    assert line.split()[-1] == "n/a"
    assert "baseline" not in line


def test_the_reference_row_is_the_baseline(bench, capsys):
    """f64 at the default accumulator is the reference; it printed '1.0x'."""
    rows = _lines(bench, capsys, _ok("f64", 1e-6, slow=1.0), _ok("posit32", 1.2e-3, slow=1200.0))
    assert rows["f64"].split()[-1] == "baseline"
    assert rows["posit32"].split()[-1] == "1200.0x"


def test_a_ratio_of_zero_is_a_ratio(bench, capsys):
    """slow is tested against None: a falsy 0.0 is still a measurement."""
    line = _lines(bench, capsys, _ok("f64", 1e-6, slow=1.0), _ok("f32", 1e-9, slow=0.0))["f32"]
    assert line.split()[-1] == "0.0x"


def test_the_lower_bound_mark_and_its_footnote(bench, capsys):
    bench.print_table(
        _report(
            bench, _ok("f64", 1e-8, slow=1.0), _ok("posit32", 1e-5, slow=1000.0, dominated=True)
        )
    )
    out = capsys.readouterr().out
    import re

    assert re.search(r"posit32 .* >\s+1000\.0x$", out, re.M)
    assert "ratio is a LOWER bound" in out


def test_no_footnote_for_the_reference_row_alone(bench, capsys):
    """The reference row prints no mark, so its overhead flag alone must not
    print the footnote (CodeRabbit on #296)."""
    bench.print_table(_report(bench, _ok("f64", 1e-8, slow=1.0, dominated=True)))
    out = capsys.readouterr().out
    assert ">" not in out.replace("->", "")
    assert "LOWER bound" not in out


def test_no_footnote_without_a_mark(bench, capsys):
    bench.print_table(_report(bench, _ok("f64", 1e-6, slow=1.0), _ok("posit32", 1e-3, slow=1000.0)))
    assert "LOWER bound" not in capsys.readouterr().out


def test_the_accumulator_columns(bench, capsys):
    """A swept accumulator adds the acc and 'vs default' columns: the default
    row is its own reference, another row its cost against it."""
    bench.print_table(
        _report(
            bench,
            _ok("f64", 1e-6, slow=1.0),
            _ok("posit32", 1e-3, slow=1000.0),
            _ok("posit32", 3e-3, slow=3000.0, acc="quire", vs_def=3.0),
            _ok("f64", 2e-6, slow=2.0, acc="quire", vs_def=2.0),
        )
    )
    out = capsys.readouterr().out
    assert "vs default" in out
    rows = [ln.split() for ln in out.splitlines() if ln.split()[:1] in (["f64"], ["posit32"])]
    by = {(r[0], r[1]): r for r in rows}
    assert by[("f64", "default")][-2:] == ["baseline", "reference"]
    assert by[("posit32", "default")][-2:] == ["1000.0x", "reference"]
    assert by[("posit32", "quire")][-2:] == ["3000.0x", "3.00x"]
    # f64 with another accumulator is measured against the f64 default.
    assert by[("f64", "quire")][-2:] == ["2.0x", "2.00x"]


def test_a_too_slow_row_has_no_ratio(bench, tmp_path, monkeypatch):
    """run()'s ratio pass divided a too_slow row's single warm-up call by
    the baseline: 1216.6x with no measurement behind it (#311). Its seconds
    are made by a sleep, so the row is too_slow on any host."""
    import time as _time

    real = bench._make_call

    def call(kernel, dtype, operands, accumulator=bench.DEFAULT_ACC):
        fn = real(kernel, dtype, operands, accumulator)
        if dtype != "posit32":
            return fn

        def slow():
            _time.sleep(0.05)
            return fn()

        return slow

    monkeypatch.setattr(bench, "_make_call", call)
    out = tmp_path / "bench.json"
    argv = ["--dtypes", "f64", "posit32", "--kernels", "dot", "--sizes", "16",
            "--min-time", "0.001", "--repeat", "1", "--max-op-seconds", "0.01",
            "--json", str(out)]  # fmt: skip
    assert bench.main(argv) == 0
    rows = {r["dtype"]: r for r in json.loads(out.read_text())["results"]}
    assert rows["f64"]["status"] == "ok" and rows["f64"]["slowdown_vs_baseline"] == 1.0
    slow = rows["posit32"]
    assert slow["status"] == "too_slow"
    assert slow["slowdown_vs_baseline"] is None
    assert slow["slowdown_vs_default_accumulator"] is None


def test_unavailable_and_too_slow_rows(bench, capsys):
    bench.print_table(
        _report(
            bench,
            {"kernel": "dot", "dtype": "posit32", "n": 32, "status": "unavailable"},
            {"kernel": "dot", "dtype": "f32", "n": 32, "status": "too_slow"},
        )
    )
    out = capsys.readouterr().out
    assert "not instantiated" in out and "too slow" in out
