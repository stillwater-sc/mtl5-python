"""MTL5 against tuned libraries: analyze.vendor_gap and analyze.sweep_gap.

The tree is the notebook sample, notebooks/data/mtl5-bench-vendor: files
copied unmodified from MTL5's benchmarks/data. It has three i7-12700k
sessions, each with the native, native-fast and blas (OpenBLAS) builds: two
at b2d0227 at one thread, and one at 1f917b4 at one and eight threads. It
also has bench_all BLAS and LAPACK sweeps: the i7-12700K's of 2026-11-30 (in
i7-12700k/, at 8e3985f), its older ones (committed outside a machine
directory, no commit), and the Ryzen 9 8945HS's.

Most tests read the two b2d0227 sessions alone (the `root` fixture), so that
a median over two sessions is tested; TestLatestCommit reads all three.
"""

from __future__ import annotations

import json
import shutil
import statistics
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pandas")

from mtl5 import bench  # noqa: E402
from mtl5.bench import analyze  # noqa: E402

SAMPLE = Path(__file__).parent.parent / "notebooks" / "data" / "mtl5-bench-vendor"
SESSIONS = ("20261128T014531Z", "20261128T015732Z")
LATEST = "20261130T151307Z"
BENCH = "i7-12700k/mtl5_bench"
BOTH = ("complete", "incomplete")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    shutil.copytree(SAMPLE, root, ignore=shutil.ignore_patterns(LATEST))
    return root


@pytest.fixture
def full_con(tmp_path: Path):
    con, _ = bench.ingest(SAMPLE, str(tmp_path / "bench.duckdb"), time_from_git=False)
    return con


@pytest.fixture
def con(root):
    con, _ = bench.ingest(root, time_from_git=False)
    return con


def _result(root: Path, session: str, run: str, area: str, op: str, shape: str) -> dict:
    doc = json.loads((root / BENCH / session / f"{run}.json").read_text())
    return next(
        r
        for r in doc["results"]
        if (r["area"], r["op"], r["dtype"], r["shape"]) == (area, op, "f64", shape)
    )


def _edit(root: Path, session: str, run: str, area: str, op: str, shape: str, **fields):
    path = root / BENCH / session / f"{run}.json"
    doc = json.loads(path.read_text())
    for r in doc["results"]:
        if (r["area"], r["op"], r["dtype"], r["shape"]) == (area, op, "f64", shape):
            r.update(fields)
    path.write_text(json.dumps(doc))


def _row(df, **match):
    if "dtype" in df.columns:
        match.setdefault("dtype", "f64")
    hit = df
    for k, v in match.items():
        hit = hit[hit[k] == v]
    assert len(hit) == 1, match
    return hit.iloc[0]


GEMM = ("blas3", "gemm", "512x512x512")
LDLT = ("direct3d", "supernodal_ldlt.factor", "20^3 grid, nnz 53600")
CHOLMOD = ("direct3d", "ref_cholmod.factor", "20^3 grid, nnz 53600")


class TestVendorGapBuilds:
    def test_pct_is_the_reference_time_over_mtl5s(self, con, root):
        g = analyze.vendor_gap(con)
        row = _row(g, comparison="build", mtl5="native-fast", op="gemm", shape=GEMM[2])
        per = [
            100.0
            * _result(root, s, "blas-t1", *GEMM)["median_s"]
            / _result(root, s, "native-fast-t1", *GEMM)["median_s"]
            for s in SESSIONS
        ]
        assert row["pct"] == pytest.approx(statistics.median(per))
        assert (row["pct_lo"], row["pct_hi"]) == pytest.approx((min(per), max(per)))
        assert row["sessions"] == 2
        assert row["reference"] == "blas (openblas)" and row["build"] == "native-fast"
        assert row["mtl5_s"] == pytest.approx(
            statistics.median(
                _result(root, s, "native-fast-t1", *GEMM)["median_s"] for s in SESSIONS
            )  # fmt: skip
        )

    def test_one_commit_and_both_mtl5_builds(self, con):
        g = analyze.vendor_gap(con)
        assert set(g["git_commit"]) == {"b2d022726b3d"}
        builds = g[g["comparison"] == "build"]
        assert set(builds["mtl5"]) == {"native", "native-fast"}
        assert not builds["op"].str.startswith("ref_").any()
        assert (g["pct_lo"] <= g["pct"]).all() and (g["pct"] <= g["pct_hi"]).all()

    def test_provenance_is_the_latest_sessions_mtl5_run(self, con):
        g = analyze.vendor_gap(con)
        row = _row(g, comparison="build", mtl5="native", op="gemm", shape=GEMM[2])
        path = con.execute("SELECT path FROM runs WHERE run_id = ?", [row["run_id"]]).fetchone()
        assert path[0] == f"{BENCH}/{SESSIONS[1]}/native-t1.json"
        for col in analyze.PROVENANCE_COLUMNS:
            assert col in g.columns

    def test_a_failed_check_is_not_compared(self, root):
        _edit(root, SESSIONS[0], "native-t1", *GEMM, check={"ok": False})
        con, _ = bench.ingest(root, time_from_git=False)
        row = _row(analyze.vendor_gap(con), comparison="build", mtl5="native", op="gemm",
                   shape=GEMM[2])  # fmt: skip
        assert row["sessions"] == 1

    def test_another_definition_version_is_not_compared(self, root):
        _edit(root, SESSIONS[0], "native-t1", *GEMM, version=99)
        con, _ = bench.ingest(root, time_from_git=False)
        row = _row(analyze.vendor_gap(con), comparison="build", mtl5="native", op="gemm",
                   shape=GEMM[2])  # fmt: skip
        assert row["sessions"] == 1


class TestVendorGapLibraries:
    def test_a_solver_against_its_library(self, con, root):
        g = analyze.vendor_gap(con)
        row = _row(g, comparison="library", op=LDLT[1], shape=LDLT[2], reference="CHOLMOD")
        assert (row["mtl5"], row["reference_op"], row["build"]) == (
            "supernodal_ldlt",
            "ref_cholmod.factor",
            "blas",
        )
        per = [
            100.0
            * _result(root, s, "blas-t1", *CHOLMOD)["median_s"]
            / _result(root, s, "blas-t1", *LDLT)["median_s"]
            for s in SESSIONS
        ]
        assert row["pct"] == pytest.approx(statistics.median(per))
        assert row["sessions"] == 2

    def test_the_counterparts(self, con):
        lib = analyze.vendor_gap(con).query("comparison == 'library'")
        pairs = {(r.reference_op.split(".")[0], r.mtl5) for r in lib.itertuples()}
        expected = {(k, c) for k, (_, cs) in analyze.DIRECT_REFERENCES.items() for c in cs}
        assert pairs == expected
        # Each phase is compared with the same phase.
        assert (lib["op"].str.partition(".")[2] == lib["reference_op"].str.partition(".")[2]).all()


class TestVendorGapSelection:
    def test_a_commit_prefix(self, con):
        assert len(analyze.vendor_gap(con, commit="b2d0227")) == len(analyze.vendor_gap(con))

    def test_an_unknown_commit(self, con):
        with pytest.raises(LookupError, match="commit='0000000'.*machines: i7-12700k"):
            analyze.vendor_gap(con, commit="0000000")

    def test_a_machine_without_a_reference_run(self, con):
        with pytest.raises(LookupError, match="no complete 'blas' mtl5-bench run"):
            analyze.vendor_gap(con, "nowhere")

    def test_threads(self, con):
        assert set(analyze.vendor_gap(con, threads=1)["threads"]) == {1}
        with pytest.raises(LookupError, match="threads=8"):
            analyze.vendor_gap(con, threads=8)


class TestLatestCommit:
    def test_the_latest_commit_by_default(self, full_con):
        g = analyze.vendor_gap(full_con, "i7-12700k", threads=1)
        assert set(g["git_commit"]) == {"1f917b44ed3e"}
        row = _row(g, comparison="build", mtl5="native-fast", op="gemm", shape=GEMM[2])
        assert row["sessions"] == 1
        path = full_con.execute(
            "SELECT path FROM runs WHERE run_id = ?", [row["run_id"]]
        ).fetchone()
        assert path[0] == f"{BENCH}/{LATEST}/native-fast-t1.json"

    def test_an_older_commit_on_request(self, full_con):
        g = analyze.vendor_gap(full_con, "i7-12700k", threads=1, commit="b2d0227")
        assert set(g["git_commit"]) == {"b2d022726b3d"}
        row = _row(g, comparison="build", mtl5="native-fast", op="gemm", shape=GEMM[2])
        assert row["sessions"] == 2

    def test_eight_threads(self, full_con):
        g = analyze.vendor_gap(full_con, "i7-12700k", threads=8)
        assert set(g["threads"]) == {8} and set(g["git_commit"]) == {"1f917b44ed3e"}
        assert {"build", "library"} <= set(g["comparison"])


class TestSweepGap:
    def test_the_sweeps_are_read_only_on_request(self, con):
        with pytest.raises(LookupError, match="incomplete tier"):
            analyze.sweep_gap(con)

    def test_pct_is_mtl5s_rate_over_the_librarys(self, con, root):
        s = analyze.sweep_gap(con, "ryzen-9-8945hs", tiers=BOTH)
        row = _row(s, operation="gemm", size=1025, mtl5="native-fast", reference="mkl")
        rates = {}
        for b in ("native-fast", "mkl"):
            lines = (root / "ryzen-9-8945hs" / f"blas_sweep_{b}.csv").read_text().splitlines()
            head = lines[0].split(",")
            for line in lines[1:]:
                v = dict(zip(head, line.split(",")))
                if v["operation"] == "gemm" and v["size"] == "1025":
                    rates[b] = float(v["gflops"])
        assert row["pct"] == pytest.approx(100.0 * rates["native-fast"] / rates["mkl"])
        assert (row["mtl5_gflops"], row["reference_gflops"]) == pytest.approx(
            (rates["native-fast"], rates["mkl"])
        )

    def test_best_marks_the_fastest_library(self, con):
        s = analyze.sweep_gap(con, tiers=BOTH)
        point = ["machine_fingerprint", "operation", "size", "mtl5"]
        top = s.groupby(point)["reference_gflops"].transform("max")
        assert s["best"].eq(s["reference_gflops"] == top).all()
        assert s.groupby(point)["best"].any().all()

    def test_machines_outside_a_machine_directory(self, con):
        s = analyze.sweep_gap(con, tiers=BOTH)
        # The i7's BLAS sweeps name their CPU in the sidecar; its LAPACK
        # sweeps have no sidecar, and are named by their fingerprint.
        assert "12th Gen Intel(R) Core(TM) i7-12700K" in set(s["machine"])
        blis = s[s["reference"] == "blis"]
        # Only the i7 has BLIS: its older sweeps and its current one (i7-12700k/).
        assert set(blis["machine"]) == {"12th Gen Intel(R) Core(TM) i7-12700K", "i7-12700k"}
        lapack = s[s["operation"] == "lu_factor"]
        assert set(lapack["machine"]) >= {"ryzen-9-8945hs"}
        assert (lapack["machine"] != "None").all() and lapack["machine"].notna().all()

    def test_only_points_both_sides_measured(self, con):
        s = analyze.sweep_gap(con, "ryzen-9-8945hs", tiers=BOTH)
        # The Ryzen has no native-fast LAPACK sweep.
        assert s.query("mtl5 == 'native-fast' and operation == 'lu_factor'").empty
        assert not s.query("mtl5 == 'native' and operation == 'lu_factor'").empty


class TestSweepGapBlasOnly:
    # MTL5's run_sweeps.sh builds BLIS without LAPACK, so the i7's
    # lapack_sweep_blis.csv times MTL5's own factorizations.
    LAPACK = ["lu_factor", "qr_factor", "cholesky", "eig_sym"]

    def test_a_blas_only_librarys_lapack_sweep_is_no_reference(self, con):
        s = analyze.sweep_gap(con, "i7-12700k", tiers=BOTH)
        blis = s[s["reference"] == "blis"]
        assert not blis.empty and not blis["operation"].isin(self.LAPACK).any()
        assert {"mkl", "openblas"} <= set(s[s["operation"] == "lu_factor"]["reference"])

    def test_its_blas_sweep_still_is(self, con):
        s = analyze.sweep_gap(con, "i7-12700k", tiers=BOTH)
        assert "blis" in set(s[s["operation"] == "gemm"]["reference"])

    def test_on_request_it_is_compared(self, con):
        s = analyze.sweep_gap(con, "i7-12700k", blas_only=(), tiers=BOTH)
        assert "blis" in set(s[s["operation"] == "lu_factor"]["reference"])


class TestSweepGapCurrentSweep:
    def test_the_machine_directory_selects_the_current_sweep(self, con):
        s = analyze.sweep_gap(con, "i7-12700k", tiers=BOTH)
        assert set(s["machine"]) == {"i7-12700k"}
        assert set(s["git_commit"]) == {"8e3985ff0d0a"}
        # A row's provenance is MTL5's run: two builds x (BLAS, LAPACK).
        assert s["run_id"].nunique() == 4

    def test_the_older_sweeps_are_another_machine(self, con):
        everything = analyze.sweep_gap(con, tiers=BOTH)
        older = everything[everything["machine"] == "12th Gen Intel(R) Core(TM) i7-12700K"]
        assert not older.empty and older["git_commit"].isna().all()


class TestSweepGapOneSweepPerMachine:
    # Two sweeps of one machine (same sidecar, so one fingerprint) in two
    # directories. Each backend's latest run alone could pair one sweep's
    # MTL5 with another sweep's library.
    @staticmethod
    def _tree(tmp_path, sweeps):
        src = SAMPLE / "ryzen-9-8945hs"
        root = tmp_path / "two-sweeps"
        for where, backends in sweeps.items():
            (root / where).mkdir(parents=True)
            for b in backends:
                for name in (f"blas_sweep_{b}.csv", f"blas_sweep_{b}.csv.sysinfo"):
                    (root / where / name).write_bytes((src / name).read_bytes())
        con, _ = bench.ingest(root, time_from_git=False)
        return con

    def test_two_undated_sweeps_are_refused(self, tmp_path):
        con = self._tree(tmp_path, {"a": ("native", "mkl"), "b": ("native", "mkl")})
        with pytest.raises(LookupError, match="more than one sweep .*a, b"):
            analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)

    def test_an_undated_sweep_is_not_taken_for_the_older(self, tmp_path):
        con = self._tree(
            tmp_path, {"20260101T000000Z": ("native", "mkl"), "later": ("native", "mkl")}
        )
        with pytest.raises(LookupError, match="no run times"):
            analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)

    def test_the_latest_sweep_is_read_whole(self, tmp_path):
        # The newer sweep measured MKL alone: its MKL is not paired with the
        # older sweep's native build.
        con = self._tree(
            tmp_path, {"20260101T000000Z": ("native", "mkl"), "20261201T000000Z": ("mkl",)}
        )
        s = analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)
        assert s.empty

    def test_the_latest_sweep_is_read(self, tmp_path):
        con = self._tree(
            tmp_path,
            {"20260101T000000Z": ("native", "mkl"), "20261201T000000Z": ("native", "mkl")},
        )
        s = analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)
        paths = dict(con.execute("SELECT run_id, path FROM runs").fetchall())
        assert {paths[r].split("/")[0] for r in s["run_id"]} == {"20261201T000000Z"}

    def test_sweeps_tied_for_the_latest_are_refused(self, tmp_path):
        con = self._tree(
            tmp_path,
            {"x/20261201T000000Z": ("native", "mkl"), "y/20261201T000000Z": ("native", "mkl")},
        )
        with pytest.raises(LookupError, match="more than one sweep"):
            analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)

    def test_a_repeat_after_a_runs_first_operation_is_seen(self, tmp_path):
        # The newer sweep is a native run of gemv alone. The older native run
        # starts with another operation, so its first row repeats nothing:
        # the repeat is gemv. The newer sweep has no MKL run to compare with,
        # so nothing is compared, rather than both native gemv runs.
        new = "20261201T000000Z"
        con = self._tree(tmp_path, {"20260101T000000Z": ("native", "mkl")})
        src = SAMPLE / "ryzen-9-8945hs" / "blas_sweep_native.csv"
        lines = src.read_text().splitlines()
        assert lines[1].split(",")[0] != "gemv"
        root = tmp_path / "two-sweeps"
        (root / new).mkdir()
        gemv = [lines[0], *(x for x in lines[1:] if x.startswith("gemv,"))]
        (root / new / src.name).write_text("\n".join(gemv) + "\n")
        (root / new / f"{src.name}.sysinfo").write_bytes(
            (SAMPLE / "ryzen-9-8945hs" / f"{src.name}.sysinfo").read_bytes()
        )
        con, _ = bench.ingest(root, time_from_git=False)
        s = analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)
        assert s.empty

    def test_a_run_holding_two_backends_is_checked_per_backend(self, tmp_path):
        # The older run is one file with MKL's rows first, then native's; the
        # newer sweep is a native run alone. The repeat is native's, behind
        # MKL in the older file, and the newer sweep has no MKL to compare.
        ryzen = SAMPLE / "ryzen-9-8945hs"
        root = tmp_path / "mixed"
        old, new = root / "20260101T000000Z", root / "20261201T000000Z"
        old.mkdir(parents=True)
        new.mkdir()
        mkl = (ryzen / "blas_sweep_mkl.csv").read_text().splitlines()
        native = (ryzen / "blas_sweep_native.csv").read_text().splitlines()
        assert mkl[0] == native[0]
        (old / "blas_sweep_mixed.csv").write_text("\n".join([*mkl, *native[1:]]) + "\n")
        (new / "blas_sweep_native.csv").write_text("\n".join(native) + "\n")
        for d, name in ((old, "blas_sweep_mixed.csv"), (new, "blas_sweep_native.csv")):
            (d / f"{name}.sysinfo").write_bytes(
                (ryzen / "blas_sweep_native.csv.sysinfo").read_bytes()
            )
        con, _ = bench.ingest(root, time_from_git=False)
        s = analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)
        assert s.empty

    def test_one_sweep_spread_over_directories_is_still_one(self, tmp_path):
        con = self._tree(tmp_path, {"a": ("native",), "b": ("mkl",)})
        s = analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)
        assert not s.empty


def test_a_commit_on_a_machine_without_runs(con):
    with pytest.raises(LookupError, match="machine='nowhere', commit='b2d0227'"):
        analyze.vendor_gap(con, "nowhere", commit="b2d0227")


class TestSweepGapPairing:
    def test_a_displayed_machine_name_selects_its_rows(self, con):
        everything = analyze.sweep_gap(con, tiers=BOTH)
        for name in set(everything["machine"]):
            picked = analyze.sweep_gap(con, name, tiers=BOTH)
            assert set(picked["machine"]) == {name}
            assert len(picked) == (everything["machine"] == name).sum()
        fp = everything["machine_fingerprint"].iloc[0]
        assert set(analyze.sweep_gap(con, fp, tiers=BOTH)["machine_fingerprint"]) == {fp}

    def test_only_backends_at_one_thread_count_are_paired(self, root):
        # A scaling sweep names its pool size in the backend (mkl-t8). The
        # one-thread MTL5 sweep must not be compared with the 8-thread MKL.
        src = (root / "ryzen-9-8945hs" / "blas_sweep_mkl.csv").read_text().splitlines()
        box = root / "scaling-box"
        box.mkdir()
        for backend in ("native-t1", "mkl-t1", "mkl-t8"):
            lines = [src[0]] + [line.replace(",mkl,", f",{backend},", 1) for line in src[1:]]
            (box / f"scaling_{backend}.csv").write_text("\n".join(lines) + "\n")
        con, _ = bench.ingest(root, time_from_git=False)
        s = analyze.sweep_gap(con, mtl5=("native-t1",), references=("mkl-t1", "mkl-t8"), tiers=BOTH)
        assert not s.empty
        assert set(s["reference"]) == {"mkl-t1"}
        assert set(s["threads"]) == {1}
        eight = analyze.sweep_gap(con, mtl5=("mkl-t8",), references=("mkl-t1",), tiers=BOTH)
        assert eight.empty

    def test_a_name_selects_every_run_of_its_machine(self, root):
        # The same machine's MKL sweep, committed in another directory: the
        # fingerprint pairs it, and selecting the machine by name keeps it.
        ryzen, again = root / "ryzen-9-8945hs", root / "ryzen-again"
        again.mkdir()
        for name in ("blas_sweep_mkl.csv", "blas_sweep_mkl.csv.sysinfo"):
            (ryzen / name).rename(again / name)
        con, _ = bench.ingest(root, time_from_git=False)
        s = analyze.sweep_gap(con, "ryzen-9-8945hs", tiers=BOTH)
        gemm = s.query("operation == 'gemm' and mtl5 == 'native'")
        assert "mkl" in set(gemm["reference"])

    def test_runs_without_a_machine_identity_pair_only_in_their_directory(self, root):
        # Two sweeps without sidecars share the empty identity's fingerprint;
        # from two directories they are two machines, and are not compared.
        for box, backend in (("box-a", "native"), ("box-b", "mkl")):
            (root / box).mkdir()
            src = root / "ryzen-9-8945hs" / f"blas_sweep_{backend}.csv"
            (root / box / src.name).write_bytes(src.read_bytes())
        con, _ = bench.ingest(root, time_from_git=False)
        s = analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)
        # The identified machines' gemm pairs; the two boxes' does not.
        machines = set(s.query("operation == 'gemm'")["machine"])
        assert "ryzen-9-8945hs" in machines
        assert all("i7-12700k" in m.lower() or m == "ryzen-9-8945hs" for m in machines)

    def test_a_run_with_hardware_but_no_cpu_brand_keeps_its_machine(self, root):
        # Two hosts in one directory whose sidecars name the hardware but no
        # CPU brand: two fingerprints, so two machines, and never compared.
        ryzen, shared = root / "ryzen-9-8945hs", root / "shared"
        shared.mkdir()
        for backend, host in (("native", "box-a"), ("mkl", "box-b")):
            name = f"blas_sweep_{backend}.csv"
            (shared / name).write_bytes((ryzen / name).read_bytes())
            side = [
                line
                for line in (ryzen / f"{name}.sysinfo").read_text().splitlines()
                if not line.startswith(("cpu_brand=", "preflight_host="))
            ]
            (shared / f"{name}.sysinfo").write_text(
                "\n".join([*side, f"preflight_host={host}"]) + "\n"
            )
        con, _ = bench.ingest(root, time_from_git=False)
        s = analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)
        fps = set(
            con.execute(
                "SELECT machine_fingerprint FROM runs WHERE path LIKE 'shared/%'"
            ).fetchall()
        )
        assert len(fps) == 2
        assert not s["machine_fingerprint"].isin({fp for (fp,) in fps}).any()


def test_a_library_entry_at_another_version_is_still_compared(root):
    # The library's entry and MTL5's are different entries, each with its own
    # version counter; a new CHOLMOD definition must not drop the pair.
    for s in SESSIONS:
        _edit(root, s, "blas-t1", *CHOLMOD, version=7)
    con, _ = bench.ingest(root, time_from_git=False)
    g = analyze.vendor_gap(con)
    row = _row(g, comparison="library", op=LDLT[1], shape=LDLT[2], reference="CHOLMOD")
    assert row["sessions"] == 2


def test_a_zero_rate_is_not_compared(root):
    path = root / "ryzen-9-8945hs" / "blas_sweep_mkl.csv"
    lines = path.read_text().splitlines()
    head = lines[0].split(",")
    out = [lines[0]]
    for line in lines[1:]:
        v = line.split(",")
        if v[head.index("operation")] == "gemm" and v[head.index("size")] == "1025":
            v[head.index("gflops")] = "0"
        out.append(",".join(v))
    path.write_text("\n".join(out) + "\n")
    con, _ = bench.ingest(root, time_from_git=False)
    s = analyze.sweep_gap(con, "ryzen-9-8945hs", tiers=BOTH)
    assert s.query("operation == 'gemm' and size == 1025 and reference == 'mkl'").empty
    assert not s.query("operation == 'gemm' and size == 1025").empty  # openblas remains
    assert np.isfinite(s["pct"]).all()


def test_an_inferred_version_is_compared_as_ingested(root):
    # The native result has no version (ingest infers one from the date);
    # the blas result says version 2. They are not one definition.
    path = root / BENCH / SESSIONS[0] / "native-t1.json"
    doc = json.loads(path.read_text())
    for r in doc["results"]:
        if (r["area"], r["op"], r["dtype"], r["shape"]) == ("blas3", "gemm", "f64", GEMM[2]):
            del r["version"]
    path.write_text(json.dumps(doc))
    _edit(root, SESSIONS[0], "blas-t1", *GEMM, version=2)
    con, _ = bench.ingest(root, time_from_git=False)
    row = _row(analyze.vendor_gap(con), comparison="build", mtl5="native", op="gemm", shape=GEMM[2])
    assert row["sessions"] == 1


def _copy_run(
    root: Path,
    session: str,
    run: str,
    new_name: str,
    *,
    dest: Path | None = None,
    sidecar_edits: dict | None = None,
    json_edits: dict | None = None,
) -> None:
    """Copy one run (its JSON and sidecar) beside itself, or into ``dest``."""
    src = root / BENCH / session
    dest = dest or src
    dest.mkdir(parents=True, exist_ok=True)
    doc = json.loads((src / f"{run}.json").read_text())
    doc.update(json_edits or {})
    (dest / f"{new_name}.json").write_text(json.dumps(doc))
    lines = (src / f"{run}.json.sysinfo").read_text().splitlines()
    for k, v in (sidecar_edits or {}).items():
        lines = [ln for ln in lines if not ln.startswith(k + "=")] + [f"{k}={v}"]
    (dest / f"{new_name}.json.sysinfo").write_text("\n".join(lines) + "\n")


class TestVendorGapOneRunPerBuild:
    """#224: a session's reference was whichever of two runs the query returned
    first, and two MTL5 runs of one label were pooled as two sessions."""

    def test_two_reference_runs_in_a_session_are_refused(self, root):
        _copy_run(root, SESSIONS[0], "blas-t1", "blas-t1-rerun")
        con, _ = bench.ingest(root, time_from_git=False)
        with pytest.raises(LookupError, match="2 'blas' runs at threads=1: .*blas-t1-rerun.json"):
            analyze.vendor_gap(con)

    def test_two_mtl5_runs_of_one_label_are_refused(self, root):
        _copy_run(root, SESSIONS[1], "native-t1", "native-t1-again")
        con, _ = bench.ingest(root, time_from_git=False)
        with pytest.raises(LookupError, match=f"session '{BENCH}/{SESSIONS[1]}'.*'native' runs"):
            analyze.vendor_gap(con)

    def test_one_run_per_thread_count_is_not_a_duplicate(self, full_con):
        # The latest session ran each build at one and at eight threads.
        g = analyze.vendor_gap(full_con)
        assert set(g["threads"]) == {1, 8}


def _set_run_field(root: Path, session: str, run: str, key: str, value: str) -> None:
    """Change a field in a run's sidecar, and in the JSON too when it holds
    it, as the two must agree for the run to be ingested."""
    side = root / BENCH / session / f"{run}.json.sysinfo"
    lines = side.read_text().splitlines()
    lines = [f"{key}={value}" if ln.startswith(f"{key}=") else ln for ln in lines]
    side.write_text("\n".join(lines) + "\n")
    path = root / BENCH / session / f"{run}.json"
    doc = json.loads(path.read_text())
    if key in doc:
        doc[key] = value
        path.write_text(json.dumps(doc))


class TestVendorGapOneStatePerPair:
    """#292: runs were paired by session and thread count only, so a session
    whose runs differ in problem class or machine state gave complete gaps."""

    def test_a_different_problem_class_is_refused(self, root):
        _set_run_field(root, SESSIONS[1], "blas-t1", "class", "OTHERCLASS")
        con, report = bench.ingest(root, time_from_git=False)
        assert not [o for o in report.outcomes if o.status == "rejected"]
        with pytest.raises(
            ValueError,
            match=rf"session '{BENCH}/{SESSIONS[1]}'.*problem class \(class\) at threads=1 "
            r"\(blas: OTHERCLASS; native: medium; native-fast: medium\)",
        ):
            analyze.vendor_gap(con)

    def test_a_different_machine_state_is_refused(self, root):
        _set_run_field(root, SESSIONS[0], "native-t1", "governor", "powersave")
        con, _ = bench.ingest(root, time_from_git=False)
        with pytest.raises(ValueError, match=r"machine state \(state_class\) at threads=1"):
            analyze.vendor_gap(con)

    def test_state_differing_across_thread_counts_is_not_refused(self, full_con):
        """The latest session's t1 and t8 runs differ in bench_cpus, which is
        part of state_class: only runs at one thread count are compared."""
        runs = full_con.execute(
            "SELECT DISTINCT state_class FROM current_runs WHERE path LIKE ?",
            [f"%{LATEST}%"],
        ).fetchall()
        assert len(runs) == 2
        assert set(analyze.vendor_gap(full_con)["threads"]) == {1, 8}


class TestVendorGapMachines:
    """#224: runs were grouped by the machine label, so two boxes sharing one
    label read as one machine and their sessions pooled."""

    def test_two_fingerprints_sharing_a_label_stay_apart(self, root):
        other = root / "i7-other" / "mtl5_bench" / "20261128T030000Z"
        for run in ("blas-t1", "native-t1", "native-fast-t1"):
            _copy_run(root, SESSIONS[0], run, run, dest=other,
                      sidecar_edits={"preflight_host": "sw-99"})  # fmt: skip
        con, _ = bench.ingest(root, time_from_git=False)
        g = analyze.vendor_gap(con)
        names = set(g["machine"])
        assert len(names) == 2 and all(n.startswith("i7-12700k [") for n in names), names
        rows = g[(g["comparison"] == "build") & (g["mtl5"] == "native") & (g["op"] == "gemm")
                 & (g["shape"] == GEMM[2]) & (g["dtype"] == "f64")]  # fmt: skip
        assert sorted(rows["sessions"]) == [1, 2]

    def test_a_label_that_reads_like_a_renamed_one_still_stays_apart(self, root):
        """Labels "box", "box" and "box [<first box's fingerprint>]": the
        first round of suffixes makes the first and third names equal."""
        boxes = {}
        for host in ("sw-91", "sw-92", "sw-93"):
            where = root / f"box-{host}" / "mtl5_bench" / "20261128T030000Z"
            for run in ("blas-t1", "native-t1", "native-fast-t1"):
                _copy_run(root, SESSIONS[0], run, run, dest=where,
                          sidecar_edits={"preflight_host": host})  # fmt: skip
            boxes[host] = where
        con, _ = bench.ingest(root, time_from_git=False)
        fp = dict(
            con.execute(
                "SELECT split_part(path, '/', 1), machine_fingerprint FROM current_runs "
                "WHERE path LIKE 'box-%'"
            ).fetchall()
        )
        labels = {"sw-91": "box", "sw-92": "box", "sw-93": f"box [{fp['box-sw-91']}]"}
        for host, where in boxes.items():
            for run in ("blas-t1", "native-t1", "native-fast-t1"):
                _copy_run(root, SESSIONS[0], run, run, dest=where,
                          sidecar_edits={"preflight_host": host, "machine": labels[host]},
                          json_edits={"machine": labels[host]})  # fmt: skip
        con, _ = bench.ingest(root, time_from_git=False)
        g = analyze.vendor_gap(con, threads=1)
        gemm = g[(g["comparison"] == "build") & (g["mtl5"] == "native") & (g["op"] == "gemm")
                 & (g["shape"] == GEMM[2]) & (g["dtype"] == "f64")]  # fmt: skip
        boxes_rows = gemm[gemm["machine"].str.startswith("box")]
        assert len(boxes_rows) == 3 and boxes_rows["machine"].is_unique
        assert (boxes_rows["sessions"] == 1).all()

    def test_one_fingerprint_keeps_its_plain_name(self, con):
        assert set(analyze.vendor_gap(con)["machine"]) == {"i7-12700k"}

    def test_a_run_with_no_machine_label_is_named_by_its_fingerprint(self, root):
        for s in SESSIONS:
            for run in ("blas-t1", "native-t1", "native-fast-t1"):
                _copy_run(root, s, run, run, sidecar_edits={"machine": ""},
                          json_edits={"machine": ""})  # fmt: skip
        con, _ = bench.ingest(root, time_from_git=False)
        g = analyze.vendor_gap(con, tiers=BOTH)
        fp = con.execute(
            "SELECT DISTINCT machine_fingerprint FROM current_runs WHERE schema = 'mtl5-bench/1'"
        ).fetchall()
        assert set(g["machine"]) == {fp[0][0]} and len(fp) == 1

    def test_sessions_are_told_apart_by_directory(self, root):
        # The same session name under two directories of one machine is two
        # sessions, not one.
        twin = root / "i7-12700k-copy" / "mtl5_bench" / SESSIONS[0]
        for run in ("blas-t1", "native-t1", "native-fast-t1"):
            _copy_run(root, SESSIONS[0], run, run, dest=twin)
        con, _ = bench.ingest(root, time_from_git=False)
        row = _row(analyze.vendor_gap(con), comparison="build", mtl5="native", op="gemm",
                   shape=GEMM[2])  # fmt: skip
        assert row["sessions"] == 3


class TestVendorGapUnidentifiedRuns:
    """Runs whose sidecars name no hardware and no host share the empty
    identity's fingerprint. Each directory of them is its own machine, so one
    directory's newer commit does not drop another's runs."""

    IDENTITY = ("cpu_vendor", "cpu_brand", "cpu_arch", "cpu_logical_cores", "preflight_host")

    def _unidentified(self, root, where, commit):
        dest = root / where / "mtl5_bench" / SESSIONS[0]
        blank = {k: "" for k in self.IDENTITY} | {"git_commit": commit}
        for run in ("blas-t1", "native-t1", "native-fast-t1"):
            _copy_run(root, SESSIONS[0], run, run, dest=dest, sidecar_edits=blank)

    def test_two_directories_at_different_commits_both_appear(self, tmp_path):
        root = tmp_path / "data"
        shutil.copytree(SAMPLE, root, ignore=shutil.ignore_patterns(LATEST))
        self._unidentified(root, "box-a", "aaaaaaaaaaaa")
        self._unidentified(root, "box-b", "bbbbbbbbbbbb")
        con, _ = bench.ingest(root, time_from_git=False)
        g = analyze.vendor_gap(con, tiers=BOTH)
        commits = set(g["git_commit"])
        assert {"aaaaaaaaaaaa", "bbbbbbbbbbbb"} <= commits, commits
        box = g[g["git_commit"] == "aaaaaaaaaaaa"]
        assert (box["sessions"] == 1).all()

    def test_a_run_without_a_commit_is_not_compared_by_commit(self, tmp_path):
        # An incomplete run with no commit is not a candidate for commit=:
        # _named_code drops it before the prefix match.
        root = tmp_path / "data"
        shutil.copytree(SAMPLE, root, ignore=shutil.ignore_patterns(LATEST))
        self._unidentified(root, "box-c", "")
        con, _ = bench.ingest(root, time_from_git=False)
        # Ingest records the empty commit as '' (incomplete tier).
        blank = con.execute(
            "SELECT count(*) FROM runs "
            "WHERE machine_dir = 'box-c' AND coalesce(git_commit, '') = ''"
        ).fetchone()[0]
        assert blank == 3
        g = analyze.vendor_gap(con, commit="b2d0227", tiers=BOTH)
        assert set(g["git_commit"]) == {"b2d022726b3d"}


class TestSessionsUnidentifiedRuns:
    """#242: machines(), cross_machine() and thread_scaling keyed a machine by
    its fingerprint alone, so every box whose sidecars name no hardware and no
    host pooled into one, as vendor_gap did before #224's fix."""

    IDENTITY = TestVendorGapUnidentifiedRuns.IDENTITY
    NEW = "20261201T000000Z"

    def _box(self, root, where, session, runs, commit, src=LATEST):
        dest = root / where / "mtl5_bench" / session
        blank = {k: "" for k in self.IDENTITY} | {"git_commit": commit}
        for run in runs:
            _copy_run(root, src, run, run, dest=dest, sidecar_edits=blank)

    @pytest.fixture
    def two_boxes(self, tmp_path):
        # box-a: a newer commit at 1 and 8 threads. box-b: an older commit at
        # 1 thread only. Both unidentified, so one fingerprint.
        root = tmp_path / "data"
        shutil.copytree(SAMPLE, root)
        self._box(root, "box-a", self.NEW, ("native-t1", "native-t8"), "aaaaaaaaaaaa")
        self._box(root, "box-b", SESSIONS[0], ("native-t1",), "bbbbbbbbbbbb", src=SESSIONS[0])
        con, _ = bench.ingest(root, time_from_git=False)
        return con

    def test_machines_keeps_each_directory(self, two_boxes):
        m = analyze.machines(two_boxes, tiers=BOTH)
        by_dir = {d: set(g["threads"]) for d, g in m.groupby("machine_dir")}
        assert by_dir.get("box-a") == {8}
        # Its own most threads and its own latest commit, not box-a's.
        assert by_dir.get("box-b") == {1}
        assert set(m.loc[m["machine_dir"] == "box-b", "git_commit"]) == {"bbbbbbbbbbbb"}

    def test_nested_directories_are_two_machines(self, tmp_path):
        # machine_dir is the first path component, "rack" for both; the
        # directory holding the sessions tells them apart.
        root = tmp_path / "data"
        shutil.copytree(SAMPLE, root)
        self._box(root, "rack/box-a", self.NEW, ("native-t1", "native-t8"), "aaaaaaaaaaaa")
        self._box(root, "rack/box-b", SESSIONS[0], ("native-t1",), "bbbbbbbbbbbb", src=SESSIONS[0])
        con, _ = bench.ingest(root, time_from_git=False)
        m = analyze.machines(con, tiers=BOTH)
        rack = m[m["machine_dir"] == "rack"]
        assert {(c, t) for c, t in zip(rack["git_commit"], rack["threads"])} == {
            ("aaaaaaaaaaaa", 8),
            ("bbbbbbbbbbbb", 1),
        }

    def test_a_directory_named_like_a_fingerprint_still_gets_its_own_name(self):
        # Identified machine A (fingerprint F, label "box") and unidentified
        # U (session directory "F", label "box [F]"): one round makes both
        # "box [F]", and suffixing _where again never separated them.
        import pandas as pd

        runs = pd.DataFrame(
            {
                "machine": ["box", "box [F]", "box"],
                "machine_fingerprint": ["F", "nobody", "G"],
                "_origin": ["F", "unidentified:F", "G"],
                "_where": ["F", "F", "G"],
            }
        )
        out = analyze._distinct_names(runs)
        assert out.groupby("machine")["_origin"].nunique().max() == 1
        assert out["machine"].nunique() == 3
        assert out.loc[2, "machine"] == "box [G]"

    def test_unique_labels_are_kept(self):
        import pandas as pd

        runs = pd.DataFrame(
            {
                "machine": ["a", None, ""],
                "machine_fingerprint": ["F", "G", "H"],
                "_origin": ["F", "G", "H"],
                "_where": ["F", "G", "H"],
            }
        )
        assert list(analyze._distinct_names(runs)["machine"]) == ["a", "G", "H"]

    def test_cross_machine_keeps_each_directory(self, two_boxes):
        df = analyze.cross_machine(two_boxes, ["blas3/gemm"], tiers=BOTH)
        assert {"box-a", "box-b"} <= set(df["machine_dir"])
        # All three keep the label i7-12700k; plot.cross_machine groups by
        # machine, so each needs its own name, or two boxes pool in one median.
        names = df.groupby("machine_dir")["machine"].unique()
        assert all(len(n) == 1 for n in names)
        assert len({n[0] for n in names}) == len(names) == 3
        assert all(n[0].startswith("i7-12700k [") for n in names)

    def test_thread_scaling_pairs_only_within_a_directory(self, tmp_path):
        # box-a has the latest 8-thread run and no 1-thread run; box-b has a
        # 1-thread run of the same commit, build and state. They are two boxes.
        root = tmp_path / "data"
        shutil.copytree(SAMPLE, root)
        self._box(root, "box-a", self.NEW, ("native-t8",), "cccccccccccc")
        self._box(root, "box-b", self.NEW, ("native-t1",), "cccccccccccc")
        con, _ = bench.ingest(root, time_from_git=False)
        with pytest.raises(LookupError, match="no 1-thread run comparable"):
            analyze.thread_scaling(con, "box-a", tiers=BOTH)

    def test_thread_scaling_refuses_a_label_other_machines_carry(self, tmp_path):
        # i7-12700k is the vendor sample's directory and box-a's and box-b's
        # label: three machines. thread_scaling took the latest box carrying
        # the label (box-a) where capability took the directory (#311).
        root = tmp_path / "data"
        shutil.copytree(SAMPLE, root)
        self._box(root, "box-a", self.NEW, ("native-t1", "native-t8"), "cccccccccccc")
        self._box(root, "box-b", self.NEW, ("native-t1",), "cccccccccccc")
        con, _ = bench.ingest(root, time_from_git=False)
        for kind in ("thread_scaling", "capability", "roofline"):
            with pytest.raises(LookupError, match=r"'i7-12700k' names 3 machines"):
                getattr(analyze, kind)(con, "i7-12700k", tiers=BOTH)
        df = analyze.thread_scaling(con, "box-a", tiers=BOTH)
        assert set(df["machine_dir"]) == {"box-a"}
        assert set(df["threads"]) == {1, 8}


class TestSweepGapSingleBackendOlderSweep:
    """The #222 sweep's gap: an older sweep that measured one backend."""

    _tree = staticmethod(TestSweepGapOneSweepPerMachine._tree)

    def test_a_repeated_backend_reads_the_latest_sweep_only(self, tmp_path):
        con = self._tree(
            tmp_path, {"20260101T000000Z": ("mkl",), "20261201T000000Z": ("native", "mkl")}
        )
        s = analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)
        assert not s.empty
        paths = dict(con.execute("SELECT run_id, path FROM runs").fetchall())
        assert all(paths[r].startswith("20261201T000000Z/") for r in s["run_id"])

    def test_a_backend_no_newer_sweep_repeats_is_read_with_it(self, tmp_path):
        # Spread over directories without a repeat: one sweep, read whole, as
        # _one_sweep_per_machine documents.
        con = self._tree(tmp_path, {"20260101T000000Z": ("mkl",), "20261201T000000Z": ("native",)})
        s = analyze.sweep_gap(con, mtl5=("native",), references=("mkl",), tiers=BOTH)
        assert not s.empty and set(s["reference"]) == {"mkl"}


class TestOneRunPerBuildKey:
    """_one_run_per_build's key, directly (#292's regression gap): a repeat is
    one machine, thread count, session directory and label."""

    @staticmethod
    def _runs(*rows):
        import pandas as pd

        cols = ["_origin", "threads", "_dir", "label", "path", "machine"]
        return pd.DataFrame([(*r, f"{r[2]}/{r[3]}-{i}.json", "m") for i, r in enumerate(rows)],
                            columns=cols)  # fmt: skip

    @pytest.mark.parametrize(
        "other",
        [("B", 1, "d", "native"), ("A", 8, "d", "native"), ("A", 1, "e", "native"),
         ("A", 1, "d", "blas")],
        ids=["another machine", "another thread count", "another session", "another label"],
    )  # fmt: skip
    def test_one_field_apart_is_not_a_repeat(self, other):
        analyze._one_run_per_build(self._runs(("A", 1, "d", "native"), other))

    def test_all_four_equal_is_refused(self):
        with pytest.raises(LookupError, match="session 'd' of 'm' has 2 'native' runs"):
            analyze._one_run_per_build(self._runs(("A", 1, "d", "native"), ("A", 1, "d", "native")))


def test_states_without_placement(full_con):
    """The latest session's t1 and t8 runs differ only in the CPUs they ran
    on; without placement their states are one (#292's regression gap)."""
    ids = [
        r
        for (r,) in full_con.execute(
            "SELECT run_id FROM current_runs WHERE path LIKE ? AND label = 'native' "
            "ORDER BY threads",
            [f"%{LATEST}%"],
        ).fetchall()
    ]
    full = dict(full_con.execute("SELECT run_id, state_class FROM current_runs").fetchall())
    assert full[ids[0]] != full[ids[1]]
    bare = analyze._states_without_placement(full_con, ids)
    assert bare[0] == bare[1] and "bench_cpus" not in bare[0]
    assert analyze._states_without_placement(full_con, ["no-such-run"]) == [
        "governor ? | turbo ? | power ? | clocks ? | gates ?"
    ]


class TestOneMachine:
    """_one_machine, the rule every entry point resolves a name with (#311)."""

    def test_a_directory_across_a_hardware_change_is_one_machine(self):
        hit = analyze._one_machine("box", ["x", "x"], ["box", "box"], ["F", "G"], ["F", "G"])
        assert hit == [True, True]

    def test_the_same_box_in_another_directory_is_one_machine(self):
        hit = analyze._one_machine("box", ["box", "box"], ["box", "copy"], ["F", "F"], ["F", "F"])
        assert hit == [True, True]

    def test_a_label_that_is_another_directory_names_two(self):
        with pytest.raises(LookupError, match="'box' names 2 machines: the machine directory"):
            analyze._one_machine("box", ["other", "box"], ["box", "elsewhere"], ["F", "G"],
                                 ["F", "G"])  # fmt: skip

    def test_another_name_counts_too(self):
        # sweep_gap's CPU names: a sweep outside a machine directory.
        with pytest.raises(LookupError, match="names 2 machines"):
            analyze._one_machine("i7", ["a", "b"], ["", ""], ["F", "G"], ["F", "G"],
                                 extra=["i7", "i7"])  # fmt: skip
        hit = analyze._one_machine("i7", ["a", "b"], ["", ""], ["F", "G"], ["F", "G"],
                                   extra=["i7", "m2"])  # fmt: skip
        assert hit == [True, False]


def test_sweep_gap_reads_the_libraries_a_tree_has(tmp_path):
    """Its default list names five backends; a tree with fewer is compared,
    not refused as rate_vs_size refuses an explicit typo (CodeRabbit)."""
    root = tmp_path / "data"
    shutil.copytree(SAMPLE, root)
    for f in root.rglob("*_sweep_mkl.csv*"):
        f.unlink()
    con, _ = bench.ingest(root, time_from_git=False)
    have = set(analyze.rate_vs_size(con, tiers=BOTH)["backend"])
    assert "mkl" not in have and {"native", "blis"} <= have
    s = analyze.sweep_gap(con, tiers=BOTH)
    assert not s.empty and set(s["reference"]) <= have
