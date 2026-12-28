"""Benchmark ingestion and provenance (mtl5.bench, #121 milestone P1).

The fixtures under tests/data/bench are three unmodified mtl5_bench runs
copied from stillwater-sc/mtl5 benchmarks/data: two native-t1 runs on the
i7-12700K a day apart (one series), and one on the Jetson Orin. The
negative cases edit copies of them in a temporary directory.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

from mtl5 import bench  # noqa: E402
from mtl5.bench import sysinfo as si  # noqa: E402
from mtl5.bench.cli import main as cli_main  # noqa: E402

FIXTURES = Path(__file__).parent / "data" / "bench"
I7_A = "i7-12700k/mtl5_bench/20261111T190041Z/native-t1.json"
I7_B = "i7-12700k/mtl5_bench/20261112T004852Z/native-t1.json"
JETSON = "jetson-orin/mtl5_bench/20261113T131507Z/native-t1.json"


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    shutil.copytree(FIXTURES, root)
    return root


def _load(root: Path, rel: str) -> dict:
    return json.loads((root / rel).read_text())


def _dump(root: Path, rel: str, doc: dict) -> None:
    (root / rel).write_text(json.dumps(doc))


def _edit_sidecar(root: Path, rel: str, **changes: str | None) -> None:
    """Set (or, with None, delete) sidecar keys."""
    path = root / (rel + ".sysinfo")
    fields, _ = si.parse_sysinfo(path.read_text())
    for k, v in changes.items():
        if v is None:
            fields.pop(k, None)
        else:
            fields[k] = v
    path.write_text("".join(f"{k}={v}\n" for k, v in fields.items()))


def _entries(root: Path, rel: str) -> set[tuple[str, ...]]:
    return {
        tuple(r[k] for k in ("area", "op", "dtype", "shape")) for r in _load(root, rel)["results"]
    }


def _status(report: bench.IngestReport, rel: str) -> bench.FileOutcome:
    (o,) = [o for o in report.outcomes if o.path == rel]
    return o


def _scalar(con, sql: str, params=None):
    return con.execute(sql, params or []).fetchone()[0]


# --------------------------------------------------------------------------
# The committed fixtures
# --------------------------------------------------------------------------


class TestFixtures:
    def test_every_file_is_accounted_for(self, tree):
        con, report = bench.ingest(tree)
        on_disk = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file())
        assert sorted(o.path for o in report.outcomes) == on_disk
        assert report.counts() == {"ingested": 3, "paired": 3}
        assert _scalar(con, "SELECT count(*) FROM files") == 6

    def test_results_match_the_json(self, tree):
        con, _ = bench.ingest(tree)
        for rel in (I7_A, I7_B, JETSON):
            doc = _load(tree, rel)
            run_id = _scalar(con, "SELECT run_id FROM runs WHERE path = ?", [rel])
            assert _scalar(con, "SELECT count(*) FROM results WHERE run_id = ?", [run_id]) == len(
                doc["results"]
            )
            assert _scalar(con, "SELECT count(*) FROM probes WHERE run_id = ?", [run_id]) == len(
                doc["probes"]
            )
            first = doc["results"][0]
            gflops = _scalar(
                con,
                "SELECT gflops FROM results WHERE run_id = ? AND entry_id = ?",
                [run_id, "/".join(first[k] for k in ("area", "op", "dtype", "shape"))],
            )
            assert gflops == pytest.approx(first["gflops"])

    def test_one_machine_one_day_apart_is_one_series(self, tree):
        con, _ = bench.ingest(tree)
        keys = dict(con.execute("SELECT path, config_key FROM runs").fetchall())
        assert keys[I7_A] == keys[I7_B]
        assert keys[JETSON] != keys[I7_A]
        # Every entry the two i7 runs share is one series with two points.
        n = _scalar(
            con,
            """SELECT count(*) FROM (
                 SELECT series_key FROM trend_results WHERE machine = 'i7-12700k'
                 GROUP BY series_key HAVING count(*) = 2)""",
        )
        shared = _entries(tree, I7_A) & _entries(tree, I7_B)
        assert n == len(shared) > 0

    def test_machines_are_fingerprinted_by_hardware(self, tree):
        con, _ = bench.ingest(tree)
        rows = con.execute("SELECT cpu_brand, host FROM machines ORDER BY host").fetchall()
        assert rows == [
            ("ARMv8 Processor rev 1 (v8l)", "branes-jetson"),
            ("12th Gen Intel(R) Core(TM) i7-12700K", "sw-21"),
        ]

    def test_run_timestamp_comes_from_the_directory(self, tree):
        con, _ = bench.ingest(tree)
        ts = _scalar(con, "SELECT run_timestamp FROM runs WHERE path = ?", [I7_A])
        assert ts.isoformat() == "2026-11-11T19:00:41"

    def test_reingest_appends_nothing(self, tree):
        con, first = bench.ingest(tree)
        before = [
            _scalar(con, f"SELECT count(*) FROM {t}")
            for t in ("files", "runs", "results", "probes")
        ]
        con, second = bench.ingest(tree, con)
        after = [
            _scalar(con, f"SELECT count(*) FROM {t}")
            for t in ("files", "runs", "results", "probes")
        ]
        assert second.new_rows == 0 and first.new_rows == 6
        assert after == before
        assert second.counts() == first.counts()

    def test_database_file_round_trip_and_rebuild(self, tree, tmp_path):
        db = tmp_path / "bench.duckdb"
        con, _ = bench.ingest(tree, db)
        con.close()
        con, report = bench.ingest(tree, db)
        assert report.new_rows == 0
        con.close()
        con, report = bench.ingest(tree, db, rebuild=True)
        assert report.new_rows == 6
        con.close()


# --------------------------------------------------------------------------
# Provenance tiers
# --------------------------------------------------------------------------


def _trend_paths(con) -> set[str]:
    return {
        p
        for (p,) in con.execute(
            "SELECT DISTINCT r.path FROM trend_results t JOIN runs r USING (run_id)"
        ).fetchall()
    }


class TestIncomplete:
    def test_no_sidecar(self, tree):
        (tree / (I7_A + ".sysinfo")).unlink()
        con, report = bench.ingest(tree)
        o = _status(report, I7_A)
        assert o.status == "incomplete" and o.reasons == ["no .sysinfo sidecar"]
        assert I7_A not in _trend_paths(con)
        assert _scalar(con, "SELECT tier FROM runs WHERE path = ?", [I7_A]) == "incomplete"

    def test_sidecar_missing_a_required_key(self, tree):
        _edit_sidecar(tree, I7_A, compiler_version=None, governor=None)
        _, report = bench.ingest(tree)
        o = _status(report, I7_A)
        assert o.status == "incomplete"
        assert o.reasons == ["sidecar lacks compiler_version, governor"]

    def test_dirty_build(self, tree):
        _edit_sidecar(tree, I7_A, git_dirty="1")
        con, report = bench.ingest(tree)
        assert _status(report, I7_A).reasons == [
            "dirty build: the commit does not identify the code"
        ]
        assert _scalar(con, "SELECT git_dirty FROM runs WHERE path = ?", [I7_A]) is True

    def test_conflicting_duplicate_sidecar_key(self, tree):
        path = tree / (I7_A + ".sysinfo")
        path.write_text(path.read_text() + "turbo=disabled\n")
        _, report = bench.ingest(tree)
        # The conflicted key is dropped, so it is also missing.
        assert _status(report, I7_A).reasons == [
            "sidecar key 'turbo' has conflicting values",
            "sidecar lacks turbo",
        ]

    def test_conflicting_identity_key_is_order_independent(self, tree):
        path = tree / (I7_A + ".sysinfo")
        text = path.read_text()
        verdicts = []
        for extra in ("machine=other\n", None):
            if extra is None:
                # The contradicting value first, the matching one last.
                body = "machine=other\n" + text
            else:
                body = text + extra
            path.write_text(body)
            _, report = bench.ingest(tree)
            o = _status(report, I7_A)
            verdicts.append((o.status, o.reasons))
        assert verdicts[0] == verdicts[1]
        assert verdicts[0][0] == "incomplete"

    def test_sidecar_without_machine_state(self, tree):
        # Older sidecars (18 of MTL5's 134 runs) predate these keys.
        _edit_sidecar(tree, I7_A, clock_policy=None, bench_cpus=None)
        con, report = bench.ingest(tree)
        assert _status(report, I7_A).reasons == ["sidecar lacks clock_policy, bench_cpus"]
        assert I7_A not in _trend_paths(con)

    def _as_blas(self, tree, rel):
        doc = _load(tree, rel)
        doc["label"] = "blas"
        doc["probes"]["blas_vendor"] = ""
        _dump(tree, rel, doc)
        _edit_sidecar(tree, rel, label="blas", blas_vendor="")

    @pytest.mark.parametrize("probe", ["", "   "])
    def test_blas_run_without_a_vendor(self, tree, probe):
        self._as_blas(tree, I7_A)
        doc = _load(tree, I7_A)
        doc["probes"]["blas_vendor"] = probe
        _dump(tree, I7_A, doc)
        _, report = bench.ingest(tree)
        assert _status(report, I7_A).reasons == [
            "a blas run with no blas_vendor in the sidecar or the probes"
        ]

    def test_blas_vendor_from_the_probes_is_part_of_the_key(self, tree):
        for rel, vendor in ((I7_A, "openblas"), (I7_B, "mkl")):
            self._as_blas(tree, rel)
            doc = _load(tree, rel)
            doc["probes"]["blas_vendor"] = vendor
            _dump(tree, rel, doc)
        con, report = bench.ingest(tree)
        assert _status(report, I7_A).status == "ingested"
        keys = dict(con.execute("SELECT path, config_key FROM runs").fetchall())
        assert keys[I7_A] != keys[I7_B]
        assert _scalar(con, "SELECT backend FROM runs WHERE path = ?", [I7_B]) == "blas (mkl)"

    def test_empty_commit_and_host(self, tree):
        _edit_sidecar(tree, I7_A, git_commit="", preflight_host=" ", cxx_flags="")
        _, report = bench.ingest(tree)
        assert _status(report, I7_A).reasons == ["sidecar has empty preflight_host, git_commit"]

    def test_thread_count_disagreement(self, tree):
        _edit_sidecar(tree, I7_A, pool_size="4")
        _, report = bench.ingest(tree)
        assert _status(report, I7_A).reasons == ["sidecar pool_size=4 but probes.threads=1"]

    def test_pool_size_not_an_integer(self, tree):
        _edit_sidecar(tree, I7_A, pool_size="unknown")
        _, report = bench.ingest(tree)
        assert _status(report, I7_A).reasons == ["sidecar pool_size='unknown' is not an integer"]

    def test_timestamp_directory_with_a_digit_missing(self, tree):
        dest = tree / "i7-12700k" / "mtl5_bench" / "20261112T00485Z"
        (tree / I7_B).parent.rename(dest)
        _, report = bench.ingest(tree)
        o = _status(report, "i7-12700k/mtl5_bench/20261112T00485Z/native-t1.json")
        assert o.status == "incomplete" and "not a UTC timestamp" in o.reasons[0]

    def test_run_directory_without_a_timestamp(self, tree):
        dest = tree / "i7-12700k" / "mtl5_bench" / "latest"
        dest.mkdir()
        for suffix in ("", ".sysinfo"):
            shutil.move(tree / (I7_B + suffix), dest / ("native-t1.json" + suffix))
        con, report = bench.ingest(tree)
        o = _status(report, "i7-12700k/mtl5_bench/latest/native-t1.json")
        assert o.status == "incomplete"
        assert "not a UTC timestamp" in o.reasons[0]


class TestRejected:
    def _rejected(self, tree, rel=I7_A):
        con, report = bench.ingest(tree)
        o = _status(report, rel)
        assert o.status == "rejected"
        assert _scalar(con, "SELECT count(*) FROM runs WHERE path = ?", [rel]) == 0
        return o.reasons[0]

    def test_invalid_json(self, tree):
        (tree / I7_A).write_text("{not json")
        assert self._rejected(tree).startswith("invalid JSON")

    def test_other_schema(self, tree):
        doc = _load(tree, I7_A)
        doc["schema"] = "mtl5-bench/2"
        _dump(tree, I7_A, doc)
        assert self._rejected(tree) == "schema is 'mtl5-bench/2', not 'mtl5-bench/1'"

    def test_sidecar_contradicts_json(self, tree):
        _edit_sidecar(tree, I7_A, machine="ryzen-7-2700x")
        assert self._rejected(tree) == "sidecar says machine='ryzen-7-2700x', the JSON 'i7-12700k'"

    def test_sidecar_of_another_benchmark(self, tree):
        _edit_sidecar(tree, I7_A, benchmark="bench_all")
        assert "not mtl5_bench" in self._rejected(tree)

    def test_missing_result_field(self, tree):
        doc = _load(tree, I7_A)
        del doc["results"][3]["median_s"]
        _dump(tree, I7_A, doc)
        assert self._rejected(tree) == "results[3] has no finite median_s"

    def test_repeated_entry(self, tree):
        doc = _load(tree, I7_A)
        doc["results"].append(dict(doc["results"][0]))
        _dump(tree, I7_A, doc)
        assert "repeats entry" in self._rejected(tree)

    def test_probe_threads_missing(self, tree):
        doc = _load(tree, I7_A)
        del doc["probes"]["threads"]
        _dump(tree, I7_A, doc)
        assert self._rejected(tree) == "probes.threads is missing or not an integer"

    def test_huge_integer_median(self, tree):
        # 400 digits overflows a double; 5000 also exceeds Python 3.11+'s
        # integer-string limit inside json.loads. Either way, one rejection.
        for digits in (400, 5000):
            text = (tree / I7_A).read_text()
            first = _load(tree, I7_A)["results"][0]["median_s"]
            (tree / I7_A).write_text(
                text.replace(f'"median_s": {first}', '"median_s": 1' + "0" * digits, 1)
            )
            reason = self._rejected(tree)
            assert reason == "results[0] has no finite median_s" or reason.startswith(
                "invalid JSON"
            )
            shutil.copy(FIXTURES / I7_A, tree / I7_A)

    def test_out_of_range_optional_integer_is_dropped(self, tree):
        doc = _load(tree, I7_A)
        doc["results"][0]["samples"] = 2**70
        _dump(tree, I7_A, doc)
        con, report = bench.ingest(tree)
        assert _status(report, I7_A).status == "ingested"
        assert _scalar(con, "SELECT count(*) FROM results WHERE samples IS NULL") == 1

    def test_run_json_without_a_schema(self, tree):
        doc = _load(tree, I7_A)
        del doc["schema"]
        _dump(tree, I7_A, doc)
        assert self._rejected(tree) == "missing field 'schema'"

    def test_non_object_json(self, tree):
        (tree / I7_A).write_text("[]")
        assert self._rejected(tree) == "the JSON is not an object"

    def test_lone_surrogate_in_the_schema(self, tree):
        text = (tree / I7_A).read_text().replace('"mtl5-bench/1"', '"\\ud800"', 1)
        (tree / I7_A).write_text(text)
        con, report = bench.ingest(tree)
        o = _status(report, I7_A)
        assert (o.kind, o.status) == ("json", "rejected")
        assert _scalar(con, "SELECT count(*) FROM runs") == 2

    def test_lone_surrogate(self, tree):
        (tree / (I7_A + ".sysinfo")).unlink()
        doc = _load(tree, I7_A)
        text = json.dumps(doc).replace('"class": "medium"', '"class": "\\ud800"', 1)
        (tree / I7_A).write_text(text)
        assert self._rejected(tree) == "the JSON contains text that is not valid Unicode"

    def test_skipped_reason_not_a_string(self, tree):
        doc = _load(tree, I7_A)
        doc["skipped"] = [{"area": "direct", "op": "x", "dtype": "f64", "reason": 3}]
        _dump(tree, I7_A, doc)
        assert self._rejected(tree) == "skipped[0].reason is not a string"

    @pytest.mark.parametrize("key", ["median_s", "min_s"])
    def test_negative_timing(self, tree, key):
        doc = _load(tree, I7_A)
        doc["results"][2][key] = -1.0
        _dump(tree, I7_A, doc)
        assert self._rejected(tree) == f"results[2].{key} is negative"

    def test_sidecar_and_probes_disagree_on_the_blas_vendor(self, tree):
        doc = _load(tree, I7_A)
        doc["probes"]["blas_vendor"] = "mkl"
        _dump(tree, I7_A, doc)
        _edit_sidecar(tree, I7_A, blas_vendor="openblas")
        assert self._rejected(tree) == "sidecar says blas_vendor='openblas', the probes 'mkl'"

    def test_orphan_sidecar(self, tree):
        (tree / I7_A).unlink()
        _, report = bench.ingest(tree)
        o = _status(report, I7_A + ".sysinfo")
        assert o.status == "rejected" and "without its data file" in o.reasons[0]


class TestOtherFiles:
    def test_csv_report_figure_and_manifest(self, tree):
        (tree / "blas_sweep_mkl.csv").write_text("n,gflops\n")
        (tree / "blas_sweep_mkl.csv.sysinfo").write_text("machine=x\n")
        (tree / "i7-12700k" / "mtl5_bench" / "20261111T190041Z" / "summary.md").write_text("# s\n")
        (tree / "gemm.png").write_bytes(b"\x89PNG")
        (tree / ".sidecar-exempt").write_text("# none\n")
        (tree / "bench_blas.json").write_text('{"meta": {}, "results": []}')
        _, report = bench.ingest(tree)
        got = {o.path: (o.kind, o.status) for o in report.outcomes}
        assert got["blas_sweep_mkl.csv.sysinfo"] == ("sidecar", "paired")
        assert got["i7-12700k/mtl5_bench/20261111T190041Z/summary.md"] == ("report", "ignored")
        assert got["gemm.png"] == ("figure", "ignored")
        assert got[".sidecar-exempt"] == ("manifest", "ignored")
        # P2 reads both: a header no format matches stays deferred, and a
        # bench_blas.py document is ingested (incomplete: no sidecar).
        assert got["blas_sweep_mkl.csv"] == ("csv", "deferred")
        assert got["bench_blas.json"] == ("bench_blas/1", "incomplete")

    @pytest.mark.skipif(os.name == "nt", reason="POSIX byte file names")
    def test_a_non_utf8_file_name_is_accounted_for(self, tree):
        name = os.fsdecode(b"run-\xff.json")
        try:
            (tree / name).write_text("{}")
        except (OSError, UnicodeEncodeError):
            pytest.skip("this file system refuses non-UTF-8 names")
        # A valid name spelling the escape literally coexists with it.
        (tree / "run-\\xff.json").write_text("{}")
        con, report = bench.ingest(tree)
        (o,) = [o for o in report.outcomes if o.path.startswith("/non-utf8/")]
        assert o.path == "/non-utf8/" + b"run-\xff.json".hex()
        assert o.reasons == ["the file name is not UTF-8: run-\\xff.json"]
        assert _status(report, "run-\\xff.json").status == "rejected"
        assert report.counts()["ingested"] == 3
        con, report = bench.ingest(tree, con)
        assert report.new_rows == 0
        # Removing either is recorded on its own.
        (tree / name).unlink()
        con, report = bench.ingest(tree, con)
        assert [o.path for o in report.outcomes if o.status == "removed"] == [
            "/non-utf8/" + b"run-\xff.json".hex()
        ]
        (tree / "run-\\xff.json").unlink()
        con, report = bench.ingest(tree, con)
        assert [o.path for o in report.outcomes if o.status == "removed"] == ["run-\\xff.json"]

    def test_a_stat_error_aborts_the_walk(self, tree, monkeypatch):
        # Python 3.14's is_file() returns False on PermissionError; stat()
        # raises on every version, and the walk must not skip the file.
        real_stat = Path.stat

        def stat(self, *a, **k):
            if self.name == "native-t1.json" and "jetson-orin" in self.parts:
                raise PermissionError(13, "Permission denied", str(self))
            return real_stat(self, *a, **k)

        con, _ = bench.ingest(tree)
        monkeypatch.setattr(Path, "stat", stat)
        with pytest.raises(PermissionError):
            bench.ingest(tree, con)
        monkeypatch.undo()
        assert _scalar(con, "SELECT count(*) FROM files WHERE status = 'removed'") == 0

    def test_hidden_directories_are_not_walked(self, tree):
        (tree / ".git").mkdir()
        (tree / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        _, report = bench.ingest(tree)
        assert not any(o.path.startswith(".git/") for o in report.outcomes)


# --------------------------------------------------------------------------
# Append-only history
# --------------------------------------------------------------------------


class TestHistory:
    def test_changed_file_supersedes_its_run(self, tree):
        con, _ = bench.ingest(tree)
        old = _scalar(con, "SELECT run_id FROM runs WHERE path = ?", [I7_A])
        doc = _load(tree, I7_A)
        doc["results"][0]["gflops"] = 1.0
        _dump(tree, I7_A, doc)
        con, report = bench.ingest(tree, con)
        assert report.new_rows == 1
        assert _scalar(con, "SELECT count(*) FROM files WHERE path = ?", [I7_A]) == 2
        current = {r for (r,) in con.execute("SELECT run_id FROM current_runs").fetchall()}
        assert old not in current
        assert _scalar(con, "SELECT count(*) FROM runs WHERE path = ?", [I7_A]) == 2

    def test_removed_and_restored(self, tree, tmp_path):
        con, _ = bench.ingest(tree)
        keep = tmp_path / "keep"
        keep.mkdir()
        for suffix in ("", ".sysinfo"):
            shutil.move(tree / (I7_A + suffix), keep / ("x" + suffix))
        con, report = bench.ingest(tree, con)
        assert _status(report, I7_A).status == "removed"
        assert _scalar(con, "SELECT count(*) FROM current_runs") == 2
        for suffix in ("", ".sysinfo"):
            shutil.move(keep / ("x" + suffix), tree / (I7_A + suffix))
        con, report = bench.ingest(tree, con)
        assert _status(report, I7_A).status == "ingested"
        assert _scalar(con, "SELECT count(*) FROM current_runs") == 3
        assert _scalar(con, "SELECT count(*) FROM runs") == 3

    def test_same_content_at_two_paths_is_one_run(self, tree):
        # Same machine directory and timestamp directory, so the same
        # provenance; z-copy sorts after mtl5_bench, so the copy is seen second.
        copy = "i7-12700k/z-copy/20261111T190041Z/native-t1.json"
        (tree / copy).parent.mkdir(parents=True)
        for suffix in ("", ".sysinfo"):
            shutil.copy(tree / (I7_A + suffix), tree / (copy + suffix))
        con, report = bench.ingest(tree)
        o = _status(report, copy)
        assert o.status == "duplicate" and o.reasons == [f"same content as {I7_A}"]
        assert _scalar(con, "SELECT count(*) FROM runs") == 3

    def test_moving_a_run_out_of_its_timestamp_directory(self, tree):
        con, _ = bench.ingest(tree)
        moved = "i7-12700k/mtl5_bench/scratch/native-t1.json"
        (tree / moved).parent.mkdir()
        for suffix in ("", ".sysinfo"):
            shutil.move(tree / (I7_A + suffix), tree / (moved + suffix))
        con, report = bench.ingest(tree, con)
        assert _status(report, I7_A).status == "removed"
        o = _status(report, moved)
        assert o.status == "incomplete" and "not a UTC timestamp" in o.reasons[0]
        assert _trend_paths(con) == {I7_B, JETSON}

    def test_sidecar_status_follows_its_data_file(self, tree, tmp_path):
        con, _ = bench.ingest(tree)
        side = I7_A + ".sysinfo"
        shutil.move(tree / I7_A, tmp_path / "x.json")
        con, report = bench.ingest(tree, con)
        assert _status(report, side).status == "rejected"
        shutil.move(tmp_path / "x.json", tree / I7_A)
        con, report = bench.ingest(tree, con)
        assert _status(report, side).status == "paired"
        assert _status(report, side).new

    def test_adding_an_empty_sidecar_revalidates(self, tree):
        side = tree / (I7_A + ".sysinfo")
        side.unlink()
        con, report = bench.ingest(tree)
        assert _status(report, I7_A).reasons == ["no .sysinfo sidecar"]
        side.write_text("")
        con, report = bench.ingest(tree, con)
        o = _status(report, I7_A)
        assert o.new and o.reasons[0].startswith("sidecar lacks benchmark, label")

    def test_database_under_the_root_is_not_an_input(self, tree):
        con, report = bench.ingest(tree, tree / "bench.duckdb")
        assert not any(o.path.startswith("bench.duckdb") for o in report.outcomes)
        con, report = bench.ingest(tree, con)
        assert report.new_rows == 0
        con.close()

    def test_rebuild_refuses_to_delete_a_non_database(self, tree):
        target = tree / I7_A
        with pytest.raises(ValueError, match="not an mtl5 benchmark database"):
            bench.ingest(tree, target, rebuild=True)
        assert target.read_bytes() == (FIXTURES / I7_A).read_bytes()

    def test_rebuild_refuses_to_delete_another_duckdb_database(self, tree, tmp_path):
        other = tmp_path / "other.duckdb"
        c = duckdb.connect(str(other))
        c.execute("CREATE TABLE important (x INTEGER)")
        c.close()
        with pytest.raises(ValueError, match="not an mtl5 benchmark database"):
            bench.connect(other, rebuild=True)
        c = duckdb.connect(str(other))
        assert c.execute("SELECT count(*) FROM important").fetchone() == (0,)
        c.close()

    def test_rebuild_refuses_a_lookalike_meta_table(self, tmp_path):
        other = tmp_path / "other.duckdb"
        c = duckdb.connect(str(other))
        c.execute("CREATE TABLE meta (key VARCHAR, value VARCHAR)")
        c.execute("INSERT INTO meta VALUES ('schema_version', '1')")
        c.close()
        with pytest.raises(ValueError, match="not an mtl5 benchmark database"):
            bench.connect(other, rebuild=True)
        assert other.exists()

    def test_another_applications_database_is_not_opened_for_writing(self, tmp_path):
        other = tmp_path / "other.duckdb"
        c = duckdb.connect(str(other))
        c.execute("CREATE TABLE meta (key VARCHAR, value VARCHAR)")
        c.close()
        with pytest.raises(RuntimeError, match="did not create"):
            bench.connect(other)
        # The failed connect closed its connection: a read-only open works.
        duckdb.connect(str(other), read_only=True).close()

    def test_a_foreign_database_without_meta_is_left_alone(self, tmp_path):
        other = tmp_path / "other.duckdb"
        c = duckdb.connect(str(other))
        c.execute("CREATE TABLE important AS SELECT 42 AS x")
        c.close()
        with pytest.raises(RuntimeError, match="did not create"):
            bench.connect(other)
        with pytest.raises(ValueError, match="not an mtl5 benchmark database"):
            bench.connect(other, rebuild=True)
        c = duckdb.connect(str(other), read_only=True)
        assert c.execute("SELECT x FROM important").fetchone() == (42,)
        assert c.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = 'meta'"
        ).fetchone() == (0,)
        c.close()

    def test_unchanged_ingest_still_checks_the_generation(self, tree, monkeypatch):
        ing = sys.modules["mtl5.bench.ingest"]
        con, _ = bench.ingest(tree)
        real_walk = ing._walk
        raced = []

        def walk_and_race(root, exclude):
            paths = real_walk(root, exclude)
            if not raced:
                raced.append(True)
                (tree / JETSON).unlink()
                (tree / (JETSON + ".sysinfo")).unlink()
                bench.ingest(tree, con.cursor())  # commits the removal
                shutil.copy(FIXTURES / JETSON, tree / JETSON)
                shutil.copy(FIXTURES / (JETSON + ".sysinfo"), tree / (JETSON + ".sysinfo"))
            return paths

        monkeypatch.setattr(ing, "_walk", walk_and_race)
        with pytest.raises(RuntimeError, match="changed during this ingest"):
            bench.ingest(tree, con)

    def test_old_schema_reports_the_version_not_a_binder_error(self, tmp_path):
        db = tmp_path / "old.duckdb"
        c = duckdb.connect(str(db))
        c.execute("CREATE TABLE meta (key VARCHAR PRIMARY KEY, value VARCHAR)")
        c.execute("INSERT INTO meta VALUES ('application', 'mtl5.bench'), ('schema_version', '0')")
        # A table without the columns the current views select.
        c.execute("CREATE TABLE runs (run_id VARCHAR)")
        c.close()
        with pytest.raises(RuntimeError, match="schema version 0"):
            bench.connect(db)
        bench.connect(db, rebuild=True).close()

    def test_rebuild_leaves_a_stray_wal_alone(self, tmp_path):
        wal = tmp_path / "b.duckdb.wal"
        wal.write_bytes(b"not ours")
        with pytest.raises(ValueError, match="no database beside it"):
            bench.connect(tmp_path / "b.duckdb", rebuild=True)
        assert wal.read_bytes() == b"not ours"

    @pytest.mark.skipif(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="needs POSIX permissions that bind the caller",
    )
    def test_a_failed_first_ingest_does_not_bind_the_root(self, tree, tmp_path):
        con = bench.connect()
        locked = tree / "jetson-orin"
        locked.chmod(0)
        try:
            with pytest.raises(PermissionError):
                bench.ingest(tree, con)
        finally:
            locked.chmod(0o755)
        other = tmp_path / "other"
        shutil.copytree(FIXTURES / "i7-12700k", other / "i7-12700k")
        _, report = bench.ingest(other, con)
        assert report.counts() == {"ingested": 2, "paired": 2}

    def test_an_empty_root_binds_on_success(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        con, report = bench.ingest(empty)
        assert report.outcomes == []
        with pytest.raises(ValueError, match="ingested from"):
            bench.ingest(tmp_path, con)

    def test_concurrent_ingest_is_refused(self, tree, tmp_path, monkeypatch):
        ing = sys.modules["mtl5.bench.ingest"]
        db = tmp_path / "b.duckdb"
        con = bench.connect(db)
        real_walk = ing._walk
        nested = []

        def walk_and_race(root, exclude):
            if not nested:
                nested.append(True)
                # Another ingest on the same database commits mid-scan.
                bench.ingest(tree, con.cursor())
            return real_walk(root, exclude)

        monkeypatch.setattr(ing, "_walk", walk_and_race)
        with pytest.raises(RuntimeError, match="changed during this ingest"):
            bench.ingest(tree, con)
        monkeypatch.setattr(ing, "_walk", real_walk)
        # The nested ingest's rows are intact, and a rerun appends nothing.
        _, report = bench.ingest(tree, con)
        assert report.new_rows == 0
        con.close()

    def test_rebuild_needs_a_path(self, tree):
        con, _ = bench.ingest(tree)
        with pytest.raises(ValueError, match="database path"):
            bench.ingest(tree, con, rebuild=True)

    def test_an_owned_connection_is_closed_on_failure(self, tree, tmp_path, monkeypatch):
        # The package re-exports ingest(), which shadows the submodule name.
        ing = sys.modules["mtl5.bench.ingest"]
        closed = []
        real = ing.connect

        def tracking(*a, **k):
            con = real(*a, **k)
            real_close = con.close

            class Wrapper:
                def __getattr__(self, name):
                    return getattr(con, name)

                def close(self):
                    closed.append(True)
                    real_close()

            return Wrapper()

        db = tmp_path / "b.duckdb"
        bench.ingest(tree, db)[0].close()
        monkeypatch.setattr(ing, "connect", tracking)
        with pytest.raises(ValueError, match="ingested from"):
            ing.ingest(tmp_path, db)
        assert closed == [True]

    @pytest.mark.skipif(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="needs POSIX permissions that bind the caller",
    )
    def test_unreadable_directory_aborts_before_recording_removals(self, tree):
        con, _ = bench.ingest(tree)
        locked = tree / "jetson-orin"
        locked.chmod(0)
        try:
            with pytest.raises(PermissionError):
                bench.ingest(tree, con)
        finally:
            locked.chmod(0o755)
        assert _scalar(con, "SELECT count(*) FROM files WHERE status = 'removed'") == 0

    def test_one_database_one_root(self, tree, tmp_path):
        con, _ = bench.ingest(tree)
        other = tmp_path / "other"
        other.mkdir()
        with pytest.raises(ValueError, match="ingested from"):
            bench.ingest(other, con)

    def test_schema_version_mismatch(self, tree, tmp_path):
        db = tmp_path / "old.duckdb"
        con = bench.connect(db)
        con.execute("UPDATE meta SET value = '0' WHERE key = 'schema_version'")
        con.close()
        with pytest.raises(RuntimeError, match="rebuild"):
            bench.connect(db)
        bench.connect(db, rebuild=True).close()


# --------------------------------------------------------------------------
# The comparability key
# --------------------------------------------------------------------------


def _config_keys(tree) -> dict[str, str]:
    con, _ = bench.ingest(tree)
    return dict(con.execute("SELECT path, config_key FROM runs").fetchall())


class TestComparabilityKey:
    def test_commit_is_the_trend_axis_not_the_key(self, tree):
        _edit_sidecar(tree, I7_B, git_commit="0123456789ab")
        keys = _config_keys(tree)
        assert keys[I7_A] == keys[I7_B]

    @pytest.mark.parametrize(
        "change",
        [
            {"compiler_version": "15.3.0"},  # build
            {"cxx_flags": "-O2"},  # build
            {"governor": "powersave"},  # machine state
            {"turbo": "disabled"},  # machine state
            {"blas_vendor": "OpenBLAS"},  # backend
            {"preflight_host": "sw-22"},  # another box with the same CPU
            {"clock_policy": "nvpmodel 15W (mode 0)"},  # machine state
        ],
    )
    def test_a_key_field_starts_a_new_series(self, tree, change):
        _edit_sidecar(tree, I7_B, **change)
        keys = _config_keys(tree)
        assert keys[I7_A] != keys[I7_B]

    def test_thermals_and_load_are_measurements_not_key(self, tree):
        _edit_sidecar(tree, I7_B, thermal_before_c="60.0", loadavg_1m="3.5")
        keys = _config_keys(tree)
        assert keys[I7_A] == keys[I7_B]

    def test_outer_flag_whitespace_is_not_a_new_build(self, tree):
        _edit_sidecar(tree, I7_B, cxx_flags="  -O3 -DNDEBUG   ")
        keys = _config_keys(tree)
        assert keys[I7_A] == keys[I7_B]

    def test_inner_flag_whitespace_is_a_new_build(self):
        # -DMSG='"a  b"' and -DMSG='"a b"' define different strings.
        a = si.build_config({"cxx_flags": "-DMSG='\"a  b\"'"})
        b = si.build_config({"cxx_flags": "-DMSG='\"a b\"'"})
        assert a != b

    def test_host_domain_is_not_a_new_machine(self):
        a = {"cpu_brand": "Xeon", "preflight_host": "sw-13"}
        b = {"cpu_brand": "Xeon", "preflight_host": "SW-13.stillwater-sc.com"}
        assert si.machine_fingerprint(a) == si.machine_fingerprint(b)

    def test_definition_version_splits_a_series(self, tree):
        doc = _load(tree, I7_B)
        # 3: past every version MTL5's history infers for an unversioned run.
        for r in doc["results"]:
            r["version"] = 3
        _dump(tree, I7_B, doc)
        con, _ = bench.ingest(tree)
        n = _scalar(
            con,
            """SELECT count(*) FROM (
                 SELECT series_key FROM trend_results WHERE machine = 'i7-12700k'
                 GROUP BY series_key HAVING count(*) = 2)""",
        )
        assert n == 0
        assert _scalar(con, "SELECT max(definition_version) FROM entry_definitions") == 3
        # Both points are still trend data, as two series of one point each.
        first = _load(tree, I7_A)["results"][0]
        eid = "/".join(first[k] for k in ("area", "op", "dtype", "shape"))
        rows = con.execute(
            "SELECT definition_version, series_key FROM trend_results "
            "WHERE machine = 'i7-12700k' AND entry_id = ? ORDER BY 1",
            [eid],
        ).fetchall()
        assert [v for v, _ in rows] == [1, 3]
        assert rows[0][1] != rows[1][1]

    @pytest.mark.parametrize("check", ["missing", "failed"])
    def test_result_without_a_passing_check_is_excluded_from_trends(self, tree, check):
        doc = _load(tree, I7_A)
        first = doc["results"][0]
        if check == "missing":
            del first["check"]
        else:
            first["check"]["ok"] = False
        _dump(tree, I7_A, doc)
        con, _ = bench.ingest(tree)
        run_id = _scalar(con, "SELECT run_id FROM runs WHERE path = ?", [I7_A])
        eid = "/".join(first[k] for k in ("area", "op", "dtype", "shape"))
        key = [run_id, eid]
        where = "WHERE run_id = ? AND entry_id = ?"
        stored = _scalar(con, f"SELECT check_ok FROM results {where}", key)
        assert stored is (None if check == "missing" else False)
        assert _scalar(con, f"SELECT count(*) FROM trend_results {where}", key) == 0
        total = _scalar(con, "SELECT count(*) FROM results")
        assert _scalar(con, "SELECT count(*) FROM trend_results") == total - 1


# --------------------------------------------------------------------------
# Command line, and an optional full MTL5 checkout
# --------------------------------------------------------------------------


def test_cli_ingest(tree, tmp_path, capsys):
    db = tmp_path / "cli.duckdb"
    (tree / (I7_A + ".sysinfo")).unlink()
    assert cli_main(["ingest", str(tree), "--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "5 files, 5 new rows" in out
    assert f"incomplete {I7_A}: no .sysinfo sidecar" in out
    assert "trend-eligible: 2 runs" in out


class TestCliIngestErrors:
    """#292: ingest's expected errors reached the user as stack traces, while
    the other subcommands print theirs; each is one line and exit code 1."""

    def test_a_missing_root(self, tmp_path, capsys):
        missing = tmp_path / "nowhere"
        assert cli_main(["ingest", str(missing), "--db", str(tmp_path / "b.duckdb")]) == 1
        assert capsys.readouterr().err == f"mtl5-bench: {missing} is not a directory\n"

    def test_an_old_schema_version(self, tree, tmp_path, capsys):
        db = tmp_path / "b.duckdb"
        bench.ingest(tree, str(db), time_from_git=False)[0].close()
        con = bench.connect(str(db))
        con.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
        con.close()
        assert cli_main(["ingest", str(tree), "--db", str(db)]) == 1
        err = capsys.readouterr().err
        assert "schema version 1" in err and "--rebuild" in err
        assert "Traceback" not in err

    def test_a_database_from_another_root(self, tree, tmp_path, capsys):
        db = tmp_path / "b.duckdb"
        bench.ingest(tree, str(db), time_from_git=False)[0].close()
        other = tmp_path / "other"
        shutil.copytree(tree, other)
        assert cli_main(["ingest", str(other), "--db", str(db)]) == 1
        assert "this database was ingested from" in capsys.readouterr().err

    def test_another_tools_database(self, tree, tmp_path, capsys):
        import duckdb

        db = tmp_path / "theirs.duckdb"
        c = duckdb.connect(str(db))
        c.execute("CREATE TABLE t (x INT)")
        c.close()
        assert cli_main(["ingest", str(tree), "--db", str(db)]) == 1
        assert "did not create" in capsys.readouterr().err


class TestDuplicateOfAnEditedFile:
    """#292: a duplicate kept reporting "same content as" a file that had been
    edited or removed since, and the run kept that file's path, so its session
    became the edited file's directory, which then held two runs of one label."""

    COPY = "i7-12700k/copy/20261111T190041Z/native-t1.json"

    def _tree(self, tree):
        for suffix in ("", ".sysinfo"):
            (tree / (self.COPY + suffix)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(tree / (I7_A + suffix), tree / (self.COPY + suffix))
        return tree

    def _runs_at(self, con, stamp):
        return sorted(
            con.execute(
                "SELECT path FROM current_runs WHERE path LIKE ?", [f"%{stamp}%"]
            ).fetchall()
        )

    def test_the_duplicate_takes_the_run_when_the_first_file_is_edited(self, tree, tmp_path):
        tree = self._tree(tree)
        db = str(tmp_path / "b.duckdb")
        con, report = bench.ingest(tree, db, time_from_git=False)
        con.close()
        assert _status(report, I7_A).status == "duplicate"  # the copy sorts first
        doc = _load(tree, self.COPY)
        doc["results"] = doc["results"][:-1]
        _dump(tree, self.COPY, doc)
        con, report = bench.ingest(tree, db, time_from_git=False)
        o = _status(report, I7_A)
        assert (o.status, o.reasons) == ("ingested", [])
        assert self._runs_at(con, "20261111T190041Z") == [(self.COPY,), (I7_A,)]
        con.close()
        # And it stays so on the next ingest, with nothing changed.
        con, report = bench.ingest(tree, db, time_from_git=False)
        assert _status(report, I7_A).status == "ingested"
        assert not _status(report, I7_A).new
        assert self._runs_at(con, "20261111T190041Z") == [(self.COPY,), (I7_A,)]

    def test_the_duplicate_takes_the_run_when_the_first_file_is_removed(self, tree, tmp_path):
        tree = self._tree(tree)
        db = str(tmp_path / "b.duckdb")
        bench.ingest(tree, db, time_from_git=False)[0].close()
        for suffix in ("", ".sysinfo"):
            (tree / (self.COPY + suffix)).unlink()
        con, report = bench.ingest(tree, db, time_from_git=False)
        assert _status(report, I7_A).status == "ingested"
        assert self._runs_at(con, "20261111T190041Z") == [(I7_A,)]

    def test_a_second_duplicate_names_the_new_holder(self, tree, tmp_path):
        tree = self._tree(tree)
        third = "i7-12700k/zzz/20261111T190041Z/native-t1.json"
        for suffix in ("", ".sysinfo"):
            (tree / (third + suffix)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(tree / (I7_A + suffix), tree / (third + suffix))
        db = str(tmp_path / "b.duckdb")
        bench.ingest(tree, db, time_from_git=False)[0].close()
        for suffix in ("", ".sysinfo"):
            (tree / (self.COPY + suffix)).unlink()
        _, report = bench.ingest(tree, db, time_from_git=False)
        assert _status(report, I7_A).status == "ingested"
        assert _status(report, third).reasons == [f"same content as {I7_A}"]


def test_git_is_not_read_when_no_file_needs_it(tree, monkeypatch):
    """#292: ingest ran git log over the whole history on every call. A tree
    whose runs all have timestamp directories never needs it."""
    ing = sys.modules["mtl5.bench.ingest"]

    def refuse(_root):
        raise AssertionError("git log was read")

    monkeypatch.setattr(ing, "_git_add_times", refuse)
    _, report = bench.ingest(tree)
    assert {o.status for o in report.outcomes} == {"ingested", "paired"}


def test_the_sidecar_exempt_manifest(tmp_path):
    from mtl5.bench.ingest import _sidecar_exempt

    assert _sidecar_exempt(tmp_path) == set()
    (tmp_path / ".sidecar-exempt").write_text(
        "# grandfathered\n\nbenchmarks/data/m/old.csv\n  local.csv  \n"
    )
    assert _sidecar_exempt(tmp_path) == {"m/old.csv", "local.csv"}


@pytest.mark.skipif(
    not os.environ.get("MTL5_BENCH_DATA"),
    reason="local only: set MTL5_BENCH_DATA to an MTL5 checkout's benchmarks/data "
    "(no CI job fetches it; see README, Development)",
)
def test_full_mtl5_checkout():
    root = Path(os.environ["MTL5_BENCH_DATA"])
    con, report = bench.ingest(root)
    on_disk = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(root).parts[:-1])
        and "__pycache__" not in p.parts
    }
    assert {o.path for o in report.outcomes} == on_disk
    assert not [o for o in report.outcomes if o.status == "rejected"]
    assert _scalar(con, "SELECT count(*) FROM runs WHERE tier = 'complete'") > 0


# MTL5 5.26: definition versions and the sample spread (#121 P7)
V526 = "i7-12700k/mtl5_bench/20261128T014531Z/native-t1.json"


@pytest.fixture
def tree526(tree: Path) -> Path:
    """The fixtures plus an unmodified MTL5 5.26 run of the same i7-12700K and
    label, which writes `version` and the spread (MTL5 #928, #929)."""
    src = Path(__file__).parent / "data" / "bench_v526"
    shutil.copytree(src, tree, dirs_exist_ok=True)
    return tree


def _rejected_reason(root: Path, rel: str) -> str:
    _, report = bench.ingest(root, time_from_git=False)
    o = _status(report, rel)
    assert o.status == "rejected", (o.status, o.reasons)
    return " ".join(o.reasons)


class TestMtl5V526:
    def test_unversioned_and_versioned_runs_are_one_series(self, tree526):
        # The two older runs carry no version. Read as version 0 they would
        # start a new series for every entry at the 5.26 run.
        con, _ = bench.ingest(tree526, time_from_git=False)
        shared, series = con.execute(
            """WITH shared AS (
                 SELECT entry_id FROM trend_results WHERE machine = 'i7-12700k'
                 GROUP BY entry_id HAVING count(DISTINCT run_id) = 3)
               SELECT count(DISTINCT entry_id), count(DISTINCT series_key) FROM trend_results
               WHERE machine = 'i7-12700k' AND entry_id IN (SELECT entry_id FROM shared)"""
        ).fetchone()
        assert shared > 100
        assert series == shared

    def test_inferred_versions_follow_mtl5s_history(self, tree526):
        con, _ = bench.ingest(tree526, time_from_git=False)
        rows = con.execute(
            """SELECT r.op, r.definition_version, r.version_inferred, count(*)
               FROM results r JOIN runs USING (run_id) WHERE runs.machine_dir = 'i7-12700k'
               GROUP BY ALL ORDER BY ALL"""
        ).fetchall()
        by = {(op, inferred): v for op, v, inferred, _ in rows if op in ("symv", "tfqmr+ilu0")}
        # Changed on 2026-11-08 to version 2; the older runs are from 11-11 and 11-12.
        assert by == {
            ("symv", False): 2,
            ("symv", True): 2,
            ("tfqmr+ilu0", False): 2,
            ("tfqmr+ilu0", True): 2,
        }
        others = {(v, inferred) for op, v, inferred, _ in rows if op not in ("symv", "tfqmr+ilu0")}
        assert others == {(1, True), (1, False)}

    def test_an_unversioned_run_before_a_change_gets_the_old_version(self, tree526):
        # Move one old run to a directory dated before 2026-11-08.
        old = tree526 / Path(I7_A).parent
        old.rename(old.with_name("20261101T120000Z"))
        con, _ = bench.ingest(tree526, time_from_git=False)
        v = _scalar(
            con,
            """SELECT r.definition_version FROM results r JOIN runs USING (run_id)
               WHERE r.op = 'symv' AND runs.run_timestamp < '2026-11-08'""",
        )
        assert v == 1

    def test_the_spread_is_read(self, tree526):
        con, _ = bench.ingest(tree526, time_from_git=False)
        r = next(r for r in _load(tree526, V526)["results"] if r["op"] == "symv")
        got = con.execute(
            """SELECT min_s, p10_s, p25_s, median_s, p75_s, p90_s, max_s
               FROM results WHERE op = 'symv' AND p10_s IS NOT NULL"""
        ).fetchone()
        assert got == tuple(
            r[k] for k in ("min_s", "p10_s", "p25_s", "median_s", "p75_s", "p90_s", "max_s")
        )
        # The older runs recorded no spread; the 5.26 run has it for every result.
        nulls = dict(
            con.execute(
                """SELECT runs.path, count(*) FILTER (WHERE r.p10_s IS NULL)
                   FROM results r JOIN runs USING (run_id)
                   WHERE runs.machine_dir = 'i7-12700k' GROUP BY 1"""
            ).fetchall()
        )
        assert nulls == {I7_A: 111, I7_B: 111, V526: 0}

    def test_trend_reports_the_within_run_spread(self, tree526):
        from mtl5.bench import analyze

        con, _ = bench.ingest(tree526, time_from_git=False)
        df = analyze.trend(con, "i7-12700k", ["blas2/symv/f64"], metric="median_s")
        assert len(df) == 3
        new = df[df["within_run_spread"].notna()]
        r = next(r for r in _load(tree526, V526)["results"] if r["op"] == "symv")
        assert len(new) == 1
        assert new["within_run_spread"].iloc[0] == pytest.approx(
            (r["p90_s"] - r["p10_s"]) / r["median_s"], rel=1e-12
        )

    @pytest.mark.parametrize("key, value", [("p10_s", 1.0), ("max_s", 0.0), ("p75_s", -1.0)])
    def test_an_out_of_order_spread_is_rejected(self, tree526, key, value):
        doc = _load(tree526, V526)
        doc["results"][0][key] = value
        _dump(tree526, V526, doc)
        reason = _rejected_reason(tree526, V526)
        assert "exceeds" in reason or "negative" in reason

    @pytest.mark.parametrize("key, value", [("p90_s", "bad"), ("max_s", "-1e400"), ("min_s", [])])
    def test_a_timing_that_is_not_a_finite_number_is_rejected(self, tree526, key, value):
        doc = _load(tree526, V526)
        doc["results"][0][key] = value
        text = json.dumps(doc)
        if value == "-1e400":  # a JSON number that overflows to -inf
            text = text.replace('"-1e400"', "-1e400")
        (tree526 / V526).write_text(text)
        assert f"{key} is not a finite number" in _rejected_reason(tree526, V526)

    def test_a_null_spread_is_allowed(self, tree526):
        doc = _load(tree526, V526)
        doc["results"][0]["p90_s"] = None
        _dump(tree526, V526, doc)
        _, report = bench.ingest(tree526, time_from_git=False)
        assert _status(report, V526).status == "ingested"

    @pytest.mark.parametrize("version", [0, -1, "2", True, 1.5, 2**63])
    def test_a_version_that_is_not_a_positive_integer_is_rejected(self, tree526, version):
        doc = _load(tree526, V526)
        doc["results"][0]["version"] = version
        _dump(tree526, V526, doc)
        assert "version is not a positive integer" in _rejected_reason(tree526, V526)

    def _with_samples(self, root: Path, edit=None) -> dict:
        # A result with samples_s consistent with its quantiles, as
        # `mtl5_bench --samples` writes it.
        doc = _load(root, V526)
        r = doc["results"][0]
        n = 20
        s = sorted(r["min_s"] + (r["max_s"] - r["min_s"]) * k / (n - 1) for k in range(n))
        r["samples"], r["samples_s"] = n, s
        r["min_s"], r["max_s"] = s[0], s[-1]
        for key, q in (
            ("p10_s", 0.1),
            ("p25_s", 0.25),
            ("median_s", 0.5),
            ("p75_s", 0.75),
            ("p90_s", 0.9),
        ):
            r[key] = s[min(n - 1, int(q * n))]
        if edit:
            edit(r)
        _dump(root, V526, doc)
        return r

    def test_samples_are_stored(self, tree526):
        r = self._with_samples(tree526)
        con, report = bench.ingest(tree526, time_from_git=False)
        assert _status(report, V526).status == "ingested"
        eid = "/".join(r[k] for k in ("area", "op", "dtype", "shape"))
        got = [
            s
            for (s,) in con.execute(
                "SELECT seconds FROM samples WHERE entry_id = ? ORDER BY k", [eid]
            ).fetchall()
        ]
        assert got == r["samples_s"]

    @pytest.mark.parametrize(
        "edit, reason",
        [
            (lambda r: r["samples_s"].reverse(), "not sorted"),
            (lambda r: r.__setitem__("samples", 19), "samples=19"),
            (lambda r: r.__setitem__("p25_s", r["samples_s"][6]), "is not its sample"),
            (lambda r: r.__setitem__("samples_s", []), "non-empty list"),
            (lambda r: r["samples_s"].__setitem__(3, None), "not a finite time"),
        ],
    )
    def test_samples_inconsistent_with_the_result_are_rejected(self, tree526, edit, reason):
        self._with_samples(tree526, edit)
        assert reason in _rejected_reason(tree526, V526)


# MTL5 5.26's tracking reports (#187)
TRACK = "i7-12700k/tracking/20261127T125653Z.json"


class TestTrackingReports:
    """`track_sessions.py compare` writes mtl5-track/1: MTL5's verdict on a pair
    of sessions that are runs in the tree. It is ingested into the tracking
    tables, and its sidecar paired. The fixture is copied unmodified from MTL5
    v5.26.0."""

    def test_the_report_is_ingested_and_its_sidecar_paired(self, tree526):
        con, report = bench.ingest(tree526, time_from_git=False)
        o = _status(report, TRACK)
        assert (o.kind, o.status, o.reasons) == ("tracking", "ingested", [])
        assert o.run_id is not None
        s = _status(report, TRACK + ".sysinfo")
        assert (s.kind, s.status) == ("sidecar", "paired")
        assert _status(report, TRACK[: -len(".json")] + ".md").status == "ignored"
        assert not [o for o in report.outcomes if o.status == "rejected"]
        # A report adds no run.
        assert _scalar(con, "SELECT count(*) FROM runs WHERE path LIKE '%tracking%'") == 0

    def test_the_tables_hold_the_report(self, tree526):
        con, _ = bench.ingest(tree526, time_from_git=False)
        doc = _load(tree526, TRACK)
        rep = con.execute(
            """SELECT machine, machine_dir, class, baseline_session, baseline_commit,
                      new_session, new_commit, run_band_pct, entry_band_pct,
                      runs_not_compared, env_changes FROM current_tracking"""
        ).fetchall()
        assert rep == [
            (
                "i7-12700k",
                "i7-12700k",
                "medium",
                "20261113T060838Z",
                "8867b44b3f52",
                "20261127T125653Z",
                "f98777e6c6f7",
                2.0,
                10.0,
                [],
                json.dumps(doc["env_changes"], sort_keys=True, ensure_ascii=False),
            )
        ]
        runs = con.execute(
            """SELECT run, entries, skipped, median_ratio, min_ratio, max_ratio, verdict, outside
               FROM tracking_runs ORDER BY run"""
        ).fetchall()
        assert runs == sorted(
            (
                r["run"],
                r["entries"],
                r["skipped"],
                r["median_ratio"],
                r["min_ratio"],
                r["max_ratio"],
                r["verdict"],
                len(r["outside"]),
            )
            for r in doc["runs"]
        )
        listed = con.execute(
            "SELECT run, entry, entry_id, baseline_s, new_s, ratio FROM tracking_outside"
        ).fetchall()
        assert len(listed) == sum(len(r["outside"]) for r in doc["runs"]) == 133
        row = next(x for x in listed if x[1] == "factor/cholesky/f32 512x512")
        assert row[0] == "blas-t1" and row[2] == "factor/cholesky/f32/512x512"
        assert row[3:] == (0.00130438, 0.00116899, 0.896203560312179)

    def test_reingest_keeps_the_report(self, tree526, tmp_path):
        db = tmp_path / "bench.duckdb"
        con, first = bench.ingest(tree526, db, time_from_git=False)
        con.close()
        con, second = bench.ingest(tree526, db, time_from_git=False)
        assert second.new_rows == 0
        assert _status(second, TRACK).status == "ingested"
        assert _status(second, TRACK + ".sysinfo").status == "paired"
        assert _scalar(con, "SELECT count(*) FROM tracking_runs") == 6
        con.close()

    def test_a_database_from_before_is_rebuilt(self, tree526, tmp_path):
        # A schema-5 database holds the report and its sidecar as ignored, and
        # an unchanged file keeps its recorded status. So the schema version
        # changed: such a database is refused, then rebuilt.
        db = tmp_path / "bench.duckdb"
        bench.ingest(tree526, db, time_from_git=False)[0].close()
        import duckdb

        with duckdb.connect(str(db)) as c:
            c.execute("UPDATE meta SET value = '5' WHERE key = 'schema_version'")
        with pytest.raises(RuntimeError, match="schema version 5.*--rebuild"):
            bench.ingest(tree526, db, time_from_git=False)
        con, report = bench.ingest(tree526, db, rebuild=True, time_from_git=False)
        assert _status(report, TRACK).status == "ingested"
        assert _status(report, TRACK + ".sysinfo").status == "paired"
        con.close()

    def test_another_tracking_schema_is_rejected(self, tree526):
        doc = _load(tree526, TRACK)
        doc["schema"] = "mtl5-track/2"
        _dump(tree526, TRACK, doc)
        assert "mtl5-track/2" in _rejected_reason(tree526, TRACK)

    @pytest.mark.parametrize(
        "edit, reason",
        [
            (lambda d: d.pop("machine"), "missing or non-string field 'machine'"),
            (lambda d: d["new"].update(session="yesterday"), "new.session is not a UTC timestamp"),
            (lambda d: d.update(entry_band_pct=0), "entry_band_pct is not a positive number"),
            (lambda d: d["runs"][0].update(verdict="worse"), "runs[0].verdict is not one of"),
            (lambda d: d["runs"][0].update(entries=-1), "runs[0].entries is not a count"),
            (lambda d: d["runs"][0].update(skipped=2**63), "runs[0].skipped is not a count"),
            (lambda d: d["runs"][1].update(run=d["runs"][0]["run"]), "appears twice"),
            (lambda d: d["runs"][0]["outside"][0].pop("ratio"), "outside[0].ratio is not a"),
            (lambda d: d.update(runs_not_compared="none"), "runs_not_compared is not a list"),
        ],
    )
    def test_a_malformed_report_is_rejected(self, tree526, edit, reason):
        doc = _load(tree526, TRACK)
        edit(doc)
        _dump(tree526, TRACK, doc)
        assert reason in _rejected_reason(tree526, TRACK)
        con, _ = bench.ingest(tree526, time_from_git=False)
        assert _scalar(con, "SELECT count(*) FROM tracking_reports") == 0

    def test_a_sidecar_that_disagrees_is_rejected(self, tree526):
        side = tree526 / (TRACK + ".sysinfo")
        side.write_text(side.read_text().replace("new_commit=f98777e6c6f7", "new_commit=000000"))
        assert "the sidecar's new_commit is '000000'" in _rejected_reason(tree526, TRACK)

    def test_a_report_without_its_sidecar_is_ingested(self, tree526):
        (tree526 / (TRACK + ".sysinfo")).unlink()
        _, report = bench.ingest(tree526, time_from_git=False)
        assert _status(report, TRACK).status == "ingested"

    def test_the_same_report_at_two_paths_is_one_report(self, tree526):
        copy = "i7-12700k/tracking/copy/20261127T125653Z.json"
        (tree526 / copy).parent.mkdir()
        for suffix in ("", ".sysinfo"):
            shutil.copy(tree526 / (TRACK + suffix), tree526 / (copy + suffix))
        con, report = bench.ingest(tree526, time_from_git=False)
        assert _status(report, copy).status == "ingested"
        assert _status(report, copy).run_id == _status(report, TRACK).run_id
        assert _scalar(con, "SELECT count(*) FROM tracking_reports") == 1

    def test_the_same_report_added_in_two_commits_is_one_report(self, tree526, monkeypatch):
        # With git dating, a file outside a timestamp directory hashes with
        # the commit that added it. A report's identity must not.
        import importlib
        from datetime import datetime

        ing = importlib.import_module("mtl5.bench.ingest")  # the package re-exports ingest()

        copy = "i7-12700k/tracking/copy/20261127T125653Z.json"
        (tree526 / copy).parent.mkdir()
        for suffix in ("", ".sysinfo"):
            shutil.copy(tree526 / (TRACK + suffix), tree526 / (copy + suffix))
        times = {TRACK: datetime(2026, 11, 27), copy: datetime(2026, 11, 28)}
        monkeypatch.setattr(ing, "_git_add_times", lambda root: (times, None))
        con, report = bench.ingest(tree526)
        assert _status(report, copy).run_id == _status(report, TRACK).run_id
        assert _scalar(con, "SELECT count(*) FROM tracking_reports") == 1

    def test_a_removed_report_is_not_current(self, tree526, tmp_path):
        db = tmp_path / "bench.duckdb"
        bench.ingest(tree526, db, time_from_git=False)[0].close()
        for suffix in ("", ".sysinfo"):
            (tree526 / (TRACK + suffix)).unlink()
        con, report = bench.ingest(tree526, db, time_from_git=False)
        assert _status(report, TRACK).status == "removed"
        assert _scalar(con, "SELECT count(*) FROM current_tracking") == 0
        con.close()


class TestInferredVersionDates:
    """A result written before MTL5 5.26 carries no definition version; it
    gets its entry's version on the run's date (#224's regression gap)."""

    SYMV = {"area": "blas2", "op": "symv", "dtype": "f64"}

    def test_a_run_with_no_date_is_taken_as_current(self):
        from mtl5.bench.ingest import _inferred_version

        assert _inferred_version(self.SYMV, None) == 2

    def test_the_change_applies_from_its_day(self):
        from datetime import datetime, timedelta

        from mtl5.bench.ingest import _inferred_version

        day = datetime(2026, 11, 8)
        assert _inferred_version(self.SYMV, day) == 2
        assert _inferred_version(self.SYMV, day + timedelta(hours=23, minutes=59)) == 2
        assert _inferred_version(self.SYMV, day - timedelta(seconds=1)) == 1

    def test_tfqmr_was_redefined_on_the_same_day(self):
        from datetime import datetime

        from mtl5.bench.ingest import _inferred_version

        tfqmr = {"area": "krylov", "op": "tfqmr+ilu0", "dtype": "f64"}
        assert _inferred_version(tfqmr, datetime(2026, 11, 7, 23, 59)) == 1
        assert _inferred_version(tfqmr, datetime(2026, 11, 8)) == 2
        # Only f64 was redefined.
        assert _inferred_version({**tfqmr, "dtype": "f32"}, datetime(2026, 11, 9)) == 1

    def test_an_entry_never_redefined_is_version_one(self):
        from datetime import datetime

        from mtl5.bench.ingest import _inferred_version

        gemm = {"area": "blas3", "op": "gemm", "dtype": "f64"}
        assert _inferred_version(gemm, None) == 1
        assert _inferred_version(gemm, datetime(2030, 1, 1)) == 1


def test_file_rows_are_written_in_one_statement(tmp_path):
    """One INSERT per file row took 1.68 s for 5,000 rows, against 0.011 s as
    one (#311). An order-of-magnitude band, by the bench test policy (#293);
    the rows keep their order in ingest_seq, which picks a path's current row."""
    import importlib
    import time

    ing = importlib.import_module("mtl5.bench.ingest")
    con = bench.connect(tmp_path / "bench.duckdb")
    rows = [
        {"path": f"p{i % 2500:05d}.json", "content_hash": f"h{i}", "kind": "json",
         "status": "rejected", "reasons": ["x"], "run_id": None}
        for i in range(5000)
    ]  # fmt: skip
    t0 = time.perf_counter()
    ing._write(con, rows, [], [], root=str(tmp_path), bind_root=True, generation=0)
    assert time.perf_counter() - t0 < 0.5
    current = dict(con.execute("SELECT path, content_hash FROM current_files").fetchall())
    assert len(current) == 2500
    assert current["p00000.json"] == "h2500" and current["p02499.json"] == "h4999"
    con.close()
