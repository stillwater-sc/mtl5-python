"""MTL5's tracking reports beside the runs they compared (#187).

The tree is MTL5 v5.26.0's i7-12700k tracking report and five of that
machine's native-t1 runs, all copied unmodified: the report's baseline session
(20261113T060838Z) and its repeat at the same commit (20261113T055208Z), its
new session (20261127T125653Z), and two sessions of a later commit
(20261128T014531Z, 20261128T015732Z). The two repeated commits give the trend
two degrees of freedom of run-to-run noise. The report's other five runs have
no files here.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pd = pytest.importorskip("pandas")

from mtl5 import bench  # noqa: E402
from mtl5.bench import analyze  # noqa: E402

DATA = Path(__file__).parent / "data"
TRACK = "i7-12700k/tracking/20261127T125653Z.json"
NEW = "i7-12700k/mtl5_bench/20261127T125653Z/native-t1.json"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    for src in ("bench_v526", "bench_v526_track"):
        shutil.copytree(DATA / src, root, dirs_exist_ok=True)
    return root


@pytest.fixture
def con(root):
    con, report = bench.ingest(root, time_from_git=False)
    assert not report.problems()  # every run complete, nothing rejected
    return con


def _report(root: Path) -> dict:
    return json.loads((root / TRACK).read_text())


class TestTracking:
    def test_one_row_per_compared_run(self, con, root):
        t = analyze.tracking(con)
        doc = _report(root)
        assert sorted(t["run"]) == sorted(r["run"] for r in doc["runs"])
        assert set(t["machine"]) == {"i7-12700k"}
        row = t.set_index("run").loc["native-fast-t8"]
        assert (row["label"], row["threads"]) == ("native-fast", 8)
        assert row["env_changes"] == "os_version, preflight_kernel"

    def test_the_compared_runs_are_found_by_path(self, con):
        t = analyze.tracking(con, "i7-12700k").set_index("run")
        found = t.loc["native-t1"]
        assert isinstance(found["baseline_run_id"], str) and isinstance(found["new_run_id"], str)
        assert found["run_id"] == found["new_run_id"]  # provenance: the new session's run
        assert (found["baseline_tier"], found["tier"]) == ("complete", "complete")
        assert found["git_commit"] == "f98777e6c6f7"
        # The other runs' files are not in this tree.
        assert t.drop(index="native-t1")["new_run_id"].isna().all()

    def test_an_unknown_machine(self, con):
        with pytest.raises(LookupError, match="no tracking report of 'nowhere'.*i7-12700k"):
            analyze.tracking(con, "nowhere")


class TestTrackingCheck:
    def test_the_report_is_reproduced_from_the_runs(self, con):
        c = analyze.tracking_check(con).set_index("run")
        row = c.loc["native-t1"]
        assert row["agrees"] is True
        assert (row["entries_recomputed"], row["skipped_recomputed"]) == (135, 1)
        assert row["median_ratio_recomputed"] == row["median_ratio"]
        assert row["outside_recomputed"] == row["outside"] == 21
        assert row["verdict_recomputed"] == "steady"
        assert row["outside_only_mtl5"] == row["outside_only_recomputed"] == ""

    def test_runs_not_in_the_tree_are_named(self, con):
        c = analyze.tracking_check(con).set_index("run").drop(index="native-t1")
        assert set(c["missing"]) == {"baseline, new"}
        assert c["agrees"].isna().all()

    def test_an_edited_run_disagrees(self, root):
        # Make one entry of the new session 20% slower: its ratio now leaves
        # the band, so the recomputed list has it and MTL5's does not.
        doc = json.loads((root / NEW).read_text())
        r = next(x for x in doc["results"] if x["op"] == "dot" and x["dtype"] == "f64")
        for k in ("min_s", "p10_s", "p25_s", "median_s", "p75_s", "p90_s", "max_s"):
            if isinstance(r.get(k), (int, float)):
                r[k] = r[k] * 1.2
        (root / NEW).write_text(json.dumps(doc))
        con, _ = bench.ingest(root, time_from_git=False)
        row = analyze.tracking_check(con).set_index("run").loc["native-t1"]
        assert row["agrees"] is False
        assert "blas1/dot/f64/" in row["outside_only_recomputed"]
        assert row["outside_recomputed"] == row["outside"] + 1

    def test_a_removed_run_is_missing(self, root):
        (root / NEW).unlink()
        (root / (NEW + ".sysinfo")).unlink()
        con, _ = bench.ingest(root, time_from_git=False)
        row = analyze.tracking_check(con).set_index("run").loc["native-t1"]
        assert row["missing"] == "new"


class TestCompareSessions:
    """The rules of MTL5's track_sessions.py compare_run."""

    def test_the_rules(self):
        base = {
            "a": (1.0, True, 1),
            "b": (1.0, True, 1),  # redefined in the new run
            "c": (1.0, False, None),  # failed its check
            "d": (None, True, None),  # no timing
            "e": (2.0, True, None),  # no recorded version: compared
            "gone": (1.0, True, None),
        }
        new = {
            "a": (1.5, True, 1),
            "b": (1.0, True, 2),
            "c": (1.0, True, None),
            "d": (1.0, True, None),
            "e": (2.0, True, 3),
            "added": (1.0, True, None),
        }
        ratios, outside, skipped, med = analyze._compare_sessions(base, new, 10.0)
        assert ratios == {"a": 1.5, "e": 1.0}
        assert outside == {"a": 1.5}
        assert skipped == 5
        assert med == 1.25

    def test_the_verdict_bands(self):
        assert analyze._verdict(1.03, 2.0) == "slower"
        assert analyze._verdict(0.97, 2.0) == "faster"
        assert analyze._verdict(1.01, 2.0) == "steady"
        assert analyze._verdict(None, 2.0) == "no entries"


class TestTrackingTrends:
    def test_one_row_per_compared_entry(self, con):
        f = analyze.tracking_trends(con, "i7-12700k")
        assert set(f["run"]) == {"native-t1"}  # the only run with both sessions here
        assert len(f) == 135
        assert not f["series_break"].any()

    def test_mtl5_side_is_the_report(self, con):
        f = analyze.tracking_trends(con, "i7-12700k")
        listed = set(
            con.execute("SELECT entry_id FROM tracking_outside WHERE run = 'native-t1'").fetchall()
        )
        assert set(f.loc[f["mtl5_outside"], "entry_id"]) == {e for (e,) in listed}
        assert ((f["ratio"] - 1).abs() > 0.10).eq(f["mtl5_outside"]).all()

    def test_the_trend_side(self, con):
        f = analyze.tracking_trends(con, "i7-12700k")
        assert f["agrees"].eq(f["mtl5_outside"] == f["trend_change"]).all()
        flagged = f[f["trend_change"]]
        assert not flagged.empty
        # A change point between the two commits measures the same step.
        assert (flagged["trend_ratio"] / flagged["ratio"]).between(0.8, 1.25).all()
        assert set(flagged["trend_kind"]) <= {"regression", "improvement"}
        assert flagged["trend_t"].abs().ge(4).all()
        assert f.loc[~f["trend_change"], "trend_ratio"].isna().all()

    def test_mtl5_outside_is_the_reports_not_the_recomputation(self, root):
        # An edited run moves an entry outside the band. The report did not
        # list it, and mtl5_outside says what the report said.
        doc = json.loads((root / NEW).read_text())
        r = next(x for x in doc["results"] if x["op"] == "dot" and x["dtype"] == "f64")
        for k in ("min_s", "p10_s", "p25_s", "median_s", "p75_s", "p90_s", "max_s"):
            if isinstance(r.get(k), (int, float)):
                r[k] = r[k] * 1.2
        (root / NEW).write_text(json.dumps(doc))
        con, _ = bench.ingest(root, time_from_git=False)
        f = analyze.tracking_trends(con, "i7-12700k").set_index("entry_id")
        edited = f.loc[next(e for e in f.index if e.startswith("blas1/dot/f64/"))]
        assert edited["ratio"] > 1.1
        assert not edited["mtl5_outside"]

    def test_a_stricter_threshold_flags_fewer(self, con):
        loose = analyze.tracking_trends(con, "i7-12700k")["trend_change"].sum()
        strict = analyze.tracking_trends(con, "i7-12700k", k=50.0)["trend_change"].sum()
        assert strict < loose
        none = analyze.tracking_trends(con, "i7-12700k", min_effect=math.inf)
        assert not none["trend_change"].any()


class TestTrackingTrendsDropped:
    """#292: rows were left out without a word; the counts are in attrs."""

    def test_the_runs_without_both_sessions(self, con):
        """The report compared six runs; only native-t1 has both sessions here."""
        f = analyze.tracking_trends(con, "i7-12700k")
        assert f.attrs["dropped"] == {"runs_not_compared": 5, "entries_not_in_trend": 0}

    def test_a_series_missing_from_the_trend(self, con, monkeypatch):
        """No entry of the series is in the trend view: every compared entry
        is counted. Consistent data cannot get here (the comparison and the
        view keep the same results), so trend() is made to refuse."""

        def no_series(*a, **k):
            raise LookupError("no such series")

        monkeypatch.setattr(analyze, "trend", no_series)
        f = analyze.tracking_trends(con, "i7-12700k")
        assert f.empty
        assert f.attrs["dropped"]["entries_not_in_trend"] == 135

    def test_an_entry_missing_from_the_trend(self, con, monkeypatch):
        real = analyze.trend
        gone = "blas1/dot/f64/"

        def without_one(*a, **k):
            hist = real(*a, **k)
            return hist[~hist["entry_id"].str.startswith(gone)]

        monkeypatch.setattr(analyze, "trend", without_one)
        f = analyze.tracking_trends(con, "i7-12700k")
        dropped = f.attrs["dropped"]["entries_not_in_trend"]
        assert dropped >= 1 and len(f) == 135 - dropped
        assert not f["entry_id"].str.startswith(gone).any()

    def test_a_run_without_a_thread_count(self, root):
        doc = _report(root)
        for r in doc["runs"]:
            if r["run"] == "native-t1":
                r["run"] = "native"
        (root / TRACK).write_text(json.dumps(doc))
        con, report = bench.ingest(root, time_from_git=False)
        assert not [o for o in report.outcomes if o.status == "rejected"]
        f = analyze.tracking_trends(con, "i7-12700k")
        assert f.empty
        assert f.attrs["dropped"]["runs_not_compared"] == 6


def _history(rows):
    """A trend frame: (run_id, commit, series_key, value) in time order."""
    return pd.DataFrame(
        {
            "entry_id": "e",
            "run_id": [r[0] for r in rows],
            "git_commit": [r[1] for r in rows],
            "series_key": [r[2] for r in rows],
            "value": [r[3] for r in rows],
            "run_timestamp": pd.date_range("2026-11-01", periods=len(rows), freq="D"),
            "metric": "median_s",
        }
    )


class TestStepBetween:
    """Each session is located at its own point, not at its commit's."""

    def test_a_commit_in_two_stretches_of_the_series(self):
        # A and B in series X, then A rerun in series Y, then C in Y. The
        # baseline is A's X session and the new one C's: they cross the break.
        # By commit, A's last point (in Y) would put both in one stretch.
        hist = _history(
            [
                ("a1", "A", "X", 1.00),
                ("a2", "A", "X", 1.01),
                ("b1", "B", "X", 1.00),
                ("b2", "B", "X", 1.01),
                ("a3", "A", "Y", 2.00),
                ("a4", "A", "Y", 2.02),
                ("c1", "C", "Y", 1.00),
                ("c2", "C", "Y", 1.01),
            ]
        )
        from mtl5.bench import trends as tr

        cps = tr.change_points(hist)
        assert analyze._step_between(hist, cps, "e", "a1", "c1") == (True, None)
        broken, best = analyze._step_between(hist, cps, "e", "a3", "c1")
        assert not broken and best["ratio"] == pytest.approx(0.5, rel=0.02)

    def test_only_the_steps_between_the_two_sessions(self):
        # A step from A to B, none from B to C: comparing B with C finds none.
        hist = _history(
            [
                ("a1", "A", "X", 1.00),
                ("a2", "A", "X", 1.01),
                ("b1", "B", "X", 2.00),
                ("b2", "B", "X", 2.02),
                ("c1", "C", "X", 2.00),
                ("c2", "C", "X", 2.02),
            ]
        )
        from mtl5.bench import trends as tr

        cps = tr.change_points(hist)
        assert len(cps) == 1
        assert analyze._step_between(hist, cps, "e", "b1", "c1") == (False, None)
        broken, best = analyze._step_between(hist, cps, "e", "a2", "c2")
        assert not broken and best["after"] == "B"
        assert analyze._step_between(hist, cps, "e", "a1", "gone") is None


def _other_box(root: Path, *, host: str | None = "other-host") -> str:
    """A copy of the later commit's native-t1 run in box-b/, which keeps the
    label i7-12700k, in a session between the report's two; ``host`` makes it
    another machine (a fingerprint of its own), ``None`` the same one."""
    src = root / "i7-12700k" / "mtl5_bench" / "20261128T014531Z"
    dest = root / "box-b" / "mtl5_bench" / "20261120T000000Z"
    dest.mkdir(parents=True)
    for suffix in ("", ".sysinfo"):
        shutil.copy(src / f"native-t1.json{suffix}", dest / f"native-t1.json{suffix}")
    if host is not None:
        side = dest / "native-t1.json.sysinfo"
        side.write_text(side.read_text().replace("preflight_host=sw-21", f"preflight_host={host}"))
    return "box-b/mtl5_bench/20261120T000000Z/native-t1.json"


class TestOneMachinePerName:
    """#311: trend and tracking_trends matched the label on every machine that
    carried it, so a second box's run pooled into the series: every entry
    became a series break and tracking_check's agreement meant nothing."""

    def test_tracking_trends_reads_the_reports_directory(self, root):
        _other_box(root)
        con, _ = bench.ingest(root, time_from_git=False)
        f = analyze.tracking_trends(con, "i7-12700k")
        assert len(f) == 135
        assert not f["series_break"].any()
        assert f["agrees"].notna().all()

    def test_trend_refuses_a_label_two_machines_carry(self, root):
        _other_box(root)
        con, _ = bench.ingest(root, time_from_git=False)
        with pytest.raises(LookupError, match=r"'i7-12700k' names 2 machines: .*box-b"):
            analyze.trend(con, "i7-12700k", ["blas1/dot"])
        # The other box by its directory; the first by its fingerprint.
        assert set(analyze.trend(con, "box-b", ["blas1/dot"])["machine_dir"]) == {"box-b"}
        fp = con.execute(
            "SELECT DISTINCT machine_fingerprint FROM runs WHERE machine_dir = 'i7-12700k'"
        ).fetchone()[0]
        assert set(analyze.trend(con, fp, ["blas1/dot"])["machine_dir"]) == {"i7-12700k"}

    def test_one_box_in_two_directories_is_one_machine(self, root):
        _other_box(root, host=None)
        con, _ = bench.ingest(root, time_from_git=False)
        t = analyze.trend(con, "i7-12700k", ["blas1/dot"])
        assert set(t["machine_dir"]) == {"i7-12700k", "box-b"}

    def test_tracking_refuses_a_name_of_two_report_directories(self, root):
        # A second report, under another directory whose report labels the
        # machine as this one's directory.
        doc = _report(root)
        doc["machine"] = "box-b"
        moved = root / "i7-12700k" / "tracking" / "relabelled.json"
        moved.write_text(json.dumps(doc))
        other = root / "box-b" / "tracking" / "20261127T125653Z.json"
        other.parent.mkdir(parents=True)
        shutil.copy(root / TRACK, other)
        con, _ = bench.ingest(root, time_from_git=False)
        with pytest.raises(LookupError, match="names the tracking reports of 2 machine dir"):
            analyze.tracking(con, "box-b")


class TestMovedReport:
    """#311: a report is its content, so one moved with its machine directory
    kept its first machine_dir, and its runs were looked for where they no
    longer were; ``--rebuild`` found them."""

    def test_renaming_the_machine_directory_moves_the_report(self, root, tmp_path):
        db = tmp_path / "bench.duckdb"
        bench.ingest(root, db, time_from_git=False)[0].close()
        (root / "i7-12700k").rename(root / "i7_12700k")
        con, _ = bench.ingest(root, db, time_from_git=False)
        t = analyze.tracking(con)
        assert set(t["machine_dir"]) == {"i7_12700k"}
        row = t.set_index("run").loc["native-t1"]
        assert row["baseline_run_id"] is not None and row["new_run_id"] is not None
        c = analyze.tracking_check(con).set_index("run").loc["native-t1"]
        assert not c["missing"]
        con.close()
        # As a fresh ingest of the renamed tree has it.
        fresh, _ = bench.ingest(root, time_from_git=False)
        assert set(analyze.tracking(fresh)["machine_dir"]) == {"i7_12700k"}


def test_a_tracking_report_reads_no_git_log(root, monkeypatch):
    """Every other file here is in a timestamp directory: a report alone made
    ingest read the whole git log, for a time it never uses (#311)."""
    import importlib

    ing = importlib.import_module("mtl5.bench.ingest")

    def refuse(_root):
        raise AssertionError("git log was read")

    monkeypatch.setattr(ing, "_git_add_times", refuse)
    _, report = bench.ingest(root)
    assert next(o for o in report.outcomes if o.path == TRACK).status == "ingested"
