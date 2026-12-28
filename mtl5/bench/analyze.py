"""DataFrames for the core figures, read from the benchmark database.

Each function here answers one question and returns a pandas DataFrame with
one row per plotted point. The figures in :mod:`mtl5.bench.plot` take these
frames and nothing else, so a figure is reproducible from its frame: save the
frame, and the same figure can be drawn again from it without the database.

Every frame carries the provenance columns (:data:`PROVENANCE_COLUMNS`): the
run, its machine, its commit, its time and its provenance tier. The figures'
provenance footers are computed from them.

MTL5's tracking reports, its own comparison of two sessions, are read by
:func:`tracking`, recomputed from the runs by :func:`tracking_check`, and set
beside :mod:`mtl5.bench.trends` by :func:`tracking_trends`.

How close MTL5 is to tuned libraries is :func:`vendor_gap` (MTL5's builds
against the OpenBLAS build, and its sparse direct solvers against CHOLMOD and
PARDISO) and :func:`sweep_gap` (the size sweeps, the only measurements of MKL
and BLIS).

A database of another schema version is refused with ``ValueError``: it is
a cache, rebuilt with ``mtl5-bench ingest --rebuild``.

Which runs are read
-------------------
Only current runs are read, and by default only runs in the ``complete``
tier; pass ``tiers=("complete", "incomplete")`` to include runs whose
provenance has gaps (most of MTL5's older CSVs). The footer of a figure says
when it does. Results whose correctness check did not pass are never read.

A ``machine`` is matched against the run's machine label, the data directory
it was committed under, and the machine fingerprint. Where a question needs
one run (a capability card, a roofline), the latest matching run is used
unless ``run_id`` picks one.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

__all__ = [
    "METRICS",
    "trend",
    "PROVENANCE_COLUMNS",
    "machines",
    "cross_machine",
    "capability",
    "roofline",
    "thread_scaling",
    "rate_vs_size",
    "DIRECT_REFERENCES",
    "vendor_gap",
    "sweep_gap",
    "tracking",
    "tracking_check",
    "tracking_trends",
]

#: The columns every frame carries, for the provenance footer.
PROVENANCE_COLUMNS = ("run_id", "machine", "git_commit", "run_timestamp", "tier")

_RUN_COLUMNS = """
    r.run_id,
    coalesce(r.machine, r.machine_dir) AS machine,
    r.machine_dir,
    r.machine_fingerprint,
    r.label,
    r.class,
    r.threads,
    r.backend,
    r.build_config,
    r.state_class,
    r.git_commit,
    r.git_dirty,
    r.run_timestamp,
    r.tier
"""

_MATCH_MACHINE = "(? IS NULL OR ? IN (r.machine, r.machine_dir, r.machine_fingerprint))"

# The probes a roofline needs, and the columns they become.
_ROOF_PROBES = {
    "fma_peak_f64_gflops": "peak_f64_gflops",
    "fma_peak_f32_gflops": "peak_f32_gflops",
    "build_fma_peak_f64_gflops": "build_peak_f64_gflops",
    "build_fma_peak_f32_gflops": "build_peak_f32_gflops",
    "bandwidth_gbytes_per_s": "bandwidth_gbytes_per_s",
}

# bench_all columns that describe one sample rather than the point measured.
_SAMPLE_COLUMNS = frozenset({"iterations"})

# Sysinfo fields a capability card shows.
_CARD_SYSINFO = (
    "cpu_simd",
    "build_isa",
    "simd_backend",
    "compiler",
    "compiler_version",
    "os_name",
    "os_version",
)


def _connection(db: Any):
    """A DuckDB connection: ``db`` itself, or the database file it names."""
    if isinstance(db, (str, os.PathLike)):
        import duckdb

        return duckdb.connect(os.fspath(db), read_only=True), True
    return db, False


def _check_schema(con, db: Any) -> None:
    """Refuse a database of another schema version, or not a benchmark one.

    The database is a cache, and a column can change its meaning between
    versions (in version 3, ``git_dirty`` came to cover ``tree_git_dirty``),
    so an older database would answer with stale values.
    """
    from .schema import SCHEMA_VERSION

    name = os.fspath(db) if isinstance(db, (str, os.PathLike)) else "the database"
    try:
        meta = dict(
            con.execute(
                "SELECT key, value FROM meta WHERE key IN ('application', 'schema_version')"
            ).fetchall()
        )
    except Exception as exc:  # duckdb.CatalogException: no meta table
        raise ValueError(f"{name} is not an mtl5.bench database") from exc
    if meta.get("application") != "mtl5.bench":
        raise ValueError(f"{name} is not an mtl5.bench database")
    if meta.get("schema_version") != str(SCHEMA_VERSION):
        raise ValueError(
            f"{name} has benchmark schema version {meta.get('schema_version')}, this "
            f"mtl5.bench reads version {SCHEMA_VERSION}; rebuild it with "
            "'mtl5-bench ingest ROOT --db ... --rebuild'"
        )


class _Db:
    def __init__(self, db: Any):
        self.con, self.owned = _connection(db)
        try:
            _check_schema(self.con, db)
        except BaseException:
            if self.owned:
                self.con.close()
            raise

    def __enter__(self):
        return self.con

    def __exit__(self, *exc):
        if self.owned:
            self.con.close()


def _machines(con, tiers: Sequence[str]) -> list[str]:
    rows = con.execute(
        "SELECT DISTINCT coalesce(machine, machine_dir) FROM current_runs "
        "WHERE schema = 'mtl5-bench/1' AND list_contains(?::VARCHAR[], tier) ORDER BY 1",
        [list(tiers)],
    ).fetchall()
    return [r[0] for r in rows if r[0]]


def _runs(
    con,
    machine: str | None,
    *,
    label: str | None = None,
    threads: int | None = None,
    run_id: str | None = None,
    tiers: Sequence[str] = ("complete",),
):
    """The matching mtl5-bench runs, latest first."""
    df = con.execute(
        f"""
        SELECT {_RUN_COLUMNS}
        FROM current_runs r
        WHERE r.schema = 'mtl5-bench/1'
          AND list_contains(?::VARCHAR[], r.tier)
          AND {_MATCH_MACHINE}
          AND (? IS NULL OR r.label = ?)
          AND (? IS NULL OR r.threads = ?)
          AND (? IS NULL OR r.run_id = ?)
        ORDER BY r.run_timestamp DESC NULLS LAST, r.run_id
        """,
        [list(tiers), machine, machine, label, label, threads, threads, run_id, run_id],
    ).df()
    return df


def _one_machine(machine: str, labels, dirs, fingerprints, origins, extra=None) -> list[bool]:
    """Which rows ``machine`` names, refusing a name that names two machines.

    A row is named by its label, its machine directory or its fingerprint
    (or by ``extra``, another name per row, such as a sweep's CPU). The rows
    named make one machine when they share one physical machine
    (``origins``, as :func:`_origins` gives them), except that the rows of
    the directory named count as one machine whatever their fingerprints, so
    a directory keeps its history across a hardware change. A name that is
    one machine's label and another's directory, or a label two machines
    carry, names two machines and is refused with ``LookupError``, in every
    entry point (#311): which of the two it meant would depend on the rule
    each entry point used, and could change at the next ingest.
    """
    extra = [None] * len(origins) if extra is None else list(extra)
    rows = list(zip(labels, dirs, fingerprints, origins, extra))
    hit = [machine in (lb, d, fp, x) for lb, d, fp, _, x in rows]
    in_dir = [d == machine for _, d, _, _, _ in rows]
    dir_origins = {o for (_, _, _, o, _), h in zip(rows, in_dir) if h}
    groups: dict[str, tuple] = {}
    if any(in_dir):
        groups["dir"] = (f"the machine directory {machine!r}",)
    for (lb, d, fp, o, _), h, inside in zip(rows, hit, in_dir):
        if h and not inside and o not in dir_origins:
            groups.setdefault(o, (f"{fp} (directory {d!r})",))
    if len(groups) > 1:
        listing = "; ".join(g[0] for g in groups.values())
        raise LookupError(
            f"machine {machine!r} names {len(groups)} machines: {listing}. Give one's "
            "fingerprint, or a directory no other machine's label repeats"
        )
    return hit


def _machine_runs(con, machine, tiers, schema="mtl5-bench/1") -> set[str]:
    """The run ids of the one machine ``machine`` names, among the current
    runs of ``schema`` (all schemas for ``None``) in ``tiers``; see
    :func:`_one_machine`. Empty when it names nothing."""
    import posixpath

    rows = con.execute(
        """
        SELECT r.run_id, r.machine, r.machine_dir, r.machine_fingerprint, r.path
        FROM current_runs r
        WHERE (?::VARCHAR IS NULL OR r.schema = ?)
          AND list_contains(?::VARCHAR[], r.tier)
          AND ? IN (r.machine, r.machine_dir, r.machine_fingerprint)
        """,
        [schema, schema, list(tiers), machine],
    ).fetchall()
    if not rows:
        return set()
    ids, labels, dirs, fps, paths = zip(*rows)
    parents = [posixpath.dirname(posixpath.dirname(p or "")) for p in paths]
    hit = _one_machine(machine, labels, dirs, fps, _origins(fps, parents))
    return {r for r, h in zip(ids, hit) if h}


def _one_run(con, machine, *, label, threads, run_id, tiers):
    """The latest matching run, from one machine.

    ``machine`` is a label, a directory or a fingerprint, and must name one
    machine (:func:`_one_machine`): a label two machines share, or one
    machine's label that is another's directory, is refused, since its latest
    run could switch boxes between two ingests (#292, #311). A directory
    keeps its latest run even across a hardware change. ``run_id`` picks a
    run outright.
    """
    runs = _runs(con, machine, label=label, threads=threads, run_id=run_id, tiers=tiers)
    if run_id is None and machine is not None and not runs.empty:
        # Counted over every run of the name, before the label and thread
        # filters, which could hide all but one machine (CodeRabbit on #295).
        mine = _machine_runs(con, machine, tiers)
        runs = runs[runs["run_id"].isin(mine)]
    if runs.empty:
        what = [f"machine={machine!r}"]
        if label is not None:
            what.append(f"label={label!r}")
        if threads is not None:
            what.append(f"threads={threads}")
        if run_id is not None:
            what.append(f"run_id={run_id!r}")
        raise LookupError(
            f"no {'/'.join(tiers)} mtl5-bench run with {', '.join(what)}; "
            f"machines: {', '.join(_machines(con, tiers)) or 'none'}"
        )
    return runs.iloc[[0]].reset_index(drop=True)


def _probes(con, run_ids: list[str]):
    import pandas as pd

    rows = con.execute(
        "SELECT run_id, name, value, text FROM probes WHERE list_contains(?::VARCHAR[], run_id)",
        [run_ids],
    ).fetchall()
    out: dict[str, dict[str, Any]] = {r: {} for r in run_ids}
    for run, name, value, text in rows:
        out[run][name] = value if value is not None else text
    return pd.DataFrame.from_dict(out, orient="index")


def capability(
    db,
    machine: str,
    *,
    label: str | None = "native",
    threads: int | None = None,
    run_id: str | None = None,
    tiers: Sequence[str] = ("complete",),
):
    """One row describing a machine: its CPU, its build and its probes.

    The probes are the run's own measurements of the machine: the FMA peaks
    (``fma_peak_*``, ``hw_fma_peak_*``, ``build_fma_peak_*``), the memory
    bandwidths, the last-level cache. Each probe is a column.

    ``machine`` is a label, a machine directory or a fingerprint, and must
    name one machine: a label two machines share (two fingerprints), or one
    machine's label that is another's directory, raises ``LookupError``
    unless ``run_id`` picks the run (#311). A directory keeps its runs
    across a hardware change. Every entry point resolves a name this way.
    """
    with _Db(db) as con:
        run = _one_run(con, machine, label=label, threads=threads, run_id=run_id, tiers=tiers)
        rid = run.at[0, "run_id"]
        m = con.execute(
            "SELECT cpu_vendor, cpu_brand, cpu_arch, cpu_logical_cores FROM machines "
            "WHERE fingerprint = ?",
            [run.at[0, "machine_fingerprint"]],
        ).fetchone() or (None, None, None, None)
        sysinfo = con.execute("SELECT sysinfo FROM runs WHERE run_id = ?", [rid]).fetchone()[0]
        sysinfo = dict(sysinfo or {})
        probes = _probes(con, [rid])
    for col, value in zip(("cpu_vendor", "cpu_brand", "cpu_arch", "cpu_logical_cores"), m):
        run[col] = value
    for key in _CARD_SYSINFO:
        run[key] = sysinfo.get(key)
    for name in sorted(probes.columns):
        if name != "threads":  # the run's own column already
            run[name] = probes.at[rid, name]
    return run


def roofline(
    db,
    machine: str,
    *,
    label: str | None = "native",
    threads: int | None = 1,
    run_id: str | None = None,
    areas: Sequence[str] | None = None,
    tiers: Sequence[str] = ("complete",),
):
    """Every entry of one run placed on its machine's roofline.

    One row per entry with a work model (``flops`` and ``bytes`` both
    positive): its arithmetic intensity (``flops / bytes``), its rate, MTL5's
    roofline bound for it and the percentage reached, plus the run's peaks and
    bandwidth as columns, so the frame holds the ceilings too.

    ``machine`` is a label, a machine directory or a fingerprint, and must
    name one machine: a label two machines share (two fingerprints), or one
    machine's label that is another's directory, raises ``LookupError``
    unless ``run_id`` picks the run (#311). A directory keeps its runs
    across a hardware change. Every entry point resolves a name this way.
    """
    with _Db(db) as con:
        run = _one_run(con, machine, label=label, threads=threads, run_id=run_id, tiers=tiers)
        rid = run.at[0, "run_id"]
        df = con.execute(
            """
            SELECT entry_id, area, op, dtype, shape, flops, bytes,
                   flops / bytes AS intensity, gflops, roofline_gflops, roofline_pct,
                   cache_resident, suspect_model
            FROM results
            WHERE run_id = ? AND check_ok IS TRUE
              AND flops > 0 AND bytes > 0 AND gflops > 0
              AND (?::VARCHAR[] IS NULL OR list_contains(?::VARCHAR[], area))
            ORDER BY entry_id
            """,
            [rid, None if areas is None else list(areas), None if areas is None else list(areas)],
        ).df()
        # Every area named, also when another of them has rows: areas are
        # exact names, so one that is not in the run is a typo (CodeRabbit).
        if areas is not None:
            have = sorted(
                a
                for (a,) in con.execute(
                    "SELECT DISTINCT area FROM results WHERE run_id = ? AND area IS NOT NULL",
                    [rid],
                ).fetchall()
            )
            unknown = [a for a in areas if a not in have]
            # A typo is refused; a run with nothing to place in an area it
            # has (no passing result, no work model) stays an empty frame, as
            # it is without areas (CodeRabbit on #315).
            if unknown:
                raise LookupError(
                    f"roofline: areas {', '.join(map(repr, unknown))} are not in run {rid}; "
                    f"areas: {', '.join(have) or 'none'}"
                )
        probes = _probes(con, [rid])
    for probe, col in _ROOF_PROBES.items():
        df[col] = probes.at[rid, probe] if probe in probes.columns else None
    for col in run.columns:
        df[col] = run.at[0, col]
    return df


def _named_code(runs):
    """The runs that name their code: a recorded commit and a clean tree."""
    import pandas as pd

    known = runs["git_commit"].map(lambda c: isinstance(c, str) and bool(c.strip()))
    clean = runs["git_dirty"].map(lambda d: d is not None and d is not pd.NA and d == 0)
    return runs[known & clean.astype(bool)]


def _states_without_placement(con, run_ids) -> list[str]:
    """Each run's machine state less the CPUs it ran on, in one query."""
    from .sysinfo import state_class

    run_ids = list(run_ids)
    fields = dict(
        con.execute(
            "SELECT run_id, sysinfo FROM runs WHERE list_contains(?::VARCHAR[], run_id)",
            [run_ids],
        ).fetchall()
    )
    return [state_class(dict(fields.get(r) or {}), placement=False) for r in run_ids]


def _session_dirs(con, run_ids) -> list[str]:
    """The directory holding each run's sessions (``<dir>/<session>/<run>``),
    as :func:`_gap_runs` takes it: ``machine_dir`` is only the first path
    component, which two nested machine directories share."""
    import posixpath

    run_ids = list(run_ids)
    paths = dict(
        con.execute(
            "SELECT run_id, path FROM runs WHERE list_contains(?::VARCHAR[], run_id)",
            [run_ids],
        ).fetchall()
    )
    return [posixpath.dirname(posixpath.dirname(paths.get(r) or "")) for r in run_ids]


def _distinct_names(runs):
    """``runs`` with each ``machine`` one machine's name.

    A run's ``machine`` is its label, or else its fingerprint. A label two
    machines (``_origin``) share gets ``_where`` appended: the fingerprint,
    or an unidentified run's directory. Unique labels are kept.

    A label can itself read like a renamed one (``"box [fp]"``), and a
    directory can be named like a fingerprint, so one round of suffixes may
    collide again. Later rounds append the origin, which differs between
    any two machines, so every round separates the names it changes.
    """
    runs = runs.copy()
    named = runs["machine"].notna() & (runs["machine"] != "")
    runs["machine"] = runs["machine"].where(named, runs["machine_fingerprint"])
    for round_ in range(len(runs) + 1):
        shared = runs.groupby("machine")["_origin"].transform("nunique") > 1
        if not shared.any():
            return runs
        suffix = runs.loc[shared, "_where" if round_ == 0 else "_origin"]
        runs.loc[shared, "machine"] = runs.loc[shared, "machine"] + " [" + suffix + "]"
    shared = runs.groupby("machine")["_origin"].transform("nunique") > 1
    if shared.any():
        raise ValueError(
            "machine names still shared by two machines: "
            + ", ".join(sorted(set(runs.loc[shared, "machine"])))
        )
    return runs


def _origins(fingerprints, dirs) -> list[str]:
    """Each run's physical machine: its fingerprint, or, for a run whose
    sidecar names no hardware and no host, ``unidentified:<dir>``.

    Every such run has the empty identity's fingerprint, so the fingerprint
    alone would pool every unidentified box into one machine; the directory
    holding its runs tells them apart.
    """
    from .sysinfo import machine_fingerprint

    nobody = machine_fingerprint({})
    return [
        fp if fp != nobody else "unidentified:" + (d if isinstance(d, str) else "")
        for fp, d in zip(fingerprints, dirs)
    ]


def _wanted_set(wanted: Sequence[str]) -> frozenset[str]:
    """``wanted`` as :func:`_matches` compares it: without trailing slashes."""
    return frozenset(w.rstrip("/") for w in wanted)


def _matches_set(entry_id: str, want: frozenset[str]) -> bool:
    """:func:`_matches` against a prepared :func:`_wanted_set`.

    ``e == w or e.startswith(w + "/")`` holds exactly when ``w`` is one of
    ``e``'s prefixes by whole segments, so each id is checked by looking up
    its few prefixes instead of comparing it with every wanted entry.
    """
    if not isinstance(entry_id, str):
        return False
    without_area = entry_id.split("/", 1)[1] if "/" in entry_id else entry_id
    for e in (entry_id, without_area):
        parts = e.split("/")
        if any("/".join(parts[:k]) in want for k in range(1, len(parts) + 1)):
            return True
    return False


def _matches(entry_id: str, wanted: Sequence[str]) -> bool:
    """Whether ``entry_id`` is one of ``wanted`` or under one, by whole segments.

    The area may be left out: ``"gemm/f64"`` matches ``blas3/gemm/f64/...``.
    """
    return _matches_set(entry_id, _wanted_set(wanted))


def _no_entry_matches(entries: Sequence[str], entry_ids, where: str) -> LookupError:
    """The error for entry prefixes that select nothing, as an unknown machine
    is one (#292): a mistyped entry used to give an empty frame, which only
    the CLI turned into an error. Lists a few entries that do exist."""
    known = sorted(set(entry_ids))
    sample = ", ".join(known[:8]) + (f", ... ({len(known)} in all)" if len(known) > 8 else "")
    return LookupError(
        f"no result matches the entries {', '.join(map(repr, entries))} {where}; "
        f"entries: {sample or 'none'}"
    )


def _match_mask(entry_ids, wanted: Sequence[str]):
    """:func:`_matches` over a Series of entry ids, as a boolean Series.

    The wanted set is built once and each distinct id is checked once, so the
    cost is linear in the rows plus the entries. Mapping :func:`_matches` per
    row compared every row with every wanted entry (#224): 4-7 s for the 13.5k
    rows and ~4500 entries of one ``tracking_trends`` call.
    """
    want = _wanted_set(wanted)
    hit = {e: _matches_set(e, want) for e in entry_ids.unique()}
    # As bool: an empty frame maps to an empty object Series, which as an
    # indexer selects columns, not rows.
    return entry_ids.map(hit).astype(bool)


def thread_scaling(
    db,
    machine: str,
    *,
    label: str | None = "native",
    entries: Sequence[str] | None = None,
    tiers: Sequence[str] = ("complete",),
):
    """Speedup and parallel efficiency against the 1-thread run.

    Only runs with a recorded commit and a clean tree are compared. The
    reference is the latest multi-threaded run. The runs compared are the
    latest run for each thread count among runs of the same physical machine,
    label, problem class, backend (with the BLAS vendor), commit, build
    configuration and
    machine state (less the CPUs it ran on) as the reference, so only the
    thread count differs. ``entries`` keeps the entries whose id is, or starts
    with, one of the given prefixes
    (``"blas3/gemm"`` keeps ``blas3/gemm/f64/...`` and ``blas3/gemm/f32/...``).

    One row per (entry, thread count), the 1-thread rows included, with
    ``speedup = median_s(1 thread) / median_s`` and
    ``efficiency = speedup / threads``.
    """
    with _Db(db) as con:
        runs = _runs(con, machine, label=label, tiers=tiers)
        if runs.empty:
            _one_run(con, machine, label=label, threads=None, run_id=None, tiers=tiers)
        # One machine, by the rule every entry point uses (#311): the latest
        # multi-threaded run carrying the name could be another box's.
        runs = runs[runs["run_id"].isin(_machine_runs(con, machine, tiers))]
        # Two runs with no commit, or two dirty builds of one commit, may run
        # different code, and their ratio would not be a speedup.
        runs = _named_code(runs)
        multi = runs[runs["threads"] > 1]
        if multi.empty:
            raise LookupError(
                f"no multi-threaded {'/'.join(tiers)} mtl5-bench run of {machine!r}"
                + (f" with label={label!r}" if label is not None else "")
                + " with a recorded commit and a clean tree"
            )
        # The reference: the latest multi-threaded run, the most threads first
        # among runs of one time (a session's runs share its directory's time).
        ref = multi.sort_values(
            ["run_timestamp", "threads"], ascending=False, na_position="last", kind="stable"
        ).iloc[0]
        runs["_state"] = _states_without_placement(con, runs["run_id"])
        # One physical machine: two unidentified boxes share a fingerprint.
        runs["_origin"] = _origins(runs["machine_fingerprint"], _session_dirs(con, runs["run_id"]))
        # The backend too: the label is "blas" for every vendor, and only the
        # backend says which.
        key = [
            "_origin",
            "label",
            "class",
            "backend",
            "build_config",
            "_state",
            "git_commit",
        ]
        # As strings, so a missing value matches a missing value.
        k = runs[key].astype(str)
        same = runs[(k == k.loc[ref.name]).all(axis=1)]
        # Latest first already, so the first row per thread count is its latest.
        chosen = (
            same.drop_duplicates("threads")
            .drop(columns=["_state", "_origin"])
            .sort_values("threads")
            .reset_index(drop=True)
        )
        if 1 not in set(chosen["threads"]):
            raise LookupError(
                f"no 1-thread run comparable with the latest multi-threaded {machine!r} run "
                f"({ref['run_id']}): thread scaling needs a 1-thread run of the "
                "same commit, build and machine state"
            )
        res = con.execute(
            """
            SELECT run_id, entry_id, area, op, dtype, shape, median_s, gflops
            FROM results
            WHERE list_contains(?::VARCHAR[], run_id) AND check_ok IS TRUE AND median_s > 0
            """,
            [list(chosen["run_id"])],
        ).df()
    df = res.merge(chosen, on="run_id")
    if entries is not None:
        hit = df[_match_mask(df["entry_id"], entries)]
        # A typo is refused; a run with no passing result stays an empty frame.
        if hit.empty and not df.empty:
            raise _no_entry_matches(entries, df["entry_id"], f"in the {machine!r} thread scaling")
        df = hit
    base = df[df["threads"] == 1].set_index("entry_id")["median_s"]
    df = df[df["entry_id"].isin(base.index)].copy()
    df["speedup"] = df["entry_id"].map(base) / df["median_s"]
    df["efficiency"] = df["speedup"] / df["threads"]
    return df.sort_values(["entry_id", "threads"]).reset_index(drop=True)


def rate_vs_size(
    db,
    machine: str | None = None,
    *,
    operations: Sequence[str] | None = None,
    backends: Sequence[str] | None = None,
    metric: str = "gflops",
    tiers: Sequence[str] = ("complete",),
    _strict: bool = True,
):
    """A rate (GFLOP/s by default) against problem size, per operation and backend.

    Read from the ``bench_all`` CSVs (the BLAS and LAPACK sweeps, the scaling
    sweeps), which measure each operation over a range of sizes. Repeated
    samples of one point are reduced to their median, with the count in
    ``samples``; rows of one point that differ in another column are refused
    with ``ValueError``, since they are different points. ``machine=None``
    reads every machine, including files committed outside a machine
    directory; a ``machine`` must name one machine, as for
    :func:`capability`. An operation or a backend that matches nothing
    raises ``LookupError``.
    """
    import json

    ops = None if operations is None else list(operations)
    bks = None if backends is None else list(backends)
    with _Db(db) as con:
        raw = con.execute(
            f"""
            SELECT {_RUN_COLUMNS},
                   m.params->>'operation' AS operation,
                   m.params->>'backend' AS series_backend,
                   TRY_CAST(m.params->>'size' AS BIGINT) AS size,
                   m.metric, m.unit, m.value, m.attributes
            FROM measurements m
            JOIN current_runs r USING (run_id)
            WHERE m.format LIKE 'bench_all/%'
              AND m.metric = ?
              AND m.valid AND m.value IS NOT NULL
              AND list_contains(?::VARCHAR[], r.tier)
              AND {_MATCH_MACHINE}
              AND (?::VARCHAR[] IS NULL OR list_contains(?::VARCHAR[], m.params->>'operation'))
              AND (?::VARCHAR[] IS NULL OR list_contains(?::VARCHAR[], m.params->>'backend'))
              AND TRY_CAST(m.params->>'size' AS BIGINT) IS NOT NULL
            """,
            [metric, list(tiers), machine, machine, ops, ops, bks, bks],
        ).df()
        if machine is not None:
            raw = raw[raw["run_id"].isin(_machine_runs(con, machine, tiers, schema=None))]
        if _strict and (ops is not None or bks is not None):
            # A typo matched nothing and gave an empty frame, as if the
            # machine had never run it (#311).
            known = con.execute(
                f"""
                SELECT DISTINCT m.params->>'operation', m.params->>'backend', r.run_id
                FROM measurements m
                JOIN current_runs r USING (run_id)
                WHERE m.format LIKE 'bench_all/%' AND m.metric = ?
                  AND m.valid AND m.value IS NOT NULL
                  AND list_contains(?::VARCHAR[], r.tier)
                  AND {_MATCH_MACHINE}
                """,
                [metric, list(tiers), machine, machine],
            ).fetchall()
            if machine is not None:
                mine = _machine_runs(con, machine, tiers, schema=None)
                known = [k for k in known if k[2] in mine]
            for name, wanted, have in (
                ("operations", ops, {k[0] for k in known}),
                ("backends", bks, {k[1] for k in known}),
            ):
                missing = [w for w in wanted or () if w not in have]
                # Nothing at all in these tiers is the callers' to explain
                # (sweep_gap and the CLI point at the incomplete tier).
                if missing and have:
                    where = f" on {machine!r}" if machine is not None else ""
                    raise LookupError(
                        f"rate_vs_size: {name} {', '.join(map(repr, missing))} match no "
                        f"bench_all {metric} measurement{where}; known: "
                        f"{', '.join(sorted(h for h in have if h)) or 'none'}"
                    )
    point = ["run_id", "operation", "series_backend", "size"]
    # Rows of one point may differ only in what describes a sample. A row that
    # differs in another column (a thread count, say) is another point, which
    # this frame has no column for: refuse it rather than take a median across.
    raw["_other"] = [
        json.dumps({k: v for k, v in json.loads(a or "{}").items() if k not in _SAMPLE_COLUMNS},
                   sort_keys=True)
        for a in raw["attributes"]
    ]  # fmt: skip
    mixed = raw.groupby(point, dropna=False)["_other"].nunique()
    if (mixed > 1).any():
        run, op, backend, size = mixed[mixed > 1].index[0]
        rows = raw[(raw["run_id"] == run) & (raw["operation"] == op)]
        cols = sorted({k for o in rows["_other"] for k in json.loads(o)})
        raise ValueError(
            f"rows of {op} ({backend}) at size {size} in run {run} differ in "
            f"{', '.join(cols)}: rate_vs_size reduces repeated samples of one point, "
            "and these are different points"
        )
    first = raw.drop(columns=["value", "attributes", "_other"]).drop_duplicates(point)
    agg = (
        raw.groupby(point, dropna=False)["value"].agg(value="median", samples="count").reset_index()
    )
    df = first.merge(agg, on=point).sort_values(
        ["machine", "operation", "series_backend", "size", "run_id"], na_position="first"
    )
    # The CSV's backend column names the series; the run's backend is the file's.
    df = df.drop(columns=["backend"]).rename(columns={"series_backend": "backend"})
    return df.reset_index(drop=True)


# --- against tuned libraries ----------------------------------------------------

#: The library entries a reference build measures beside MTL5's sparse direct
#: solvers (MTL5's benchmarks/README.md, "References"): each entry's library,
#: and the MTL5 solvers it is the counterpart of.
DIRECT_REFERENCES = {
    "ref_cholmod": ("CHOLMOD", ("sparse_cholesky", "supernodal_ldlt")),
    "ref_pardiso_spd": ("PARDISO SPD", ("sparse_cholesky", "supernodal_ldlt")),
    "ref_pardiso_lu": ("PARDISO LU", ("sparse_lu", "supernodal_lu")),
}

_GAP_KEY = ["machine", "threads", "comparison", "build", "mtl5", "reference", "area", "op",
            "reference_op", "dtype", "shape"]  # fmt: skip


def _session_of(path: str) -> str:
    """The session of an mtl5-bench run: the directory its file is in."""
    parts = path.split("/")
    return parts[-2] if len(parts) >= 2 else ""


def _latest_first(df):
    """``df`` ordered latest run first: by run time, then run id, as a tiebreak
    that does not depend on the order a query returned the rows in."""
    return df.sort_values(["run_timestamp", "run_id"], ascending=[False, True], na_position="last")


def _gap_runs(con, machine, threads, commit, labels, reference, tiers):
    """Each machine's runs of ``labels`` at one commit, with their sessions.

    A machine (``_origin``) is a fingerprint, not a ``machine`` label: two
    boxes given one label stay two machines (#224). A run whose sidecar names
    no hardware and no host has the empty identity's fingerprint, which every
    such run shares, so its machine is the directory holding its sessions
    instead, as :func:`sweep_gap` does: one such directory's newer commit
    must not drop another's runs. A run's ``machine`` is its label, or its
    directory, or else its fingerprint; a label two machines share gets the
    fingerprint (or that directory) appended, so the two never pool in one
    row. ``_dir`` is the run's directory, which pairs runs into a session.
    """
    import posixpath

    import pandas as pd

    runs = _named_code(
        con.execute(
            f"""
            SELECT {_RUN_COLUMNS}, r.path
            FROM current_runs r
            WHERE r.schema = 'mtl5-bench/1'
              AND list_contains(?::VARCHAR[], r.tier)
              AND list_contains(?::VARCHAR[], r.label)
              AND {_MATCH_MACHINE}
              AND (? IS NULL OR r.threads = ?)
            """,
            [list(tiers), labels, machine, machine, threads, threads],
        ).df()
    )
    if machine is not None:
        # One machine, by the rule every entry point uses (#311).
        runs = runs[runs["run_id"].isin(_machine_runs(con, machine, tiers))]
    if commit is not None:
        runs = runs[runs["git_commit"].map(lambda c: c.startswith(commit)).astype(bool)]
    parent = runs["path"].map(lambda p: posixpath.dirname(posixpath.dirname(p)))
    origin = _origins(runs["machine_fingerprint"], parent)
    unidentified = pd.Series([o.startswith("unidentified:") for o in origin], index=runs.index)
    runs = runs.assign(
        _origin=origin,
        _where=runs["machine_fingerprint"].where(~unidentified, parent),
    )
    picked = []
    for _, group in runs.groupby("_origin", sort=True):
        refs = group[group["label"] == reference]
        if refs.empty:
            continue
        latest = _latest_first(refs).iloc[0]
        picked.append(group[group["git_commit"] == latest["git_commit"]])
    if not picked:
        what = [f"machine={machine!r}"] if machine is not None else []
        if threads is not None:
            what.append(f"threads={threads}")
        if commit is not None:
            what.append(f"commit={commit!r}")
        raise LookupError(
            f"no {'/'.join(tiers)} {reference!r} mtl5-bench run with a recorded commit and "
            "a clean tree" + (f" and {', '.join(what)}" if what else "")
            + f"; machines: {', '.join(_machines(con, tiers)) or 'none'}"
        )  # fmt: skip
    runs = pd.concat(picked).reset_index(drop=True)
    runs = _distinct_names(runs).drop(columns=["_where"])
    runs["session"] = runs["path"].map(_session_of)
    runs["_dir"] = runs["path"].map(posixpath.dirname)
    return runs


def _one_run_per_build(runs):
    """Refuse a session holding two runs of one label at one thread count.

    The reference used to be whichever such run the query returned first, and
    two MTL5 runs of one label were pooled into the median as though they were
    two sessions (#224). A run's time is its directory's, so the runs of one
    session tie, and neither can be taken as the current one.
    """
    key = ["_origin", "threads", "_dir", "label"]
    dup = runs[runs.duplicated(key, keep=False)]
    if dup.empty:
        return
    first = dup.sort_values([*key, "path"]).iloc[0]
    same = dup[(dup[key] == first[key]).all(axis=1)]
    raise LookupError(
        f"session {first['_dir']!r} of {first['machine']!r} has {len(same)} {first['label']!r} "
        f"runs at threads={first['threads']}: {', '.join(sorted(same['path']))}. A session "
        "holds one run of each build, and their times, which are the directory's, cannot "
        "tell which is current; remove the others from the tree, or ingest a copy without them"
    )


def _one_state_per_pair(runs):
    """Refuse a session whose runs at one thread count differ in problem class
    or machine state.

    vendor_gap pairs a session's runs by thread count only, on the rule that
    MTL5's driver takes them back to back on one machine state. A tree edited
    by hand can break that, and the gap was then reported as complete (#292).
    No session of MTL5's benchmarks/data (68 sessions) nor of the notebook
    samples differs within a thread count. Across thread counts state_class
    does differ, by the benchmark's cpus, so that is not compared.
    """
    for (_, threads, d), group in runs.groupby(["_origin", "threads", "_dir"], sort=True):
        for column, what in (("class", "problem class"), ("state_class", "machine state")):
            values = group[column].fillna("").unique()
            if len(values) > 1:
                listing = "; ".join(
                    f"{r['label']}: {r[column] or 'none'!s}"
                    for _, r in group.sort_values(["label", "path"]).iterrows()
                )
                raise ValueError(
                    f"session {d!r} of {group['machine'].iloc[0]!r} has runs of different "
                    f"{what} ({column}) at threads={threads} ({listing}), so its gaps "
                    "would compare unlike measurements; remove the odd run from the tree"
                )


def _gap_results(con, run_ids):
    """Each run's passing results: (area, op, dtype, shape) -> (median_s, version)."""
    res = con.execute(
        """
        SELECT run_id, area, op, dtype, shape, median_s, definition_version
        FROM results
        WHERE list_contains(?::VARCHAR[], run_id) AND check_ok IS TRUE AND median_s > 0
        """,
        [list(run_ids)],
    ).fetchall()
    out: dict[str, dict] = {r: {} for r in run_ids}
    for run, area, op, dtype, shape, t, v in res:
        out[run][(area, op, dtype, shape)] = (t, v)
    return out


def vendor_gap(
    db,
    machine: str | None = None,
    *,
    threads: int | None = None,
    commit: str | None = None,
    mtl5: Sequence[str] = ("native", "native-fast"),
    reference: str = "blas",
    tiers: Sequence[str] = ("complete",),
):
    """How fast MTL5 is against tuned libraries, in percent of their speed.

    Read from the mtl5-bench runs, which make two kinds of comparison on one
    commit, in the same sessions:

    - ``comparison == "build"``: an entry in an MTL5 build (``mtl5``: by
      default ``native``, MTL5's generic C++, and ``native-fast``, its own
      SIMD kernels) against the same entry in the ``reference`` build, which
      hands MTL5's operations to the BLAS and LAPACK it was built with
      (``blas``: OpenBLAS; ``reference`` is that run's backend). An
      operation the reference build does not hand to the library runs the
      same code in both builds, and comes out near 100%.
    - ``comparison == "library"``: MTL5's sparse direct solvers against
      CHOLMOD and MKL PARDISO, on the same matrix and phase in the same run
      (:data:`DIRECT_REFERENCES`). ``op`` is the MTL5 entry with its phase
      (``supernodal_ldlt.factor``), ``reference_op`` the library's, and
      ``build`` the run's label.

    ``pct`` is ``100 * reference_s / mtl5_s``: MTL5's speed in percent of the
    reference's, so 100 is parity, 10 is ten times slower and 200 twice as
    fast. It is computed in each session from the two entries' ``median_s``;
    ``pct``, ``mtl5_s`` and ``reference_s`` are the medians over the
    ``sessions``, and ``pct_lo`` and ``pct_hi`` the least and greatest
    session. Only results that passed their check are read. An entry is
    compared with itself in another build only at one definition version; a
    solver and its library are two entries, whose versions are not compared.

    Each machine is read at one commit: the latest with a ``reference`` run,
    or the one ``commit`` starts. Only runs with a recorded commit and a
    clean tree are read. The provenance columns are the latest session's
    MTL5 run.

    A machine is a fingerprint: two boxes given one ``machine`` label are two
    machines, and their rows' ``machine`` gets the fingerprint appended. A
    session is one directory of one machine, and it is the unit of
    comparability: its runs share the machine state (``state_class``) by how
    MTL5's driver takes them, and differ in ``build_config``, which is the
    point. A session holding two runs of one label at one thread count is
    refused: a run's time is its directory's, so nothing tells which of the
    two is current. So is a session whose runs at one thread count differ in
    ``class`` or ``state_class`` (``ValueError``).
    """
    import pandas as pd

    labels = list(dict.fromkeys([*mtl5, reference]))
    with _Db(db) as con:
        runs = _gap_runs(con, machine, threads, commit, labels, reference, tiers)
        _one_run_per_build(runs)
        _one_state_per_pair(runs)
        res = _gap_results(con, runs["run_id"])
    rows = []

    def add(run, comparison, mtl5_name, ref_name, key, r_op, t_m, t_r):
        area, op, dtype, shape = key
        rows.append(
            {
                "machine": run["machine"], "threads": run["threads"],
                "comparison": comparison, "build": run["label"],
                "mtl5": mtl5_name, "reference": ref_name,
                "area": area, "op": op, "reference_op": r_op, "dtype": dtype, "shape": shape,
                "mtl5_s": t_m, "reference_s": t_r,
                "session": run["session"], "_dir": run["_dir"], "run_id": run["run_id"],
                "_origin": run["_origin"],
            }
        )  # fmt: skip

    for _, group in runs.groupby(["_origin", "threads", "_dir"], sort=True):
        refs = group[group["label"] == reference]
        if not refs.empty:
            ref = refs.iloc[0]
            r_res = res[ref["run_id"]]
            for _, run in group[group["label"] != reference].iterrows():
                m_res = res[run["run_id"]]
                for key in sorted(m_res.keys() & r_res.keys()):
                    (t_m, v_m), (t_r, v_r) = m_res[key], r_res[key]
                    # One definition: the versions as ingested, an inferred
                    # one included, must be equal.
                    if key[1].startswith("ref_") or v_m != v_r:
                        continue
                    add(run, "build", run["label"], ref["backend"], key, key[1], t_m, t_r)
        for _, run in group.iterrows():
            r = res[run["run_id"]]
            # A solver and its library are two entries of one run, so one
            # commit; their definition versions are separate counters.
            for (area, op, dtype, shape), (t_r, _) in sorted(r.items()):
                base, _, phase = op.partition(".")
                if base not in DIRECT_REFERENCES:
                    continue
                name, counterparts = DIRECT_REFERENCES[base]
                for c in counterparts:
                    key = (area, c + ("." + phase if phase else ""), dtype, shape)
                    if key in r:
                        add(run, "library", c, name, key, op, r[key][0], t_r)

    cols = list(dict.fromkeys([*_GAP_KEY, "pct", "pct_lo", "pct_hi", "mtl5_s", "reference_s",
                               "sessions", *PROVENANCE_COLUMNS]))  # fmt: skip
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    df["pct"] = 100.0 * df["reference_s"] / df["mtl5_s"]
    df = df.sort_values(["session", "run_id"])
    out = (
        # The machine's identity, not only its name, so two machines never pool.
        df.groupby([*_GAP_KEY, "_origin"], dropna=False, sort=True)
        .agg(
            pct=("pct", "median"),
            pct_lo=("pct", "min"),
            pct_hi=("pct", "max"),
            mtl5_s=("mtl5_s", "median"),
            reference_s=("reference_s", "median"),
            sessions=("_dir", "nunique"),
            run_id=("run_id", "last"),
        )
        .reset_index()
    )
    prov = runs.set_index("run_id")[["git_commit", "run_timestamp", "tier"]]
    out = out.join(prov, on="run_id")
    return out[cols].reset_index(drop=True)


def _sweep_threads(backend: str) -> int:
    """The thread count a bench_all backend name carries: ``mkl-t8`` is 8.

    MTL5's scaling sweeps name each pool size in the backend; the plain
    names are its single-threaded BLAS and LAPACK sweeps.
    """
    import re

    m = re.search(r"-t(\d+)$", backend)
    return int(m.group(1)) if m else 1


def _one_sweep_per_machine(rates, paths):
    """Each machine's current sweep: one run per backend and operation.

    ``run_sweeps.sh`` writes a sweep, every backend, into one directory. A
    machine whose backends are spread over directories without repeating
    (one MKL sweep committed elsewhere) has one sweep, and is read whole. A
    backend and operation measured in more than one run means more than one
    sweep: the latest directory's runs are read, never one backend from each
    sweep, since a comparison is between backends of one sweep. Ordering
    them needs run times; without one, or with two sweeps tied for the
    latest, the choice is refused, not guessed.
    """
    import posixpath

    import pandas as pd

    def repeats(keys):
        return keys.groupby(["backend", "operation"])["run_id"].nunique().gt(1).any()

    rates = rates.assign(_dir=[posixpath.dirname(paths.get(r) or "") for r in rates["run_id"]])
    kept = []
    for _, sub in rates.groupby("_origin", sort=False):
        # A run measures many operations, and may hold several backends:
        # decide per run, backend and operation.
        keys = sub[["run_id", "backend", "operation", "_dir", "run_timestamp"]].drop_duplicates(
            ["run_id", "backend", "operation"]
        )
        if repeats(keys):
            if keys["run_timestamp"].isna().any():
                _ambiguous_sweep(sub, keys)
            when = keys.groupby("_dir")["run_timestamp"].max()
            if (when == when.max()).sum() > 1:
                _ambiguous_sweep(sub, keys[keys["_dir"].isin(when[when == when.max()].index)])
            keys = keys[keys["_dir"] == when.idxmax()]
            newest = keys.groupby(["backend", "operation"])["run_timestamp"].transform("max")
            keys = keys[keys["run_timestamp"] == newest]
            if repeats(keys):
                _ambiguous_sweep(sub, keys)
            chosen = set(zip(keys["run_id"], keys["backend"], keys["operation"]))
            sub = sub[[k in chosen for k in zip(sub["run_id"], sub["backend"], sub["operation"])]]
        kept.append(sub)
    return pd.concat(kept, ignore_index=True).drop(columns=["_dir"])


def _ambiguous_sweep(sub, keys):
    where = ", ".join(sorted({d or "." for d in keys["_dir"]}))
    raise LookupError(
        f"machine {sub['machine'].iloc[0]!r} has more than one sweep ({where}) and no run "
        "times to tell which is current: ingest with time_from_git=True, or ingest one "
        "sweep's directory"
    )


def sweep_gap(
    db,
    machine: str | None = None,
    *,
    mtl5: Sequence[str] = ("native", "native-fast"),
    references: Sequence[str] = ("openblas", "blis", "mkl"),
    blas_only: Sequence[str] = ("blis",),
    tiers: Sequence[str] = ("complete",),
):
    """MTL5's rate in percent of each tuned library's, from the size sweeps.

    Read from the ``bench_all`` BLAS and LAPACK sweeps (:func:`rate_vs_size`),
    which build one program per backend: MTL5's (``mtl5``) and the libraries'
    (``references``: OpenBLAS, BLIS and MKL by default). They are the only
    measurements of MKL's and BLIS's BLAS. One row per machine, operation,
    size, MTL5 backend and library: ``pct`` is ``100 * mtl5_gflops /
    reference_gflops``, and ``best`` marks the fastest library at that point.
    A point with a rate of 0 is left out.

    The sweeps record their thread count in the backend's name (``mkl-t8``;
    a plain name is one thread), and a backend is compared only with
    libraries at the same count, in ``threads``. A sweep is one run per
    backend, so there is no spread between sessions. Runs are paired within
    one machine fingerprint; a run whose sidecar names no hardware (all such
    runs share one fingerprint) is paired only within its own directory.
    A machine with more than one sweep (a backend measured in more than
    one run) reads its latest directory's, and refuses the choice when a run
    has no run time to order it by. ``machine`` is the
    run's machine, else its CPU, else its fingerprint, since the sweeps
    committed outside a machine directory name neither; any of the names in
    the frame selects every run paired with it.

    ``blas_only`` names the libraries that provide BLAS alone. MTL5's
    ``run_sweeps.sh`` builds BLIS without LAPACK, so its LAPACK sweep
    (``lapack_sweep_blis.csv``) times MTL5's own factorizations, and is no
    reference for them: a LAPACK sweep (a file named ``lapack_sweep_*``) of
    a ``blas_only`` library is not compared.

    The sweeps are in the ``incomplete`` tier: the older ones record no
    commit, and a sweep outside a timestamped directory has no run time
    unless ingest reads it from git. Pass ``tiers=("complete",
    "incomplete")``.
    """
    import pandas as pd

    backends = list(dict.fromkeys([*mtl5, *references]))
    # The defaults name every library a tree may hold: one it does not is
    # no error here, as it is for an explicit rate_vs_size filter (#311).
    rates = rate_vs_size(db, None, backends=backends, tiers=tiers, _strict=False)
    cols = list(dict.fromkeys(["machine", "machine_fingerprint", "threads", "operation", "size",
                               "mtl5", "reference", "pct", "best", "mtl5_gflops",
                               "reference_gflops", *PROVENANCE_COLUMNS]))  # fmt: skip
    if not rates.empty:
        import posixpath

        with _Db(db) as con:
            cpus = dict(con.execute("SELECT fingerprint, cpu_brand FROM machines").fetchall())
            paths = dict(
                con.execute(
                    "SELECT run_id, path FROM runs WHERE list_contains(?::VARCHAR[], run_id)",
                    [list(rates["run_id"].unique())],
                ).fetchall()
            )
        # Where to pair: the machine, or, for a run whose sidecar names no
        # hardware and no host, its directory: every such run has the empty
        # identity's fingerprint. Any other fingerprint names a machine.
        origins = _origins(
            rates["machine_fingerprint"],
            [posixpath.dirname(paths.get(run) or "") for run in rates["run_id"]],
        )
        names = [
            m if isinstance(m, str) and m else (cpus.get(fp) or fp)
            for m, fp in zip(rates["machine"], rates["machine_fingerprint"])
        ]
        if machine is not None:
            # One machine, by the rule every entry point uses (#311); the
            # name may also be the CPU a sweep outside a machine directory
            # is named by.
            hit = _one_machine(
                machine, rates["machine"], rates["machine_dir"], rates["machine_fingerprint"],
                origins, extra=names,
            )  # fmt: skip
            # Every row of the machine selected, as the pairing below sees it.
            chosen = {o for o, h in zip(origins, hit) if h}
            keep = [o in chosen for o in origins]
            rates = rates[keep]
            names = [n for n, k in zip(names, keep) if k]
            origins = [o for o, k in zip(origins, keep) if k]
        rates = rates.assign(machine=names, _origin=origins)
        # A BLAS-only library's LAPACK sweep times MTL5's own factorizations.
        lapack = [
            posixpath.basename(paths.get(run) or "").startswith("lapack_sweep_")
            for run in rates["run_id"]
        ]
        rates = rates[
            ~(rates["backend"].isin(list(blas_only)) & pd.Series(lapack, index=rates.index))
        ]
    if rates.empty:
        raise LookupError(
            f"no {'/'.join(tiers)} bench_all sweep of {', '.join(backends)}"
            + (f" on {machine!r}" if machine is not None else "")
            + "; MTL5's sweeps are in the incomplete tier (no commit, or no run time): pass "
            "tiers=('complete', 'incomplete')"
        )
    rates = _one_sweep_per_machine(rates, paths)
    rates = rates.drop(columns=["threads"])
    # A rate of 0 is no measurement to compare with.
    rates = rates[rates["value"] > 0]
    rates["threads"] = rates["backend"].map(_sweep_threads)
    point = ["_origin", "threads", "operation", "size"]
    mine = rates[rates["backend"].isin(list(mtl5))]
    libs = rates[rates["backend"].isin(list(references))]
    df = mine.merge(libs[[*point, "backend", "value"]], on=point, suffixes=("", "_ref"))
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df.rename(columns={"backend": "mtl5", "backend_ref": "reference",
                            "value": "mtl5_gflops", "value_ref": "reference_gflops"})  # fmt: skip
    df["pct"] = 100.0 * df["mtl5_gflops"] / df["reference_gflops"]
    top = df.groupby([*point, "mtl5"])["reference_gflops"].transform("max")
    df["best"] = df["reference_gflops"] == top
    df = df.sort_values(["machine", "threads", "operation", "size", "mtl5", "reference"])
    return df[cols].reset_index(drop=True)


# --- across machines ------------------------------------------------------------

#: The result columns :func:`cross_machine` can compare, and their units.
METRICS = {
    "gflops": "GFLOP/s",
    "roofline_pct": "% of roofline",
    "gbytes_per_s": "GB/s",
    "median_s": "s",
}

# What a machine's runs must share to be one measurement of it: everything but
# the session. The thread count is chosen per machine before this.
_SESSION_KEY = (
    "machine_fingerprint",
    "label",
    "class",
    "backend",
    "build_config",
    "state_class",
    "git_commit",
    "threads",
)


def _threads_arg(threads: int | str) -> int | str:
    if threads == "max":
        return threads
    try:
        n = int(threads)
    except (TypeError, ValueError):
        raise ValueError(f"threads must be 'max' or a positive integer, not {threads!r}") from None
    if n < 1:
        raise ValueError(f"threads must be 'max' or a positive integer, not {threads!r}")
    return n


def _sessions(
    con,
    *,
    label: str | None,
    threads: int | str,
    machines: Sequence[str] | None,
    tiers: Sequence[str],
):
    """Each machine's comparable runs: its latest commit's sessions.

    For each physical machine, the thread count is ``threads``, or with
    ``"max"`` the most the machine has a run of. The reference is the latest
    such run; the machine's runs are those that share its configuration and
    commit (:data:`_SESSION_KEY`), so they differ only in the session. MTL5's
    method takes two sessions per commit, so most machines have two.
    """
    threads = _threads_arg(threads)
    runs = _named_code(_runs(con, None, label=label, tiers=tiers))
    if machines is not None:
        wanted = set(machines)
        hit = runs[["machine", "machine_dir", "machine_fingerprint"]].isin(wanted).any(axis=1)
        missing = wanted - set(runs.loc[hit, ["machine", "machine_dir", "machine_fingerprint"]]
                               .stack().dropna())  # fmt: skip
        if missing:
            raise LookupError(
                f"no {'/'.join(tiers)} mtl5-bench run of {', '.join(sorted(missing))}; "
                f"machines: {', '.join(_machines(con, tiers)) or 'none'}"
            )
        runs = runs[hit]
    # One physical machine: two unidentified boxes share a fingerprint.
    dirs = _session_dirs(con, runs["run_id"])
    origin = _origins(runs["machine_fingerprint"], dirs)
    runs = runs.assign(
        _origin=origin,
        _where=[
            d if o.startswith("unidentified:") else fp
            for o, d, fp in zip(origin, dirs, runs["machine_fingerprint"])
        ],
    )
    if threads == "max":
        most = runs.groupby("_origin")["threads"].transform("max")
        runs = runs[runs["threads"] == most]
    else:
        runs = runs[runs["threads"] == threads]
        if machines is not None:
            # A named machine with runs at other thread counts only would
            # otherwise drop out of the comparison without a word.
            names = runs[["machine", "machine_dir", "machine_fingerprint"]].stack().dropna()
            absent = set(machines) - set(names)
            if absent:
                raise LookupError(
                    f"no {threads}-thread run of {', '.join(sorted(absent))} with a "
                    "recorded commit and a clean tree"
                )
    if runs.empty:
        raise LookupError(
            f"no {'/'.join(tiers)} mtl5-bench run with label={label!r}, threads={threads} "
            "and a recorded commit and a clean tree"
        )
    # As strings, so a missing value matches a missing value.
    key = runs[list(_SESSION_KEY)].astype(str)
    keep = []
    for _, group in runs.groupby("_origin", sort=True):
        ref = group.sort_values(
            ["run_timestamp", "run_id"], ascending=[False, True], na_position="last"
        ).index[0]
        keep.extend(group.index[(key.loc[group.index] == key.loc[ref]).all(axis=1)])
    # One name per machine: plot.cross_machine groups by it.
    out = _distinct_names(runs.loc[keep]).drop(columns=["_origin", "_where"])
    return out.sort_values(["machine", "run_timestamp", "run_id"]).reset_index(drop=True)


def machines(
    db,
    *,
    label: str | None = "native",
    threads: int | str = "max",
    machines: Sequence[str] | None = None,
    tiers: Sequence[str] = ("complete",),
):
    """Every machine's description and probes, one row per run.

    A machine contributes its comparable runs (the latest commit's sessions,
    at ``threads``, or its most threads with ``"max"``). Each row has the
    machine's CPU and build, the run's probes as columns (FMA peaks,
    bandwidths, the last-level cache) and ``ridge_f64``, the f64 FMA peak
    over the bandwidth: the arithmetic intensity, in FLOP/byte, where a
    kernel stops being bandwidth-bound. ``machines`` keeps the named ones.
    """
    with _Db(db) as con:
        runs = _sessions(con, label=label, threads=threads, machines=machines, tiers=tiers)
        hw = con.execute(
            "SELECT fingerprint AS machine_fingerprint, cpu_vendor, cpu_brand, cpu_arch, "
            "cpu_logical_cores FROM machines"
        ).df()
        sysinfo = {
            rid: dict(m or {})
            for rid, m in con.execute(
                "SELECT run_id, sysinfo FROM runs WHERE list_contains(?::VARCHAR[], run_id)",
                [list(runs["run_id"])],
            ).fetchall()
        }
        probes = _probes(con, list(runs["run_id"]))
    df = runs.merge(hw, on="machine_fingerprint", how="left")
    for key in _CARD_SYSINFO:
        df[key] = [sysinfo[r].get(key) for r in df["run_id"]]
    for name in sorted(probes.columns):
        if name != "threads":
            df[name] = [probes.at[r, name] for r in df["run_id"]]
    peak = df.get("fma_peak_f64_gflops")
    bw = df.get("bandwidth_gbytes_per_s")
    if peak is not None and bw is not None:
        df["ridge_f64"] = [
            p / b if _positive(p) and _positive(b) else None for p, b in zip(peak, bw)
        ]
    return df


def _positive(v) -> bool:
    try:
        return float(v) > 0
    except (TypeError, ValueError):
        return False


def cross_machine(
    db,
    entries: Sequence[str],
    *,
    metric: str = "gflops",
    label: str | None = "native",
    threads: int | str = "max",
    machines: Sequence[str] | None = None,
    tiers: Sequence[str] = ("complete",),
):
    """Entries compared across machines, one row per (run, entry).

    Each machine contributes its comparable runs, as in :func:`machines`.
    ``entries`` keeps the entries whose id is, or starts with, one of the
    given prefixes. ``value`` is the result's ``metric``
    (:data:`METRICS`); results whose check did not pass are left out, and an
    entry a machine did not run is simply absent for it; entries that match
    nothing on any machine raise ``LookupError``. ``cache_resident``
    and ``suspect_model`` carry MTL5's own flags: a result above its roofline
    is usually one of them.
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; use one of {', '.join(METRICS)}")
    with _Db(db) as con:
        runs = _sessions(con, label=label, threads=threads, machines=machines, tiers=tiers)
        res = con.execute(
            f"""
            SELECT run_id, entry_id, area, op, dtype, shape, {metric} AS value,
                   cache_resident, suspect_model
            FROM results
            WHERE list_contains(?::VARCHAR[], run_id) AND check_ok IS TRUE
              AND {metric} IS NOT NULL
            """,
            [list(runs["run_id"])],
        ).df()
    hit = res[_match_mask(res["entry_id"], entries)]
    if hit.empty:
        raise _no_entry_matches(entries, res["entry_id"], "on these machines")
    df = hit.merge(runs, on="run_id")
    df["metric"] = metric
    df["unit"] = METRICS[metric]
    return df.sort_values(["entry_id", "machine", "run_timestamp", "run_id"]).reset_index(drop=True)


# --- trends ---------------------------------------------------------------------


def trend(
    db,
    machine: str,
    entries: Sequence[str],
    *,
    metric: str = "gflops",
    label: str | None = "native",
    threads: int = 1,
    _directory: bool = False,
):
    """An entry's history on one machine, one row per (run, entry).

    Read from the ``trend_results`` view only: current runs in the complete
    tier whose check passed, so every row is a comparable measurement. Each
    row carries its ``series_key`` and the run fields that make it
    (``backend``, ``build_config``, ``state_class``, ``class``,
    ``definition_version``), so :mod:`mtl5.bench.trends` can tell a series
    break from a change. ``entries`` are ids or prefixes of whole segments;
    the area may be left out (``"gemm/f64"``). Entries that match nothing
    raise ``LookupError``, as an unknown machine does. ``machine`` must name
    one machine, as for :func:`capability`: a second box carrying the label
    would pool into the series (#311). (``_directory`` reads the machine
    directory ``machine`` alone, as a tracking report names it.)

    ``within_run_spread`` is ``(p90_s - p10_s) / median_s``, how widely the
    run's own samples scattered around the value (MTL5 #929). It is NaN for a
    run written before MTL5 5.26, which recorded no spread. A wide one marks a
    point the trend should trust less: on a shared or unpinned machine, one
    median can hide a 40% scatter.
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; use one of {', '.join(METRICS)}")
    threads = _threads_arg(threads)
    if threads == "max":
        raise ValueError("a trend holds the thread count fixed: give a number")
    with _Db(db) as con:
        df = con.execute(
            f"""
            SELECT t.run_id, coalesce(t.machine, r.machine_dir) AS machine, r.machine_dir,
                   t.machine_fingerprint, t.label, t.threads, t.backend, t.build_config,
                   t.state_class, t.class, t.git_commit, r.git_dirty, t.run_timestamp, r.tier,
                   t.entry_id, t.definition_version, t.series_key, t.area, t.op, t.dtype,
                   t.shape, t.{metric} AS value,
                   (t.p90_s - t.p10_s) / nullif(t.median_s, 0) AS within_run_spread
            FROM trend_results t
            JOIN current_runs r USING (run_id)
            WHERE {_MATCH_MACHINE.replace("r.machine,", "t.machine, r.machine_dir,")}
              AND (? IS NULL OR t.label = ?)
              AND t.threads = ?
              AND t.{metric} > 0
            ORDER BY t.entry_id, t.run_timestamp, t.run_id
            """,
            [machine, machine, label, label, threads],
        ).df()
        if _directory:
            df = df[df["machine_dir"] == machine]
        elif not df.empty:
            df = df[df["run_id"].isin(_machine_runs(con, machine, ("complete",)))]
        if df.empty:
            known = _machines(con, ("complete",))
    if df.empty:
        raise LookupError(
            f"no complete run of {machine!r} with label={label!r} and threads={threads}; "
            f"machines: {', '.join(known) or 'none'}"
        )
    hit = df[_match_mask(df["entry_id"], entries)]
    if hit.empty:
        raise _no_entry_matches(
            entries, df["entry_id"], f"on {machine!r} (label={label!r}, threads={threads})"
        )
    df = hit.copy()
    df["metric"] = metric
    df["unit"] = METRICS[metric]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# MTL5's tracking reports (mtl5-track/1, MTL5 #962)
# ---------------------------------------------------------------------------

_TRACKING_ID = ("report_id", "machine", "machine_dir", "baseline_session", "new_session", "run")


def _split_run(run: str) -> tuple[str, int | None]:
    """A tracking run name, ``native-fast-t8``, as its label and thread count."""
    label, sep, threads = run.rpartition("-t")
    if sep and threads.isdigit():
        return label, int(threads)
    return run, None


def tracking(db, machine: str | None = None):
    """MTL5's tracking reports, one row per (report, run) they compared.

    Each report is MTL5's comparison of two sessions of one machine, at its
    own bands (``run_band_pct``, ``entry_band_pct``): the median over the
    run's entries of new / baseline ``median_s``, its ``verdict`` (``slower``
    or ``faster`` outside the run band, else ``steady``), and the number of
    entries ``outside`` the entry band. ``baseline_run_id`` and
    ``new_run_id`` are the two runs it compared, found by their paths in the
    tree, or missing when that file was not ingested. The provenance columns
    are the new session's run. ``env_changes`` lists the sidecar keys the
    report says changed between the sessions besides the commit.
    """
    import json

    with _Db(db) as con:
        df = con.execute(
            """
            WITH runfile AS (
                SELECT f.path, f.run_id FROM current_files f
                WHERE f.run_id IS NOT NULL AND f.status IN ('ingested', 'incomplete', 'duplicate')
            )
            SELECT t.report_id, t.path, t.machine, t.machine_dir, t.class,
                   t.baseline_session, t.baseline_commit, t.new_session, t.new_commit,
                   t.run_band_pct, t.entry_band_pct, t.env_changes,
                   x.run, x.entries, x.skipped, x.median_ratio, x.min_ratio, x.max_ratio,
                   x.verdict, x.outside,
                   b.run_id AS baseline_run_id, rb.tier AS baseline_tier,
                   n.run_id AS run_id, rn.git_commit, rn.run_timestamp, rn.tier
            FROM current_tracking t
            JOIN tracking_runs x USING (report_id)
            LEFT JOIN runfile b
              ON b.path = t.machine_dir || '/mtl5_bench/' || t.baseline_session || '/'
                          || x.run || '.json'
            LEFT JOIN runfile n
              ON n.path = t.machine_dir || '/mtl5_bench/' || t.new_session || '/'
                          || x.run || '.json'
            LEFT JOIN runs rb ON rb.run_id = b.run_id
            LEFT JOIN runs rn ON rn.run_id = n.run_id
            WHERE ? IS NULL OR ? IN (t.machine, t.machine_dir)
            ORDER BY t.machine, t.new_session, x.run
            """,
            [machine, machine],
        ).df()
        if machine is not None and df["machine_dir"].nunique() > 1:
            # A report's machine is its directory: a name that is one
            # directory and another's label names two machines (#311).
            dirs = ", ".join(repr(d) for d in sorted(df["machine_dir"].unique()))
            raise LookupError(
                f"machine {machine!r} names the tracking reports of {df['machine_dir'].nunique()} "
                f"machine directories: {dirs}. Read tracking(db) whole and select by "
                "machine_dir, or give the machines distinct labels"
            )
        if df.empty and machine is not None:
            known = [
                m
                for (m,) in con.execute(
                    "SELECT DISTINCT machine FROM current_tracking ORDER BY 1"
                ).fetchall()
            ]
    if df.empty and machine is not None:
        raise LookupError(
            f"no tracking report of {machine!r}; machines with one: {', '.join(known) or 'none'}"
        )
    df["new_run_id"] = df["run_id"]
    split = df["run"].map(_split_run)
    df["label"] = split.map(lambda t: t[0])
    df["threads"] = split.map(lambda t: t[1])
    df["env_changes"] = df["env_changes"].map(lambda j: ", ".join(sorted(json.loads(j))))
    return df.reset_index(drop=True)


def _compare_sessions(base, new, entry_band: float):
    """MTL5's track_sessions.py compare_run, on the results of two runs.

    ``base`` and ``new`` map an entry id to (median_s, check_ok, version),
    the version None when the file had none (an inferred one is not
    recorded). The same rules: an entry in only one run, one whose two
    recorded versions differ, one that failed its check in either run, and
    one without a timing are not compared.
    """
    import statistics

    ratios, outside, skipped = {}, {}, 0
    for e in sorted(set(base) | set(new)):
        if e not in base or e not in new:
            skipped += 1
            continue
        (tb, okb, vb), (tn, okn, vn) = base[e], new[e]
        if vb is not None and vn is not None and vb != vn:
            skipped += 1
            continue
        if not (okb and okn) or tb is None or tn is None:
            skipped += 1
            continue
        r = tn / tb
        ratios[e] = r
        if abs(r - 1.0) * 100.0 > entry_band:
            outside[e] = r
    med = statistics.median(ratios.values()) if ratios else None
    return ratios, outside, skipped, med


def _session_results(con, run_id: str) -> dict:
    rows = con.execute(
        """
        SELECT entry_id, median_s, check_ok IS TRUE,
               CASE WHEN version_inferred THEN NULL ELSE definition_version END
        FROM results WHERE run_id = ?
        """,
        [run_id],
    ).fetchall()
    return {e: (t if t is not None and t > 0 else None, ok, v) for e, t, ok, v in rows}


def _verdict(median: float | None, run_band: float) -> str:
    if median is None:
        return "no entries"
    dev = (median - 1.0) * 100.0
    return "slower" if dev > run_band else "faster" if dev < -run_band else "steady"


def tracking_check(db, machine: str | None = None):
    """Each tracking report's numbers, recomputed from the two runs it compared.

    One row per (report, run) of :func:`tracking`, with MTL5's ``entries``,
    ``skipped``, ``median_ratio``, ``min_ratio``, ``max_ratio``, ``outside``
    and ``verdict`` beside the same quantities recomputed from the ingested
    results (suffix ``_recomputed``), by the rules of MTL5's
    ``track_sessions.py``. ``outside_only_mtl5`` and
    ``outside_only_recomputed`` name the entries outside the entry band on one
    side only. ``agrees`` is true when everything matches; it is missing when
    either run was not ingested, and the frame then says which in
    ``missing``. A disagreement means the report and the tree differ: a run
    was edited or replaced after the report was written, or the two read the
    files differently.
    """
    import math

    import pandas as pd

    df = tracking(db, machine)
    with _Db(db) as con:
        listed = con.execute("SELECT report_id, run, entry_id FROM tracking_outside").fetchall()
        mtl5_outside: dict = {}
        for rid, run, e in listed:
            mtl5_outside.setdefault((rid, run), set()).add(e)
        rows = []
        for r in df.itertuples(index=False):
            row = {c: getattr(r, c) for c in _TRACKING_ID}
            row.update(
                {
                    "entries": r.entries,
                    "skipped": r.skipped,
                    "median_ratio": r.median_ratio,
                    "min_ratio": r.min_ratio,
                    "max_ratio": r.max_ratio,
                    "outside": r.outside,
                    "verdict": r.verdict,
                }
            )
            gone = [
                side
                for side, rid in (("baseline", r.baseline_run_id), ("new", r.new_run_id))
                if not isinstance(rid, str)
            ]
            if gone:
                row.update({"missing": ", ".join(gone), "agrees": None})
                rows.append(row)
                continue
            base = _session_results(con, r.baseline_run_id)
            new = _session_results(con, r.new_run_id)
            ratios, outside, skipped, med = _compare_sessions(base, new, r.entry_band_pct)
            theirs = mtl5_outside.get((r.report_id, r.run), set())
            rec = {
                "entries_recomputed": len(ratios),
                "skipped_recomputed": skipped,
                "median_ratio_recomputed": med,
                "min_ratio_recomputed": min(ratios.values()) if ratios else None,
                "max_ratio_recomputed": max(ratios.values()) if ratios else None,
                "outside_recomputed": len(outside),
                "verdict_recomputed": _verdict(med, r.run_band_pct),
            }
            row.update(rec)
            row["outside_only_mtl5"] = "; ".join(sorted(theirs - set(outside)))
            row["outside_only_recomputed"] = "; ".join(sorted(set(outside) - theirs))

            def same(a, b) -> bool:
                if a is None or b is None or (isinstance(a, float) and math.isnan(a)):
                    return (a is None or a != a) and (b is None or b != b)
                return math.isclose(a, b, rel_tol=1e-12)

            row["missing"] = ""
            row["agrees"] = bool(
                row["entries"] == rec["entries_recomputed"]
                and row["skipped"] == rec["skipped_recomputed"]
                and row["outside"] == rec["outside_recomputed"]
                and row["verdict"] == rec["verdict_recomputed"]
                and all(
                    same(row[k], rec[f"{k}_recomputed"])
                    for k in ("median_ratio", "min_ratio", "max_ratio")
                )
                and not row["outside_only_mtl5"]
                and not row["outside_only_recomputed"]
            )
            rows.append(row)
    return pd.DataFrame(rows)


class _Located:
    """A trend frame's runs located at their segment and point, per entry,
    with its change points by entry: what :func:`_step_between` reads, built
    once per series instead of once per (run, entry) (#292)."""

    def __init__(self, hist, cps):
        from . import trends as tr

        d = tr._assign(hist)
        self.where: dict[tuple[str, str], tuple[int, int]] = {}
        points: dict[tuple[str, int], set[int]] = {}
        for e, run, seg, pt in zip(d["entry_id"], d["run_id"], d["_segment"], d["_point"]):
            self.where[(e, run)] = (int(seg), int(pt))
            points.setdefault((e, int(seg)), set()).add(int(pt))
        self.seg_points = {k: sorted(v) for k, v in points.items()}
        self.cps = {e: g for e, g in cps.groupby("entry_id", sort=False)}

    def step(self, entry: str, base_run: str, new_run: str):
        import math

        b, n = self.where.get((entry, base_run)), self.where.get((entry, new_run))
        if b is None or n is None:
            return None
        (seg_b, pt_b), (seg_n, pt_n) = b, n
        if seg_b != seg_n:
            return True, None
        c = self.cps.get(entry)
        if c is None:
            return False, None
        c = c[c["segment"] == seg_b]
        # change_points' index counts the points of its segment, in order.
        seg_points = self.seg_points[(entry, seg_b)]
        after = c["index"].map(lambda i: seg_points[int(i)])
        c = c[(after > pt_b) & (after <= pt_n)]
        if c.empty:
            return False, None
        return False, c.loc[c["ratio"].map(lambda x: abs(math.log(x))).idxmax()]


def _step_between(hist, cps, entry: str, base_run: str, new_run: str):
    """Whether the trend has a step between two runs of one entry's history.

    ``hist`` is a trend frame and ``cps`` the change points of
    :func:`mtl5.bench.trends.change_points` on it. Each run is located at its
    own point and segment (by :func:`mtl5.bench.trends._assign`, which
    numbers them), so a commit that has a point in two stretches of the
    series is not mistaken for the other one. Returns None when either run is
    not in the history, else ``(series_break, change_point)``: the largest
    change point after the first run's point and at or before the second's,
    or None.
    """
    return _Located(hist, cps).step(entry, base_run, new_run)


def tracking_trends(db, machine: str, *, k: float = 4.0, min_effect: float = 0.02):
    """MTL5's tracking verdicts beside :mod:`mtl5.bench.trends`' change points.

    One row per entry that one of ``machine``'s tracking reports compared
    (in both sessions, with a timing and a passed check), for each run of the
    report whose two sessions are complete runs. ``mtl5_outside`` is the
    report's own classification: the entry is in its list of entries outside
    the entry band. ``ratio`` is new / baseline ``median_s`` recomputed from
    the two runs, which :func:`tracking_check` compares with the report. The
    trend side is the entry's whole ``median_s`` history on the machine at
    the run's label and thread count, with
    :func:`mtl5.bench.trends.change_points` at ``k`` and ``min_effect``:
    ``trend_change`` is true when a change point falls after the baseline
    session's point and at or before the new session's, and ``trend_ratio``,
    ``trend_t`` and ``trend_kind`` describe it (the largest, if several do).
    Each session's point is the one its own run belongs to, so a commit that
    recurs in the history is not confused with its other point.
    ``series_break`` marks an entry whose two sessions lie in different
    stretches of the series, where the trend compares nothing. ``agrees`` is
    ``mtl5_outside == trend_change``, missing across a break.

    Two kinds of row are left out, and counted in ``attrs["dropped"]``:
    ``runs_not_compared``, the report's runs whose two sessions are not both
    complete runs in the database (a session not ingested, an incomplete
    run, or a run name with no ``-tN`` suffix, which names no session run);
    and ``entries_not_in_trend``, the compared entries the trend view
    excludes (a failed check or a non-positive time).

    The two need not agree, and the frame is for seeing where they don't.
    MTL5 compares one session with another at a fixed band; the trend weighs
    a step against the run-to-run noise of that entry's own history, from the
    repeated sessions at each commit.
    """
    import math

    import pandas as pd

    from . import trends as tr

    df = tracking(db, machine)
    reported = len(df)
    # A run whose name has no -tN suffix finds no session run, so no tier.
    df = df[df["baseline_tier"].eq("complete") & df["tier"].eq("complete") & df["threads"].notna()]
    not_compared = reported - len(df)
    not_in_trend = 0
    rows = []
    with _Db(db) as con:
        # Pass 1: each report run's comparison, and the entries each series
        # (machine, label, threads) needs a trend of.
        compared = []
        wanted: dict[tuple, set] = {}
        for r in df.itertuples(index=False):
            base = _session_results(con, r.baseline_run_id)
            new = _session_results(con, r.new_run_id)
            ratios, _, _, _ = _compare_sessions(base, new, r.entry_band_pct)
            if not ratios:
                continue
            key = (r.machine_dir, r.label, int(r.threads))
            compared.append((r, key, ratios))
            wanted.setdefault(key, set()).update(ratios)
        # Pass 2: one trend, one set of change points and one location map
        # per series. Querying and segmenting per (report, run), and filtering
        # the history per entry, was quadratic in entries x rows (#292).
        located: dict[tuple, _Located | None] = {}
        for key, entries in wanted.items():
            machine_dir, label, threads = key
            try:
                # The report's own directory: a box elsewhere carrying the
                # same label would pool into the series (#311).
                hist = trend(
                    con, machine_dir, sorted(entries), metric="median_s",
                    label=label, threads=threads, _directory=True,
                )  # fmt: skip
            except LookupError:
                located[key] = None  # none of the entries is in the trend view
                continue
            located[key] = _Located(hist, tr.change_points(hist, k=k, min_effect=min_effect))
        for r, key, ratios in compared:
            loc = located[key]
            if loc is None:
                not_in_trend += len(ratios)
                continue
            listed = {
                e
                for (e,) in con.execute(
                    "SELECT entry_id FROM tracking_outside WHERE report_id = ? AND run = ?",
                    [r.report_id, r.run],
                ).fetchall()
            }
            for e, ratio in ratios.items():
                step = loc.step(e, r.baseline_run_id, r.new_run_id)
                if step is None:
                    not_in_trend += 1  # a result the trend view excludes
                    continue
                broken, best = step
                row = {c: getattr(r, c) for c in _TRACKING_ID}
                row.update(
                    {
                        "entry_id": e,
                        "ratio": ratio,
                        "mtl5_outside": e in listed,
                        "series_break": broken,
                        "trend_change": best is not None,
                        "trend_ratio": math.nan if best is None else best["ratio"],
                        "trend_t": math.nan if best is None else best["t"],
                        "trend_kind": "" if best is None else best["kind"],
                    }
                )
                row["agrees"] = None if broken else row["mtl5_outside"] == row["trend_change"]
                rows.append(row)
    cols = [
        *_TRACKING_ID,
        "entry_id",
        "ratio",
        "mtl5_outside",
        "series_break",
        "trend_change",
        "trend_ratio",
        "trend_t",
        "trend_kind",
        "agrees",
    ]
    out = pd.DataFrame(rows, columns=cols)
    out.attrs["dropped"] = {
        "runs_not_compared": not_compared,
        "entries_not_in_trend": not_in_trend,
    }
    return out
