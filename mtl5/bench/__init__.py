"""Benchmark data: ingestion, provenance, analysis and figures.

This subpackage reads the benchmark results MTL5 commits under
``benchmarks/data`` into a DuckDB database, with the provenance that decides
whether two measurements are comparable (#121). It needs the ``bench`` extra::

    pip install 'mtl5[bench]'
    mtl5-bench ingest <mtl5 checkout>/benchmarks/data --db bench.duckdb

or from Python::

    from mtl5 import bench
    con, report = bench.ingest("<mtl5>/benchmarks/data", "bench.duckdb")
    print(report)
    df = con.sql("SELECT * FROM trend_results").df()

A **series** is one measurement repeated over time. Every result row carries a
``series_key``, the hash of its comparability key: the physical machine, its
state class, the backend, the build configuration without the commit, the
thread count, the problem class, the entry and the entry's definition version.
Two rows with the same series key are the same measurement at different
commits or times; a change in any key field starts a new series. The readable
parts of the key are stored on each run (``machine_fingerprint``,
``state_class``, ``backend``, ``build_config``, ``threads``), so a series break
can say which one changed.

MTL5 writes the definition version (``version``) from 5.26 on (MTL5 #928). A
result from an older file has none, and gets the version its entry had on the
run's date, from MTL5's list of definition changes, marked
``version_inferred``. Read as a separate "unversioned" value instead, it would
start a new series for every benchmark at the upgrade. From 5.26 a result also
carries the spread of the run's own samples, ``p10_s`` to ``p90_s`` and
``max_s`` (MTL5 #929), each one of the samples; ``mtl5_bench --samples`` adds
the samples themselves, stored in the ``samples`` table. A result whose spread
is out of order or disagrees with its samples is rejected.

Legacy formats (MTL5's CSVs, ``bench_blas.py`` JSON) go to the long
``measurements`` table and the ``trend_measurements`` view instead, one row
per file row and metric; :mod:`mtl5.bench.formats` describes each dialect.
A legacy file outside a timestamp directory takes its run time from the git
commit that added it.

Figures are drawn in two steps: :mod:`mtl5.bench.analyze` reads the database
into a DataFrame per question, and :mod:`mtl5.bench.plot` draws a figure from
that frame alone, in the house style of :mod:`mtl5.bench.style`::

    from mtl5.bench import analyze, plot
    df = analyze.thread_scaling("bench.duckdb", "i7-12700k", entries=["blas3/gemm"])
    plot.thread_scaling(df).save("scaling")   # scaling.pdf/.svg/.png and .csv

Across machines, :func:`mtl5.bench.analyze.machines` and
:func:`~mtl5.bench.analyze.cross_machine` take each machine's latest commit's
sessions, and :mod:`mtl5.bench.tables` reduces them to comparison tables.

Over time, :func:`mtl5.bench.analyze.trend` reads an entry's history, and
:mod:`mtl5.bench.trends` finds its series breaks, confidence intervals and
change points.

MTL5's own tracking reports (``mtl5-track/1``) are ingested too:
:func:`mtl5.bench.analyze.tracking` lists their verdicts,
:func:`~mtl5.bench.analyze.tracking_check` recomputes them from the runs they
compared, and :func:`~mtl5.bench.analyze.tracking_trends` sets them beside the
trend's change points.

The submodules ``sysinfo``, ``schema``, ``formats``, ``ingest``, ``analyze``,
``plot``, ``tables``, ``trends`` and ``style`` hold the details. Only the standard library is
imported here; DuckDB, pandas and matplotlib are imported when a function
needs them.
"""

from .ingest import INGEST_STATUSES, FileOutcome, IngestReport, connect, ingest
from .sysinfo import REQUIRED_KEYS

__all__ = [
    "INGEST_STATUSES",
    "REQUIRED_KEYS",
    "FileOutcome",
    "IngestReport",
    "connect",
    "ingest",
]
