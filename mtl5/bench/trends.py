"""Trends: series, confidence intervals and change points.

The input is the frame of :func:`mtl5.bench.analyze.trend`: one row per
(run, entry) from the ``trend_results`` view, so every row is a complete,
checked run. This module needs only pandas and numpy, so its rules can be
tested on synthetic series.

Series
    A series is one ``series_key``: the comparability key of :mod:`mtl5.bench`
    (machine, machine state, backend, build without the commit, threads,
    class, entry and its definition version). Along one entry's history the
    key can change, for a compiler upgrade, say. That is a **series break**:
    the two sides are different measurements, and nothing is compared across
    it. :func:`points` names the key fields that changed.
Points
    A point is one commit of one series: every run (session) at that commit.
    Its value is the geometric mean of the runs, because timing noise is
    multiplicative.
Noise and confidence intervals
    Run-to-run noise is the standard deviation of ``log(value)`` between
    runs of one commit, pooled over the series' commits. With fewer than two
    degrees of freedom from repeats, it is estimated instead from the
    differences between successive points (robustly, by their median), and
    ``source`` says so; failing that, a single pair of repeats gives one
    degree of freedom, and a correspondingly wide interval. A point's 95%
    confidence interval is its mean log value plus or minus
    ``t * s / sqrt(n)``, with ``t`` the 97.5% Student quantile for the
    noise's degrees of freedom.
Change points
    Within each unbroken stretch of a series, binary segmentation looks for
    the split between commits with the largest t statistic of the step in
    mean log value, using the pooled noise. A step is a change point when
    ``|t| >= k`` (default 4: a step the noise makes only by rare chance, with
    room for having searched every split) **and** the step is at least
    ``min_effect`` (default 2%) in size. Each side is then searched again.
    A step in the bad direction (slower, or a lower rate) is a regression.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence

__all__ = [
    "BREAK_FIELDS",
    "HIGHER_IS_BETTER",
    "t975",
    "noise",
    "points",
    "change_points",
    "summary",
]

#: The run fields of the series key that can change along an entry's history.
#: ``machine_fingerprint`` is the hardware: a directory keeps its history
#: across a hardware change, and the break says so (#311).
BREAK_FIELDS = (
    "backend",
    "build_config",
    "state_class",
    "class",
    "definition_version",
    "machine_fingerprint",
)

#: Metrics where a larger value is better; for the others (times) smaller is.
HIGHER_IS_BETTER = frozenset({"gflops", "gbytes_per_s", "roofline_pct"})

# The 97.5% quantile of Student's t, for a two-sided 95% interval, by degrees
# of freedom. Between entries it is interpolated in 1/df, which is accurate to
# the third decimal; beyond 120 it approaches the normal quantile.
_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
    23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045,
    30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}  # fmt: skip
_Z975 = 1.959964


def t975(df: float) -> float:
    """The 97.5% quantile of Student's t with ``df`` degrees of freedom."""
    if df < 1:
        raise ValueError(f"degrees of freedom must be at least 1, not {df}")
    if df in _T975:
        return _T975[df]
    keys = sorted(_T975)
    if df > keys[-1]:
        lo_df, lo_t, hi_inv, hi_t = keys[-1], _T975[keys[-1]], 0.0, _Z975
        lo_inv = 1 / lo_df
    else:
        hi = next(k for k in keys if k > df)
        lo = max(k for k in keys if k < df)
        lo_inv, lo_t, hi_inv, hi_t = 1 / lo, _T975[lo], 1 / hi, _T975[hi]
    w = (1 / df - hi_inv) / (lo_inv - hi_inv)
    return hi_t + w * (lo_t - hi_t)


def _logs(df):
    import numpy as np

    values = df["value"].astype(float)
    if (values <= 0).any():
        raise ValueError("trend values must be positive: noise is measured on a log scale")
    return np.log(values)


def _assign(df):
    """The runs in the order they happened, each with its segment and point.

    Per entry, runs are ordered by time (then run id). A run whose series
    key differs from the previous run's starts a new segment, even if its
    commit already has a point earlier on; a point is a stretch of
    consecutive runs of one segment at one commit. So a rerun of an older
    commit after another series ran joins neither that series nor its own
    earlier point. A missing commit or key equals a missing one.
    """
    d = df.assign(_log=_logs(df), _order=range(len(df)))
    d = d.sort_values(["entry_id", "run_timestamp", "run_id", "_order"], kind="stable")

    def changed(col):
        v = d[col].astype(object).where(d[col].notna(), None).astype(str)
        return v.ne(v.shift())

    new_entry = changed("entry_id")
    new_entry.iloc[:1] = True
    new_seg = new_entry | changed("series_key")
    new_pt = new_seg | changed("git_commit")
    # Counted per entry: the first run of each entry is segment 0, point 0.
    seg = new_seg.astype(int).groupby(new_entry.cumsum()).cumsum() - 1
    pt = new_pt.astype(int).groupby(new_entry.cumsum()).cumsum() - 1
    return d.assign(_segment=seg.to_numpy(), _point=pt.to_numpy())


def _point_stats(d):
    """Per (entry, point): its key, segment, run count, mean log and sum of
    squared deviations, in entry then point order."""
    g = d.groupby(["entry_id", "_point"], sort=True)
    stats = g.agg(
        series_key=("series_key", "first"),
        _segment=("_segment", "first"),
        n=("_log", "size"),
        mean=("_log", "mean"),
    )
    dev = d["_log"] - g["_log"].transform("mean")
    stats["ss"] = (dev * dev).groupby([d["entry_id"], d["_point"]], sort=True).sum()
    return stats.reset_index()


def noise(df):
    """Run-to-run noise per (entry, series): ``s`` on the log scale, ``dof``, ``source``.

    ``source`` is ``"repeats"`` when the runs at one point give the degrees
    of freedom (two or more, or one when nothing better exists),
    ``"differences"`` when successive points had to stand in, and ``"none"``
    when neither is possible.

    Computed with grouped aggregates over the whole frame: a Python loop
    over the series, with a grouped apply in each, took 3.6 s for 45,000
    rows (#311).
    """
    return _noise(_point_stats(_assign(df)))


def _noise(pts):
    import numpy as np
    import pandas as pd

    cols = ["entry_id", "series_key", "s", "dof", "source"]
    if pts.empty:
        return pd.DataFrame(columns=cols)
    by = ["entry_id", "series_key"]
    rep = pts.assign(_dof=(pts["n"] - 1).clip(lower=0)).groupby(by, sort=True)
    dof = rep["_dof"].sum().astype(int)
    ss = rep["ss"].sum()
    # Successive points within each unbroken stretch: a key that recurs
    # after a break (A, B, A) must not difference across the B stretch.
    diffs = pts.groupby(["entry_id", "_segment"], sort=False)["mean"].diff()
    ad = pts.assign(_d=diffs.abs()).dropna(subset=["_d"]).groupby(by, sort=True)["_d"]
    n_diffs = ad.size().reindex(dof.index, fill_value=0)
    med = ad.median().reindex(dof.index)
    with np.errstate(invalid="ignore", divide="ignore"):
        s_rep = np.sqrt(ss / dof.where(dof > 0))
    # Median absolute difference: robust to the few steps a trend has. A
    # difference of two noisy means has sqrt(2) times their noise.
    s_diff = 1.4826 * med / math.sqrt(2)
    use_rep = dof >= 2
    use_diff = ~use_rep & (n_diffs >= 2)
    # One point's pair of sessions: an estimate, with a wide interval.
    use_one = ~use_rep & ~use_diff & (dof == 1)
    s = np.select([use_rep, use_diff, use_one], [s_rep, s_diff, np.sqrt(ss)], np.nan)
    out_dof = np.select([use_rep, use_diff, use_one], [dof, n_diffs - 1, 1], 0)
    source = np.select([use_rep | use_one, use_diff], ["repeats", "differences"], "none")
    out = pd.DataFrame(
        {"s": s.astype(float), "dof": out_dof.astype(int), "source": source}, index=dof.index
    ).reset_index()
    return out[cols]


def points(df):
    """One row per point, in the order the runs happened, per entry.

    A point is consecutive runs of one series at one commit. ``value`` is
    the geometric mean of its runs, ``ci_lo`` and ``ci_hi`` its 95%
    confidence interval (missing when the noise is unknown), ``n`` the run
    count, ``segment`` the index of the unbroken stretch of the entry's
    history it belongs to, ``point`` its index in the entry's history, and
    ``break_fields`` the key fields that changed at the first point of a new
    stretch (:data:`BREAK_FIELDS`).

    Vectorized: a per-point ``.loc`` into the noise took 11.6 s for 45,000
    rows (#311).
    """
    import numpy as np
    import pandas as pd

    d = _assign(df)
    if d.empty:
        return pd.DataFrame()
    pts = _point_stats(d)
    nz = _noise(pts)
    first = d.groupby(["entry_id", "_point"], sort=True).head(1).set_index(["entry_id", "_point"])
    first = first.loc[pd.MultiIndex.from_frame(pts[["entry_id", "_point"]])]
    t_min = d.groupby(["entry_id", "_point"], sort=True)["run_timestamp"].min()
    # Looked up by key, row for row with pts: an inner merge keeps the left
    # order only from pandas 2.2, and the bench extra allows 2.0 (CodeRabbit).
    key = pd.MultiIndex.from_frame(pts[["entry_id", "series_key"]])
    out = nz.set_index(["entry_id", "series_key"])[["s", "dof"]].reindex(key)
    out["n"] = pts["n"].to_numpy()
    out["mean"] = pts["mean"].to_numpy()
    # The breaks compare each point's first run with the previous point's,
    # within an entry.
    entry = pts["entry_id"].to_numpy()
    seg = pts["_segment"].to_numpy()
    starts = np.r_[False, (entry[1:] == entry[:-1]) & (seg[1:] != seg[:-1])]
    fields = [f for f in BREAK_FIELDS if f in d.columns]
    changed = pd.Series([""] * len(pts), dtype=object)
    if starts.any() and fields:
        names = []
        for f in fields:
            v = first[f].astype(str).to_numpy()
            prev = np.r_[v[:1], v[:-1]]
            names.append(np.where(starts & (v != prev), f, ""))
        changed = pd.Series([", ".join(x for x in row if x) for row in zip(*names)], dtype=object)
    s = out["s"].to_numpy(float)
    dof = out["dof"].to_numpy()
    n = out["n"].to_numpy()
    ok = (dof >= 1) & ~np.isnan(s)
    tq = np.array([t975(int(x)) if x >= 1 else np.nan for x in dof])
    with np.errstate(invalid="ignore"):
        half = np.where(ok, tq * s / np.sqrt(n), np.nan)
    mean = out["mean"].to_numpy(float)
    res = pd.DataFrame(
        {
            "entry_id": pts["entry_id"].to_numpy(),
            "series_key": pts["series_key"].to_numpy(),
            "segment": seg.astype(int),
            "point": pts["_point"].to_numpy().astype(int),
            "git_commit": first["git_commit"].to_numpy(),
            "run_timestamp": t_min.to_numpy(),
            "n": n.astype(np.int64),
            "value": np.exp(mean),
            "ci_lo": np.exp(mean - half),
            "ci_hi": np.exp(mean + half),
            "break_fields": changed.to_numpy(),
            "machine": first["machine"].to_numpy() if "machine" in first else None,
        }
    )
    return res


def _split(logs: Sequence, s: float, k: float, min_effect: float, lo: int, hi: int, cuts: list):
    """Binary segmentation of points ``lo..hi-1``; each point is a list of logs.

    Candidates are ranked by the step over its scale, ``|step| / sqrt(1/nl +
    1/nr)``: the same order as ``|t|`` when the noise is positive, and still
    an order when it is zero (identical repeats make every ``t`` infinite).

    Each point's sum and count are taken once, and a pass over the candidate
    cuts carries the left side's running sum, so a pass is linear in the
    points. Rebuilding and re-summing both sides for every candidate was
    quadratic: 0.17 s for 400 commits, 0.95 s for 800 (#292).
    """
    sums = [math.fsum(p) for p in logs]
    counts = [len(p) for p in logs]
    _split_sums(logs, sums, counts, s, k, min_effect, lo, hi, cuts)


def _split_sums(logs, sums, counts, s, k, min_effect, lo, hi, cuts) -> None:
    total = math.fsum(sums[lo:hi])
    n_total = sum(counts[lo:hi])
    best = None
    left, n_left = 0.0, 0
    for c in range(lo + 1, hi):
        left += sums[c - 1]
        n_left += counts[c - 1]
        n_right = n_total - n_left
        step = (total - left) / n_right - left / n_left
        scale = math.sqrt(1 / n_left + 1 / n_right)
        rank = abs(step) / scale
        if best is None or rank > best[1]:
            best = (c, rank, step, scale)
    if best is None:
        return
    c, _, _, scale = best
    # The running sums rank the cuts; the chosen one's step is taken again
    # from the values, with exactly rounded sums. total - left accumulates a
    # rounding residual that grows with the run count, so a flat history had
    # a step of about 1e-16 and, at min_effect=0, a change point (CodeRabbit
    # on #292). Each mean below is within one ulp of the exact mean, so a
    # step within 4 ulps of them is no step, for any flat history.
    nl = sum(counts[lo:c])
    left_mean = math.fsum(x for p in logs[lo:c] for x in p) / nl
    right_mean = math.fsum(x for p in logs[c:hi] for x in p) / (n_total - nl)
    step = right_mean - left_mean
    if abs(step) <= 4 * sys.float_info.epsilon * max(abs(left_mean), abs(right_mean)):
        return
    t = math.inf if s == 0 else abs(step) / scale / s
    if t >= k and abs(step) >= math.log1p(min_effect):
        cuts.append(c)
        _split_sums(logs, sums, counts, s, k, min_effect, lo, c, cuts)
        _split_sums(logs, sums, counts, s, k, min_effect, c, hi, cuts)


def change_points(df, *, k: float = 4.0, min_effect: float = 0.02):
    """The change points of every series, one row each.

    ``before`` and ``after`` are the commits either side of the step.
    ``ratio`` and ``t`` describe the step between the two **adjacent**
    stretches the change point separates, after all change points are
    found: the after/before ratio of their geometric means, and its t
    statistic (infinite when the noise is zero). ``index`` is the position of
    the ``after`` point within its segment. ``kind`` is ``"regression"`` or
    ``"improvement"`` by the metric's direction (:data:`HIGHER_IS_BETTER`).
    A series whose noise is unknown has none.
    """
    import pandas as pd

    if k <= 0 or min_effect < 0:
        raise ValueError("k must be positive and min_effect non-negative")
    metric = _one(df, "metric")
    higher = metric in HIGHER_IS_BETTER
    d = _assign(df)
    nz = _noise(_point_stats(d)).set_index(["entry_id", "series_key"])["s"]
    # The runs in (entry, segment, point) order, as arrays: slicing them per
    # segment replaces a grouped iteration that built frames for every
    # point, 5.6 s for 45,000 rows (#311).
    d = d.sort_values(["entry_id", "_segment", "_point"], kind="stable")
    entry = d["entry_id"].to_numpy()
    seg = d["_segment"].to_numpy()
    pt = d["_point"].to_numpy()
    logs_all = d["_log"].to_numpy(float).tolist()
    commit_all = d["git_commit"].to_numpy()
    key_all = d["series_key"].to_numpy()
    n = len(d)
    new_seg = [i for i in range(1, n) if entry[i] != entry[i - 1] or seg[i] != seg[i - 1]]
    seg_bounds = [0, *new_seg, n] if n else [0]
    rows = []
    for lo, hi in zip(seg_bounds[:-1], seg_bounds[1:]):
        key = key_all[lo]
        s = float(nz.loc[(entry[lo], key)])
        starts = [lo] + [i for i in range(lo + 1, hi) if pt[i] != pt[i - 1]]
        if math.isnan(s) or len(starts) < 2:
            continue
        logs = [logs_all[i:j] for i, j in zip(starts, [*starts[1:], hi])]
        commits = [commit_all[i] for i in starts]
        segment = seg[lo]
        cuts: list = []
        _split(logs, s, k, min_effect, 0, len(logs), cuts)
        cuts.sort()
        bounds = [0, *cuts, len(logs)]
        for i, c in enumerate(cuts):
            left = [x for p in logs[bounds[i] : c] for x in p]
            right = [x for p in logs[c : bounds[i + 2]] for x in p]
            step = sum(right) / len(right) - sum(left) / len(left)
            scale = math.sqrt(1 / len(left) + 1 / len(right))
            t = math.copysign(math.inf, step) if s == 0 else step / (s * scale)
            ratio = math.exp(step)
            worse = ratio < 1 if higher else ratio > 1
            rows.append(
                {
                    "entry_id": entry[lo],
                    "series_key": key,
                    "segment": int(segment),
                    "before": commits[c - 1],
                    "after": commits[c],
                    "index": c,
                    "ratio": ratio,
                    "t": t,
                    "kind": "regression" if worse else "improvement",
                }
            )
    cols = ["entry_id", "series_key", "segment", "before", "after", "index", "ratio", "t", "kind"]
    return pd.DataFrame(rows, columns=cols)


def _one(df, col: str):
    values = sorted(set(df[col].dropna())) if col in df else []
    if len(values) != 1:
        raise ValueError(f"a trend has one {col}; the frame has {values or 'none'}")
    return values[0]


def summary(df):
    """One row per entry: its points, series, breaks and noise, for a report."""
    import pandas as pd

    cols = ["entry_id", "commits", "runs", "series", "breaks", "noise_pct", "noise_source",
            "noise_dof"]  # fmt: skip
    pts = points(df)
    if pts.empty:
        return pd.DataFrame(columns=cols)
    nz = noise(df)
    rows = []
    for entry, p in pts.groupby("entry_id", sort=True):
        breaks = [
            f"{str(r.git_commit)[:7]} ({r.break_fields or 'series key'})"
            for r in p.itertuples()
            if r.segment > 0 and r.Index == p.index[p["segment"] == r.segment][0]
        ]
        n = nz[nz["entry_id"] == entry]
        latest = n[n["series_key"] == p["series_key"].iloc[-1]].iloc[0]
        rows.append(
            {
                "entry_id": entry,
                "commits": len(p),
                "runs": int(p["n"].sum()),
                "series": int(p["segment"].max()) + 1,
                "breaks": "; ".join(breaks),
                "noise_pct": (math.exp(latest["s"]) - 1) * 100 if latest["dof"] else None,
                "noise_source": latest["source"],
                "noise_dof": int(latest["dof"]),
            }
        )
    return pd.DataFrame(rows, columns=cols)
