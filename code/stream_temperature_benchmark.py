"""Estimate paired sparse-record performance against a later dense seasonal reference."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


B, D = .42, .46
BUDGETS = (240, 120)
LONG_ALLOCATIONS = (6, 12, 18, 24, 30, 36, 42, 48, 54, 57)
REPS = 200
THRESHOLDS = np.r_[-np.inf, np.arange(1, 21) / 10, np.inf]
DATES = np.arange(np.datetime64("2017-01-01"), np.datetime64("2024-01-01"))
YEAR = DATES.astype("datetime64[Y]").astype(int) + 1970
PHASE = np.arange(2048) * (2*np.pi/2048)
TEMPLATE = cKDTree(np.cos(PHASE[:, None] + np.arange(3)*30*(2*np.pi/365.25)))


def winds(points, radius=B):
    """An odd cycle connects a vertex to its opposite sheet in the parity lift."""
    count = len(points)
    if count < 3:
        return False
    i, j = cKDTree(points).query_pairs(2*radius, output_type="ndarray").T
    p, q = points[i], points[j]
    crossing = (p[:, 1] > 0) != (q[:, 1] > 0)
    a, b = p[crossing], q[crossing]
    crossing[crossing] = (a[:, 0] - a[:, 1]*(b[:, 0]-a[:, 0])/(b[:, 1]-a[:, 1])) > 0
    ii = np.r_[i, i+count]
    jj = np.r_[j+count*crossing, j+count*(~crossing)]
    graph = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(2*count, 2*count))
    _, component = connected_components(graph, directed=False)
    return bool(np.any(component[:count] == component[count:]))


def long_gate(points):
    return bool(np.all(np.hypot(*points.T) > D) and winds(points))


def ordered_panels(site, ok):
    start = np.arange(len(ok))
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(
        ("stream-temp-20261215-"+site).encode()).digest()[:8], "big"))
    for attempt in range(1000):
        phases = rng.integers(4, size=30)
        starts = start[ok & (start//30 % 4 == phases[start % 30])]
        if len(starts) >= 80:
            yield attempt, rng.permutation(starts)


def dense(x, dates):
    pairs = np.column_stack((x[90:], x[:-90]))
    ok = np.isfinite(pairs).all(axis=1)
    months = dates[:-90][ok].astype("datetime64[M]").astype(int) % 12
    pairs = pairs[ok]
    exterior = np.hypot(*pairs.T) > D
    winding = winds(pairs[exterior])
    return dict(label=bool(exterior.all() and winding), pairs=len(pairs),
                entries=int((~exterior).sum()), exterior_winding=winding,
                month_counts=np.bincount(months, minlength=12).tolist())


def analyse(record, allocation=False):
    result = {k: record[k] for k in ("site", "huc", "series")}
    if not record["values"]:
        return dict(result, status="no approved series")
    x = np.asarray(record["values"], dtype=float)
    coverage = {str(y): np.isfinite(x[YEAR == y]).mean() for y in (2017, 2018, 2019, 2020, 2022, 2023)}
    result["coverage"] = coverage
    if min(coverage.values()) < .8:
        return dict(result, status="annual coverage below 80%")
    lo, hi = np.nanquantile(x[YEAR <= 2018], [.05, .95])
    if hi <= lo:
        return dict(result, status="constant baseline scale")
    x = (2*x-hi-lo)/(hi-lo)
    ref = dense(x[YEAR >= 2022], DATES[YEAR >= 2022])
    if min(ref["month_counts"]) < 10:
        return dict(result, status="reference month coverage")
    period = (YEAR == 2019) | (YEAR == 2020)
    result["sample_period_dense"] = dense(x[period], DATES[period])
    result.update(reference=ref, scaling=[lo, hi])
    x = x[period]
    start = np.arange(len(x)-90)
    words = x[start[:, None]+30*np.arange(4)]
    ok = np.isfinite(words).all(axis=1)
    distances = np.full(len(words), np.nan)
    distances[ok] = TEMPLATE.query(words[ok, :3])[0]
    endpoints = words[:, [3, 0]]
    counts = {budget: np.zeros((3, len(THRESHOLDS)), int) for budget in BUDGETS}
    allocation_hits = np.zeros((len(LONG_ALLOCATIONS), len(THRESHOLDS)), int)
    reps = 0
    for attempt, starts in ordered_panels(record["site"], ok):
        for budget in BUDGETS:
            ms, nl = budget//5, budget//10
            short = distances[starts[:budget//3]]
            joint_short = distances[starts[nl:nl+ms]]
            def passes(values):
                return (values[:, None] > THRESHOLDS).sum(axis=0) <= len(values)//10
            counts[budget][0] += passes(short)
            counts[budget][1] += long_gate(endpoints[starts[:budget//4]])
            counts[budget][2] += (long_gate(endpoints[starts[:nl]]) & passes(joint_short))
        if allocation:
            for i, nl in enumerate(LONG_ALLOCATIONS):
                ms = (240-4*nl)//3
                if long_gate(endpoints[starts[:nl]]):
                    allocation_hits[i] += passes(distances[starts[nl:nl+ms]])
        reps += 1
        if reps == REPS:
            break
    if reps < REPS:
        return dict(result, status="insufficient disjoint panels", reps=reps)
    if allocation:
        result["allocation_hits"] = allocation_hits.tolist()
        assert np.array_equal(allocation_hits[LONG_ALLOCATIONS.index(24)], counts[240][2])
    return dict(result, status="included", reps=reps, attempts=attempt+1,
                counts={str(k): v.tolist() for k, v in counts.items()})


if __name__ == "__main__":
    import gzip
    with gzip.open(sys.argv[1], "rt", encoding="utf-8") as f:
        rows = json.load(f)
    print(json.dumps([analyse(r, "--allocation" in sys.argv[2:]) for r in rows]))
