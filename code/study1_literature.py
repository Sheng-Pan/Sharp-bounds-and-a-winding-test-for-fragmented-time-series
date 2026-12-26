"""Fasy subsampling and a Delaigle--Hall-type completion for Study 1."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import gudhi
import numpy as np
from numba import njit
from scipy.spatial.distance import cdist
from scipy.stats import binom, binomtest

from conditional_pairing_budget import trajectory
from hummingbird_winding import first_witness
from learned_pairing_freeze import fit, score
from primary_entry_budget import ALPHA, B, D, LOW, TAU, long_boundary_coin


ROOT = Path(__file__).resolve().parents[1]
LAWS = ("base", "fast", "entry_null", "quadrant", "translated", "markov", "markov_null")
SEED, REPS, SUBSAMPLES = 601234501, 1000, 199
WIDTH = 1 / 12
STATES = np.r_[np.arange(-12, 0), np.arange(1, 13)] * WIDTH
ORDER = np.argsort(np.argsort(np.cos(2 * np.pi * (np.arange(24) + .23) / 24)))


def sample(rng, law, size, length):
    theta = TAU if law in ("entry_null", "markov_null") else LOW
    if law.startswith("markov"):
        phase = rng.integers(24, size=(size, 1))
        x = STATES[ORDER[(phase + 2 * np.arange(length)) % 24]]
        x += rng.uniform(-WIDTH/4, WIDTH/4, x.shape)
        inner = rng.random(size) < theta
        x[inner] = rng.uniform(-WIDTH/4, WIDTH/4, (inner.sum(), length))
        return x
    x, inner = trajectory(rng, size, length, theta, law != "quadrant", .03 if law == "fast" else 0.)
    if law == "translated":
        x[~inner] += 2.
    return x


@lru_cache(None)
def binomial_rule(n):
    c = int(binom.ppf(ALPHA, n, TAU))
    return c, long_boundary_coin(n, c)


def reject(count, c, gamma, u):
    return count < c or (count == c and u < gamma)


def geometry(long):
    points = long[:, [3, 0]]
    hit = (points ** 2).sum(axis=1) <= D ** 2
    exterior = np.ascontiguousarray(points[~hit])
    n = len(exterior)
    winds = n >= 3 and first_witness(exterior, np.arange(n).reshape(1, -1), B)[0] <= n
    return exterior, hit.sum(), bool(winds)


@njit
def hausdorff_distances(dist, nearest, subs):
    n = len(dist)
    out = np.zeros(len(subs))
    selected = np.zeros(n, np.int32)
    for rep, ids in enumerate(subs):
        selected[ids] = rep + 1
        for i in range(n):
            if selected[i] == rep + 1:
                continue
            for j in nearest[i]:
                if selected[j] == rep + 1:
                    out[rep] = max(out[rep], dist[i, j])
                    break
    return out


def fasy(exterior, winds, rng):
    n = len(exterior)
    if n < 4:
        return [(False, False)] * 3, False
    tree = gudhi.AlphaComplex(points=exterior).create_simplex_tree()
    tree.compute_persistence(homology_coeff_field=2)
    bars = np.sqrt(np.maximum(tree.persistence_intervals_in_dimension(1), 0))
    if not len(bars):
        return [(False, False)] * 3, False
    # Independent uniform subsets, without replacement within each row.
    ranks = rng.random((SUBSAMPLES, n))
    dist = cdist(exterior, exterior)
    nearest = np.argsort(dist, axis=1)
    alive = (bars[:, 0] <= B) & (B < bars[:, 1])
    # With a unique class at B and an odd-winding cycle, that class surrounds z.
    unique = np.count_nonzero(alive) == 1
    decisions = []
    for exponent in (.85, .80, .90):
        k = min(n - 1, int(n ** exponent))
        subs = np.argpartition(ranks, k-1, axis=1)[:, :k].copy()
        hd = hausdorff_distances(dist, nearest, subs)
        radius = 2 * np.quantile(hd, .95, method="higher")
        significant = bars[:, 1] - bars[:, 0] > 2 * radius
        decisions.append((bool(significant.any()), bool(winds and unique and (alive & significant).any())))
    return decisions, bool(winds and not unique)


@njit
def complete_count(query, before, after, weights, uniforms):
    imputed = 0
    groups = np.floor(before / WIDTH + .5).astype(np.int64)
    for j in range(len(query)):
        x, _, z = query[j]
        if abs(x) > D:
            continue
        g = int(np.floor(z / WIDTH + .5))
        gap = np.min(np.abs(groups - g))
        total = 0.
        inside = 0.
        for i in range(len(before)):
            if abs(groups[i] - g) == gap:
                total += weights[i]
                if x*x + after[i]*after[i] <= D*D:
                    inside += weights[i]
        imputed += uniforms[j]*total < inside
    return imputed


def markov_count(long, short, pilot, hits, rng):
    value = int(hits)
    for fold in (0, 1):
        # Hold out entire episodes. Donor transition weights share one draw per episode.
        donors = (pilot, long[1-fold::2], short[1-fold::2])
        source = np.concatenate([x[:, :-1].ravel() for x in donors])
        dest = np.concatenate([x[:, 1:].ravel() for x in donors])
        weights = np.concatenate([np.repeat(rng.exponential(size=len(x)), x.shape[1]-1) for x in donors])
        queries = short[fold::2]
        value += complete_count(queries, source, dest, weights, rng.random(len(queries)))
    return value


def experiment(task):
    law, block, count = task
    rows = {}
    designs = json.loads((ROOT/"results/study1_ols_budget.json").read_text())["rows"]
    designs = [r for r in designs if r["budget"] == 1200]
    for j in range(count):
        seed = np.random.SeedSequence([SEED, LAWS.index(law), block, j])
        rd, rp, rf1, rf2, rm1, rm2, rc = map(np.random.default_rng, seed.spawn(7))
        long = sample(rd, law, 300, 4)
        # Same available short records for completion and pairing. Keep historical
        # clean base pilot for OLS in original four regimes; Markov gets the same
        # independent reference-law pilot (including under its boundary null).
        pilot_law = "markov" if law.startswith("markov") else ("translated" if law == "translated" else "base")
        pilot = sample(rp, pilot_law, 32, 3)
        short = sample(rd, law, 157, 3)
        u = rc.random()
        for r, rf, rm in zip(designs, (rf1, rf2), (rm1, rm2)):
            exact = r["exact_spend"]
            n, m = r["n"], r["m"]
            sublong = long[:n]
            cloud, hits, w = geometry(sublong)
            ols = reject(3*hits + score(short[:m], fit(pilot)).sum(), r["cutoff"], r["gamma"], u)
            completed = markov_count(sublong, short[:m], pilot, hits, rm)
            mk = reject(completed, *binomial_rule(n+m), u)
            if exact:
                cloud, hits, wlong = geometry(long)
            else:
                wlong = w
            decisions, ambiguous = fasy(cloud, wlong, rf)
            pd, loc = decisions[0]
            binary = reject(hits, *binomial_rule(300 if exact else n), u)
            values = dict(w_pair=w, ols=w and ols, markov=w and mk, w_long=wlong,
                          binomial=wlong and binary, ph=pd, localized=loc, full=loc and binary,
                          ambiguous=ambiguous)
            for suffix, (sig, located) in zip(("80", "90"), decisions[1:]):
                values["ph"+suffix] = sig
                values["full"+suffix] = located and binary
            values["imputed_entries"] = completed - (np.hypot(sublong[:,0], sublong[:,3]) <= D).sum()
            key = "exact" if exact else "fixed_n"
            if key not in rows:
                rows[key] = {name: 0 for name in values}
            for name, value in values.items():
                rows[key][name] += int(value)
    return law, rows


def main():
    result = {law: {} for law in LAWS}
    tasks = [(law, i, min(50, REPS-i*50)) for law in LAWS for i in range((REPS+49)//50)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for law, rows in pool.map(experiment, tasks):
            for key, vals in rows.items():
                dest = result[law].setdefault(key, {})
                for name, val in vals.items():
                    dest[name] = dest.get(name, 0)+val
    for rows in result.values():
        for counts in rows.values():
            assert counts["full"] <= counts["localized"] <= counts["ph"]
    intervals = {law: {key: {k: list(binomtest(v, REPS).proportion_ci()) for k,v in vals.items()
                             if k != "imputed_entries"}
                       for key, vals in rows.items()} for law, rows in result.items()}
    data = dict(seed=SEED, reps=REPS, subsamples=SUBSAMPLES, markov_bin_width=WIDTH,
                gudhi_version=gudhi.__version__, counts=result, ci95=intervals)
    path = ROOT/"results/study1_literature.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    temp.replace(path)


if __name__ == "__main__":
    main()
