"""Independent pilot checks for S12, plus a separate S13 date inventory."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import sys

import numpy as np
from scipy.stats import beta, binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
from lag_projection import WordProjection, binomial_limits, block_law, long_projection

SEED = 231649
BUDGET, SHORT_COST = 768, 3
LONG_COSTS = (3, 4, 12, 24, 48)
PILOT, FITS, FORECASTS, EVALUATIONS, SCREENS = 256, 64, 24, 2000, 10000
ALPHA = .05
MODEL = WordProjection(2, 3)
EVENT = np.array([w[0]*w[3] for w in MODEL.blocks])
GROUPS = np.array([[u, 4+u, 2*u, 2*u+1] for u in range(4)])


@lru_cache(None)
def limits(n, words):
    return binomial_limits(n, ALPHA/words)


def screen_floor(counts):
    n = int(counts[0].sum())
    k = np.arange(1, n+1)
    lower = np.r_[0., beta.ppf(ALPHA/8, k, n-k+1)]
    return lower[counts][:, GROUPS].min(axis=2).sum(axis=1)


def stationary_fit(counts, pseudo):
    # Smooth each of the two outgoing transitions per triple, then use the
    # invariant triple distribution of this fitted order-three Markov chain.
    transitions = counts.reshape(8, 2) + pseudo
    transitions /= transitions.sum(axis=1, keepdims=True)
    matrix = np.zeros((8, 8))
    for u in range(8):
        matrix[u, (2*u)%8:(2*u)%8+2] = transitions[u]
    system = matrix.T - np.eye(8)
    system[-1] = 1
    pi = np.linalg.solve(system, np.r_[np.zeros(7), 1])
    q = (pi[:, None]*transitions).ravel()
    assert np.all(q > 0)
    np.testing.assert_allclose(MODEL.equalities @ q, MODEL.rhs, atol=1e-12)
    return q


def project(counts, short):
    n = int(counts[0].sum())
    lo, hi = limits(n, counts.shape[1])
    rows = []
    for c in counts:
        if short:
            ab, empty = MODEL.interval(EVENT, lo[c], hi[c])
        else:
            ab, empty = long_projection(MODEL, EVENT, lo[c], hi[c])
        rows.append((ab[1]-ab[0], empty))
    return np.array(rows)


def summarise(rows):
    a = np.asarray(rows)
    return dict(mean=a.mean(axis=0).tolist(),
                se=(a.std(axis=0, ddof=1)/np.sqrt(len(a))).tolist())


def method_samples(law, reps, costs, rng):
    m = BUDGET//SHORT_COST
    triples = rng.multinomial(m, law.reshape(8, 2).sum(axis=1), size=reps)
    short = project(triples, True)
    rows = {}
    for c in costs:
        n = BUDGET//c
        counts = rng.multinomial(n, law, size=reps)
        long = project(counts, False)
        lo, hi = limits(n, 1)
        direct = (hi-lo)[counts @ EVENT]
        rows[c] = np.column_stack([short[:,0], long[:,0], direct, short[:,1], long[:,1]])
    return rows


def experiment(spec):
    ident, noise = spec
    seeds = np.random.SeedSequence([SEED, ident]).spawn(5)
    srng, prng, frng, erng, arng = map(np.random.default_rng, seeds)
    q = block_law(MODEL, noise)
    mu = q.reshape(8, 2).sum(axis=1)
    flo = float(mu[GROUPS].min(axis=1).sum())
    bounds, empty = MODEL.interval(EVENT, mu, mu)
    assert not empty and np.isclose(bounds[1]-bounds[0], flo)
    screens = {}
    for p in (256, 1024, 8192):
        lower = screen_floor(srng.multinomial(p, mu, size=SCREENS))
        stats = dict(mean=float(lower.mean()), quantiles=np.quantile(lower, [.05,.5,.95]).tolist(),
                     above_true=int(np.sum(lower > flo+1e-12)), exclusions={})
        for c in LONG_COSTS:
            lo, hi = limits(BUDGET//c, 1)
            stats["exclusions"][c] = int(np.sum(.95*lower > np.max(hi-lo)))
        screens[p] = stats
    pilots = prng.multinomial(PILOT, q, size=FITS)
    truth = method_samples(q, EVALUATIONS, LONG_COSTS, erng)
    preds = {c: [] for c in LONG_COSTS}
    sensitive = []
    for counts in pilots:
        by_cost = method_samples(stationary_fit(counts, .5), FORECASTS, LONG_COSTS, frng)
        for c, result in by_cost.items():
            preds[c].append(result.mean(axis=0))
        if noise == 0:
            row = method_samples(stationary_fit(counts, .05), FORECASTS, [4], arng)[4]
            sensitive.append(row.mean(axis=0))
    summaries = {}
    for c in LONG_COSTS:
        n = BUDGET//c
        lo, hi = limits(n, 1)
        pred = np.asarray(preds[c])
        actual = truth[c]
        exact_direct = float(binom.pmf(np.arange(n+1), n, q @ EVENT) @ (hi-lo))
        assert abs(exact_direct-actual[:,2].mean()) < 5*actual[:,2].std()/np.sqrt(len(actual))
        # Average over independently fitted pilots. Each cluster mean includes its inner simulation.
        summaries[c] = dict(n=n, m=BUDGET//SHORT_COST, predicted=summarise(pred),
                            actual=summarise(actual), exact_direct=exact_direct,
                            pilot_short_beats_both=int(np.sum(pred[:,0] < pred[:,1:3].min(axis=1))),
                            forecast_short_minus_direct=summarise(pred[:,0]-pred[:,2]),
                            actual_short_minus_direct=summarise(actual[:,0]-actual[:,2]),
                            threshold=float(np.max(hi-lo)/.95))
    output = dict(noise=noise, W=flo, screens=screens, widths=summaries)
    if sensitive:
        output["baseline_smaller_pseudocount"] = summarise(sensitive)
    return output


def inventory():
    from flagellar_winding import split_cells
    reference = json.loads((HERE.parent/"flagellar_exceedance_dates/results.json").read_text())
    with np.load(ROOT/"results/flagellar_winding/distal_angles.npz") as a:
        _, held = split_cells(a)
        dates = {key.split("/")[2]: key.split("/")[1] for key in a if key.startswith("CC/")}
    day_counts = {}
    for cell, (short, long) in held.items():
        day = dates[cell]
        row = day_counts.setdefault(day, [0,0,0,0])
        row[0] += 1
        if len(short) and len(long):
            row[1] += 1
            row[2] += len(short)
            row[3] += len(long)
    assert set(day_counts) == set(reference["inventory"])
    for day, row in day_counts.items():
        ref = reference["inventory"][day]
        assert row == [ref[k] for k in ("all_cells","paired_cells","shorts","longs")]
    available = sum(row[1] > 0 for row in day_counts.values())
    designs = []
    for m,n in [(4,0),(0,3),(4,3),(0,6),(8,0)]:
        designs.append(dict(short=m, long=n, readings=3*m+4*n, dates=m+n,
                            feasible=m+n<=available))
    return dict(days=day_counts, eligible_dates=available, designs=designs)


if __name__ == "__main__":
    specs = [(0,0.),(1,.1),(2,.5)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        settings = list(pool.map(experiment, specs))
    out = dict(seed=SEED, budget=BUDGET, short_cost=SHORT_COST, long_costs=LONG_COSTS,
               screen_pilots=SCREENS, pilot_words=PILOT, forecasts_per_pilot=FORECASTS,
               prediction_pilots=FITS, evaluation_reps=EVALUATIONS,
               widths_columns=["short","long","direct","short_fallback","long_fallback"],
               settings=settings, s13=inventory())
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n", encoding="utf8")
