"""Finite-word projections and the equal-budget comparison in Supplementary Section S8."""
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta


def binomial_limits(n, alpha):
    """Two-sided Clopper--Pearson limits, indexed by the success count."""
    k = np.arange(n + 1)
    lo, hi = np.zeros(n + 1), np.ones(n + 1)
    lo[1:] = beta.ppf(alpha / 2, k[1:], n - k[1:] + 1)
    hi[:-1] = beta.isf(alpha / 2, k[:-1] + 1, n - k[:-1])
    return lo, hi


class WordProjection:
    """Full-support finite alphabet encoded by 0,...,K-1. Counts in lexicographic order."""
    def __init__(self, alphabet_size, lag):
        self.words = list(product(range(alphabet_size), repeat=lag))
        self.blocks = list(product(range(alphabet_size), repeat=lag + 1))
        n = len(self.words)
        prefix = np.eye(n)[np.arange(len(self.blocks)) // alphabet_size].T
        suffix = np.eye(n)[np.arange(len(self.blocks)) % n].T
        self.inequalities = np.vstack([prefix, -prefix])
        self.equalities = np.vstack([prefix - suffix, np.ones(len(self.blocks))])
        self.rhs = np.r_[np.zeros(n), 1.]

    def interval(self, cost, lower, upper):
        """Return the projected interval and whether the full-range fallback was used."""
        options = dict(A_ub=self.inequalities, b_ub=np.r_[upper, -lower],
                       A_eq=self.equalities, b_eq=self.rhs, method="highs")
        cost = np.asarray(cost, dtype=float)
        low = linprog(cost, **options)
        if low.status == 2:
            return (float(cost.min()), float(cost.max())), True
        high = linprog(-cost, **options)
        if not low.success or not high.success:
            raise RuntimeError(f"Projection solver failed: {low.message}, {high.message}")
        return (float(low.fun), float(-high.fun)), False


def short_intervals(model, counts, limits):
    lower, upper = (limit[counts] for limit in limits)
    event = [w[0]*w[-1] for w in model.blocks]
    joint, fallback = model.interval(event, lower, upper)
    marginal, _ = model.interval([w[0] for w in model.blocks], lower, upper)
    frechet = (max(0., 2*marginal[0]-1), marginal[1])
    assert frechet[0] <= joint[0]+1e-8 and joint[1] <= frechet[1]+1e-8
    return joint, frechet, fallback


def summary(intervals, identified):
    low, high = np.asarray(intervals).T
    widths = high-low
    def covered(a, b):
        return int(np.count_nonzero((low <= a+1e-9) & (high >= b-1e-9)))
    return dict(point_hits=covered(.25, .25),
                set_hits=covered(*identified) if identified is not None else None,
                width=float(widths.mean()), width_se=float(widths.std(ddof=1)/np.sqrt(len(low))))


def block_law(model, noise):
    """Stationary random-phase 0011 cycle passed through independent bit flips."""
    base = np.array([0, 0, 1, 1])
    phases = np.array([np.roll(base, i) for i in range(4)])
    mismatches = (np.array(model.blocks)[:, None, :] != phases).sum(axis=2)
    return np.mean(noise**mismatches * (1-noise)**(4-mismatches), axis=1)


def draw_long_counts(rng, hits, n, law, event):
    # Conditioning on the saved endpoint count preserves the S12 binomial arm exactly.
    # Independent conditional multinomials in the two categories give the full word counts.
    counts = np.zeros((len(hits), len(law)), dtype=int)
    for group, total in [(event, hits), (~event, n-hits)]:
        probabilities = law[group] / law[group].sum()
        counts[:, group] = rng.multinomial(total, probabilities)
    assert np.all(counts.sum(axis=1) == n) and np.array_equal(counts[:, event].sum(axis=1), hits)
    return counts


def long_projection(model, cost, lower, upper):
    # Each coordinate is one four-word frequency among n independent trajectories.
    # Prefix and suffix enter only through the stationary flow equalities.
    options = dict(A_eq=model.equalities, b_eq=model.rhs, bounds=list(zip(lower, upper)),
                   method="highs")
    low = linprog(cost, **options)
    if low.status == 2:
        return (0., 1.), True
    high = linprog(-cost, **options)
    if not low.success or not high.success:
        raise RuntimeError((low.message, high.message))
    return (float(low.fun), float(-high.fun)), False


def experiment():
    model = WordProjection(2, 3)
    m, n, alpha, reps, seed = 256, 192, .05, 2000, 46021
    assert 3*m == 4*n
    word_limits = binomial_limits(m, alpha/len(model.words))
    long_limits = binomial_limits(n, alpha)
    cycle = np.array([w in {(0,0,1), (0,1,1), (1,1,0), (1,0,0)} for w in model.words])/4
    example = short_intervals(model, (m*cycle).astype(int), word_limits)
    rng = np.random.default_rng(seed)
    # Use common endpoint counts, then sample the matching independent whole words.
    hits = rng.binomial(n, .25, size=reps)
    all_long = summary(np.column_stack([a[hits] for a in long_limits]), None)
    full_limits = binomial_limits(n, alpha/len(model.blocks))
    event = np.array([word[0]*word[-1] for word in model.blocks], dtype=bool)
    cost = event.astype(float)
    extra_seed = 96044
    streams = np.random.SeedSequence(extra_seed).spawn(4)
    results = {}
    for i, (name, noise) in enumerate([("strong", 0.), ("weak", .5), ("moderate", .1)]):
        law = block_law(model, noise)
        mu = law.reshape(8, 2).sum(axis=1)
        np.testing.assert_allclose(mu, law.reshape(2, 8).sum(axis=0))
        np.testing.assert_allclose(cost @ law, .25)
        identified, empty = model.interval(cost, mu, mu)
        assert not empty
        short_rng = np.random.default_rng(streams[3]) if name == "moderate" else rng
        short_counts = short_rng.multinomial(m, mu, size=reps)
        long_counts = draw_long_counts(np.random.default_rng(streams[i]), hits, n, law, event)
        short_intervals_drawn, long_intervals_drawn = [], []
        short_empty = long_empty = 0
        for short, long in zip(short_counts, long_counts, strict=True):
            a, empty_s = model.interval(cost, word_limits[0][short], word_limits[1][short])
            b, empty_l = long_projection(model, cost, full_limits[0][long], full_limits[1][long])
            short_intervals_drawn.append(a)
            long_intervals_drawn.append(b)
            short_empty += int(empty_s)
            long_empty += int(empty_l)
        results[name] = dict(flip=noise, identified=identified,
                             projection=summary(short_intervals_drawn, identified),
                             long_projection=summary(long_intervals_drawn, None),
                             all_long=all_long, fallbacks=short_empty, long_fallbacks=long_empty)
    return dict(m=m, n=n, budget=3*m, alpha=alpha, reps=reps, seed=seed, extra_seed=extra_seed,
                example=dict(projection=example[0], marginal=example[1]), designs=results)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1]/"results/lag_projection.json"
    out.parent.mkdir(exist_ok=True)
    result = experiment()
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(out)
