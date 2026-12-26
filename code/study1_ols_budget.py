"""Study 1 with independent OLS planning triples and the Section 3 count envelope."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom, binomtest

from conditional_pairing_budget import CAPS, INNER, INTERVALS, JITTER, trajectory
from learned_pairing_freeze import fit, score
from primary_entry_budget import ALPHA, COVER, D, LOW, OMEGA, TARGET, TAU, winding
from soft_pairing_budget import MAX_SCORE, calibrate, powers, short_cdfs


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "study1_ols_budget.json"
PILOT = 32
PILOT_COST = 3 * PILOT
SEED = 601231907
FAST_SHARE = 0.03
FAST_DRAWS = 262144
REPS = 20000


def verify_base_support(coeff):
    """Enclose the full base phase/jitter support for this fitted selector."""
    cells = 4096
    phase = (np.arange(cells) + 0.5) * 2 * np.pi / cells
    x = np.cos(phase[:, None] + OMEGA * np.arange(4))
    error = np.pi / cells + JITTER + 1e-12
    left, right = abs(coeff[:, :1] + coeff[:, 1:] @ x[:, 1:3].T)
    dl, dr = abs(coeff[:, 1:]).sum(axis=1) * error + 1e-12
    always_left = (left - dl > right + dr) | ((left + dl < D) & (right + dr < D))
    always_right = (right - dr > D) & (right - dr > left + dl)
    # An endpoint inside the band must never be the selected endpoint.
    assert np.all((abs(x[:, 0]) - error > D) | always_right)
    assert np.all((abs(x[:, 3]) - error > D) | always_left)
    assert np.all(abs(coeff[:, 0]) + abs(coeff[:, 1:]).sum(axis=1) * INNER < D)


def budget_rows():
    available = max(CAPS) - PILOT_COST
    n, m = np.array([(n, m) for n in range(1, available // 4 + 1)
                     for m in range((available - 4 * n) // 3 + 1)]).T.copy()
    cost = PILOT_COST + 4 * n + 3 * m
    edges = np.linspace(0, TAU / 2, INTERVALS + 1)
    cdf = short_cdfs(m.max(), TAU - edges[1:], edges[:-1])
    long_mass = binom.pmf(np.arange(MAX_SCORE // 3 + 1), np.arange(n.max() + 1)[:, None], TAU)
    cuts, gamma, size = calibrate(n, m, cdf, long_mass, weight=3)
    assert np.all(cuts >= 0) and np.all(size <= ALPHA)
    menu = (n, m, cuts, gamma)
    base = powers(menu, LOW, 0., LOW)
    # The pilot-free binomial comparator uses the same winding witness.
    counts = np.arange(1, max(CAPS) // 4 + 1)
    k = binom.ppf(ALPHA, counts, TAU).astype(int)
    coin = (ALPHA - binom.cdf(k - 1, counts, TAU)) / binom.pmf(k, counts, TAU)
    h = np.arange(k.max() + 1)
    long_power = (binom.pmf(h, counts[:, None], LOW) * COVER[np.maximum(counts[:, None] - h, 0)]
                  * ((h < k[:, None]) + (h == k[:, None]) * coin[:, None])).sum(axis=1)

    rows = []
    for exact in (False, True):
        for budget in CAPS:
            ids = np.flatnonzero(cost == budget if exact else cost <= budget)
            meets = ids[base[ids] >= TARGET]
            i = meets[0] if len(meets) else ids[base[ids].argmax()]
            target = (4 * counts == budget if exact else 4 * counts <= budget) & (long_power >= TARGET)
            j = np.flatnonzero(target)[0]
            rows.append(dict(budget=budget, exact_spend=exact, meets_target=bool(len(meets)),
                             n=int(n[i]), m=int(m[i]), readings=int(cost[i]), cutoff=int(cuts[i]),
                             gamma=float(gamma[i]), envelope=float(size[i]), base=float(base[i]),
                             binomial_n=int(counts[j]), binomial_power=float(long_power[j])))
    return rows


def evaluate_rows(rows, fits, rng):
    menu = tuple(np.array([row[key] for row in rows]) for key in ("n", "m", "cutoff", "gamma"))
    boundary = powers(menu, TAU, 0., TAU)
    fast, _ = trajectory(rng, FAST_DRAWS, 3, theta=0., loop=True, fast_share=1.)
    fast_counts, perturbed = [], []
    for coeff in fits:
        verify_base_support(coeff)
        y = score(fast, coeff)
        counts = np.array([np.count_nonzero(y), np.count_nonzero(y == 2)])
        fast_counts.append(counts.tolist())
        positive, double = (1 - LOW) * FAST_SHARE * counts / FAST_DRAWS
        perturbed.append(powers(menu, LOW + positive, double, LOW))
    for i, row in enumerate(rows):
        rates = np.asarray(perturbed)[:, i]
        row.update(boundary=float(boundary[i]), geometric_null=0.,
                   perturbed_median=float(np.median(rates)), perturbed_min=float(rates.min()),
                   perturbed_max=float(rates.max()))
    return fast_counts


def trajectory_replay(row, theta, loop, fast_share, rng):
    """Unconditional check: fit a fresh base pilot on every replicate."""
    n, m, k, gamma = (row[key] for key in ("n", "m", "cutoff", "gamma"))
    rejected = 0
    for start in range(0, REPS, 100):
        count = min(100, REPS - start)
        pilots, _ = trajectory(rng, count * PILOT, 3, LOW, True)
        long, _ = trajectory(rng, count * n, 4, theta, loop, fast_share)
        short, _ = trajectory(rng, count * m, 3, theta, loop, fast_share)
        scores = [score(y, fit(x)).sum() for x, y in
                  zip(pilots.reshape(count, PILOT, 3), short.reshape(count, m, 3))]
        entries = (np.hypot(long[:, 0], long[:, 3]) <= D).reshape(count, n)
        angles = np.arctan2(long[:, 0], long[:, 3]).reshape(count, n)
        stat = 3 * entries.sum(axis=1) + scores
        rejected += np.count_nonzero(winding(angles, entries) &
                                     ((stat < k) | ((stat == k) & (rng.random(count) < gamma))))
    interval = binomtest(rejected, REPS).proportion_ci()
    return dict(rejected=int(rejected), reps=REPS, rate=float(rejected / REPS), ci95=list(interval))


def main():
    pilot_seed, validation_seed, *replays = np.random.SeedSequence(SEED).spawn(6)
    fits = [fit(trajectory(np.random.default_rng(s), PILOT, 3, LOW, True)[0])
            for s in pilot_seed.spawn(128)]
    for coeff in fits[:64]:
        verify_base_support(coeff)
    rows = budget_rows()
    fast_counts = evaluate_rows(rows, fits[64:], np.random.default_rng(validation_seed))
    design = next(row for row in rows if row["budget"] == 1200 and not row["exact_spend"])
    laws = [("base", LOW, True, 0.), ("perturbed", LOW, True, FAST_SHARE),
            ("boundary", TAU, True, 0.), ("geometric_null", LOW, False, 0.)]
    checks = {name: trajectory_replay(design, theta, loop, frac, np.random.default_rng(s))
              for (name, theta, loop, frac), s in zip(laws, replays)}
    result = dict(seed=SEED, pilot_triples=PILOT, development_fits=64, heldout_fits=64,
                  null_intervals=INTERVALS, fast_share=FAST_SHARE, fast_draws=FAST_DRAWS,
                  fast_counts_positive_double=fast_counts, rows=rows,
                  replay_design=[design["n"], design["m"]], fresh_pilot_checks=checks)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
