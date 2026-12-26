"""Paired validation of the pilot-selected test on new independent draws."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

from study1_local_cover_trial import code_hashes, draw as draw_study1
from study2_common_ccs import (
    D, FIX, FROZEN, GRID, RULE, TAU, XS, binomial_rule, cover_scores,
    draw as draw_study2, geometry, reject,
)
import numpy as np
from scipy.stats import binom, binomtest
from study1_disk_allocation import paired_interval

OUT = Path(__file__).resolve().parents[1] / "results/pilot_switch_studies"
R, N, M = (FIX[k] for k in ("r", "n", "m"))
C, GAMMA = FIX["cutoff"], FIX["gamma"]
K, THETA_PLAN, SEED, REPS, BLOCK = 4, TAU / 2, 620126741, 10000, 100
LAWS = ("base", "fast", "markov", "entry_null", "shift_boundary", "markov_null",
        "quadrant", "translated")
CASES = [("study1", law) for law in LAWS] + [
    (kind, k) for kind, grid in (("power", GRID), ("boundary", GRID), ("rank", XS))
    for k in grid
]
FOLDS = np.array_split(np.arange(R), K)
TRAIN = [np.setdiff1d(np.arange(R), hold) for hold in FOLDS]
METHODS = ("binomial", "cover", "switch")


@lru_cache(None)
def lookup(n=N, m=M, cutoff=C, gamma=GAMMA):
    """Exact projected entry power for each possible pair of pilot counts."""
    bc, bg = binomial_rule(int(n))
    baseline = binom.cdf(bc-1, n, THETA_PLAN) + bg * binom.pmf(bc, n, THETA_PLAN)
    powers = np.full((R+1, R+1), np.nan)
    i, j = np.triu_indices(R+1)
    ones, twos = i, j-i
    p1, p2 = ones/R, twos/R
    p0 = (R-ones-twos)/R
    # Terms above the critical score cannot contribute to rejection.
    masses = np.zeros((len(i), cutoff+1))
    masses[:, 0] = 1
    for _ in range(m):
        after = masses*p0[:, None]
        after[:, 1:] += masses[:, :-1]*p1[:, None]
        after[:, 2:] += masses[:, :-2]*p2[:, None]
        masses = after
    projected = np.zeros(len(i))
    for h in range(cutoff//3+1):
        residual = cutoff-3*h
        projected += binom.pmf(h, n, THETA_PLAN) * (
            masses[:, :residual].sum(axis=1) + gamma*masses[:, residual])
    powers[ones, twos] = projected
    return powers, float(baseline)


def oof_counts(pilot):
    oof = np.empty(R, dtype=np.int8)
    for train, hold in zip(TRAIN, FOLDS):
        oof[hold] = cover_scores(pilot[train], pilot[hold], D, [RULE])[RULE]
    return np.sum(oof == 1), np.sum(oof == 2)


def select(pilot):
    powers, baseline = lookup()
    return bool(powers[oof_counts(pilot)] > baseline)


def block_run(task):
    case, block = task
    kind, level = CASES[case]
    def draw(rng, count, length):
        if kind == "study1":
            return draw_study1(rng, level, count, length)
        return draw_study2(rng, count, length, kind, level)

    pilot_rng, long_rng, short_rng, coin_rng = map(np.random.default_rng,
        np.random.SeedSequence([SEED, case, block]).spawn(4))
    # Frequency table indexed by enabled, winding, binomial decision, cover decision.
    counts = np.zeros((2, 2, 2, 2), dtype=int)
    bc, bg = binomial_rule(N)
    for _ in range(BLOCK):
        pilot = draw(pilot_rng, R, 3)
        enabled = select(pilot)
        _, h, winding = geometry(draw(long_rng, N, 4))
        y = cover_scores(pilot, draw(short_rng, M, 3), D, [RULE])[RULE]
        u = coin_rng.random()
        exact = winding and reject(h, bc, bg, u)
        cover = winding and reject(3*h+y.sum(), C, GAMMA, u)
        counts[int(enabled), int(winding), int(exact), int(cover)] += 1
    return case, counts


def summarise(counts):
    enabled, witness, exact, cover = np.indices(counts.shape)
    switch = np.where(enabled, cover, exact)
    assert counts.sum() == REPS and not counts[(witness == 0) & ((cover+exact) > 0)].any()
    decisions = dict(zip(METHODS, (exact, cover, switch)))
    row = {"joint_counts": counts.tolist()}
    for name, mask in dict(decisions, enabled=enabled, witness=witness).items():
        hits = int(counts[mask == 1].sum())
        row[name] = dict(count=hits, ci=list(binomtest(hits, REPS).proportion_ci()))
    for first, second in (("switch","binomial"), ("switch","cover"), ("cover","binomial")):
        diff = decisions[first] - decisions[second]
        wins, losses = (int(counts[diff == sign].sum()) for sign in (1, -1))
        assert wins-losses == row[first]["count"]-row[second]["count"]
        row[first+"-"+second] = dict(wins=wins, losses=losses, ci=paired_interval(wins,losses,REPS))
    return row


def main():
    assert (R, N, M) == (64, 207, 60) and code_hashes() == FROZEN["code_sha256"]
    assert np.array_equal(np.sort(np.concatenate(FOLDS)), np.arange(R))
    powers, baseline = lookup()
    accepted = np.argwhere(powers > baseline).tolist()
    plan = dict(reps=REPS, block=BLOCK, seed=SEED, folds=K, planning_entry=THETA_PLAN,
                fixed=FIX, frozen_rule=RULE, learner_hashes=code_hashes(), cases=CASES,
                projected_binomial=baseline, enable_oof_counts=accepted)
    OUT.mkdir(exist_ok=True)
    (OUT/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    batches = [np.zeros((2,2,2,2), dtype=int) for _ in CASES]
    tasks = [(case, block) for block in range(REPS//BLOCK) for case in range(len(CASES))]
    with ProcessPoolExecutor(max_workers=12) as pool:
        for j, (case, counts) in enumerate(pool.map(block_run, tasks), 1):
            batches[case] += counts
            if j % 290 == 0:
                print(f"{j*BLOCK:,} / {len(tasks)*BLOCK:,}", flush=True)
    rows = [dict(kind=kind, level=level, **summarise(counts))
            for (kind,level),counts in zip(CASES,batches)]
    (OUT/"results.json").write_text(json.dumps(rows,indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
