"""Exploratory paired replay of independently trained disk covers; no manuscript edits."""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist
from scipy.stats import binomtest

from learned_pairing_freeze import fit, score
from primary_entry_budget import D
from study1_literature import binomial_rule, geometry, reject, sample


ROOT = Path(__file__).resolve().parents[1]
SEED = 61040217
REPS = 4000
LAWS = ("base", "entry_null", "markov", "markov_null")
METHODS = ("ols_axis", "ols_disk", "smooth_disk")
LENGTH_FACTORS = (.25, .5, 1.)
PENALTIES = np.array([.001, .01, .1, 1.])


def fit_endpoint(x, y, linear):
    """Fit a kernel correction to the linear trend by pilot-only leave-one-out error."""
    design = np.column_stack((np.ones(len(x)), x))
    residual = y - design @ linear
    projector = np.eye(len(x)) - design @ np.linalg.pinv(design)
    diag = np.diag(projector)
    best = np.mean((residual / np.maximum(diag, 1e-12))**2)
    selected = None
    dist = cdist(x, x, metric="sqeuclidean")
    positive = pdist(x)
    if not np.any(positive > 0):
        return selected
    scale = np.median(positive[positive > 0])
    for factor in LENGTH_FACTORS:
        bandwidth = factor * scale
        vals, vec = eigh(np.exp(-dist / (2 * bandwidth**2)), check_finite=False)
        inverse = 1 / (np.maximum(vals[:, None], 0) + PENALTIES)
        shrink = PENALTIES * inverse
        projected_y = vec.T @ residual
        err = vec @ (shrink * projected_y[:, None])
        # Removing pilot i also changes the linear trend fitted before the kernel.
        # The residual vector against that deleted trend is e + H[:,i]*e_i/(1-H_ii).
        residual_diag = (vec**2) @ shrink
        trend_diag = (vec * (vec - projector @ vec)) @ shrink
        deleted_error = (err + trend_diag * (residual/np.maximum(diag, 1e-12))[:, None]) / residual_diag
        loss = np.mean(deleted_error**2, axis=0)
        index = int(loss.argmin())
        if loss[index] < best:
            best = loss[index]
            selected = (bandwidth, vec @ (inverse[:, index] * projected_y))
    return selected


def disk_roles(pred):
    """Squared left/right cutoffs; negative cutoff denotes an empty band."""
    a, b = np.abs(pred).T
    delta = a - b
    # Interior-of-disc prediction: always use the single leading band here.
    # Outside, split the squared radius to equalise the two magnitude margins.
    inner = np.hypot(a, b) <= D
    t = ((np.clip(delta, -D, D) + np.sqrt(2*D**2 - np.clip(delta, -D, D)**2))/2)**2
    left = np.clip(t, 0, D**2)
    right = D**2 - left
    only_left = inner | (delta >= D)
    only_right = ~inner & (delta <= -D)
    left[only_left], right[only_left] = D**2, -1.
    left[only_right], right[only_right] = -1., D**2
    return left, right


def disk_score(y, predictions):
    m = len(y)
    left, right = disk_roles(predictions)
    guard = 1e-14
    return ((y[:, 0]**2 <= left[:m] + guard).astype(int)
            + (y[:, 2]**2 <= right[m:] + guard))


def scores(pilot, short):
    coef = fit(pilot)
    overlaps = np.vstack([short[:, 1:], short[:, :2]])
    linear = coef[:, 0] + overlaps @ coef[:, 1:].T
    smooth = linear.copy()
    for j, (x, y) in enumerate(((pilot[:, 1:], pilot[:, 0]), (pilot[:, :2], pilot[:, 2]))):
        correction = fit_endpoint(x, y, coef[j])
        if correction is not None:
            bandwidth, weights = correction
            dist = cdist(overlaps, x, metric="sqeuclidean")
            smooth[:, j] += np.exp(-dist / (2 * bandwidth**2)) @ weights
    return (score(short, coef), disk_score(short, linear), disk_score(short, smooth))


def simulate(law, stream, designs):
    rng_pilot, rng_eval, rng_coin = map(np.random.default_rng, stream.spawn(3))
    decisions = np.zeros((len(designs), len(METHODS), REPS), dtype=bool)
    total_score = np.zeros((len(designs), len(METHODS)), dtype=int)
    witness = np.zeros(len(designs), dtype=int)
    long_only = np.zeros((len(designs), REPS), dtype=bool)
    for i in range(REPS):
        pilot = sample(rng_pilot, law, 32, 3)
        long = sample(rng_eval, law, 159, 4)
        short = sample(rng_eval, law, 157, 3)
        u = rng_coin.random()
        fitted = scores(pilot, short)
        for j, row in enumerate(designs):
            n, m = row["n"], row["m"]
            _, h, w = geometry(long[:n])
            witness[j] += w
            long_only[j,i] = w and reject(h, *binomial_rule(n), u)
            for k, y in enumerate(fitted):
                csum = int(y[:m].sum())
                total_score[j,k] += csum
                decisions[j,k,i] = w and reject(3*h+csum, row["cutoff"], row["gamma"], u)
    results = []
    for j, row in enumerate(designs):
        reference = long_only[j]
        learned = decisions[j, METHODS.index("smooth_disk")]
        results.append(dict(n=row["n"], m=row["m"], readings=row["readings"], witness=int(witness[j]),
                            same_n_long_only=dict(rejections=int(reference.sum()), rate=reference.mean(),
                                                  learned_wins=int((learned & ~reference).sum()),
                                                  learned_losses=int((reference & ~learned).sum())),
                            methods={name: dict(rejections=int(v.sum()), rate=v.mean(),
                                                ci95=list(binomtest(int(v.sum()), REPS).proportion_ci()),
                                                mean_score=total_score[j,k]/(REPS*row["m"]),
                                                wins_vs_ols=int((v & ~decisions[j,0]).sum()),
                                                losses_vs_ols=int((~v & decisions[j,0]).sum()))
                                     for k,(name,v) in enumerate(zip(METHODS,decisions[j]))}))
    print(law, "complete", flush=True)
    return results


def main():
    rows = json.loads((ROOT/"results/study1_ols_budget.json").read_text())["rows"]
    designs = [r for r in rows if r["budget"]==1200]
    assert [(r["n"],r["m"]) for r in designs]==[(158,157),(159,156)]
    outputs = {law: simulate(law, stream, designs) for law,stream in
               zip(LAWS,np.random.SeedSequence(SEED).spawn(len(LAWS)))}
    path = ROOT/"results/study1_pilot_disk_cover.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(seed=SEED, reps=REPS, pilot=32, pilot_law="target",
                                   length_factors=LENGTH_FACTORS, penalties=PENALTIES.tolist(),
                                   calibration=[{k:r[k] for k in ("n","m","cutoff","gamma","envelope")}
                                                for r in designs], results=outputs),indent=2)+"\n",
                   encoding="utf8")
    tmp.replace(path)


if __name__ == "__main__":
    main()
