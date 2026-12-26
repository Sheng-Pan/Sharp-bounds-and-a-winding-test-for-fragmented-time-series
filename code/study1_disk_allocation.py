"""Fit-free menu calibration, independent allocation development, then frozen validation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.stats import beta, binom, binomtest

from conditional_pairing_budget import INTERVALS
from hummingbird_winding import first_witness
from primary_entry_budget import ALPHA, B, D, TAU
from soft_pairing_budget import MAX_SCORE, calibrate, short_cdfs
from study1_literature import binomial_rule, sample
from study1_pilot_disk_cover import scores


OUT = Path(__file__).resolve().parents[1] / "results" / "study1_disk_allocation"
BUDGET = 1200
PILOTS = (4, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96)
DEVELOPMENT, VALIDATION = 2400, 10000
DEV_SEED, VAL_SEED = 61221091, 61221092
LAWS = ("base", "markov", "entry_null", "markov_null")
BLOCK = 100


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name + ".json")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def menu():
    allocations = [(r, n, (BUDGET-4*n)//3-r) for r in PILOTS
                   for n in range(3, 300, 3) if (BUDGET-4*n)//3 > r]
    r, n, m = np.asarray(allocations).T.copy()
    assert (3*r + 4*n + 3*m == BUDGET).all()
    v = np.linspace(0, TAU/2, INTERVALS+1)
    cdf = short_cdfs(m.max(), TAU-v[1:], v[:-1])
    mass = binom.pmf(np.arange(MAX_SCORE//3+1), np.arange(n.max()+1)[:, None], TAU)
    c, g, bound = calibrate(n, m, cdf, mass, weight=3)
    assert np.all(c >= 0) and np.all(bound <= ALPHA)
    return [dict(r=int(ri), n=int(ni), m=int(mi), cutoff=int(ci), gamma=float(gi),
                 envelope=float(bi)) for ri, ni, mi, ci, gi, bi in zip(r,n,m,c,g,bound)]


def witness_prefix(x):
    pts = x[:, [3, 0]]
    hit = np.sum(pts**2, axis=1) <= D**2
    ids = np.flatnonzero(~hit)
    if len(ids) < 3:
        return np.cumsum(hit), len(x)+1
    first = int(first_witness(np.ascontiguousarray(pts[ids]), np.arange(len(ids))[None,:], B)[0])
    return np.cumsum(hit), int(ids[first-1])+1 if first <= len(ids) else len(x)+1


def block_run(task):
    seed, law, block, designs = task
    r, n, m, c = (np.array([d[key] for d in designs], dtype=int) for key in ("r","n","m","cutoff"))
    g = np.array([d["gamma"] for d in designs])
    groups = [(ri, np.flatnonzero(r == ri)) for ri in np.unique(r)]
    rng_p, rng_l, rng_s, rng_u = map(np.random.default_rng,
        np.random.SeedSequence([seed, LAWS.index(law), block]).spawn(4))
    all_c, all_g = binomial_rule(300)
    # Rejections, wins and losses vs 300 longs, sum of short scores, conditional
    # rejection probability (integrates the boundary coin during development).
    totals = np.zeros((len(designs), 5))
    baseline = np.zeros(2)
    for _ in range(BLOCK):
        pilot = sample(rng_p, law, r.max(), 3)
        long = sample(rng_l, law, 300, 4)
        short = sample(rng_s, law, m.max(), 3)
        u = rng_u.random()
        hits, first = witness_prefix(long)
        ref_prob = float(first <= 300)*((hits[-1]<all_c) + all_g*(hits[-1]==all_c))
        ref = u < ref_prob
        baseline += (ref, ref_prob)
        for ri, ids in groups:
            prefix = scores(pilot[:ri], short[:m[ids].max()])[-1].cumsum()
            sy = prefix[m[ids]-1]
            stat = 3*hits[n[ids]-1]+sy
            prob = (first<=n[ids])*((stat<c[ids])+g[ids]*(stat==c[ids]))
            win = u < prob
            totals[ids] += np.column_stack((win, win & (not ref), ~win & ref, sy, prob))
    return law, totals, baseline


def trial(designs, laws, seed, reps):
    assert reps % BLOCK == 0
    totals = {law: np.zeros((len(designs),5)) for law in laws}
    reference = {law: np.zeros(2) for law in laws}
    tasks = [(seed, law, j, designs) for j in range(reps//BLOCK) for law in laws]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for law, table, ref in pool.map(block_run, tasks):
            totals[law] += table
            reference[law] += ref
    return totals, reference


def develop():
    designs = menu()
    alts = LAWS[:2]
    stats, ref = trial(designs, alts, DEV_SEED, DEVELOPMENT)
    screens = []
    for i,d in enumerate(designs):
        power = [stats[l][i,4]/DEVELOPMENT for l in alts]
        gains = [p-ref[l][1]/DEVELOPMENT for l,p in zip(alts,power)]
        # Nominal one-sided 95% binomial planning bounds; independent validation
        # below is what tests retained designs after searching the menu.
        successes = [int(stats[l][i,0]) for l in alts]
        lower = min(beta.ppf(.05,k,DEVELOPMENT-k+1) if k else 0. for k in successes)
        screens.append(dict(**d, powers=power, min_gain=min(gains), planning_lower=lower))
    competitive = max(screens, key=lambda d:(d["min_gain"],-d["n"],-d["r"]))
    feasible = [d for d in screens if d["planning_lower"]>=.90]
    economical = min(feasible,key=lambda d:(d["n"],-min(d["powers"]),d["r"])) if feasible else None
    save("development",dict(laws=alts,reps=DEVELOPMENT,seed=DEV_SEED,
                            long_only={l:(ref[l]/DEVELOPMENT).tolist() for l in alts}, rows=screens))
    save("frozen",dict(budget=BUDGET,pilots=PILOTS,menu_size=len(designs),
                       planning_qualified=len(feasible),development_seed=DEV_SEED,
                       validation_seed=VAL_SEED,validation_reps=VALIDATION,
                       highest_minimum_gain=competitive, fewest_longs=economical))
    print("Frozen:",competitive,economical,flush=True)


def summarize(k, reps):
    return dict(count=k, rate=k/reps, ci95=list(binomtest(k,reps).proportion_ci()))


def paired_interval(w,l,reps):
    # Conservative 95% interval for P(win)-P(loss), using the discordance
    # probability and the conditional probability of winning a discordant pair.
    discord = w+l
    lo,hi = binomtest(discord,reps).proportion_ci(.975)
    wl,wh = binomtest(w,discord).proportion_ci(.975) if discord else (0.,1.)
    corners = [s*(2*t-1) for s in (lo,hi) for t in (wl,wh)]
    return [min(corners),max(corners)]


def validate():
    frozen = json.loads((OUT/"frozen.json").read_text())
    goals = {k:frozen[k] for k in ("highest_minimum_gain","fewest_longs") if frozen[k]}
    designs = list(goals.values())
    reps = frozen["validation_reps"]
    stats, ref = trial(designs, LAWS, frozen["validation_seed"], reps)
    result = {}
    for law in LAWS:
        result[law] = dict(long_only=summarize(int(ref[law][0]),reps))
        for i,key in enumerate(goals):
            k,w,l,total,_ = stats[law][i]
            k,w,l = int(k),int(w),int(l)
            assert k-int(ref[law][0])==w-l
            result[law][key] = dict(**summarize(k,reps), wins=w,losses=l, difference=(w-l)/reps,
                paired_ci95=paired_interval(w,l,reps), mean_score=total/(reps*designs[i]["m"]),
                superiority_p=(binomtest(w,w+l,.5,alternative="greater").pvalue if w+l else 1.),
                simultaneous_power_lower=(beta.ppf(.05/(2*len(goals)),k,reps-k+1) if k else 0.))
    save("validation",dict(frozen=frozen,laws=result))
    print("Independent validation complete.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["develop","validate"])
    args = parser.parse_args()
    develop() if args.stage=="develop" else validate()
