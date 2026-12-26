"""Continuous three-reading pairing certificate and fixed-budget validation."""
import json
from dataclasses import asdict
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom
from scipy.special import bdtr
from primary_entry_budget import (
    ALPHA, B, COVER, D, LOW, OMEGA, TAU, TARGET, best_rule, calibrate_oracle, long_boundary_coin, weighted_rule,
    winding,
)

CAPS = (928, 932, 1200, 2400)
M_MAX = max(CAPS) // 3
# Even the all-single reference (v=0) must pass the size constraint.
K_MAX = int(binom.ppf(ALPHA, M_MAX, TAU)) + 2
COUNTS = np.arange(K_MAX + 1)
JITTER, INNER = .005, .02
INTERVALS = 256
REPS, SEED = 20000, 345197
OUT = Path(__file__).resolve().parents[1] / "results" / "conditional_pairing_budget.json"


def choose_left(x, y):
    """Choose the endpoint predicted farther from zero; ties go left."""
    return (np.maximum(abs(x), abs(y)) <= INNER) | (abs(x) >= abs(y))


def pairing_score(x):
    a, b, c = x.T
    return ((choose_left(b, c) & (abs(a) <= D)).astype(int)
            + (~choose_left(a, b) & (abs(c) <= D)).astype(int))


def short_upper_limit(scores, alpha=ALPHA):
    """Nonrandomized inversion of a certified lower-tail p-value; no long data."""
    y = np.asarray(scores)
    if y.ndim != 1 or not np.all(np.isin(y, [0, 1, 2])) or not 0 < alpha < 1:
        raise ValueError("Expected scores in {0,1,2} and 0 < alpha < 1")
    if not y.size or np.any(y == 2):
        return 1.
    count = int(y.sum())
    m = len(y)
    def p_bound(t):
        edges = np.linspace(0., t / 2, INTERVALS + 1)
        q = np.clip((t - 2*edges[1:])/(1-edges[1:]), 0., 1.)
        return np.max((1-edges[:-1])**m * binom.cdf(count, m, q))
    lo, hi = 0., 1.
    for _ in range(55):
        mid = (lo+hi)/2
        if p_bound(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi  # upper-rounded endpoint


def short_reference(ms, left, right):
    """Upper bound on P(no double and <=a singles) throughout each interval."""
    ms = np.asarray(ms)[:, None, None]
    q = np.clip((TAU-2*right)/(1-right), 0., 1.)
    counts = np.minimum(ms, COUNTS)
    return ((1-left[None, :, None])**ms
            * bdtr(counts.astype(np.int32), ms.astype(np.int32), q[None, :, None]))


def convolution_cdf(short_cdf, mass):
    total = np.zeros_like(short_cdf)
    for h, prob in enumerate(mass):
        total[..., h:] += prob * short_cdf[..., :len(mass)-h]
    return total


def pairing(n, ms, certified=True):
    """Vectorised test of H + singles, with any double withholding."""
    ms = np.asarray(ms, dtype=int)
    edges = np.linspace(0., TAU/2, INTERVALS+1)
    if certified:
        left, right = edges[:-1], edges[1:]
    else:  # optimistic bound on attainable power, using two necessary size constraints
        left = right = edges[[0,-1]]
    ref = short_reference(ms, left, right)
    ref = convolution_cdf(ref, binom.pmf(COUNTS, n, TAU))
    assert np.all(ref[:, :, -1].max(axis=1) >= ALPHA)
    k = np.argmax(ref.max(axis=1) >= ALPHA, axis=1)
    idx = np.arange(len(ms))
    after = ref[idx, :, k]
    before = ref[idx, :, np.maximum(0,k-1)] * (k>0)[:, None]
    mass = after-before
    frac = np.divide(ALPHA-before, mass, out=np.full_like(mass,np.inf), where=mass>0)
    gamma = np.clip(frac.min(axis=1), 0., 1.)
    if certified:
        gamma = np.nextafter(gamma, 0.)
        empty = ms == 0
        if empty.any():
            exact = long_boundary_coin(int(n), int(k[empty][0]))
            gamma[empty] = np.minimum(gamma[empty], exact)
        assert np.all(before + gamma[:, None]*mass <= ALPHA)
    alt_cdf = binom.cdf(COUNTS, ms[:,None], LOW)
    alt_h = binom.pmf(COUNTS,n,LOW) * COVER[np.maximum(0,n-COUNTS)]
    alt = convolution_cdf(alt_cdf,alt_h)
    low = alt[idx,np.maximum(k-1,0)] * (k>0)
    return low + gamma*(alt[idx,k]-low), k, gamma


def row(n,m,power,**kw):
    return dict(n=int(n),m=int(m),readings=int(4*n+3*m),power=float(power),**kw)


def first_pair(cap, exact_cost=False):
    for n in range(1,cap//4+1):
        if COVER[n] < TARGET:
            continue
        ms = np.arange((cap-4*n)//3+1)
        if exact_cost:
            ms = ms[4*n+3*ms == cap]
        if not len(ms):
            continue
        optimistic = pairing(n,ms,False)[0]
        candidates = ms[optimistic >= TARGET-1e-12]
        for start in range(0,len(candidates),16):
            batch = candidates[start:start+16]
            power,k,frac = pairing(n,batch)
            passed = np.flatnonzero(power >= TARGET)
            if len(passed):
                i = passed[0]
                return row(n,batch[i],power[i],cutoff=int(k[i]),gamma=float(frac[i]))


@lru_cache(None)
def comparator(n,m,weighted):
    return weighted_rule(n,m) if weighted else best_rule(n,m)


def first_comparator(cap,weighted,exact_cost=False):
    for n in range(1,cap//4+1):
        if COVER[n] < TARGET:
            continue
        for m in range((cap-4*n)//3+1):
            if exact_cost and 4*n+3*m!=cap:
                continue
            cfg = comparator(n,m,weighted)
            if cfg.power >= TARGET:
                return row(n,m,cfg.power)


def trajectory(rng, size, length, theta, loop, fast_share=0.):
    central = rng.random(size) < theta
    x = rng.uniform(.8,1.,(size,length))
    if loop:
        phase = rng.uniform(0,2*np.pi,(size,1))
        jitter = rng.uniform(-JITTER,JITTER,(size,3))
        t = np.arange(length)
        steps = OMEGA if fast_share == 0 else np.where(
            rng.random((size,1)) < fast_share, 5*OMEGA, OMEGA)
        x = np.cos(phase + steps*t + jitter[:,t%3])
    x[central] = rng.uniform(-INNER,INNER,(central.sum(),length))
    return x, central


def loop_rejection_probability(n, m, cutoff, gamma, theta):
    """Pairing rejection probability on a Study 1 loop, including its winding witness."""
    h = np.arange(min(cutoff, n) + 1)
    short_tail = binom.cdf(cutoff - 1 - h, m, theta) + gamma * binom.pmf(cutoff - h, m, theta)
    return float((binom.pmf(h, n, theta) * COVER[n - h]) @ short_tail)


def oracle_comparison(design):
    """Table S2 for a frozen allocation and its no-double pairing threshold."""
    n, m = design["n"], design["m"]
    cutoff, gamma = design["cutoff"], design["gamma"]
    h = np.arange(n + 1)
    witness_probability = float(binom.pmf(h, n, LOW) @ COVER[n - h])
    witnessed = calibrate_oracle(n, m, require_witness=True)
    unrestricted = calibrate_oracle(n, m, require_witness=False)
    power = loop_rejection_probability(n, m, cutoff, gamma, LOW)
    assert abs(power - design["power"]) < 1e-12
    assert witnessed.power <= min(witness_probability, unrestricted.power) + 1e-12
    return dict(n=n, m=m, readings=design["readings"], cutoff=cutoff, gamma=gamma,
                pairing_boundary_size=loop_rejection_probability(n, m, cutoff, gamma, TAU),
                pairing_power=power, all_exterior_coverage=float(COVER[n]),
                witness_probability=witness_probability, witnessed_oracle=asdict(witnessed),
                unrestricted_oracle=asdict(unrestricted))


def trajectory_check(cfg, theta, loop, seed, fast_share=0.):
    rng = np.random.default_rng(seed)
    n,m,k,gamma = (cfg[x] for x in ('n','m','cutoff','gamma'))
    tally = 0
    for start in range(0,REPS,125):
        reps = min(125,REPS-start)
        x, _ = trajectory(rng,reps*n,4,theta,loop,fast_share)
        short, central = trajectory(rng,reps*m,3,theta,loop,fast_share)
        scores = pairing_score(short)
        assert np.array_equal(scores,central.astype(int))
        hits = (np.hypot(x[:,0],x[:,3])<=D).reshape(reps,n)
        angles = np.arctan2(x[:,0],x[:,3]).reshape(reps,n)
        witness = winding(angles,hits) if loop else np.zeros(reps,dtype=bool)
        stats = hits.sum(axis=1)+scores.reshape(reps,m).sum(axis=1)
        tally += np.sum(witness & ((stats<k) | ((stats==k)&(rng.random(reps)<gamma))))
    exact = loop_rejection_probability(n, m, k, gamma, theta) if loop else 0.
    return dict(exact=float(exact),mc=int(tally),reps=REPS)


def count_ablation(n, m):
    """Compare the two score experiments at identical n,m and H+A ordering."""
    lh = binom.pmf(COUNTS,n,TAU)
    cdf = convolution_cdf(binom.cdf(COUNTS,m,TAU/2),lh)
    k = int(np.searchsorted(cdf,ALPHA))
    before = cdf[k-1] if k else 0.
    gamma = (ALPHA-before)/(cdf[k]-before)
    h = np.arange(k+1)
    alt = binom.cdf(k-1-h,m,LOW) + gamma*binom.pmf(k-h,m,LOW)
    return float((binom.pmf(h,n,LOW)*COVER[n-h])@alt)


def verification_at_selected(cfg):
    n,m,k,g = (cfg[key] for key in ("n","m","cutoff","gamma"))
    v = np.linspace(0.,TAU/2,4097)
    q = (TAU-2*v)/(1-v)
    h = np.arange(k+1)
    lower = binom.cdf(k-1-h,m,q[:,None])
    boundary = binom.pmf(k-h,m,q[:,None])
    null = (1-v)**m * ((lower+g*boundary)@binom.pmf(h,n,TAU))
    assert null.max() <= ALPHA+1e-12
    return dict(n=n,m=m,kpd_same_order=count_ablation(n,m),
                kpd_weighted=weighted_rule(n,m).power,
                pairing=cfg["power"], largest_grid_null=float(null.max()),
                worst_grid_double=float(v[null.argmax()]))


def verify_pairing_identity():
    """Independent primal LPs for finite signed states, including boundary atoms."""
    from itertools import product
    states = np.array([-1.,0.,.65,1.])
    rng = np.random.default_rng(SEED)
    weights = rng.dirichlet(np.arange(1.,5.))
    words = list(product(range(4), repeat=4))
    triples = list(product(range(4), repeat=3))
    # A mixture of iid and periodic, uniformly shifted words gives a balanced triple law.
    mu = np.array([.55*np.prod(weights[list(t)]) for t in triples])
    cycle = [0,0,2,3,1,2,1,3]
    for i in range(len(cycle)):
        t = tuple(cycle[(i+j)%len(cycle)] for j in range(3))
        mu[triples.index(t)] += .45/len(cycle)
    mat = np.array([[int(w[:3]==t) for w in words] for t in triples] +
                   [[int(w[1:]==t) for w in words] for t in triples])
    event = np.array([states[w[0]]**2+states[w[-1]]**2<=D**2 for w in words])
    lp = linprog(-event.astype(float),A_eq=mat,b_eq=np.tile(mu,2),bounds=(0,None),method="highs")
    assert lp.success
    mu = mu.reshape(4,4,4)
    conditional = 0.
    for i,j in product(range(4), repeat=2):
        source,target = mu[:,i,j],mu[i,j,:]
        # Cover accepts all left states at or below a threshold (or none), then
        # all right neighbours of the remaining left states.
        choices = [source.sum()]
        for t in [-np.inf,*np.unique(states**2)]:
            covered = states**2<=t
            possible = np.any(event.reshape(4,4,4,4)[:,i,j,:][~covered,:],axis=0)
            choices.append(source[covered].sum()+target[possible].sum())
        conditional += min(choices)
    assert abs(-lp.fun-conditional)<1e-10
    return dict(full_lp=-lp.fun,conditional=conditional)


def main():
    out = dict(alpha=ALPHA,tau=TAU,target=TARGET,intervals=INTERVALS,
               pairing_check=verify_pairing_identity(),caps={})
    base = next(row(n,0,best_rule(n,0).power) for n in range(1,max(CAPS)//4+1)
                if best_rule(n,0).power>=TARGET)
    for cap in CAPS:
        result = dict(long=base, separate=first_comparator(cap,False),
                      weighted=first_comparator(cap,True), pairing=first_pair(cap))
        result["exact_expenditure"] = dict(
            long=row(cap//4,0,best_rule(cap//4,0).power),
            separate=first_comparator(cap,False,True),weighted=first_comparator(cap,True,True),
            pairing=first_pair(cap,True))
        out["caps"][cap]=result
        print(cap,result,flush=True)
    cfg = out["caps"][1200]["pairing"]
    out["trajectory_checks"] = {
        name:trajectory_check(cfg,theta,loop,SEED+i)
        for i,(name,theta,loop) in enumerate([("entry_null",TAU,True),
                                               ("low_loop",LOW,True),("no_loop",LOW,False)])}
    out["matched_controls"] = verification_at_selected(cfg)
    out["fast_mixture_check"] = trajectory_check(cfg,LOW,True,SEED+3,fast_share=.03)
    # One frozen batch from the primary alternative, used only to illustrate the short-only limit.
    rng = np.random.default_rng(SEED+4)
    short,_ = trajectory(rng,cfg["m"],3,LOW,True)
    scores = pairing_score(short)
    out["short_only_example"] = dict(m=len(scores),counts=np.bincount(scores,minlength=3).tolist(),
                                     upper=short_upper_limit(scores))
    out["short_only_ci_check"] = short_upper_limit(np.zeros(300,dtype=int))
    out["oracle_comparison"] = [oracle_comparison(result["pairing"]) for result in out["caps"].values()]
    OUT.write_text(json.dumps(out,indent=2)+"\n")
    print(out["trajectory_checks"],flush=True)


if __name__=='__main__':
    main()

