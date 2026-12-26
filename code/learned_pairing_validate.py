"""Evaluate a previously frozen, budget-charged pairing score on stationary holdout laws."""
import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import beta, binom

from learned_pairing_freeze import OUT, digest, score
from primary_entry_budget import (B, COVER, D, LOW, OMEGA, TAU, TARGET, best_rule,
                                 score_grid, winding)


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8-sig"))


def modulated(rng, size, length):
    t = np.arange(length)
    phi, psi = rng.uniform(0, 2*np.pi, (2, size, 1))
    r = rng.uniform(.010, .016, (size, 1))
    return np.cos(phi + OMEGA*t + r*np.sin(psi + 2*np.pi*t/3))


def modulated_certificate(coeff):
    # Enclose all four readings on each phase/amplitude cell by the mean-value bound.
    # Every entering left endpoint must select right at the overlap, and vice versa.
    for nphi, npsi, nr in [(512, 96, 3), (2048, 256, 4)]:
        phi = 2*np.pi*(np.arange(nphi)[:, None, None]+.5)/nphi
        psi = 2*np.pi*(np.arange(npsi)[None, :, None]+.5)/npsi
        t = np.arange(4)
        err = np.pi/nphi + .016*np.pi/npsi + .003/nr + 1e-12
        undecided = 0
        for r in .010 + .006*(np.arange(nr)+.5)/nr:
            x = np.cos(phi + OMEGA*t + r*np.sin(psi + 2*np.pi*t/3))
            mid = x[..., 1:3]
            l, f = [np.abs(c[0]+c[1]*mid[..., 0]+c[2]*mid[..., 1]) for c in coeff]
            el, ef = np.abs(coeff[:, 1:]).sum(axis=1)*err + 1e-12
            sure_right = (f-ef>D) & (f-ef>l+el)
            sure_left = (l-el>f+ef) | ((l+el<D) & (f+ef<D))
            undecided += int(np.count_nonzero(((abs(x[..., 0])-err <= D) & ~sure_right)
                                              | ((abs(x[..., 3])-err <= D) & ~sure_left)))
        if undecided == 0:
            break
    return dict(grid=[nphi,npsi,nr],undecided=undecided)


def simulate_rates(rng, coeff, mod=False):
    # All estimates below are conditional on an exterior episode.
    # Enclose distance to the continuous curve using a discrete net and its mesh radius.
    N, grid = 1_000_000, 8192
    curve = np.cos((2*np.pi/grid)*np.arange(grid)[:,None] + OMEGA*np.arange(3))
    tree = cKDTree(curve)
    counts = np.zeros(4, dtype=int)
    eps = np.sqrt(3)*np.pi/grid + 1e-12
    a = 2*np.cos(OMEGA)
    for start in range(0, N, 25000):
        size = min(25000,N-start)
        x = modulated(rng,size,3) if mod else np.cos(rng.uniform(0,2*np.pi,(size,3)))
        y = score(x,coeff)
        outside_cube = np.linalg.norm(np.maximum(.8-x,0),axis=1) > .03
        residual = abs(x[:,0] + x[:,2] - a*x[:,1])
        surely_far = residual > .03*np.sqrt(2+a*a)+1e-12
        pending = outside_cube & ~surely_far
        if pending.any():
            dist = tree.query(x[pending])[0]
        else:
            dist = np.empty(0)
        definite = np.count_nonzero(outside_cube & surely_far)
        counts += [np.sum(y>=1), np.sum(y==2),
                   definite + np.sum(dist>.03+eps), definite + np.sum(dist>.03-1e-12)]
    # Eight pairs of one-sided tails suffice even if both laws need sampling.
    tail = .001/16
    def lo(k):
        return float(beta.ppf(tail,k,N-k+1)) if k else 0.
    def hi(k):
        return float(beta.ppf(1-tail,k+1,N-k)) if k<N else 1.
    pairs = [(counts[0],counts[0]),(counts[1],counts[1]),(counts[2],counts[3])]
    return dict(N=N,counts=counts.tolist(),rates=[[lo(l),(l+u)/(2*N),hi(u)] for l,u in pairs])


def power(cfg, rule, theta, rates):
    n,m = cfg["n"],cfg["m"]
    positive,double,pd = rates
    if rule == "pairing":
        k,g = cfg["pk"],cfg["pg"]
        h = np.arange(min(k,n)+1)
        p = (positive-double)/(1-double) if double<1 else 0.
        gate = (1-double)**m*(binom.cdf(k-1-h,m,p)+g*binom.pmf(k-h,m,p))
        return float((binom.pmf(h,n,theta)*COVER[n-h])@gate)
    values,h,a = score_grid()
    use = (values<=cfg["wp"]) & (h<=n) & (a<=m)
    h,a = h[use],a[use]
    accept = np.where(values[use]==cfg["wp"],cfg["wg"],1.)
    return float((binom.pmf(h,n,theta)*COVER[n-h]*binom.pmf(a,m,pd))@accept)


def evaluation(menu,theta,rates):
    rows = []
    for cfg in menu:
        row = dict(n=cfg["n"],m=cfg["m"])
        for rule in ["weighted","pairing"]:
            row[rule] = [power(cfg,rule,theta,rates[:,i]) for i in (2,1,0)]
        rows.append(row)
    return rows


def frontier(rows,rule):
    crossings = []
    for i in (0,1,2):
        crossings.append(next((dict(n=r["n"],m=r["m"],power=r[rule]) for r in rows
                               if r[rule][i]>=TARGET),None))
    return crossings


def full_check(coeff,cfg,theta,rng,reps=20000):
    n,m,k,g = [cfg[key] for key in ("n","m","pk","pg")]
    accept = 0
    for start in range(0,reps,100):
        count = min(reps-start,100)
        def sample(num,length):
            x = modulated(rng,num,length)
            central = rng.random(num)<theta
            x[central] = rng.uniform(-.018,.018,(central.sum(),length))
            return x
        x = sample(count*n,4)
        s = score(sample(count*m,3),coeff).reshape(count,m)
        h = (np.hypot(x[:,0],x[:,3])<=D).reshape(count,n)
        angles = np.arctan2(x[:,0],x[:,3]).reshape(count,n)
        stat = h.sum(axis=1) + s.sum(axis=1)
        passed = (stat<k) | ((stat==k) & (rng.random(count)<g))
        accept += int(np.sum(winding(angles,h) & ~np.any(s==2,axis=1) & passed))
    return dict(rejections=accept,reps=reps,rate=accept/reps)


def main():
    f,p = read("frozen.json"),read("protocol.json")
    assert f["protocol_sha256"] == digest(OUT/"protocol.json")
    coeff = np.array(f["coefficients"])
    assert np.all(abs(coeff[:,0])+abs(coeff[:,1:]).sum(axis=1)*.018<D)
    # The harmonic curve has norm >= sqrt(1/2); the modulated curve moves
    # by at most sqrt(3)*.016. Inner triples thus alarm, modulated exterior passes.
    assert np.sqrt(.5)-.018*np.sqrt(3)>.03 and np.sqrt(3)*.016<.03
    cert = modulated_certificate(coeff)
    rng = np.random.default_rng(p["seed_validation"])
    primary = np.zeros((3,3))
    check = None
    if cert["undecided"]:
        check = simulate_rates(rng,coeff,True)
        primary[:2] = np.array(check["rates"])[:2]
    stress = simulate_rates(rng,coeff)
    outer = np.array(stress["rates"])
    inner = np.array([[1.],[0.],[1.]])
    result = dict(frozen_sha256=digest(OUT/"frozen.json"),certificate=cert,
                  primary_empirical=check,stress_empirical=stress,scenarios={})
    detail = {}
    for frac in p["held_out"]["stress_fractions"]:
        rates = LOW*inner+(1-LOW)*((1-frac)*primary + frac*outer)
        summary,detail[frac] = {},{}
        for available in ("1200","1104"):
            rows = evaluation(f["menus"][available],LOW,rates)
            summary[available] = {r:frontier(rows,r) for r in ("pairing","weighted")}
            detail[frac][available] = rows
        result["scenarios"][frac] = summary
    first = result["scenarios"][0]["1104"]["pairing"][1]
    cfg = next(c for c in f["menus"]["1104"] if c["n"]==first["n"])
    sim = np.random.default_rng(p["seed_full"])
    result["full_primary"] = {}
    for theta in (LOW,TAU):
        result["full_primary"][theta] = dict(exact_or_bounds=[power(cfg,"pairing",theta,
            (theta*inner+(1-theta)*primary)[:,i]) for i in (2,1,0)],
            direct=full_check(coeff,cfg,theta,sim))
    result["no_loop_power"] = 0.  # all exterior points in positive quadrant
    for n in range(1,301):
        d = best_rule(n,0)
        if d.power>=TARGET:
            result["long_cap"] = dict(n=n,power=d.power)
            break
    for n in (276,300):
        result[f"long_{n}"] = best_rule(n,0).power
    for name,data in [("validation.json",result),("power_grid.json",detail)]:
        (OUT/name).write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="scenarios"},indent=2))
    for frac,summary in result["scenarios"].items():
        print(frac, {b:{r:v[1] for r,v in rules.items()} for b,rules in summary.items()})


if __name__ == "__main__":
    main()

