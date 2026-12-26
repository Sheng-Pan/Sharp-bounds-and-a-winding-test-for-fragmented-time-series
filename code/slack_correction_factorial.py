"""Finite-sample slack correction. Run from the project root with Python."""
import json
from pathlib import Path
from math import comb

import numpy as np
from numba import njit
from scipy.stats import binom

from primary_entry_budget import B, D, LOW, TAU, long_boundary_coin
from learned_pairing_freeze import score, left

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "slack_correction_factorial"
LIMIT = 12
LEVEL = .05 - 1.e-10
COVERAGE = (.90, .30, .18)
SLACK = (0., .005, .02, .05)
# Rational end points /100000 for the conditional false-positive probability.
EDGES = np.unique(np.r_[np.arange(0, 6001, 25), np.arange(6100, 20001, 100),
                         np.arange(20500, 100001, 500)]) / 100000
ALLOCS = ROOT / "results" / "soft_pairing_1200" / "frozen.npz"


def check_coordinates():
    phases = np.arange(12) * np.pi / 6 + np.pi / 12
    x = np.cos(phases[:, None] + np.arange(4) * np.pi / 6)
    coef = np.array([[0., np.sqrt(3), -1.], [0., -1., np.sqrt(3)]])
    for value, entry, expected in [(x, 0, 0), (0., 1, 1), (.55, 0, 1), (.71, 0, 0)]:
        y = value if isinstance(value, np.ndarray) else np.full((1, 4), value)
        l = left(y[:, 1], y[:, 2], coef)
        covered = np.where(l, abs(y[:, 0]) <= D, abs(y[:, 3]) <= D)
        assert np.all(covered == expected)
        assert np.all(score(y[:, :3], coef) == expected)
        assert np.all((y[:, 0]**2 + y[:, 3]**2 <= D**2) == entry)
    verts = x[:, [3, 0]]
    pts = np.vstack([verts, [.55, .55], [.71, .71]])
    angles = np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2*np.pi)
    slots = np.rint((angles - np.pi/12)/(np.pi/6)).astype(int) % 12
    steps = np.abs(slots[:, None] - slots)
    dist = np.linalg.norm(pts[:, None, :] - pts, axis=2)
    assert np.array_equal(dist <= 2*B, (steps <= 1) | (steps == 11))
    # The two planning dictionary recurrences have opposite sign and known frequency.
    assert np.allclose(x[:, 0]+x[:, 2], np.sqrt(3)*x[:, 1])
    assert np.min(abs(x[:, 1])) > .1


def short_tables(mmax, probs):
    v = np.arange(LIMIT+4)[None, :, None]
    ms = np.arange(mmax+1)[:, None, None]
    pm = binom.pmf(v, ms, np.asarray(probs)[None, None, :])
    return np.ascontiguousarray(pm.transpose(0, 2, 1))


@njit
def calibrate_grid(ns, ms, short, longpm, edges, cap):
    # At a fixed nuisance cell use the lower endpoint for short successes
    # and the upper endpoint for credits. Sum H exactly, conditional on H.
    cuts = np.zeros(len(ns), np.int32)
    coins = np.ones(len(ns))
    for i in range(len(ns)):
        n, m = ns[i], ms[i]
        rho = m/(2*n)
        bestcut = LIMIT
        bestcoin = 1.
        for j in range(len(edges)-1 if cap else 1):
            f = rho*edges[j+1] if cap else 0.
            u = 1-f
            # Start at the largest possible H and build downwards.
            maxh = min(n, bestcut+cap)
            z0 = u**(n-maxh)
            z1 = (n-maxh)*f*u**(n-maxh-1) if n>maxh else 0.
            dist = np.zeros(LIMIT+3)  # offset by two: corrected score may be -2
            p = short[m,j]
            for h in range(maxh,-1,-1):
                for b in range(bestcut+cap-h+1):
                    mass = longpm[n,h]*p[b]
                    if 2+h+b < len(dist):
                        dist[2+h+b] += mass*z0
                    if cap:
                        if 1+h+b < len(dist):
                            dist[1+h+b] += mass*z1
                        dist[h+b] += mass*max(0.,1.-z0-z1)
                z1 = z1*u+z0*f
                z0 *= u
            below = 0.
            for k in range(-2,bestcut+1):
                atom = dist[k+2]
                if below+atom >= LEVEL:
                    gamma = (LEVEL-below)/atom
                    if k < bestcut or gamma < bestcoin:
                        bestcut, bestcoin = k, gamma
                    break
                below += atom
        cuts[i], coins[i] = bestcut, np.floor(bestcoin*1.e8)/1.e8
    return cuts, coins


def build_menus():
    f = np.load(ALLOCS)
    alln, allm = f["n"], f["m"]
    # Beyond 2n, this corrected design uses the first 2n shorts;
    # all such allocations are already represented at m=2n.
    use = allm <= 2*alln
    ns, ms = alln[use].copy(), allm[use].copy()
    p = short_tables(ms.max(), (TAU+(1-TAU)*EDGES[:-1])/2)
    h = np.arange(LIMIT+3)
    lp = binom.pmf(h, np.arange(301)[:,None], TAU)
    menus = {}
    for name,cap in [('corrected',2), ('ablation',0)]:
        k, gamma = calibrate_grid(ns, ms, p, lp, EDGES, cap)
        assert max(k) < LIMIT
        menus[name]=(ns, ms, k, gamma)
    menus['weighted']=(alln, allm, f['k'], f['g'])
    ns=np.arange(1,301)
    k=binom.ppf(.05,ns,TAU).astype(int)
    g=np.array([long_boundary_coin(int(n), int(c)) for n,c in zip(ns,k)])
    menus['long']=(ns,ns*0,k,g)
    return menus


@njit
def evaluate(ns,ms,ks,coins,scdf,theta,r,g,choose,weighted,credit):
    # Inclusion-exclusion over eleven ordinary slots and the central slot.
    # The central slot contains its harmonic vertex and both exterior constants.
    power=np.zeros(len(ns))
    witness=np.zeros(len(ns))
    for i in range(len(ns)):
        n,m,k,gamma=ns[i],ms[i],ks[i],coins[i]
        rho=m/(2*n) if credit else 0.
        for j in range(12):
            for central in range(2):
                sign=choose[j] * (-1 if (j+central)%2 else 1)
                other=1-theta-j*g/12. if not central else (11-j)*g/12.
                witness[i]+=sign*(other+theta)**n
                for h in range(min(n,k+2)+1):
                    at=k-(3 if weighted else 1)*h
                    if at < -2: continue
                    total=other**(n-h)
                    F=r*rho if not central else 0.
                    rem=max(0.,other-F)
                    none=rem**(n-h)
                    one=(n-h)*F*rem**(n-h-1) if n>h else 0.
                    # scdf is padded to return zero for k<0.
                    for c in range(3):
                        mass=none if c==0 else (one if c==1 else total-none-one)
                        loc=at+c+4
                        gate=(1-gamma)*scdf[m,loc-1]+gamma*scdf[m,loc]
                        power[i]+=sign*choose_h(n,h)*theta**h*mass*gate
    return power,witness


@njit
def choose_h(n,h):
    val=1.
    for i in range(h):
        val *= (n-i)/(i+1)
    return val


def run_eval(menu, name, theta, r, g):
    n,m,k,coins=menu
    q=theta+r
    prob=q if name=='weighted' else (q/2 if name!='long' else 0)
    cdf=binom.cdf(np.arange(-4,LIMIT+5)[None,:],np.arange(max(m)+1)[:,None],prob)
    choose=np.array([comb(11,j) for j in range(12)],float)
    power,witness=evaluate(n,m,k,coins,cdf,theta,r,g,choose,name=='weighted',name=='corrected')
    pilot=1. if name=='long' else 1.-(1-g)**32
    return power*pilot, witness


def main():
    check_coordinates()
    OUT.mkdir(parents=True,exist_ok=True)
    menus=build_menus()
    rows=[]
    for g in COVERAGE:
        for r in SLACK:
            for name,menu in menus.items():
                n,m,k,coin=menu
                power,witness=run_eval(menu,name,LOW,r,g)
                qualified=np.flatnonzero(power>=.90)
                if not len(qualified):
                    i=int(np.argmax(power))
                else:
                    i=int(qualified[0])
                single=tuple(x[i:i+1] for x in menu)
                size,wnull=run_eval(single,name,TAU,r,g)
                smaller=power[n<n[i]]
                rows.append(dict(rule=name,regular=g,slack=r,n=int(n[i]),m=int(m[i]),
                    cut=int(k[i]),gamma=float(coin[i]),met=bool(len(qualified)),
                    power=float(power[i]),witness=float(witness[i]),boundary=float(size[0]),
                    boundary_witness=float(wnull[0]),pilot_pass=1 if name=='long' else 1-(1-g)**32,
                    best_with_fewer=float(smaller.max()) if len(smaller) else 0.,
                    readings=(0 if name=='long' else 96)+4*int(n[i])+3*int(m[i])))
            print(g,r,[(x['rule'],x['n'],x['m'],round(x['power'],6)) for x in rows[-4:]],flush=True)
    (OUT/'frontiers.json').write_text(json.dumps(rows,indent=2)+'\n')
    np.savez_compressed(OUT/'calibration.npz',n=menus['corrected'][0],m=menus['corrected'][1],
        k=menus['corrected'][2],gamma=menus['corrected'][3],edges=EDGES)
if __name__=='__main__':
    main()

