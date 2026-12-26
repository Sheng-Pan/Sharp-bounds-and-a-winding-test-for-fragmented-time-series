"""Exact conditional slack correction and deterministic factorial power integration."""
import csv
import json
from math import comb
from pathlib import Path

import numpy as np
from numba import njit
from scipy.stats import binom

from learned_pairing_freeze import left, score
from primary_entry_budget import B, D, LOW, TAU
from slack_correction_factorial import (ALLOCS, COVERAGE, OUT, SLACK, check_coordinates,
                                         choose_h, run_eval)


def plan(triples):
    """Fit the recurrence sign on informative records from a two-frequency dictionary."""
    if triples.shape != (32, 3):
        raise ValueError("expected 32 independent planning triples")
    use = np.ptp(triples, axis=1) > 1.e-10
    if not use.any():
        return None
    x, y, z = triples[use].T
    slopes = np.array([np.sqrt(3), -np.sqrt(3)])
    loss = np.square(x + z - slopes[:, None]*y).sum(axis=1)
    slope = slopes[loss.argmin()]
    return np.array([[0., slope, -1.], [0., -1., slope]])


def corrected_count(short, long, coef, rng):
    """Return H and retained short score; use an independent boundary coin afterwards."""
    x,y,z,v = long.T
    entered = x*x+v*v <= D*D
    flag = np.where(left(y,z,coef), abs(x)<=D, abs(v)<=D)
    if np.any(entered & ~flag):
        raise AssertionError("cover missed entry")
    validators = flag[~entered]   # iid in acquisition order, conditional on the entry vector
    pos = 0
    kept = 0
    for value in score(short, coef):
        if not value:
            continue
        while pos < len(validators):
            if rng.random() < TAU:
                kept += value
                break
            hit = validators[pos]
            pos += 1
            if hit:
                break
        else:
            kept += value
    return int(entered.sum()), int(kept)


def certified_size(n, m, k, gamma):
    """Rational-arithmetic bound for the archived 256-cell monotone null envelope."""
    from fractions import Fraction
    g = Fraction(float(gamma))
    denom = g.denominator * (50**n) * (25600**m)
    largest = 0
    for i in range(256):
        # Upper CDF by lowering each ordered tail (positive and double) separately.
        zero, single, double = 25089+i, 511-2*i, i
        top = 0
        for h in range(min(n, k//3)+1):
            long_mass = comb(n,h) * 49**(n-h)
            budget = k-3*h
            for b in range(min(m,budget//2)+1):
                for a in range(min(m-b,budget-2*b)+1):
                    coin = g.numerator if a+2*b==budget else g.denominator
                    top += (coin*long_mass*comb(m,b)*comb(m-b,a)*double**b
                            *single**a*zero**(m-a-b))
        largest = max(largest,top)
    if 20*largest>denom:
        raise ArithmeticError("nominal size exceeded")
    return float(Fraction(largest,denom))


def reject(pilot, short, long, rng):
    """Original exact-reading witness and archived 3:1:2 critical value, with slack correction."""
    from hummingbird_winding import first_witness
    n, m = len(long), len(short)
    if len(pilot) != 32 or 96 + 4*n + 3*m > 1200:
        raise ValueError("data outside the calibrated planning and evaluation budget")
    coef = plan(pilot)
    if coef is None:
        return False
    points = long[:, [3, 0]]
    points = np.unique(points[(points*points).sum(axis=1) > D*D], axis=0)
    if len(points) < 3:
        return False
    draws = np.arange(len(points)).reshape(1, -1)
    if first_witness(points, draws, B)[0] > len(points):
        return False
    with np.load(ALLOCS) as calibration:
        match = np.flatnonzero((calibration['n'] == n) & (calibration['m'] == m))
        if len(match) != 1:
            raise ValueError("allocation absent from the frozen menu")
        k, gamma = calibration['k'][match[0]], calibration['g'][match[0]]
    certified_size(n, m, int(k), float(gamma))
    h, s = corrected_count(short, long, coef, rng)
    return 3*h+s < k or (3*h+s == k and rng.random() < gamma)


@njit
def joint_kernel(theta, r, g, nmax, kmax, amax):
    # K[n,k,a]=P(W and 3H+retained<=k | a original unit short scores).
    kernel=np.zeros((nmax+1,kmax+1,amax+1))
    for j in range(12):
        for central in range(2):
            sign=choose_h(11,j)*(-1 if (j+central)%2 else 1)
            other=1.-theta-j*g/12. if not central else (11-j)*g/12.
            fp=r/other if not central else 0.
            prev=np.zeros((kmax+1,amax+1))
            cur=np.zeros_like(prev)
            for M in range(nmax+1):
                for c in range(kmax+1):
                    for a in range(amax+1):
                        if a<=c:
                            cur[c,a]=1.
                        elif M==0:
                            cur[c,a]=0.
                        else:
                            stop=TAU*cur[c-1,a-1] if c else 0.
                            cur[c,a]=stop+(1.-TAU)*(fp*prev[c,a-1]+(1.-fp)*prev[c,a])
                for h in range(min(kmax//3,nmax-M)+1):
                    n=M+h
                    mass=sign*choose_h(n,h)*theta**h*other**M
                    for k in range(3*h,kmax+1):
                        for a in range(amax+1):
                            kernel[n,k,a]+=mass*cur[k-3*h,a]
                prev,cur=cur,prev
    return kernel


@njit
def integrate(ns,ms,ks,gamma,kernel,pm):
    out=np.zeros(len(ns))
    for i in range(len(ns)):
        n,m,k=ns[i],ms[i],ks[i]
        for a in range(pm.shape[1]):
            prev=kernel[n,k-1,a] if k else 0.
            out[i]+=pm[m,a]*(gamma[i]*kernel[n,k,a]+(1.-gamma[i])*prev)
    return out


def race_power(menu,theta,r,g,amax=95):
    ns,ms,ks,gamma=menu
    kernel=joint_kernel(theta,r,g,int(ns.max()),int(ks.max()),amax)
    pm=binom.pmf(np.arange(amax+1),np.arange(ms.max()+1)[:,None],theta+r)
    assert binom.sf(amax,ms.max(),theta+r)<1.e-14
    return integrate(ns,ms,ks,gamma,kernel,pm)*(1-(1-g)**32)


def simulate(rows):
    # Independent raw-coordinate check at a nonzero-slack crossing.
    rng=np.random.default_rng(23120811)
    phases=np.pi/12+np.arange(12)*np.pi/6
    x=np.cos(phases[:,None]+np.arange(4)*np.pi/6)
    coord=np.vstack([x,np.zeros(4),np.full(4,.55),np.full(4,.71)])
    # Verified adjacency: repeated 45-degree vertices all fill slot 1.
    angles=np.arctan2(coord[:,0],coord[:,3])
    slots=np.rint((np.mod(angles,2*np.pi)-np.pi/12)/(np.pi/6)).astype(int)%12
    row=next(i for i in rows if i['regular']==.90 and i['slack']==.02 and i['rule']=='race')
    results=[]
    for theta in [LOW,TAU]:
        dist=np.r_[np.repeat(row['regular']/12,12),theta,row['slack'],
                   1-row['regular']-theta-row['slack']]
        rejs=wit=0
        reps=10000
        for it in range(reps):
            pilot=coord[rng.choice(15,32,p=dist),:3]
            coef=plan(pilot)
            li=rng.choice(15,row['n'],p=dist)
            si=rng.choice(15,row['m'],p=dist)
            w=len(np.unique(slots[li[li!=12]]))==12
            wit+=w
            if coef is None or not w:
                continue
            h, cs=corrected_count(coord[si,:3],coord[li],coef,rng)
            val=3*h+cs
            rejs+=val<row['cut'] or (val==row['cut'] and rng.random()<row['gamma'])
        results.append(dict(theta=theta,reps=reps,power=rejs/reps,witness=wit/reps))
    return results


def main():
    check_coordinates()
    f=np.load(ALLOCS)
    menu=tuple(f[x] for x in ('n','m','k','g'))
    n,m,k,coins=menu
    rows=json.loads((OUT/'frontiers.json').read_text())
    for g in COVERAGE:
        for r in SLACK:
            power=race_power(menu,LOW,r,g)
            base,w=run_eval(menu,'weighted',LOW,r,g)
            assert np.min(power-base)>-1.e-9
            if r==0:
                assert np.max(abs(base-power))<1.e-9
            ok=np.flatnonzero(power>=.9)
            i=int(ok[0]) if len(ok) else int(np.argmax(power))
            sub=tuple(x[i:i+1] for x in menu)
            size=race_power(sub,TAU,r,g)
            _,wb=run_eval(sub,'weighted',TAU,r,g)
            rows.append(dict(rule='race',regular=g,slack=r,n=int(n[i]),m=int(m[i]),
                cut=int(k[i]),gamma=float(coins[i]),met=bool(len(ok)),power=float(power[i]),
                witness=float(w[i]),boundary=float(size[0]),boundary_witness=float(wb[0]),
                pilot_pass=1-(1-g)**32,best_with_fewer=float(max(power[n<n[i]])),
                readings=96+4*int(n[i])+3*int(m[i]),uncorrected_same=float(base[i])))
            print(g,r,n[i],m[i],power[i],base[i],size[0],flush=True)
    checks=simulate(rows)
    (OUT/'race_check.json').write_text(json.dumps(checks,indent=2)+'\n')
    (OUT/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':
    main()

