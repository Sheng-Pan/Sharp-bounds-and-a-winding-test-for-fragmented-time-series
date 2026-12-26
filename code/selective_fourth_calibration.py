"""Exact power integration and level certificates for selectively missing fourth readings."""
import json
from fractions import Fraction
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import comb as choose, rel_entr
from scipy.stats import binom

from slack_correction_factorial import ALLOCS, check_coordinates
from slack_race_factorial import certified_size, plan
from learned_pairing_freeze import left, score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "selective_fourth_calibration"
LEVEL = .05
TAU = .02
GEOMETRIC_MASS = .9
PILOT = 32


@lru_cache(None)
def discrete_cut(total):
    h = np.arange(total + 1)
    keep = (1-TAU/2)**h
    for k in range(total+1):
        lo = keep * binom.cdf(k-1, total-h, TAU)
        atom = keep * binom.pmf(k, total-h, TAU)
        if np.max(lo+atom) >= LEVEL-1.e-12:
            use = atom > 1.e-25
            gamma = np.clip(np.min((LEVEL-1.e-12-lo[use])/atom[use]), 0., 1.)
            return k, np.floor(gamma*1.e9)/1.e9
    raise AssertionError("no randomisation boundary")


def entry_pvalue(positive_scores, tau, coin):
    """One uniform coin held fixed if the family is inverted for a confidence bound."""
    z = np.asarray(positive_scores)
    if not np.all(np.isin(z, (0,1,2))) or not (0 < tau < 1 and 0 <= coin <= 1):
        raise ValueError("invalid score, ceiling or randomisation")
    if np.any(z==2):
        return 1.
    h = np.arange(len(z)+1)
    s = int(z.sum())
    return float(np.max((1-tau/2)**h * (binom.cdf(s-1,len(z)-h,tau)
                                         +coin*binom.pmf(s,len(z)-h,tau))))


def reject(pilot, short, attempts, rng):
    """Exact-reading simulation design; NaN in the fourth coordinate means missing."""
    from hummingbird_winding import first_witness
    attempts = np.asarray(attempts).reshape(-1,4)
    short = np.asarray(short).reshape(-1,3)
    if 96+3*len(short)+4*len(attempts)>1200:
        raise ValueError("design exceeds the reading budget")
    if not all(np.isfinite(v).all() for v in (pilot,short,attempts[:,:3])) or np.isinf(attempts[:,3]).any():
        raise ValueError("all planned prefixes must be measurable")
    coef = plan(pilot)
    if coef is None:
        return False
    visible = np.isfinite(attempts[:,3])
    a,u,v,b = attempts[visible].T
    hit = a*a+b*b <= .65**2
    points = np.unique(np.column_stack((b[~hit],a[~hit])),axis=0)
    if len(points)<3 or first_witness(points,np.arange(len(points))[None,:],.32)[0]>len(points):
        return False
    cover = np.where(left(u,v,coef),abs(a)<=.65,abs(b)<=.65)
    corrected = score(attempts[:,:3],coef).astype(int)
    corrected[visible] -= cover.astype(int)-hit.astype(int)
    scores = np.r_[np.maximum(0,corrected),score(short,coef)]
    k,gamma = discrete_cut(len(scores))
    count = np.count_nonzero(scores==1)
    return bool(not np.any(scores==2) and (count<k or (count==k and rng.random()<gamma)))


def exact_envelope(total, k, gamma):
    g = Fraction(str(gamma))
    t = Fraction(1,50)
    vals = []
    for h in range(total+1):
        s = total-h
        tail = sum((g if a==k else 1)*comb(s,a)*t**a*(1-t)**(s-a)
                   for a in range(min(s,k)+1))
        vals.append((1-t/2)**h * tail)
    assert max(vals) <= Fraction(1,20)
    return float(max(vals))


def categories(theta, slack, dropout):
    # Mask all entries, and independently drop a fraction of high-|fourth|
    # harmonic episodes. Both constant exterior regimes remain visible.
    phase = np.pi/12 + np.arange(12)*np.pi/6
    harmonic = np.cos(phase[:,None]+np.arange(4)*np.pi/6)
    x = np.vstack([harmonic, np.zeros(4), np.full(4,.55), np.full(4,.71)])
    prob = np.r_[np.full(12, GEOMETRIC_MASS/12),theta,slack,1-GEOMETRIC_MASS-theta-slack]
    miss = np.r_[dropout*(abs(harmonic[:,3])>.85),1.,0.,0.]
    coef = plan(np.tile(harmonic[:1,:3], (PILOT,1)))
    a,u,v,b = x.T
    entry = (a*a+b*b <= .65**2)
    cover = np.where(left(u,v,coef), abs(a)<=.65, abs(b)<=.65).astype(int)
    prefix = score(x[:,:3],coef).astype(int)
    # Harmonic vertices and the two constant exterior vertices occupy 12 slots.
    slot = np.rint((np.mod(np.arctan2(a,b),2*np.pi)-np.pi/12)/(np.pi/6)).astype(int)%12
    output = []
    for visible, mass in [(True,prob*(1-miss)),(False,prob*miss)]:
        imputed = entry if visible else abs(a)<=.65
        corrected = prefix-(cover-entry.astype(int)) if visible else prefix
        output.append((mass,np.where(visible & ~entry,slot,-1),
                       imputed.astype(int), np.maximum(corrected,0), prefix))
    return output, float(prob @ (1-miss)),float(prob @ prefix)


def joint_law(cats, column, maxn, maxh):
    """P(W and h unit long scores), via inclusion-exclusion over unvisited slots."""
    masses = np.zeros((13,2))
    for cat in cats:
        prob, slot, value = cat[0],cat[1],cat[column]
        assert np.all((value==0)|(value==1))
        np.add.at(masses, (slot+1,value),prob)
    groups, counts = np.unique(masses[1:].round(14),axis=0,return_counts=True)
    if np.any(masses[1:].sum(axis=1)==0):
        return np.zeros((maxn+1,maxh+1)),np.zeros(maxn+1)
    n = np.arange(maxn+1)[:,None]
    h = np.arange(maxh+1)
    coeff = choose(n,h)
    terms = np.zeros((maxn+1,maxh+1))
    witness = np.zeros(maxn+1)
    for index in np.ndindex(*(counts+1)):
        omitted = np.asarray(index)
        neg = (-1)**int(sum(index))
        factor = neg * np.prod([comb(int(c),i) for c,i in zip(counts,index)])
        p0,p1 = np.maximum(0,masses.sum(axis=0)-omitted@groups)
        terms += factor*coeff*p0**np.maximum(0,n-h)*p1**h
        witness += factor*(p0+p1)**n[:,0]
    return terms,witness


def verify_occupancy(cats, maxn=276, maxh=6):
    """Independent forward occupancy recursion, with nonnegative transition masses."""
    raw = np.zeros((13,2))
    for prob,slot,imputed,corrected,prefix in cats:
        np.add.at(raw,(slot+1,corrected),prob)
    groups, counts = np.unique(raw[1:].round(14),axis=0,return_counts=True)
    states = np.array(list(np.ndindex(*(counts+1))))
    steps = np.cumprod(np.r_[1,(counts+1)[::-1][:-1]])[::-1]
    stay = raw[0]+states@groups
    dp = np.zeros((len(states),maxh+1))
    dp[0,0] = 1.
    target,_ = joint_law(cats,3,maxn,maxh)
    for n in range(1,maxn+1):
        nxt = dp*stay[:,0,None]
        nxt[:,1:] += dp[:,:-1]*stay[:,1,None]
        for i,g in enumerate(groups):
            mask = states[:,i]<counts[i]
            dest = np.flatnonzero(mask)+steps[i]
            moves = (counts[i]-states[mask,i,None])*dp[mask]
            nxt[dest] += g[0]*moves
            nxt[dest,1:] += g[1]*moves[:,:-1]
        dp = nxt
        assert np.max(abs(dp[-1]-target[n]))<2.e-10


def strict_example():
    # One percent common, fully observed circle supplies the same exterior loop.
    eps = .01
    null_inner = TAU/(1-eps)
    alt_inner = .01
    def grouped_entries(x):
        return (np.array([.1-x,.1,.8+x]), np.array([.1-x,x,.9]))
    p,q = grouped_entries(alt_inner),grouped_entries(null_inner)
    info = (1-eps)*sum(rel_entr(pp,qq).sum() for pp,qq in zip(p,q))/2
    bern_kl = lambda v: rel_entr([v,1-v],[LEVEL,1-LEVEL]).sum()
    return dict(entry=(1-eps)*alt_inner, null_entry=(1-eps)*null_inner,
                kl_upper=info, required_attempts=int(np.ceil(bern_kl(.9)/info)),
                power_upper_300=brentq(lambda v:bern_kl(v)-300*info,LEVEL,.99))


def menus():
    with np.load(ALLOCS) as f:
        n,m,k,g = (f[key].copy() for key in ('n','m','k','g'))
    totals = n+m
    calibration = np.array([discrete_cut(i) for i in range(totals.max()+1)])
    corr = (n,m,calibration[totals,0].astype(int), calibration[totals,1])
    ln = np.arange(1,301)
    lk = binom.ppf(LEVEL,ln,TAU).astype(int)
    lg = (LEVEL-1.e-12-binom.cdf(lk-1,ln,TAU))/binom.pmf(lk,ln,TAU)
    return {'long':(ln,ln*0,lk,lg),'pairing':(n,m,k,g),
            'selective':corr,'without_visible_correction':corr}


def powers(menu, name, theta, slack, dropout):
    n,m,k,g = menu
    cats,vis,q = categories(theta,slack,dropout)
    weight = 3 if name=='pairing' else 1
    column = {'long':2,'pairing':2,'selective':3,'without_visible_correction':4}[name]
    maxh = k.max()//weight
    joint,witness = joint_law(cats,column,int(n.max()),int(maxh))
    out = np.zeros(len(n))
    grid = np.arange(k.max()+1)
    mgrid = np.arange(m.max()+1)[:,None]
    cdf = np.c_[np.zeros(len(mgrid)),binom.cdf(grid,mgrid,q)]
    pm = np.c_[np.zeros(len(mgrid)),binom.pmf(grid,mgrid,q)]
    for h in range(maxh+1):
        idx = np.maximum(0,1+k-weight*h)
        out += joint[n,h]*(cdf[m,np.maximum(0,idx-1)] + g*pm[m,idx])
    return out*(1 if name=='long' else 1-(1-GEOMETRIC_MASS)**PILOT),witness[n],vis


def integer_checks(name, n, m, k, g):
    if name in ('selective','without_visible_correction'):
        return exact_envelope(n+m,k,g)
    if name=='pairing':
        return certified_size(n,m,k,g)
    return exact_envelope_long(n,k,g)


def exact_envelope_long(n,k,g):
    prob = Fraction(1,50)
    bound = sum((Fraction(float(g)) if h==k else 1)*comb(n,h)*prob**h*(1-prob)**(n-h)
                for h in range(k+1))
    assert bound <= Fraction(1,20)
    return float(bound)


def main():
    check_coordinates()
    configurations = menus()
    rows = []
    for dropout in (0.,.01,.10,1.):
        for slack in (0.,.005,.02):
            for name,menu in configurations.items():
                n,m,k,g = menu
                power,witness,vis = powers(menu,name,.002,slack,dropout)
                ok = np.flatnonzero(power>=.9)
                i = int(ok[0]) if len(ok) else int(np.argmax(power))
                sub = tuple(x[i:i+1] for x in menu)
                bound = integer_checks(name,int(n[i]),int(m[i]),int(k[i]),float(g[i]))
                boundary,_,_ = powers(sub,name,TAU,slack,dropout)
                off = powers(sub,'without_visible_correction',.002,slack,dropout)[0][0] if name=='selective' else None
                rows.append(dict(dropout=dropout,slack=slack,rule=name,met=bool(len(ok)),
                                 n=int(n[i]),m=int(m[i]),power=float(power[i]),witness=float(witness[i]),
                                 mean_complete=n[i]*vis,cut=int(k[i]),gamma=float(g[i]),
                                 size_certificate=bound,boundary=float(boundary[0]),
                                 best_fewer=float(max(power[n<n[i]],default=0.)),
                                 same_design_correction_off=off,
                                 readings=int(4*n[i]+3*m[i]+(0 if name=='long' else 96))))
    OUT.mkdir(parents=True,exist_ok=True)
    for theta in (.002,TAU):
        for slack in (0.,.005,.02):
            for dropout in (0.,.01,.10,1.):
                verify_occupancy(categories(theta,slack,dropout)[0])
    (OUT/'information_bound.json').write_text(json.dumps(strict_example(),indent=2)+'\n')
    (OUT/'frontier.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    for row in rows:
        print(row['dropout'],row['slack'],row['rule'],row['met'],row['n'],row['m'],
              round(row['power'],6),round(row['boundary'],6))


if __name__=='__main__':
    main()
