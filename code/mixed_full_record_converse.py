"""Finite-budget converse for the 1% interleaved alternative; no simulated data.

Integer upper bounds for the NP dual, including support truncation and circular
coverage. Scale all category masses upwards, likelihood ratios downwards.
"""
import json
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from mpmath import iv

OUT = Path(__file__).resolve().parents[1]/"results"/"mixed_oracle_lower_1200"
SCALE = 10**18
DEN = 100000
PI, PJ, PS = 200, 998, 98802  # inner, interleaved, smooth
A_LO, A_HI = F("0.45046224303"), F("0.45046224305")
W_LO, W_HI = F("0.10368291602"), F("0.10368291604")
ALPHA, TARGET = F(1,20), F(9,10)
TMAX, JMAX, KMAX = 10, 14, 26


def brackets():
    iv.dps = 40
    def mp(q):
        return iv.mpf(q.numerator)/q.denominator
    for lo,hi,target,div in [(A_LO,A_HI,F(65,100),2),(W_LO,W_HI,F(32,100),1)]:
        assert iv.sin(mp(lo)*iv.pi/div)<mp(target)<iv.sin(mp(hi)*iv.pi/div)


def ceil_ratio(a,b):
    return (a+b-1)//b


@lru_cache(None)
def coverage(r):
    if r<3 or r*W_HI<=1:
        return 0
    upper=F(1)
    for i in range(1,min(r,9)+1):
        width=W_LO if i%2==0 else W_HI
        upper+=(-1)**i*comb(r,i)*max(F(0),1-i*width)**(r-1)
    assert int(1/W_LO)==int(1/W_HI)==9
    return min(SCALE,ceil_ratio(upper.numerator*SCALE,upper.denominator))


@lru_cache(None)
def bin_tail(n,pnum,k):
    if k>=n:
        return F(0)
    den=DEN**n
    partial=sum(comb(n,i)*pnum**i*(DEN-pnum)**(n-i) for i in range(k+1))
    return F(den-partial,den)


@lru_cache(None)
def categories(n,jmax,witness):
    # Upper masses for h central and j interleaved episodes, plus W if long.
    den=DEN**n
    rows=[]
    for h in range(min(TMAX,n)+1):
        factor=comb(n,h)*PI**h*(coverage(n-h) if witness else SCALE)
        rows.append([ceil_ratio(factor*comb(n-h,j)*PJ**j*PS**(n-h-j),den)
                     for j in range(min(n-h,jmax)+1)])
    return rows


def submasses(n,m):
    a,b=categories(n,JMAX,True),categories(m,KMAX,False)
    p={}
    for h,long in enumerate(a):
        for s,short in enumerate(b[:TMAX-h+1]):
            for l,lp in enumerate(long):
                if lp:
                    for k,sp in enumerate(short):
                        key=(h+s,l,k)
                        p[key]=p.get(key,0)+lp*sp
    return p


def lower_powers(r,maxexp):
    bound=r.numerator*SCALE//r.denominator
    seq=[SCALE]
    for _ in range(maxexp):
        seq.append(seq[-1]*bound//SCALE)
    return seq


def witness_upper(n):
    return sum(F(comb(n,h)*PI**h*(DEN-PI)**(n-h),DEN**n)*F(coverage(n-h),SCALE)
               for h in range(n+1))


def oracle(n,m,lam):
    # Q = smooth + .0035 J + .01 altered J + (.02-.01*a) central.
    x,j,tau=F(".01"),F(".0035"),F(".02")
    cmin=tau-x*A_HI
    smin=1-(tau-x*A_LO)-j-x
    R=[smin/F(PS,DEN),cmin/F(PI,DEN),j/F(PJ,DEN),(x+j)/F(PJ,DEN)]
    seq=[lower_powers(r,k) for r,k in zip(R,[n+m,TMAX,JMAX,KMAX])]
    tail=bin_tail(n+m,PI,TMAX)+bin_tail(n,PJ,JMAX)+bin_tail(m,PJ,KMAX)
    p=submasses(n,m)
    whole=lam.denominator*SCALE**4
    total=0
    masses,likelihoods=[],[]
    for (t,l,k),prob in p.items():
        likelihood=seq[0][n+m-t-l-k]*seq[1][t]*seq[2][l]*seq[3][k]
        total+=prob*max(0,whole-lam.numerator*likelihood)
        masses.append(prob/SCALE**2)
        likelihoods.append(likelihood/SCALE**4)
    upper=lam*ALPHA+F(total,whole*SCALE**2)+tail
    # The sorted NP calculation is a cross-check. The certificate uses only the dual above.
    masses,likelihoods=map(np.array,(masses,likelihoods))
    order=np.argsort(likelihoods)
    pp,ll=masses[order],likelihoods[order]
    q=np.cumsum(pp*ll)
    ix=np.searchsorted(q,.05)
    np_power=pp[:ix].sum()
    if ix<len(pp):
        np_power+=(.05-(q[ix-1] if ix else 0.))/ll[ix]
    return upper,dict(n=n,m=m,dual_upper_rounded_up=ceil_ratio(upper.numerator*10**10,upper.denominator)/1e10,
                      np_power_approx=np_power,omitted_mass_upper=float(tail))


def verify(cap,excluded,lam):
    rows=[]
    for n in range(excluded+1):
        m=(cap-4*n)//3
        easy=lam*ALPHA+witness_upper(n)
        if easy < F(".89"):
            rows.append(dict(n=n,m=m,dual_upper_rounded_up=ceil_ratio(easy.numerator*10**10,easy.denominator)/1e10))
        else:
            bound,data=oracle(n,m,lam)
            assert bound<TARGET
            rows.append(data)
    n=excluded+1
    _,adjacent=oracle(n,(cap-4*n)//3,lam)
    return dict(evaluation_budget=cap,common_lambda=str(lam),all_excluded=rows,
                lower_bound=n,adjacent=adjacent,max_certified_upper=max(r["dual_upper_rounded_up"] for r in rows))


def main():
    brackets()
    out=dict(geometry_59=float(witness_upper(59)),geometry_60=float(witness_upper(60)),
             charged=verify(1104,62,F(".846780")),unrestricted=verify(1200,61,F(".566173")))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"certificate.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    for a in ["charged","unrestricted"]:
        v=out[a]
        print(a,v["lower_bound"],v["max_certified_upper"],v["adjacent"])
    print("Witness only:",out["geometry_59"],out["geometry_60"])


if __name__=="__main__":
    main()

