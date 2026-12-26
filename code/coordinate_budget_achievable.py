"""Composite-valid coordinate comparator, and the archived fixed-score comparator."""
from fractions import Fraction as F
from math import comb
import json
import numpy as np
from scipy.stats import binom
from primary_entry_budget import COVER
from soft_pairing_budget import OUT, powers
from mixed_full_record_converse import W_LO,W_HI

UNITS=10**11
SMALL=10**7
GRID=1024
DEN=50*GRID
LIMIT=7

def integer_masses(nmax,success,failure):
    x=np.zeros((nmax+1,LIMIT+1,GRID),dtype='int64')
    x[0,0]=UNITS
    for n in range(nmax):
        numerator=x[n]*failure
        numerator[1:]+=x[n,:-1]*success
        x[n+1]=(numerator+DEN-1)//DEN
    return x

def allocations():
    idx=np.arange(GRID)
    long=integer_masses(276,idx+1,DEN-GRID)
    short=integer_masses(368,idx,DEN-idx)
    cdf=(np.cumsum(short,axis=1)+(UNITS//SMALL)-1)//(UNITS//SMALL)
    rows=[]
    for n in range(277):
        m=(1104-4*n)//3
        prev=np.zeros(GRID,dtype='int64')
        unit=UNITS*SMALL
        for k in range(LIMIT+1):
            curr=sum(long[n,j]*cdf[m,k-j] for j in range(k+1))
            if curr.max()>=unit//20:break
            prev=curr
        else: raise RuntimeError("increase count cutoff")
        active=np.flatnonzero(curr>prev)
        # Integer micro-units of boundary randomisation, rounded DOWN.
        gamma=min(1000000,min((int(unit//20-prev[i])*1000000)//int(curr[i]-prev[i]) for i in active))
        size=max((1000000-gamma)*int(v)+gamma*int(w) for v,w in zip(prev,curr))
        assert size*20<=1000000*unit and gamma>=0
        p=.002+.00998*(2*np.arcsin(.018)/np.pi)**3
        h=np.arange(min(n,k)+1)
        joint=binom.pmf(h,n,.002)*COVER[n-h]
        prob=joint@((1-gamma/1e6)*binom.cdf(k-h-1,m,p)+gamma/1e6*binom.cdf(k-h,m,p))
        rows.append(dict(n=n,m=m,cut=int(k),gamma_micro=int(gamma),power=float(prob),
                         size_upper=float(size/(1e6*unit))))
    return rows

def coverage_lower(n):
    if n*W_LO<=1:return F(0)
    return max(F(0),sum((-1)**k*comb(n,k)*(1-k*(W_LO if k%2 else W_HI))**(n-1)
                         for k in range(10)))

def check_crossing(row):
    n,m,k,g=[row[key] for key in ('n','m','cut','gamma_micro')]
    gamma=F(g,10**6); p=F('.002')+F('.00998')*F('.01147')**3
    low=F(0)
    for h in range(min(n,k)+1):
        mass=comb(n,h)*F('.002')**h*F('.998')**(n-h)
        short=sum(comb(m,i)*p**i*(1-p)**(m-i)*(gamma if i==k-h else 1)
                  for i in range(min(m,k-h)+1))
        low+=mass*coverage_lower(n-h)*short
    return low

def archived_curve():
    frozen=np.load(OUT/'frozen.npz')
    menu=tuple(frozen[key] for key in ('n','m','k','g'))
    ns,ms,*_=menu
    fit=json.loads((OUT/'validation.json').read_text())['all_rate_bounds']
    select=(ms==(1104-4*ns)//3)
    bycap=tuple(x[select] for x in menu)
    arr=[]
    for bounds in np.array(fit)[64:]:
        tails=np.array([.002,0])+.00998*bounds[1,1]
        arr.append(powers(bycap,*tails,.002))
    return dict(zip(bycap[0],np.median(arr,axis=0)))
