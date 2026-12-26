"""Unconditional budget grid for the frozen 32-triple interval selector."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

from pilot_interval_budget import (ROOT, D, COVER, GRID, DEN, LIMIT, SMALL, UNITS,
                                  integer_masses, menu_for_n, select_radius, target_pilots)

OUT = ROOT/'results/pilot_interval_grid'
RESULTS = ROOT/'results'


def frozen_menu():
    cells = np.arange(GRID)
    long = integer_masses(276,cells+1,DEN-GRID)
    short = integer_masses(368,cells,DEN-cells)
    cdf = (np.cumsum(short,axis=1)+UNITS//SMALL-1)//(UNITS//SMALL)
    configs = []
    for n in range(277):
        if .05/.98**n < .90:
            continue
        for m,k,g,size in menu_for_n(n,long,cdf):
            configs.append((n,m,k,g,size))
    ns,ms,ks,gs,sizes = np.array(configs).T
    ns,ms,ks = [v.astype(int) for v in (ns,ms,ks)]
    coef = np.zeros((len(ns),LIMIT+1))
    for h in range(LIMIT+1):
        mass = binom.pmf(h,ns,.002)*COVER[ns-h]
        for shift,weight in [(0,gs/1e6),(1,1-gs/1e6)]:
            valid = ks>=h+shift
            coef[np.flatnonzero(valid),ks[valid]-h-shift] += mass[valid]*weight[valid]
    return ns,ms,ks,gs.astype(int),sizes,coef


def pilot(seed,e,count):
    rng=np.random.default_rng(seed)
    radii=np.empty(count)
    for start in range(0,count,1024):
        block=radii[start:start+1024]
        block[:]=select_radius(target_pilots(rng,len(block),e),D)
    return radii


def bounds(e,radii,menu):
    ns,ms,ks,gs,_,coef=menu
    reps=len(radii)
    small=radii[radii<.018]
    bad_upper=beta.ppf(1-.0025/9,len(small)+1,reps-len(small))
    eps=math.sqrt(math.log(18/.0025)/(2*reps))
    eb_log=math.log(4*9*len(ns)/.005)
    cap=D/math.sqrt(2)
    assert math.pi/3-.032>2*math.asin(cap)
    edges=np.linspace(.018,cap,16385)
    weights=np.histogram(np.maximum(.018,radii),edges)[0]/reps
    p=.002+.998*e*(2*np.arcsin(edges)/np.pi)**3
    cdf=np.ones((LIMIT+1,len(edges)))
    table=np.zeros((ms.max()+1,6,LIMIT+1))
    for m in range(len(table)):
        for side,values in enumerate((cdf[:,1:],cdf[:,:-1])):
            mean=values@weights
            table[m,side]=mean
            table[m,side+2]=np.sqrt((((values-mean[:,None])**2)@weights)*reps/(reps-1))
        table[m,4:]=cdf[:,[0,-1]].T
        new=cdf*(1-p)
        new[1:]+=cdf[:-1]*p
        cdf=new
    lower,upper,sd_lo,sd_hi,maximum,minimum=np.einsum('ijk,ik->ji',table[ms],coef)
    span=np.maximum(0.,maximum-minimum)
    # For a nonnegative linear combination its sample SD is at most the
    # weighted sum of component SDs. All pilot and allocation bands are joint.
    def error(sd):
        bernstein=sd*np.sqrt(2*eb_log/reps)+7*span*eb_log/(3*(reps-1))
        return np.minimum(eps*span,bernstein)+bad_upper+1e-10
    adjusted=(lower+upper)/2
    for r in small:
        raw=np.zeros(len(ns))
        if r>0:
            ps=.002*(r/.018)**3+.998*e*(2*np.arcsin(r)/np.pi)**3
            for h in range(LIMIT+1):
                long=binom.pmf(h,ns,.002)*(r/.018)**(4*h)*COVER[ns-h]
                raw+=long*((1-gs/1e6)*binom.cdf(ks-h-1,ms,ps)+gs/1e6*binom.cdf(ks-h,ms,ps))
        adjusted+=(raw-maximum)/reps
    return adjusted,lower-error(sd_lo),upper+error(sd_hi),len(small)


def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert hashlib.sha256((RESULTS/'pilot_interval_1200/protocol.json').read_bytes()).hexdigest()==protocol['selector_protocol_sha256']
    old=json.loads((RESULTS/'hidden_mixture_1200/results.json').read_text())['rows']
    legacy=json.loads((RESULTS/'soft_pairing_1200/m5_boundary_audit.json').read_text())['scenarios']
    menu=frozen_menu()
    ns,ms,ks,gs,size,_=menu
    fixed=np.flatnonzero((ns==166)&(ms==146)).item()
    def record(i,p,l,u):
        return dict(n=int(ns[i]),m=int(ms[i]),power=p[i],lo=l[i],hi=u[i],
                    cost=int(96+4*ns[i]+3*ms[i]),cut=int(ks[i]),gamma_micro=int(gs[i]),size=size[i])
    rows=[]; powers=[]; lows=[]; highs=[]
    for j,prior in enumerate(old):
        e=prior['e']
        radii=pilot(protocol['seeds'][j],e,protocol['reps_per_fraction'])
        p,l,u,small=bounds(e,radii,menu)
        first=np.flatnonzero(p>=.9)[0]
        secure=np.flatnonzero(l>=.9)[0]
        earlier=np.max(u[ns<ns[secure]])
        row=dict(e=e,fixed=record(fixed,p,l,u),first=record(first,p,l,u),secure=record(secure,p,l,u),
                 max_upper_smaller_n=earlier,max_upper_earlier_ties=u[:secure].max(),
                 failures=int(np.count_nonzero(radii==0)),below_inner=small,
                 median_radius=float(np.median(radii)),pair_n=prior['mean_n'],pair_power=prior['power'],
                 legacy_pair_n=legacy[j]['n'],long_n=232,long_power=prior['long_power'])
        print(e,row['fixed']['power'],(ns[first],ms[first]),(ns[secure],ms[secure]),earlier,flush=True)
        rows.append(row);powers.append(p);lows.append(l);highs.append(u)
    common=np.flatnonzero(np.min(lows,axis=0)>=.9)[0]
    for row,p,l,u in zip(rows,powers,lows,highs):
        row['common']=record(common,p,l,u)
    summary=dict(rows=rows,menu_size=len(ns),analytic_exclusion_through=int(ns.min()-1),
                 common_smaller_n_best_upper=float(np.min(highs,axis=0)[ns<ns[common]].max()))
    (OUT/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    np.savez_compressed(OUT/'allocations.npz',n=ns,m=ms,cut=ks,gamma_micro=gs,size_upper=size,
                        e=[r['e'] for r in rows],power=powers,lower99=lows,upper99=highs)

if __name__=='__main__': main()
