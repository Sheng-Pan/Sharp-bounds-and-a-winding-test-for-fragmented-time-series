"""Pilot-learned centered interval, fixed 1% Study 2 budget experiment."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

from coordinate_budget_achievable import DEN, GRID, LIMIT, SMALL, UNITS, integer_masses
from hidden_mixture_planning import target_pilots
from learned_pairing_validate import modulated
from primary_entry_budget import COVER, D, winding

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pilot_interval_1200"


def select_radius(triples, disc_radius):
    """Lower median of eligible scalar magnitudes. Zero denotes no confirmation."""
    magnitudes = np.abs(triples).reshape(len(triples), -1)
    eligible = magnitudes <= disc_radius / math.sqrt(2)
    count = eligible.sum(axis=1)
    ordered = np.sort(np.where(eligible, magnitudes, np.inf), axis=1)
    median = ordered[np.arange(len(ordered)), np.maximum(0, (count-1)//2)]
    return np.where(count > 0, median, 0.)


def draw_radii(seed, reps):
    rng = np.random.default_rng(seed)
    radii = np.empty(reps)
    for start in range(0,reps,1024):
        block = radii[start:start+1024]
        block[:] = select_radius(target_pilots(rng,len(block),.01),D)
    return radii


def short_rate(r):
    return .002*np.minimum(r/.018,1.)**3 + .00998*(2*np.arcsin(r)/np.pi)**3


def evaluation_tables(radii):
    # Clip only for monotonic integration; restore any clipped cases explicitly.
    cap = D / math.sqrt(2)
    assert math.pi/3-.032 > 2*math.asin(cap)
    clipped = np.maximum(.018,radii)
    edges = np.linspace(.018,cap,4097)
    weights = np.histogram(clipped,bins=edges)[0]/len(radii)
    rates = short_rate(edges)
    cdf = np.ones((LIMIT+1,len(edges)))
    result = np.zeros((369,4,LIMIT+1))
    for m in range(369):
        # high radii give lower power. Last two columns are range endpoints.
        result[m] = [cdf[:,1:]@weights,cdf[:,:-1]@weights,cdf[:,0],cdf[:,-1]]
        if m<368:
            new=cdf*(1-rates)
            new[1:]+=cdf[:-1]*rates
            cdf=new
    return result


def conditional(n,m,k,g,r):
    if r<=0:return 0.
    h = np.arange(min(k,n)+1)
    long = binom.pmf(h,n,.002)*np.minimum(r/.018,1.)**(4*h)*COVER[n-h]
    p=short_rate(r)
    return long@((1-g)*binom.cdf(k-h-1,m,p)+g*binom.cdf(k-h,m,p))


def integrated(n,m,k,g,tab,radii,bad,uniform_error,bad_upper):
    h=np.arange(min(k,n)+1)
    long=binom.pmf(h,n,.002)*COVER[n-h]
    tails=tab[m,:,k-h].T
    before=tab[m,:,np.maximum(0,k-h-1)].T*(k>h)
    low,up,small,large=((1-g)*before+g*tails)@long
    adjustment=sum(conditional(n,m,k,g,r)-small for r in bad)/len(radii)
    err=uniform_error*(small-large)+bad_upper+1e-11
    return (low+up)/2+adjustment, max(0,low-err), min(1,up+err), up-low


def menu_for_n(n,long,cdf):
    # Same 1024 interval upper calibration as the known-interval benchmark.
    max_m=(1104-4*n)//3
    prev=np.zeros((max_m+1,GRID),dtype=np.int64)
    pending=np.ones(max_m+1,dtype=bool)
    unit=UNITS*SMALL
    configs=[]
    for k in range(LIMIT+1):
        curr=sum(long[n,j]*cdf[:max_m+1,k-j] for j in range(min(n,k)+1))
        for m in np.flatnonzero(pending & (curr.max(axis=1)>=unit//20)):
            jumps=curr[m]-prev[m]
            active=np.flatnonzero(jumps>0)
            g=min(1000000,min((int(unit//20-prev[m,i])*1000000)//int(jumps[i]) for i in active))
            assert g>=0
            size=max((1000000-g)*int(v)+g*int(w) for v,w in zip(prev[m],curr[m]))/(1000000*unit)
            assert size<=.05
            configs.append((int(m),k,g,size))
            pending[m]=False
        if not pending.any():break
        prev=curr
    assert not pending.any()
    return sorted(configs)


def raw_draw(rng,number,length):
    x=modulated(rng,number,length)
    typ=rng.random(number)
    j=(typ>=.002)&(typ<.002+.00998)
    phases=rng.uniform(0,2*np.pi,(j.sum(),3))
    x[j,:3]=np.cos(phases)
    if length==4:
        x[j,3]=np.cos(phases[:,0]+rng.choice([-1,1],len(phases))*np.pi/2)
    inner=typ<.002
    x[inner]=rng.uniform(-.018,.018,(inner.sum(),length))
    return x


def replay(seed,cfg,reps=20000):
    rng=np.random.default_rng(seed)
    n,m,k,g=(cfg[s] for s in ('n','m','cut','gamma_micro'))
    passed=0
    for offset in range(0,reps,100):
        size=min(reps-offset,100)
        r=select_radius(target_pilots(rng,size,.01),D)
        x=raw_draw(rng,size*n,4).reshape(size,n,4)
        y=raw_draw(rng,size*m,3).reshape(size,m,3)
        inside=np.hypot(x[:,:,0],x[:,:,3])<=D
        cube=np.abs(x).max(axis=2)<=r[:,None]
        t=cube.sum(axis=1)+(np.abs(y).max(axis=2)<=r[:,None]).sum(axis=1)
        w=winding(np.arctan2(x[:,:,0],x[:,:,3]),inside)
        passed+=int(np.sum((r>0)&w&(~(inside&~cube).any(axis=1))&
                           ((t<k)|((t==k)&(rng.random(size)<g/1e6)))))
    return dict(passed=passed,reps=reps,rate=passed/reps,
                interval95=[beta.ppf(.025,passed,reps-passed+1),beta.ppf(.975,passed+1,reps-passed)])


def main():
    protocol=(OUT/'protocol.json').read_bytes()
    config=json.loads(protocol)
    reps=config['pilot_repetitions']
    radii=draw_radii(config['seeds'][0],reps)
    bad=radii[radii<.018]
    bad_upper=beta.ppf(.995,len(bad)+1,reps-len(bad))
    uniform_error=math.sqrt(math.log(2/.005)/(2*reps))
    tab=evaluation_tables(radii)
    cells=np.arange(GRID)
    long=integer_masses(276,cells+1,DEN-GRID)
    short=integer_masses(368,cells,DEN-cells)
    cdf=(np.cumsum(short,axis=1)+(UNITS//SMALL)-1)//(UNITS//SMALL)
    rows=[]
    # At v=0 the boundary envelope includes (.98)^n times rejection at zero.
    # Monotonicity bounds all alternative powers by rejection at zero.
    first=next(n for n in range(277) if .05/.98**n>=.9)
    for n in range(first,277):
        for m,k,g,size in menu_for_n(n,long,cdf):
            power,lo,hi,width=integrated(n,m,k,g/1e6,tab,radii,bad,uniform_error,bad_upper)
            rows.append(dict(n=n,m=m,readings=96+4*n+3*m,cut=k,gamma_micro=g,
                             size_upper=size,power=power,lower99=lo,upper99=hi,
                             integration_width=width))
        if any(row['n']==n and row['lower99']>=.9 for row in rows) and n>=166:break
    first_observed=next(row for row in rows if row['power']>=.9)
    first_verified=next(row for row in rows if row['lower99']>=.9)
    earlier=max((row for row in rows if row['n']<first_verified['n']),key=lambda row:row['upper99'])
    edge=max((row for row in rows if row['n']==first_verified['n']),key=lambda row:row['m'])
    original=next(row for row in rows if (row['n'],row['m'])==(166,146))
    raw=replay(config['seeds'][1],original)
    assert raw['interval95'][0]<=original['power']<=raw['interval95'][1]
    summary=dict(protocol_sha256=hashlib.sha256(protocol).hexdigest(),reps=reps,
                 radii_quantiles=np.quantile(radii,[0,.025,.5,.975,1]).tolist(),
                 failures=int((radii==0).sum()),undercoverage=int(len(bad)),
                 bad_rate_upper_one_sided=bad_upper,DKW=uniform_error,
                 no_inner_probability=.998**32,analytic_exclusion_through=first-1,
                 original=original,first_observed=first_observed,first_verified=first_verified,
                 earlier_max_upper=earlier,budget_edge=edge,raw_check=raw,
                 rows=len(rows))
    (OUT/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (OUT/'allocations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
