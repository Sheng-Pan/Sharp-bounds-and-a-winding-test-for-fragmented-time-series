"""Secondary budget-cap analysis of the same frozen rules, permitting unused readings."""
import json

import numpy as np
from scipy.stats import binom

from conditional_pairing_budget import pairing
from learned_pairing_freeze import OUT
from learned_pairing_validate import read
from primary_entry_budget import ALPHA,COVER,LOW,TAU,TARGET,score_grid


def pair_power(n,ms,k,g,rates):
    pos, double, _ = rates
    h = np.arange(k.max()+1)
    count = k[:,None]-h
    p = (pos-double)/(1-double)
    gate = binom.cdf(count-1,ms[:,None],p)+g[:,None]*binom.pmf(count,ms[:,None],p)
    return (1-double)**ms*(gate@(binom.pmf(h,n,LOW)*COVER[n-h]))


def weighted_powers(n,ms,rates):
    values,h,a = score_grid()
    null = binom.pmf(h,n,TAU)*binom.pmf(a,ms[:,None],TAU/2)
    # Distinct grid values in this experiment; ties would require grouped randomization.
    assert np.all(np.diff(values)>0)
    cdf = np.cumsum(null,axis=1)
    k = np.argmax(cdf>=ALPHA,axis=1)
    ix = np.arange(len(ms))
    g = np.clip(1-(cdf[ix,k]-ALPHA)/null[ix,k],0,1)
    reject = (values<values[k,None]) + g[:,None]*(values==values[k,None])
    long = binom.pmf(h,n,LOW)*COVER[np.maximum(0,n-h)]
    return (long*binom.pmf(a,ms[:,None],rates[2])*reject).sum(axis=1)


def first(rule,cap,rates):
    for n in range(1,cap//4+1):
        if COVER[n]<TARGET:
            continue
        ms = np.arange((cap-4*n)//3+1)
        if rule=="weighted":
            powers = weighted_powers(n,ms,rates)
        else:
            # Relax the composite size constraint to its two endpoints first.
            # All exact cutoffs are initial segments of the same randomized ordering.
            _,k,g = pairing(n,ms,False)
            valid = pair_power(n,ms,k,g,rates)>=TARGET-1e-12
            ms = ms[valid]
            if not len(ms):
                continue
            power_parts = []
            for i in range(0,len(ms),16):
                chunk = ms[i:i+16]
                _,k,g = pairing(n,chunk)
                power_parts.append(pair_power(n,chunk,k,g,rates))
            powers = np.concatenate(power_parts)
        ix = np.flatnonzero(powers>=TARGET)
        if ix.size:
            j = ix[0]
            return dict(n=n,m=int(ms[j]),power=float(powers[j]),test_readings=int(4*n+3*ms[j]))
    raise ValueError("No feasible design")


def main():
    f=read("validation.json")
    assert f["certificate"]["undecided"]==0
    outer=np.array(f["stress_empirical"]["rates"])
    scenarios={}
    for frac in (0,.01,1):
        rates=LOW*np.array([[1.],[0.],[1.]])+(1-LOW)*frac*outer
        scenarios[frac]={}
        for rule,cap in (("weighted",1200),("pairing",1104)):
            cache={}
            rows=[]
            for i in (2,1,0):
                r=tuple(rates[:,i])
                if r not in cache:
                    cache[r]=first(rule,cap,r)
                rows.append(cache[r])
            scenarios[frac][rule]=rows
        print(frac,scenarios[frac],flush=True)
    (OUT/"cap.json").write_text(json.dumps(scenarios,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

