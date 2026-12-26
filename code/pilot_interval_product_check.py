"""Order-statistic integration at 100% interleaving, resolving the last integer."""
import json
import math
from math import comb

import numpy as np
from scipy.special import roots_legendre
from scipy.stats import binom

from pilot_interval_grid import OUT, D, COVER, LIMIT


def product_pilot():
    q=2*math.asin(D/math.sqrt(2))/math.pi
    inner_q=2*math.asin(.018)/math.pi
    weights=np.zeros(96)
    atom=0.
    for count in range(33):
        N=96-3*count
        for ell in range(N+1):
            mass=binom.pmf(count,32,.002)*binom.pmf(ell,N,q)
            rank=(ell+3*count+1)//2-3*count
            if rank<=0:
                atom+=mass
            else:
                # Rank in a random ell-subset of 96 iid uniforms.
                for j in range(rank,96-ell+rank+1):
                    weights[j-1]+=mass*(comb(j-1,rank-1)*comb(96-j,ell-rank)/comb(96,ell))
    assert abs(atom+weights.sum()-1)<1e-13
    bad=atom+weights@binom.sf(np.arange(96),96,inner_q/q)
    return q,atom,weights,bad


def powers(order,menu,law):
    ns,ms,k,g=menu
    q,atom,weights,bad=law
    x,w=roots_legendre(order)
    x=(x+1)/2
    density=weights@(96*binom.pmf(np.arange(96)[:,None],95,x))
    w=np.r_[atom,w*density/2]
    x=np.r_[0.,x]
    assert abs(w.sum()-1)<1e-12
    p=.002+.998*(q*x)**3
    cdf=np.ones((LIMIT+1,len(x)))
    table=[]
    for m in range(ms.max()+1):
        table.append(cdf@w)
        nxt=cdf*(1-p); nxt[1:]+=cdf[:-1]*p; cdf=nxt
    table=np.array(table)
    out=np.zeros(len(ns))
    for h in range(LIMIT+1):
        mass=binom.pmf(h,ns,.002)*COVER[ns-h]
        out+=mass*((k>h)*(1-g)*table[ms,np.maximum(0,k-h-1)]+
                   (k>=h)*g*table[ms,np.maximum(0,k-h)])
    return out


def main():
    a=np.load(OUT/'allocations.npz')
    menu=a['n'],a['m'],a['cut'],a['gamma_micro']/1e6
    law=product_pilot()
    p=powers(384,menu,law)
    check=powers(512,menu,law)
    diff=float(np.max(abs(p-check)))
    assert diff<1e-12 and 3*max(menu[1])+95<2*384
    margin=law[-1]+1e-10
    lower=a['lower99'].copy(); upper=a['upper99'].copy(); power=a['power'].copy()
    lower[-1]=p-margin;upper[-1]=p+margin;power[-1]=p
    i=np.flatnonzero(lower.min(axis=0)>=.9)[0]
    ns,ms=menu[:2]
    results=json.loads((OUT/'results.json').read_text())
    def record(j,idx):
        return dict(n=int(ns[idx]),m=int(ms[idx]),cost=int(96+4*ns[idx]+3*ms[idx]),
                    power=power[j,idx],lo=lower[j,idx],hi=upper[j,idx])
    rows=results['rows']; j=len(rows)-1
    f=np.flatnonzero(lower[j]>=.9)[0]; fixed=np.flatnonzero((ns==166)&(ms==146))[0]
    product=dict(first=record(j,f),fixed=record(j,fixed),
                 best_smaller_n=float(upper[j,ns<ns[f]].max()),best_earlier=float(upper[j,:f].max()),
                 rare_pilot_upper=law[-1],quadrature_discrepancy=diff)
    summary=dict(product=product,common=[record(j,i) for j in range(len(rows))],
                 best_smaller_common_n=float(upper.min(axis=0)[ns<ns[i]].max()))
    (OUT/'product_check.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
