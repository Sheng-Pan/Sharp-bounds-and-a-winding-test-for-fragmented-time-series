"""Additional original-null converse. The triple-law tilt is explicit here."""
from fractions import Fraction as F
from math import comb
import json

from full_interleaving_bound import (A, ALPHA, EPS, INNER_UP, OUT, SCALE, TAU,
                                     bin_masses)
from mixed_full_record_converse import coverage


def cdf_bounds(needed,p,up):
    # Bernoulli convolution with directed integer rounding; save requested rows.
    pmf=[SCALE]; out={}
    num,den=p.numerator,p.denominator
    for n in range(max(needed)+1):
        if n in needed:
            total=0; cdf=[]
            for value in pmf:
                total+=value
                cdf.append(min(total,SCALE))
            out[n]=cdf
        if n<max(needed):
            old=pmf+[0]
            pmf=[(x*(den-num)+y*num+(den-1 if up else 0))//den
                 for x,y in zip(old,[0]+pmf)]
    return out


def certify(c,lam,rectangles):
    rho=(TAU-c)/(1-c)
    g0=1-rho
    g1=g0+rho/A
    assert A*g1+(1-A)*g0==1
    rl=(1-TAU)/(1-EPS)
    rs=(1-c)/(1-EPS)
    jcube=rs*g1**3
    assert c>EPS*jcube
    b=jcube+(c-EPS*jcube)/INNER_UP
    assert jcube<=b<=c/EPS
    trunc=12
    byrow={(n,m):[(h,t,2*(n-h)+3*(m-t)) for h in range(trunc+1)
                   for t in range(trunc-h+1)] for _,n,m in rectangles}
    needed={M for triples in byrow.values() for _,_,M in triples}
    top=cdf_bounds(needed,A,True); bot=cdf_bounds(needed,A*g1,False)
    rows=[]
    for low,n,m in rectangles:
        ph=bin_masses(n,EPS);pt=bin_masses(m,EPS)
        tail=1-sum(bin_masses(n+m,EPS)[:trunc+1])
        upper=ALPHA*lam+tail
        for h,t,M in byrow[n,m]:
            factor=lam*b**(h+t)*rl**(n-h)*rs**(m-t)
            factor_lo=int(SCALE*factor)
            # Exact binomial likelihood tilting reduces the positive part
            # to a maximum of differences of two lower-tail probabilities.
            diff=max(0,max(SCALE*x-factor_lo*y for x,y in zip(top[M],bot[M])))
            upper+=ph[h]*pt[t]*F(coverage(n-h),SCALE)*F(diff,SCALE**2)
        value=-(-upper.numerator*10**9//upper.denominator)/1e9
        rows.append(dict(first_n=low,dominating_n=n,dominating_triples=m,power_upper=value))
        assert upper<F('.9'),rows[-1]
    return rows


def main():
    common=[(0,100,400),(101,130,266),(131,150,228),(151,156,200),(157,157,190)]
    assert all(m>=32+(1104-4*lo)//3 for lo,n,m in common)
    # For 158..160 under the original conditional-on-planning design, no
    # reserved triple is used as fresh evidence. Grant 157 evaluation triples.
    reserved=common+[(158,160,157)]
    assert all(m>=(1104-4*lo)//3 for lo,n,m in reserved)
    rows=certify(F('.0051'),F('5.6'),reserved)
    assert 189==32+(1104-4*158)//3
    recycled=certify(F('.00451'),F('5.95'),[(158,158,189)])
    report=dict(shared_null=dict(c='.0051',lam='5.6'),reserved=rows,
                recycled_final=dict(c='.00451',lam='5.95',row=recycled[0]),
                reserved_lower=161,fully_pooled_lower=159)
    OUT.mkdir(exist_ok=True)
    (OUT/'tilted_certificate.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
