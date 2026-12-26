"""Fixed-budget lower bounds at full interleaving. Tests see coordinates only."""
import json
from fractions import Fraction as F
from math import comb
from pathlib import Path

from functools import lru_cache
from mixed_full_record_converse import W_HI, W_LO, brackets

OUT=Path(__file__).resolve().parents[1]/'results/full_interleaving_bound'
EPS,TAU,ALPHA=F('.002'),F('.02'),F('.05')
A=F('.45046')
ACTIVE=2*A*(1-EPS)
INNER_UP=EPS+(1-EPS)*F('.01147')**3
SCALE=10**18

def ratios(c):
    base=(1-c)/(1-EPS)
    s=(TAU-c)/((1-c)*A)
    return base,base+(c-base*EPS)/INNER_UP,base*(1-s)


@lru_cache(None)
def bin_masses(n,p):
    den=p.denominator**n
    return tuple(F(comb(n,k)*p.numerator**k*(p.denominator-p.numerator)**(n-k),den)
                 for k in range(n+1))


def matched_upper(n):
    # Exact NP upper relaxing the witness. Under P, larger K is more favorable.
    p=bin_masses(n,ACTIVE)
    _,_,retained=ratios(EPS)
    size=power=F(0)
    for k in range(n,-1,-1):
        cost=p[k]*retained**k
        coin=min(F(1),(ALPHA-size)/cost)
        power+=coin*p[k]
        size+=coin*cost
        if size==ALPHA:
            return power,k,coin
    raise ArithmeticError("no critical count")


def coverage_lower(n):
    if n*W_LO<=1:return F(0)
    return max(F(0),sum((-1)**j*comb(n,j)*(1-j*(W_HI if j%2==0 else W_LO))**(n-1)
                         for j in range(10)))


def matched_class_achievable(n):
    # Only for the smaller null class whose triples match P (and any no-loop null).
    a=F('.45047')
    p=2*a*(1-EPS)
    qa=p-2*(TAU-EPS)
    qb=1-p+(INNER_UP-EPS)
    successes=bin_masses(n,p)
    budget=ALPHA
    power=F(0)
    for k in range(n,-1,-1):
        cost=comb(n,k)*qa**k*qb**(n-k)
        coin=min(F(1),budget/cost)
        power+=coin*successes[k]
        budget-=coin*cost
        if budget==0:break
    witness=sum(ph*coverage_lower(n-h) for h,ph in enumerate(bin_masses(n,EPS)))
    return dict(critical_count=k,coin=float(coin),size_upper=float(ALPHA-budget),
                power_before_witness=float(power),witness_lower=float(witness),
                power_lower=float(power+witness-1))


def main():
    from mpmath import iv
    brackets()
    for rank,direction in [('0.45046','below'),('0.45047','above')]:
        value=iv.sin(iv.mpf(rank)*iv.pi/2)
        assert value<iv.mpf('.65') if direction=='below' else value>iv.mpf('.65')
    assert iv.mpf('.036')/(iv.pi*iv.sqrt(1-iv.mpf('.018')**2))<iv.mpf('.01147')
    matched=matched_upper(78)
    restricted=matched_class_achievable(79)
    assert matched[0]<F('.9') and restricted['power_lower']>.9
    def rounded_up(x):return -(-x.numerator*10**9//x.denominator)/1e9
    report=dict(matched_null=dict(a=str(A),switch=str((TAU-EPS)/((1-EPS)*A)),
                                  power_upper_at_78=rounded_up(matched[0]),
                                  np_boundary=matched[1],necessary_n=79),
                restricted_class_at_79=restricted,
                achieved_grid_n=219,achieved_grid_m=17)
    OUT.mkdir(exist_ok=True)
    (OUT/'certificate.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
