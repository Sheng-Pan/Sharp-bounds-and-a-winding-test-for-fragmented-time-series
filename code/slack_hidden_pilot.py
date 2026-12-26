"""Freeze (--mode freeze), then replay a pilot-only allocation map on the slack factorial."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction
from math import comb, factorial
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import binom
from slack_correction_factorial import ALLOCS, OUT as PRIOR, run_eval, TAU, LOW, D
from slack_race_factorial import certified_size, plan, race_power
from soft_pairing_budget import frozen_menu_id, verify_frozen_menu

OUT = PRIOR.parent / "slack_hidden_pilot"
PROTOCOL = OUT / "protocol.json"
FROZEN = OUT / "frozen.json"
CFG = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
GS, RS = CFG["grid_g"], CFG["grid_r"]
METHODS = ["long", "weighted", "race"]
LARGE = (276, 0)
STOP = (0, 0)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stratum(gcount, zcount):
    if gcount == 0:
        return 0
    if gcount <= 7:
        return 1
    return 2 + 4*int(gcount >= 20) + min(3, zcount)


def select(pilot, method, frozen):
    """Only the observed pilot and the static lookup enter this decision."""
    if pilot.shape != (32,3):
        raise ValueError("expected 32 planning triples")
    dynamic = np.ptp(pilot,axis=1)>1.e-10
    magnitude = abs(pilot[:,0])
    z = np.count_nonzero(~dynamic & (magnitude>D/np.sqrt(2)) & (magnitude<=D))
    group = stratum(int(dynamic.sum()), int(z))
    return tuple(frozen["methods"][method]["allocations"][group])


def planning_weights(g, r):
    # Design calculation: conditional binomial given the number of harmonic triples.
    z = np.arange(33)
    result = np.zeros(10)
    for x, gx in enumerate(binom.pmf(z,32,g)):
        for y, prob in enumerate(binom.pmf(z[:33-x],32-x,r/(1-g))):
            result[stratum(x,y)] += gx*prob
    assert abs(result.sum()-1)<2.e-14
    return result


def exact_planning_weights(g, r):
    g,r = Fraction(str(g)),Fraction(str(r))
    result = [Fraction(0) for _ in range(10)]
    for x in range(33):
        for y in range(33-x):
            mass = comb(32,x)*comb(32-x,y)*g**x*r**y*(1-g-r)**(32-x-y)
            result[stratum(x,y)] += mass
    assert sum(result) == 1
    return np.array(result, dtype=float)


def candidates():
    old=json.loads((PRIOR/'results.json').read_text())
    designs={(v["n"],v["m"]) for v in old if v["rule"] in METHODS and v["n"]<=276}
    for n in {p[0] for p in designs}|{276}:
        designs.update([(n,0),(n,(1104-4*n)//3)])
    return sorted(designs)


def menu(designs, method):
    n,m=np.array(designs).T
    if method=="long":
        k=binom.ppf(.05,n,TAU).astype(int)
        # Exactly floor the randomization probability in units of 10^-12.
        coins=[]
        for size,cut in zip(n.tolist(),k.tolist()):
            below=sum(comb(size,h)*49**(size-h) for h in range(cut))
            atom=comb(size,cut)*49**(size-cut)
            num=50**size-20*below
            units=(num*10**12)//(20*atom)
            coin=units/10**12
            if Fraction(coin)>Fraction(num,20*atom):
                coin=np.nextafter(coin,0.)
            coins.append(coin)
        return n,m,k,np.array(coins)
    with np.load(ALLOCS) as f:
        ix={(int(a),int(b)):i for i,(a,b) in enumerate(zip(f['n'],f['m']))}
        use=np.array([ix[d] for d in designs])
        return n,m,f['k'][use],f['g'][use]


def conditional(arr, method, theta, r, g):
    # Previous routines include pilot success. Here we integrate the pilot separately.
    unc,w=run_eval(arr,'weighted' if method=='race' else method,theta,r,g)
    if method=='race':
        unc=race_power(arr,theta,r,g)
    return unc/(1.0 if method=='long' else 1-(1-g)**32),w


def solve_policy(method):
    designs=[d for d in candidates() if method!='long' or d[1]==0]
    arr=menu(designs,method)
    n,m=arr[:2]
    N=len(n)
    laws=[(g,r) for g in GS[:2] for r in RS]
    pilot=np.array([planning_weights(g,r) for g,r in laws])
    benefit=np.array([conditional(arr,method,LOW,r,g)[0] for g,r in laws])
    forced=pilot[:,1]+(pilot[:,0] if method=='long' else 0.)
    guaranteed=forced*benefit[:,designs.index(LARGE)]
    # Binary decision variables: one allocation per nontrivial pilot stratum.
    rows=[]; lb=[]; ub=[]
    def add(mat,lo,hi):
        rows.append(mat.ravel());lb.append(lo);ub.append(hi)
    for j in range(8):
        mat=np.zeros((8,N));mat[j]=1;add(mat,1,1)
    for w,power,offset in zip(pilot[:,2:],benefit,guaranteed):
        add(10000*w[:,None]*power,10000*(.90001-offset),np.inf)
    for j,k in [(1,0),(2,1),(3,2),(5,4),(6,5),(7,6)]+[(a,a+4) for a in range(4)]:
        mat=np.zeros((8,N));mat[j]=n;mat[k]=-n;add(mat,0,np.inf)
    obj=(pilot[:,2:].mean(axis=0)[:,None]*(n+1.e-5*m)).ravel()
    cons=LinearConstraint(np.array(rows),np.array(lb),np.array(ub))
    fit=milp(obj,integrality=np.ones(8*N),bounds=Bounds(0,1),constraints=cons,
             options={"time_limit":50,"mip_rel_gap":1.e-5})
    if fit.x is None:
        raise RuntimeError(fit.message)
    use=np.argmax(fit.x.reshape(8,N),axis=1)
    power=(pilot[:,2:]*benefit[:,use]).sum(axis=1)+guaranteed
    assert np.min(power)>=.90001-1.e-9
    chosen=[LARGE if method=='long' else STOP,LARGE]+[designs[i] for i in use]
    return dict(allocations=chosen,mip_gap=fit.mip_gap,solver_status=fit.message,
                minimum_training_power=min(power),candidate_count=N)


def freeze():
    if FROZEN.exists():
        raise FileExistsError("the frozen policy already exists")
    obj=dict(protocol_sha256=digest(PROTOCOL), archive_sha256=frozen_menu_id(ALLOCS),
             prior_results_sha256=digest(PRIOR/'results.json'),methods={})
    for method in METHODS:
        obj['methods'][method]=solve_policy(method)
        print(method,obj['methods'][method],flush=True)
    FROZEN.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
    print('frozen',digest(FROZEN),flush=True)


def replay():
    frozen=json.loads(FROZEN.read_text())
    assert frozen['protocol_sha256']==digest(PROTOCOL)
    verify_frozen_menu(ALLOCS, frozen['archive_sha256'])
    outcomes={}
    certs={}
    results=[]
    for method in METHODS:
        decisions=[tuple(x) for x in frozen['methods'][method]['allocations']]
        designs=sorted(set(decisions)-{STOP})
        arr=menu(designs,method)
        if method!='long':
            for n,m,k,gamma in zip(*arr):
                key=f'{n}+{m}'
                if key not in certs:certs[key]=certified_size(int(n),int(m),int(k),float(gamma))
        for g in GS:
            for r in RS:
                w=exact_planning_weights(g,r)
                assert np.max(abs(w-planning_weights(g,r)))<1.e-13
                alt,witness=conditional(arr,method,LOW,r,g)
                boundary,_=conditional(arr,method,TAU,r,g)
                records=[]
                for j,d in enumerate(decisions):
                    i=designs.index(d) if d!=STOP else None
                    records.append([d[0],d[1],alt[i] if i is not None else 0,
                                     boundary[i] if i is not None else 0,witness[i] if i is not None else 0])
                records=np.array(records)
                outcomes[g,r,method]=records
                en,em,p,b,wit=w@records
                assert all(96+4*x+3*y<=1200 for x,y in decisions)
                assert b<=.05+1.e-12
                if g>=.3:assert p>=.90
                results.append(dict(g=g,r=r,method=method,power=p,mean_long=en,mean_short=em,
                    mean_readings=96+4*en+3*em,boundary=b,witness=wit,stopped=w[0] if STOP in decisions else 0.))
    with (OUT/'unconditional.csv').open('w',newline='',encoding='utf-8-sig') as s:
        writer=csv.DictWriter(s,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    rng=np.random.default_rng(381203)
    # Fresh raw pilot draws; integrate future outcomes conditional on the actual lookup.
    support=np.vstack([np.cos(np.pi/12+np.arange(12)[:,None]*np.pi/6+np.arange(3)*np.pi/6),
                       np.zeros(3),np.full(3,.55),np.full(3,.71)])
    checks=[]
    for g in GS:
        for r in RS:
            totals=np.zeros(10,dtype=int)
            for block in range(10):
                raw=support[rng.choice(15,(10000,32),p=np.r_[np.full(12,g/12),LOW,r,1-g-LOW-r])]
                active=np.ptp(raw,axis=2)>1.e-10
                G=active.sum(axis=1); mag=abs(raw[:,:,0])
                Z=((~active)&(mag>D/np.sqrt(2))&(mag<=D)).sum(axis=1)
                index=np.where(G==0,0,np.where(G<=7,1,2+4*(G>=20)+np.minimum(3,Z)))
                totals+=np.bincount(index,minlength=10)
                for i in range(3):
                    assert (plan(raw[i]) is None)==(index[i]==0)
                    for method in METHODS:
                        assert select(raw[i],method,frozen)==tuple(frozen['methods'][method]['allocations'][index[i]])
            prob=totals/totals.sum()
            true=exact_planning_weights(g,r)
            for method in METHODS:
                vals=outcomes[g,r,method][:,[0,2]]
                got=prob@vals; expected=true@vals
                se=np.sqrt(true@((vals-expected)**2)/totals.sum())
                assert np.all(abs(got-expected)<6*se+1.e-10)
                checks.append(dict(g=g,r=r,method=method,replications=int(totals.sum()),
                                   mean_long=got[0],power=got[1],se_n=se[0],se_power=se[1]))
    (OUT/'checks.json').write_text(json.dumps(dict(frozen_sha256=digest(FROZEN),
            certificates=certs,raw_pilot_checks=checks),indent=2)+'\n')
    for g in GS:
        for r in RS:
            print(g,r,[(x['method'],round(x['mean_long'],3),round(x['power']*100,5))
                        for x in results if x['g']==g and x['r']==r])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['freeze','replay'])
    if parser.parse_args().mode=='freeze':freeze()
    else:replay()
