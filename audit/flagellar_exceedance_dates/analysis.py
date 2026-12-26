"""Lag-3 natural-gap replay, one observed word per acquisition date in each arm."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linprog

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code"))
from flagellar_winding import split_cells, fit
from lag_projection import WordProjection, binomial_limits


REPS, SEED, BENCH=2000,231618,.25
model=WordProjection(2,3)
cost=np.array([w[0]*w[3] for w in model.blocks],dtype=float)


def codes(words,cut):
    return (words>=cut).astype(int) @ (2**np.arange(words.shape[1]-1,-1,-1))


@lru_cache(None)
def cp(n,k,alpha):
    return binomial_limits(n,alpha/k)


@lru_cache(None)
def interval(short,long,alpha=.05):
    # Project a simultaneous confidence set for the triple and/or quadruple laws.
    # Split error equally between data sources when both are used.
    level=alpha/(bool(short)+bool(long))
    options=dict(A_eq=model.equalities,b_eq=model.rhs,method="highs")
    if short:
        x=np.array(short)
        lo,hi=cp(sum(short),8,level)
        options.update(A_ub=model.inequalities,b_ub=np.r_[hi[x],-lo[x]])
    if long:
        x=np.array(long)
        lo,hi=cp(sum(long),16,level)
        options["bounds"]=list(zip(lo[x],hi[x]))
    low=linprog(cost,**options)
    if low.status==2: return (0.,1.)
    high=linprog(-cost,**options)
    if not(low.success and high.success): raise RuntimeError((low.message,high.message))
    return (max(0.,low.fun),min(1.,-high.fun))


def binary(counts,alpha=.05):
    k=int(cost @ counts)
    lo,hi=cp(sum(counts),1,alpha)
    return (lo[k],hi[k])


def intersection(a,b):
    lo,hi=max(a[0],b[0]),min(a[1],b[1])
    return (lo,hi) if lo<=hi else (0.,1.)


def hist(x,k): return tuple(int(i) for i in np.bincount(x,minlength=k))


def main():
    path=ROOT/"results/flagellar_winding/distal_angles.npz"
    with np.load(path,allow_pickle=False) as angles:
        pilot,held=split_cells(angles)
        threshold=fit(pilot)[0]
        keys={k.split("/")[-1]:k.split("/")[1] for k in angles if k.startswith("CC/")}
    frozen=json.loads((ROOT/"results/flagellar_winding/results.json").read_text())
    assert abs(threshold-frozen["center"])<1e-12
    dates={date:{} for date in sorted({keys[k] for k in held})}
    for cell,(s,l) in held.items():
        if len(s) and len(l):
            dates[keys[cell]][cell]=(codes(s,threshold),codes(l,threshold))
    inventory={}
    for day,cells in dates.items():
        inventory[day]=dict(all_cells=sum(keys[k]==day for k in held),paired_cells=len(cells),
                            paired_videos=len({k.split("_cell-")[0] for k in cells}),
                            shorts=sum(len(v[0]) for v in cells.values()),
                            longs=sum(len(v[1]) for v in cells.values()))
    dates={k:v for k,v in dates.items() if v}
    assert len(dates)==7 and sum(len(v) for v in dates.values())==26
    # Exact descriptive frequencies in the entire eligible archive, equal date then equal cell.
    law=[]
    for cells in dates.values():
        law.append([np.mean([np.bincount(v[t],minlength=k)/len(v[t]) for v in cells.values()],axis=0)
                    for t,k in ((0,8),(1,16))])
    mu=np.mean([v[0] for v in law],axis=0)
    q=np.mean([v[1] for v in law],axis=0)
    pre=q.reshape(8,2).sum(axis=1);suf=q.reshape(2,8).sum(axis=0)
    rng=np.random.default_rng(SEED)
    draws=[];first_log={}
    for r in range(REPS):
        days=rng.permutation(list(dates)).tolist()
        ids=[];sw=[];lw=[]
        for day in days:
            names=sorted(dates[day]);cell=names[rng.integers(len(names))]
            ss,ll=dates[day][cell]
            ids.append(cell)
            sw.append(int(rng.choice(ss)));lw.append(int(rng.choice(ll)))
        # Fixed and mixed share first three long draws; same-budget all-long uses six.
        # In the mix the remaining four dates contribute the short words.
        s,l,all_l=hist(sw[3:],8),hist(lw[:3],16),hist(lw[:6],16)
        row=dict(short4=interval(s,()),long3=interval((),l),bin3=binary(l),
                 combined=interval(s,l),combined_bin=intersection(interval(s,(),.025),binary(l,.025)),
                 long6=interval((),all_l),bin6=binary(all_l),long3_split=interval((),l,.025),
                 bin3_split=binary(l,.025))
        draws.append(row)
        if r==0:
            first_log=dict(permuted_dates=days,cell_ids=ids,short4=sw[3:],long6=lw[:6],intervals=row)
    arr={k:np.array([r[k] for r in draws]) for k in draws[0]}
    widths={k:x[:,1]-x[:,0] for k,x in arr.items()}
    def decisions(x): return (x[:,0]>BENCH).astype(int)-(x[:,1]<BENCH).astype(int)
    stats={k:dict(mean_width=v.mean(),median_width=np.median(v),mean_endpoints=arr[k].mean(axis=0).tolist(),
                  n_exclude_above=int((decisions(arr[k])>0).sum()),n_exclude_below=int((decisions(arr[k])<0).sum()))
           for k,v in widths.items()}
    pairs={}
    for a,b in [('combined','long3'),('combined','long3_split'),('combined','long6'),
                ('combined','bin3'),('combined','bin6'),('combined_bin','bin3'),('combined_bin','bin3_split'),
                ('combined_bin','bin6'),('short4','long3'),('short4','bin3')]:
        delta=widths[a]-widths[b]
        pairs[a+' vs '+b]=dict(mean_width_change=delta.mean(),mcse=delta.std(ddof=1)/np.sqrt(REPS),
                                narrower=float(np.mean(delta < -1e-9)),same=float(np.mean(abs(delta)<=1e-9)),
                                changed_decisions=int(np.sum(decisions(arr[a])!=decisions(arr[b]))))
    report=dict(reps=REPS,seed=SEED,angle_cut_radians=threshold,reference=BENCH,
                input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),inventory=inventory,
                primary=first_log,summaries=stats,paired=pairs,
                archive=dict(observed_long_event=float(cost@q),short_words=mu.tolist(),long_words=q.tolist(),
                             by_date_event={d:float(cost@v[1]) for d,v in zip(dates,law)},
                             tv_short_prefix=float(abs(mu-pre).sum()/2),tv_short_suffix=float(abs(mu-suf).sum()/2)),
                independent_unit_assumption="independent identically sampled eligible acquisition dates; donor linkage unavailable")
    Path(__file__).with_name("results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__": main()
