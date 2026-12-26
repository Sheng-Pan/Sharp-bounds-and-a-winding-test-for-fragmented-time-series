"""Direct winding-graph replay at two declared disc radii, using the original fit."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from numba import njit
from scipy.stats import binom

import hummingbird_turn_replay as hb
import replay_geometry as f
from replay_geometry import average
from soft_pairing_budget import short_cdfs, rejection_probs, MAX_SCORE

REPS=16000
DIR=hb.OUT/"winding"
DIR.mkdir(parents=True, exist_ok=True)
@njit
def root(parent,parity,x):
    bit=0
    while parent[x]!=x:
        bit^=parity[x]
        x=parent[x]
    return x,bit

@njit
def first_witness(points,draws,b):
    n=draws.shape[1]
    events=np.full(len(draws),n+1)
    for k in range(len(draws)):
        parent=np.arange(n)
        parity=np.zeros(n,np.int8)
        found=False
        for i in range(n):
            x,y=points[draws[k,i]]
            for j in range(i):
                u,v=points[draws[k,j]]
                if (x-u)**2+(y-v)**2>4*b*b:continue
                edge=0
                if (y>0)!=(v>0):
                    edge=int(x+y*(u-x)/(y-v)>0)
                ri,pi=root(parent,parity,i);rj,pj=root(parent,parity,j)
                if ri==rj:
                    if pi^pj!=edge:found=True;break
                else:
                    parent[rj]=ri;parity[rj]=edge^pi^pj
            if found:
                events[k]=i+1;break
    return events

def build_frame(groups,cfg):
    """Uniform bird, uniform trial, then uniform complete start; split runs before pooling."""
    rr=[];cloud=[];weight=[]
    for bird,trials in groups.items():
        for x in trials:
            segments=[v[np.isfinite(v)] for v in np.split(x,np.flatnonzero(~np.isfinite(x)))]
            wins=[f.windows((v-cfg["center"])/cfg["scale"],cfg["step"]) for v in segments if len(v)>3*cfg["step"]]
            starts=sum(map(len,wins))
            if not starts:raise ValueError("Trial has no complete start")
            for w in wins:
                z=f.cat_rates(w,cfg,True);pts=w[:,[0,3]].copy()
                prob=len(w)/(len(groups)*len(trials)*starts)
                rr.append(z); cloud.append(pts);weight.append(np.full(len(w),prob/len(w)))
    weights=np.concatenate(weight);points=np.vstack(cloud)
    assert abs(weights.sum()-1)<1e-12
    r={k:np.average([a[k] for a in rr],axis=0,weights=[a.sum() for a in weight]).tolist() for k in ["theta","scores","template","sectors"]}
    ext=np.sum(points**2,axis=1)>cfg["radius"]**2
    return r,points[ext],weights[ext]/weights[ext].sum()

def coverage(points,weights,b,seed):
    rng=np.random.default_rng(seed)
    cum=np.zeros(max(f.N)+2)
    for _ in range(REPS//1000):
        draws=rng.choice(len(points),size=(1000,max(f.N)),p=weights)
        cum+=np.bincount(first_witness(points,draws,b),minlength=len(cum))
    return np.cumsum(cum[:-1])/REPS

def power(r,menu,method,cover):
    n,m,k,g,_=menu
    pos,dbl=(sum(r["scores"][1:]),r["scores"][2]) if method=="pair" else (r["template"],r["template"])
    cdf=short_cdfs(m.max(),pos,dbl)[:,:,0]
    nn=np.arange(n.max()+1)[:,None];h=np.arange(MAX_SCORE//3+1)
    mass=binom.pmf(h,nn,r["theta"])*cover[np.maximum(0,nn-h)]
    return rejection_probs(n,m,k,g,cdf,mass)

def run(mode):
    base=json.loads((hb.OUT/"frozen.json").read_text())
    path=DIR/"frozen.json"
    z=ZipFile(hb.ZIP)
    blocks={}
    for n in base["files"]:
        x=hb.raw(z,n);a=(len(x)-64)//2
        blocks.setdefault(n.split("/")[2],[]).append(x[a:a+64])
    # Bound the 2 x 5 held-out winding CDFs simultaneously with DKW.
    epsilon=np.sqrt(np.log(2*10/.05)/(2*REPS))
    if mode=="freeze":
        data={}
        for d in [.65,.45]:
            cfg=dict(base);cfg["radius"]=d;cfg["offset"]=.99*d
            # Sector counts are unused by the direct winding witness.
            cfg["shell"]=[1.001*d,1.97*d];cfg["sector_fraction"]=1.
            raw=np.concatenate(sum(blocks.values(),[]));norm=(raw-cfg["center"])/cfg["scale"]
            cfg["reference"]=np.mean(norm[:,None]**2+norm**2<=d*d)
            cfg["tau"]=min(.02,.25*cfg["reference"])
            r,pts,w=build_frame(blocks,cfg)
            cover=coverage(pts,w,cfg["offset"],175177)
            cfg["pilot"]=r;cfg["designs"]={}
            for method in f.METHODS:
                menu=hb.make_menu(cfg,method);p=power(r,menu,method,cover)
                ok=np.flatnonzero(p>=.95)
                if len(ok):
                    n=menu[0][ok[0]];idx=ok[menu[0][ok]==n];i=idx[np.argmax(p[idx])]
                else:i=np.argmax(p)
                cfg["designs"][method]=hb.row(menu,p,i)
            data[str(d)]=cfg
        with path.open("x") as dest:json.dump(data,dest,indent=2)
        return
    files=[n for n in z.namelist() if n.startswith("Data/Digitized_Points/") and n.lower().endswith("xyzpts.csv") and n.split("/")[2] not in hb.PILOT_IDS]
    groups={}
    for n in files:
        bird,trial=n.split("/")[2:4]
        cond=trial.split("-")[0]
        groups.setdefault(cond,{}).setdefault(bird,[]).append(hb.raw(z,n))
    ans={}
    for d,cfg in json.loads(path.read_text()).items():
        ans[d]={}
        menus={m:hb.make_menu(cfg,m) for m in f.METHODS}
        for cond,group in groups.items():
            r,pts,w=build_frame(group,cfg);cover=coverage(pts,w,cfg["offset"],1000+int(cond))
            methods={}
            for method,menu in menus.items():
                p=power(r,menu,method,cover)
                lo=power(r,menu,method,np.maximum(0,cover-epsilon))
                hi=power(r,menu,method,np.minimum(1,cover+epsilon))
                rule=cfg["designs"][method]
                i=int(np.flatnonzero((menu[0]==rule["n"])&(menu[1]==rule["m"]))[0])
                ix=np.flatnonzero(lo>=.90)
                methods[method]=dict(frozen=hb.row(menu,p,i),interval=[lo[i],hi[i]],
                                     conservative_frontier=hb.row(menu,p,ix[0]) if len(ix) else None)
            ans[d][cond]=dict(rates=r,methods=methods)
    (DIR/"validation.json").write_text(json.dumps(ans,indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=["freeze","replay"])
    run(parser.parse_args().mode)
