"""Budgeted replay on raw hummingbird wingtip coordinates, using birds 175 and 177 for design."""
import argparse
import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import binom

import replay_geometry as f
from learned_pairing_freeze import fit
from replay_geometry import average
from soft_pairing_budget import calibrate, rejection_probs, short_cdfs, MAX_SCORE

from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/"results"/"hummingbird_turn"
ZIP=OUT/"Data.zip"
STEP=2
PILOT_IDS=("175","177")
ALLOCS=[(n,m) for n in f.N for m in range((1200-256-4*n)//3+1)]
NS,MS=np.array(ALLOCS).T.copy()

def raw(z,path):
    with z.open(path) as source:
        return forewing_sweep(pd.read_csv(source))

def forewing_sweep(t):
    """Bilateral shoulder-to-tip sweep projected on the horizontal body heading."""
    def xyz(i):
        return t[[f"pt{i}_{axis}" for axis in "XYZ"]].to_numpy()
    head=xyz(7)-xyz(8)
    unit=head[:,:2]/np.linalg.norm(head[:,:2],axis=1)[:,None]
    projections=[]
    for shoulder,tip in [(1,2),(4,5)]:
        wing=xyz(tip)-xyz(shoulder)
        projections.append((wing[:,:2]*unit).sum(axis=1)/np.linalg.norm(wing,axis=1))
    return np.mean(projections,axis=0)

def grid(blocks):
    x=np.concatenate(blocks)
    scale=(np.quantile(x,.95)-np.quantile(x,.05))/2
    options=[]
    for quant in [.4,.5,.6,.7]:
        center=np.quantile(x,quant); norm=(x-center)/scale
        windows=[f.windows((b-center)/scale,STEP) for b in blocks]
        w=np.concatenate(windows)
        coef=fit(np.vstack([w[:,:3],w[:,1:]]))
        for d in [.35,.45,.55,.65]:
            ref=np.mean(norm[:,None]**2+norm**2<=d*d)
            tau=min(.02,.25*ref)
            for lo,hi in [(1.001*d,1.97*d),(.65,1.15),(.75,1.20),(.8,1.1),(.65,1.05)]:
                for width in [1.,.75,.5]:
                    angle=np.pi/6*(1+width)
                    chord=max(np.sqrt(a*a+b*b-2*a*b*np.cos(angle)) for a in [lo,hi] for b in [lo,hi])
                    if lo<=d or chord>=1.98*d:continue
                    cfg=dict(center=center,scale=scale,radius=d,offset=.99*d,
                             shell=[lo,hi],sector_fraction=width,step=STEP,tau=tau,reference=ref,
                             coefficients=coef.tolist())
                    r=average([f.cat_rates(v,cfg,True) for v in windows])
                    score=r["scores"][1]+2*r["scores"][2]
                    # Require an observable perimeter and half of the 2% benchmark.
                    key=(min(r["sectors"])>0 and tau>=.01,
                         min(tau-r["theta"],tau-score),min(r["sectors"]),tau)
                    options.append((key,cfg,r))
    return max(options,key=lambda v:v[0])[1:]

def make_menu(cfg,method):
    if method=="long":
        ns=f.N.copy();ms=np.zeros_like(ns)
    else:
        ns,ms=NS,MS
    tau=cfg["tau"]
    if method=="pair":
        edges=np.linspace(0,tau/2,257);pos=tau-edges[1:];double=edges[:-1]
    else:pos=double=np.array([tau/2])
    cdf=short_cdfs(ms.max(),pos,double)
    h=np.arange(MAX_SCORE//3+1)
    mass=binom.pmf(h,np.arange(ns.max()+1)[:,None],tau)
    cut,g,envelope=calibrate(ns,ms,cdf,mass)
    assert np.all(cut>=0) and envelope.max()<.05
    return ns,ms,cut,g,envelope

def power(r,menu,method):
    n,m,k,g,_=menu
    t=r["theta"]
    cover=f.winding_cover(np.array(r["sectors"])/(1-t))
    pos,dbl=(sum(r["scores"][1:]),r["scores"][2]) if method=="pair" else (r["template"],r["template"])
    cdf=short_cdfs(m.max(),pos,dbl)[:,:,0]
    nn=np.arange(n.max()+1)[:,None];h=np.arange(MAX_SCORE//3+1)
    mass=binom.pmf(h,nn,t)*cover[np.maximum(0,nn-h)]
    return rejection_probs(n,m,k,g,cdf,mass)

def row(menu,p,i):
    n,m,k,g,env=menu
    return dict(n=int(n[i]),m=int(m[i]),gamma=float(g[i]),cutoff=int(k[i]),size_bound=float(env[i]),
                readings=int(256+4*n[i]+3*m[i]),power=float(p[i]))

def main(mode):
    dest=OUT/"frozen.json"
    with ZipFile(ZIP) as z:
        files=sorted(n for n in z.namelist() if n.startswith("Data/Digitized_Points/") and n.lower().endswith("xyzpts.csv"))
        def identity(n):
            bird,trial=n.split("/")[2:4]
            # Bird 177's hover folders use 0; the source filenames use condition 1.
            return bird,("1-"+trial[2:] if trial.startswith("0-") else trial)
        if mode=="freeze":
            pilot=[n for n in files if identity(n)[0] in PILOT_IDS and identity(n)[1] in ["1-1","1-2"]]
            assert len(pilot)==4
            blocks=[]
            for n in pilot:
                x=raw(z,n);a=(len(x)-64)//2;blocks.append(x[a:a+64])
            assert np.isfinite(blocks).all()
            cfg,r=grid(blocks);cfg.update(pilot=r,files=pilot,designs={},sha256=hashlib.sha256(ZIP.read_bytes()).hexdigest())
            for method in f.METHODS:
                menu=make_menu(cfg,method);p=power(r,menu,method)
                ok=np.flatnonzero(p>=.95)
                if len(ok):
                    n=menu[0][ok[0]];ids=ok[menu[0][ok]==n];i=ids[np.argmax(p[ids])]
                else:i=np.argmax(p)
                cfg["designs"][method]=dict(planned95=bool(len(ok)),**row(menu,p,i))
            with dest.open("x") as w:json.dump(cfg,w,indent=2)
            return
        cfg=json.loads(dest.read_text()); assert hashlib.sha256(ZIP.read_bytes()).hexdigest()==cfg["sha256"]
        menus={m:make_menu(cfg,m) for m in f.METHODS}
        data={};missing=[]
        for n in files:
            bird,trial=identity(n)
            if bird in PILOT_IDS:continue
            x=raw(z,n)
            # All contiguous finite runs; weight starts uniformly within each trial.
            runs=np.split(x,np.flatnonzero(~np.isfinite(x)))
            rates=[]
            for run in runs:
                run=run[np.isfinite(run)]
                if len(run)>3*STEP:
                    w=f.windows((run-cfg["center"])/cfg["scale"],STEP)
                    rates.append(f.cat_rates(w,cfg,True))
            if not rates:missing.append(n);continue
            lengths=[r["starts"] for r in rates]
            rr={k:np.average([r[k] for r in rates],axis=0,weights=lengths).tolist() for k in rates[0] if k!="starts"}
            rr["starts"]=sum(lengths)
            data.setdefault(trial.split("-")[0],{}).setdefault(bird,[]).append(rr)
        output={"missing":missing,"conditions":{}}
        for cond,records in data.items():
            animals={b:average(v) for b,v in records.items()};pool=average(list(animals.values()));res={}
            for method,menu in menus.items():
                p=power(pool,menu,method);old=cfg["designs"][method]
                i=np.flatnonzero((menu[0]==old["n"])&(menu[1]==old["m"]))[0]
                ok=np.flatnonzero(p>=.9)
                res[method]=dict(frozen=row(menu,p,i),frontier=row(menu,p,ok[0]) if len(ok) else None,maximum=float(max(p)))
            output["conditions"][cond]=dict(birds=animals,n_trials=sum(map(len,records.values())),starts=sum(r["starts"] for v in records.values() for r in v),pool=pool,methods=res)
        (OUT/"validation.json").write_text(json.dumps(output,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["freeze","replay"])
    main(p.parse_args().mode)
