"""Transport the frozen small-disc designs to fresh trial files and separate escape data."""
import argparse
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile
import numpy as np
from scipy.io import loadmat

import hummingbird_turn_replay as hb
import hummingbird_winding as geom
import replay_geometry as frame

rng=np.random.default_rng(20261216)

def observed_scores(x,cfg):
    d=cfg["radius"];s=cfg["step"]
    x=(x-cfg["center"])/cfg["scale"];w=frame.windows(x,s)
    left,right=np.array(cfg["coefficients"])
    def choose(a,b):
        l=abs(left[0]+left[1]*a+left[2]*b);r=abs(right[0]+right[1]*a+right[2]*b)
        return (l>=r)|((l<=d)&(r<=d))
    def parts(q):
        a,b,c=q.T;return (choose(b,c)&(abs(a)<=d)).astype(int),(~choose(a,b)&(abs(c)<=d)).astype(int)
    def alarm(q):
        a,b,c=abs(q.T);return ((a<d+.02)&(c-b<.025))|((c<d+.02)&(a-b<.025))
    l,r=parts(w[:,:3]);l2,r2=parts(w[:,1:])
    cp=l+r;cs=l2+r2;cp[:s]=2*l[:s];cs[-s:]=2*r2[-s:]
    return w[:,[0,3]],np.stack((cp,cs),axis=1),np.stack((alarm(w[:,:3]),alarm(w[:,1:])),axis=1)

def one_draw(groups,cfg):
    trials=[[observed_scores(x,cfg) for x in xs] for xs in groups.values()]
    def draw():
        b=trials[rng.integers(len(trials))];xyz,cp,binary=b[rng.integers(len(b))]
        i=rng.integers(len(xyz));role=rng.integers(2)
        return xyz[i],cp[i,role],binary[i,role]
    rules=cfg["designs"]; n=max(r["n"] for r in rules.values());m=max(r["m"] for r in rules.values())
    long=np.array([draw()[0] for _ in range(n)]);sh=[draw() for _ in range(m)];coin=rng.uniform()
    res={}
    for meth,r in rules.items():
        ep=long[:r["n"]];hit=np.linalg.norm(ep,axis=1)<=cfg["radius"];ext=ep[~hit]
        witness=bool(len(ext)>0 and geom.first_witness(ext,np.arange(len(ext))[None,:],cfg["offset"])[0]<=len(ext))
        sc=3*sum(hit)+sum(s[1] if meth=="pair" else 2*s[2] for s in sh[:r["m"]])
        res[meth]=dict(entries=int(sum(hit)),total_score=int(sc),witness=witness,coin=coin,reject=bool(witness and (sc<r["cutoff"] or sc==r["cutoff"] and coin<r["gamma"])))
    return res

def validate(groups,seed,cfg):
    r,pts,w=geom.build_frame(groups,cfg)
    cover=geom.coverage(pts,w,cfg["offset"],seed)
    eps=np.sqrt(np.log(2*8/.05)/(2*geom.REPS))
    ans={}
    for meth in frame.METHODS:
        menu=hb.make_menu(cfg,meth);fit=cfg["designs"][meth]
        i=np.flatnonzero((menu[0]==fit["n"])&(menu[1]==fit["m"]))[0]
        def p(cv):return geom.power(r,menu,meth,cv)[i]
        ans[meth]=[p(np.maximum(cover-eps,0)),p(cover),p(np.minimum(1,cover+eps))]
    return dict(animals=len(groups),trials=sum(map(len,groups.values())),rates=r,powers=ans,draw=one_draw(groups,cfg))

def main(escape_mat=None):
    cfg=json.loads((geom.DIR/"frozen.json").read_text())["0.45"]
    out={}
    with ZipFile(hb.ZIP) as z:
        groups={};new={}
        for name in z.namelist():
            if not name.startswith("Data/Digitized_Points/") or not name.lower().endswith("xyzpts.csv"):continue
            bird,trial=name.split("/")[2:4];condition=trial.split("-")[0]
            if condition not in ["1","0"]:continue
            if bird in hb.PILOT_IDS and not trial.endswith("-3"):continue
            x=hb.raw(z,name)
            (new if bird in hb.PILOT_IDS else groups).setdefault(bird,[]).append(x)
        out["unused_third_hover_trials"]=validate(new,43783,cfg)
        out["four_heldout_hover_birds"]=validate(groups,653782,cfg)
        for b,xs in groups.items():out["bird_"+b]=validate({b:xs},int(b)+20261216,cfg)
    (geom.DIR/"replication.json").write_text(json.dumps(out,indent=2))
    if escape_mat is None:
        return
    path=escape_mat
    out={}
    data=loadmat(path,simplify_cells=True);external={}
    for bird in ("bird_1","bird_2"):
        arr=data[bird]["kinematics"]
        runs=[]
        for kind in ["Forward","Stopping"]:
            for clip in arr[kind]:
                t=clip["time"];assert np.allclose(np.diff(t),.0001)
                pt=clip["Points"]
                heading=(pt["BeakTip"]-(pt["hipLeft"]+pt["hipRight"])/2)[::10,:2]
                head=heading/np.linalg.norm(heading,axis=1)[:,None]
                pro=[]
                for side in ["Left","Right"]:
                    wing=(pt["WingTip"+side]-pt["WingBase"+side])[::10]
                    pro.append((wing[:,:2]*head).sum(axis=1)/np.linalg.norm(wing,axis=1))
                x=np.mean(pro,axis=0)
                if np.isfinite(x).all():runs.append(x)
                else:raise ValueError("nonfinite external clip")
        external[bird]=runs
    out["external_escape"]=validate(external,56738,cfg)
    out["external_source_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    (geom.DIR/"optional_escape.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--escape-mat", type=Path, help="optional separate escape-kinematics file")
    main(parser.parse_args().escape_mat)
