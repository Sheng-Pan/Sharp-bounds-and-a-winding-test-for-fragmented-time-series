"""Finite-frame OpenWorm replay. Run from the project root; input extracts sit beside this script."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.stats import binom,beta
D=Path(__file__).resolve().parents[1]/'results'/'worm_natural_windows'
from hummingbird_winding import first_witness
from soft_pairing_budget import calibrate,short_cdfs,MAX_SCORE
from learned_pairing_freeze import fit
pilot=['1023876','1030221']
test=['1029256','1006140','1019411','1020975','1021825','1006540']
rad=.45
b=.99*rad
rng=np.random.default_rng(613029)
def grid(n):
    t=np.load(D/(n+'.npz'))
    fps=float(t['fps']);step=round(.2*fps)
    return {k:t[k][::step] for k in ('x','y','absent','stage')},step/fps
def save(name,d):
    (D/name).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
def plan():
    blocks=[grid(n)[0]['x'][:128] for n in pilot]
    v=np.concatenate(blocks);v=v[np.isfinite(v)]
    center=np.median(v);scale=(np.quantile(v,.95)-np.quantile(v,.05))/2
    w=np.vstack([np.lib.stride_tricks.sliding_window_view((x-center)/scale,3) for x in blocks])
    w=w[np.isfinite(w).all(1)];coef=fit(w)
    v=(v-center)/scale
    tau=min(.02,.25*np.mean(np.hypot(v[:,None],v[None,:])<=rad))
    return dict(pilot=pilot,evaluation=test,d=rad,b=b,center=center,scale=scale,tau=tau,coeff=coef.tolist(),
                usable_pilot=len(v),usable_training_triples=len(w),pilot_charged=256,configs=[[212,0],[164,96]],budget=1200,
                stride_seconds=.2,phase='atan2(-eigen_projection_3,eigen_projection_2) at middle sample, 12 bins',
                population='equal weight to each evaluation recording, then uniform eligible start; independent draws with replacement')
def check_plan(frozen, fitted):
    floating = {"center", "scale", "tau", "coeff"}
    if frozen.keys() != fitted.keys() or any(frozen[k] != fitted[k] for k in fitted.keys() - floating):
        raise ValueError("Planning design differs from the frozen protocol")
    for k in floating:
        a, b = np.asarray(frozen[k]), np.asarray(fitted[k])
        if (a.shape != b.shape or a.dtype.kind not in "fi" or not np.isfinite(a).all()
                or not np.isfinite(b).all() or not np.allclose(a, b, rtol=0, atol=1e-12)):
            raise ValueError(f"Planning fit differs from the frozen protocol for {k}")


def score(w,cfg):
    a,b,c=w.T
    def left(u,v):
        q=np.asarray(cfg['coeff'])
        l,r=np.abs(q[:,0,None]+q[:,1,None]*u+q[:,2,None]*v)
        return (l>=r)|((l<=rad)&(r<=rad))
    return (left(b,c)&(abs(a)<=rad)).astype(int)+(~left(a,b)&(abs(c)<=rad)).astype(int)
def pct(x):return np.percentile(x,[2.5,97.5],axis=0).tolist()
def exact_three_starts(x):
    """Starts of maximal finite runs, including either recording boundary."""
    changes = np.diff(np.r_[False, np.isfinite(x), False].astype(int))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return starts[ends - starts == 3]


def summarise(n,cfg):
    t,dt=grid(n);x=(t['x']-cfg['center'])/cfg['scale']
    w=np.lib.stride_tricks.sliding_window_view(x,4)
    idx=np.arange(len(w));prefix=np.isfinite(w[:,:3]).all(1)
    full=prefix&np.isfinite(w[:,3])
    stage=prefix&~np.isfinite(w[:,3])&t['stage'][3:]
    drop=prefix&~np.isfinite(w[:,3])&t['absent'][3:]
    nat=stage|drop;other=prefix&~np.isfinite(w[:,3])&~nat
    bins=np.zeros(len(w),int)
    good=prefix&np.isfinite(t['y'][1:-2])&((t['x'][1:-2]!=0)|(t['y'][1:-2]!=0))
    phi=np.arctan2(-t['y'][1:-2][good],t['x'][1:-2][good])
    bins[good]=np.minimum((np.mod(phi,2*np.pi)*12/(2*np.pi)).astype(int),11)
    positive=score(w[:,:3],cfg)>0
    s=score(w[:,:3],cfg)
    clusters=(idx*dt//30).astype(int)
    cnt=lambda mask:np.bincount(clusters[mask],minlength=clusters.max()+1)
    counts=np.array([cnt(mask) for mask in (nat,nat&positive,full,full&positive)]).T
    mult=rng.multinomial(len(counts),np.full(len(counts),1/len(counts)),size=4000)
    ct=mult@counts; ct=ct[(ct[:,0]>0)&(ct[:,2]>0)]
    stats={}
    exact_three = exact_three_starts(x)
    # A terminal run has no scheduled fourth reading and cannot enter the comparison.
    maximal = nat & np.isin(idx, exact_three)
    for key,mask in [('natural',nat),('complete',full),('stage',stage),('dropped',drop),('unknown',other),('maximal3',maximal)]:
        hist=np.bincount(bins[mask&good],minlength=12)
        stats[key]=dict(n=int(mask.sum()),positive=int(positive[mask].sum()),scores=np.bincount(s[mask],minlength=3).tolist(),phase=hist.tolist(),n_bins=int((hist>0).sum()))
    if len(ct):
        diff=ct[:,1]/ct[:,0]-ct[:,3]/ct[:,2]
        stats['positive_ci_30s_blocks']={'natural':pct(ct[:,1]/ct[:,0]),'complete':pct(ct[:,3]/ct[:,2]),'difference':pct(diff)}
    pts=w[full][:,[0,3]]
    stats.update(dt=dt,ref_entries=int((np.hypot(*pts.T)<=rad).sum()))
    return stats,pts
def replay(pts,weights,scorep,cfg,n,m):
    tau=cfg['tau']
    edges=np.linspace(0,tau/2,257)
    ref=short_cdfs(m,tau-edges[1:],edges[:-1])
    hs=np.arange(MAX_SCORE//3+1)
    mass=binom.pmf(hs,np.arange(n+1)[:,None],tau)
    k,g,size=calibrate(np.array([n]),np.array([m]),ref,mass);k=int(k[0]);g=float(g[0])
    ext=np.hypot(*pts.T)>rad
    theta=float(weights[~ext].sum())
    c=short_cdfs(m,np.array([1-scorep[0]]),np.array([scorep[2]]))[m,:,0]
    def gate(h):
        j=k-3*h
        lo=np.where(j>0,c[np.clip(j-1,0,MAX_SCORE)],0)
        hi=np.where(j>=0,c[np.clip(j,0,MAX_SCORE)],0)
        return lo+g*(hi-lo)
    # Independent exterior draws conditional on the number of entries.
    reps=4000
    h=rng.binomial(n,theta,reps)
    p=pts[ext];wp=weights[ext]/weights[ext].sum()
    draws=rng.choice(len(p),size=(reps,n),p=wp)
    first=first_witness(p,draws,b);wins=first<=n-h
    # Integrate the count gate exactly; use simulated conditional exterior coverage for the witness.
    hh=np.arange(k//3+1)
    weights_h=binom.pmf(hh,n,theta)*gate(hh)
    powr=float(np.dot(weights_h,[(first<=n-i).mean() for i in hh]))
    successes=int(wins.sum())
    ci=[float(beta.ppf(.025,successes,reps-successes+1)) if successes else 0.,
        float(beta.ppf(.975,successes+1,reps-successes)) if successes<reps else 1.]
    return dict(n=n,m=m,theta=theta,critical=k,gamma=g,envelope=float(size[0]),witness=successes/reps,witness_ci=ci,reps=reps,power=powr,exact_count_only_upper=float(weights_h.sum()))
def run():
    cfg=json.loads((D/'protocol.json').read_text())
    stats={};cloud=[];probs=[]
    for n in test:
        s,p=summarise(n,cfg);stats[n]=s;cloud.append(p)
        probs.append(np.asarray(s['natural']['scores'])/s['natural']['n'])
    pp=np.mean(probs,axis=0)
    pts=np.vstack(cloud);weights=np.concatenate([np.full(len(p),1/len(p)/len(test)) for p in cloud])
    replays=[replay(pts,weights,pp,cfg,n,m) for n,m in cfg['configs']]
    for name,p,q in zip(test,cloud,probs):
        stats[name]['replays']=[replay(p,np.full(len(p),1/len(p)),q,cfg,n,m) for n,m in cfg['configs']]
    def series(key,field):
        return np.array([np.asarray(s[key][field])/s[key]['n'] for s in stats.values()])
    a=series('natural','positive');c=series('complete','positive')
    hist=lambda key:np.array([np.asarray(s[key]['phase'])/sum(s[key]['phase']) for s in stats.values()])
    ha=hist('natural');hc=hist('complete')
    sample=rng.integers(len(test),size=(20000,len(test)))
    tv=lambda u,v:np.abs(u-v).sum(axis=-1)/2
    out=dict(trials=stats,replay=replays,pooled=dict(natural=a.mean(),complete=c.mean(),difference=(a-c).mean(),
          natural_ci=pct(a[sample].mean(1)),complete_ci=pct(c[sample].mean(1)),difference_ci=pct((a-c)[sample].mean(1)),
          phase_natural=ha.mean(0).tolist(),phase_complete=hc.mean(0).tolist(),phase_tv=tv(ha.mean(0),hc.mean(0)),
          phase_tv_ci=pct(tv(ha[sample].mean(1),hc[sample].mean(1))),short_mean=float(pp@[0,1,2])))
    save('results.json',out)
if __name__=='__main__':
    if sys.argv[1]=='plan':
        p=D/'protocol.json'
        cfg=plan()
        if p.exists():
            check_plan(json.loads(p.read_text()), cfg)
        else:
            save('protocol.json',cfg)
    elif sys.argv[1]=='evaluate':run()

