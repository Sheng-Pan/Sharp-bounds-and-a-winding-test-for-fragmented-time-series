"""Paired, bounded-error harmonic oscillator experiment (one independent shard per job)."""
import hashlib
import json
import numpy as np
from scipy.spatial import cKDTree

N, M, GRID = 80, 6063, 8192
OMEGA = np.pi/6
CONDITIONS = ((.005,"uniform"),(.010,"uniform"),(.020,"uniform"),(.020,"sign"))
BASE = 73521174
B, D = .32,.65


def rng_for(index,role,shard=0,law=0):
    return np.random.default_rng(np.random.SeedSequence([BASE,index,role,shard,law]))


def noise(rng,shape,eps,kind):
    if kind=="sign":
        return (2*rng.integers(0,2,size=shape,dtype=np.int8)-1)*eps
    return rng.uniform(-eps,eps,size=shape)


def oscillator(phase,length):
    return np.cos(phase[...,None]+OMEGA*np.arange(length))


def libraries(index):
    eps,kind=CONDITIONS[index]
    rng=rng_for(index,1)
    grid=oscillator(2*np.pi*np.arange(GRID)/GRID,3)
    ref=oscillator(rng.uniform(0,2*np.pi,size=1024),3)+noise(rng,(1024,3),eps,kind)
    return cKDTree(grid),cKDTree(ref),hashlib.sha256(ref.astype("<f8").tobytes()).hexdigest()


def calibrate(index):
    eps,kind=CONDITIONS[index]
    template,knn,digest=libraries(index)
    rng=rng_for(index,2)
    maxima=[]
    for start in range(0,499,8):
        n=min(8,499-start)
        obs=oscillator(rng.uniform(0,2*np.pi,size=(n,M)),3)+noise(rng,(n,M,3),eps,kind)
        maxima.extend(np.column_stack([tree.query(obs,k=[k])[0][:,:,0].max(axis=1)
                                      for tree,k in ((template,1),(knn,5))]).tolist())
    fitted=np.sort(maxima,axis=0)[494]
    grid_error=np.sqrt(3)*np.pi/GRID
    certified=np.sqrt(3)*eps+grid_error
    assert certified+np.sqrt(3)*eps+.01 < .35/(2+np.sqrt(5))
    assert max(row[0] for row in maxima)<=certified
    return dict(index=index,eps=eps,noise=kind,certified=certified,knn=float(fitted[1]),
                template_cal=float(fitted[0]),sha256=digest,calibration_batches=499)


def draw_long(rng,law,n,eps,kind):
    phase=rng.uniform(0,2*np.pi,size=(n,N))
    if law=="repeat":
        offset=rng.integers(0,3,size=(n,N,1))
        x=np.cos(phase[...,None]+OMEGA*((offset+np.arange(4))%3))
    else:
        x=oscillator(phase,4)
        if law=="fill":
            mask=rng.random((n,N))<1/2000
            x[mask]=np.cos(rng.uniform(0,2*np.pi,size=(mask.sum(),4)))
    x+=noise(rng,x.shape,eps,kind)
    pts=x[:,:,[0,3]]
    u=np.sqrt(2)*eps
    radius=np.linalg.norm(pts,axis=-1)
    order=np.argsort(np.arctan2(pts[:,:,1],pts[:,:,0]),axis=1)
    pts=np.take_along_axis(pts,order[:,:,None],axis=1)
    nxt=np.roll(pts,-1,axis=1)
    winding=(pts[:,:,0]*nxt[:,:,1]-pts[:,:,1]*nxt[:,:,0]>0).all(axis=1)
    return ((np.abs(radius-1)<=.01+u)&(radius>D+u)).all(axis=1) & winding & (
            ((pts-nxt)**2).sum(axis=-1)<=(2*(B-u))**2).all(axis=1)


def evaluate(index,shard,cal,batches=500):
    eps,kind=CONDITIONS[index]
    templ,knn,digest=libraries(index)
    assert digest==cal["sha256"]
    # Lipschitz upper bound for the fifth-neighbour score of any noisy intact
    # observation from a phase cell. Unresolved scores are queried exactly.
    bins=4096
    centers=(np.arange(bins)+.5)*2*np.pi/bins
    knn_bound=knn.query(oscillator(centers,3),k=[5])[0][:,0]+np.sqrt(3)*(eps+np.pi/bins)
    tcert,tk,tc=[cal[k] for k in ("certified","knn","template_cal")]
    grid_error=np.sqrt(3)*np.pi/GRID
    out={}
    for idx,law in enumerate(("intact","fill","repeat")):
        rng=rng_for(index,3,shard,idx)
        gate=draw_long(rng,law,batches,eps,kind)
        # One bit each: long, long+certified, long+5NN, long+calibrated template.
        hist=np.zeros(16,dtype=int)
        hist[0]=(~gate).sum()
        if law=="repeat":
            # The buffered witness transfers to the latent diagonal, which cannot wind.
            assert not gate.any()
        for start in range(0,int(gate.sum()),8):
            n=min(8,int(gate.sum())-start)
            phases=rng.uniform(0,2*np.pi,(n,M))
            e=noise(rng,(n,M,3),eps,kind)
            fill=(rng.random((n,M))<1/2000) if law=="fill" else np.zeros((n,M),bool)
            obs=oscillator(phases,3)
            obs[fill]=np.cos(rng.uniform(0,2*np.pi,(int(fill.sum()),3)))
            obs+=e
            # No intact triple can exceed the certified cutoff. The noise norm
            # plus the phase-grid allowance is also an upper bound for its score.
            near=fill | (np.linalg.norm(e,axis=2)+grid_error>=tc)
            dt=np.zeros((n,M))
            dt[near]=templ.query(obs[near])[0]
            dk=np.zeros((n,M))
            hard=fill | (knn_bound[(phases*(bins/(2*np.pi))).astype(int).clip(0,bins-1)]>=tk)
            dk[hard]=knn.query(obs[hard],k=[5])[0][:,0]
            assert not (dt[~fill]>tcert).any()
            masks=1+2*(dt.max(axis=1)<=tcert)+4*(dk.max(axis=1)<=tk)+8*(dt.max(axis=1)<=tc)
            if start==0:
                direct_t=templ.query(obs[0])[0].max()
                direct_k=knn.query(obs[0],k=[5])[0].max()
                direct=1+2*int(direct_t<=tcert)+4*int(direct_k<=tk)+8*int(direct_t<=tc)
                assert int(masks[0])==direct
            hist+=np.bincount(masks,minlength=16)
        assert hist.sum()==batches
        out[law]=hist.tolist()
    return dict(index=index,shard=shard,batches=batches,counts=out)
