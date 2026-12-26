"""Window scores, phase coverage and averaging for finite-record replays."""
import numpy as np

D, B = .58, .565
LOW, HIGH, SECTORS = .59, 1.12, 12
N = np.arange(1, (1200-256)//4+1)
METHODS = ("long", "template", "pair")

def windows(block, step):
    return np.lib.stride_tricks.sliding_window_view(block, 3*step+1)[:, ::step]


def cat_rates(w,cfg,edge_correct=False):
    d = cfg.get("radius", D)
    lo, hi = cfg.get("shell", [LOW, HIGH])
    width=cfg.get("sector_fraction",1.)
    angle=2*np.pi/SECTORS*(1+width)
    chord=max(np.sqrt(a*a+b*b-2*a*b*np.cos(angle)) for a in (lo,hi) for b in (lo,hi))
    assert lo>d and chord<2*cfg.get("offset",B)<2*d
    rad = np.hypot(w[:,0], w[:,3])
    theta = np.mean(rad<=d)
    ang = np.mod(np.arctan2(w[:,0],w[:,3]),2*np.pi)
    shell = (rad>=lo)&(rad<=hi)
    phase=ang*SECTORS/(2*np.pi)
    shell &= abs(phase-np.floor(phase)-.5)<=width/2
    cells = np.bincount(np.floor(ang[shell]*SECTORS/(2*np.pi)).astype(int),minlength=SECTORS)/len(w)
    coef = np.asarray(cfg["coefficients"])
    def choose(u,v):
        left,right = [abs(c[0]+c[1]*u+c[2]*v) for c in coef]
        return (left>=right)|((left<=d)&(right<=d))
    def parts(t):
        x,y,z=t.T
        return (choose(y,z)&(abs(x)<=d)).astype(int),(~choose(x,y)&(abs(z)<=d)).astype(int)
    def template(t):
        x,y,z = abs(t.T)
        return ((x<d+.02)&(z-y<.025))|((z<d+.02)&(x-y<.025))
    prefix,suffix=w[:,:3],w[:,1:]
    entry=rad<=d
    assert (template(prefix)|template(suffix))[entry].all()
    lp,rp=parts(prefix)
    ls,rs=parts(suffix)
    cp,cs=lp+rp,ls+rs
    if edge_correct:
        step=cfg["step"]
        cp[:step]=2*lp[:step]
        cs[-step:]=2*rs[-step:]
        assert np.isclose((cp.mean()+cs.mean())/2,lp.mean()+rs.mean())
    assert ((cp+cs)[entry]>=1).all()
    tot=np.bincount(cp,minlength=3)+np.bincount(cs,minlength=3)
    return dict(starts=len(w),theta=float(theta),sectors=cells.tolist(),
                template=float((template(prefix).mean()+template(suffix).mean())/2),
                scores=(tot/(2*len(w))).tolist())


def winding_cover(p):
    bases, signs=np.array([1.]),np.array([1.])
    for prob in p:
        bases=np.r_[bases,bases-prob]
        signs=np.r_[signs,-signs]
    powers=np.clip(bases,0,1)[None,:]**np.arange(N.max()+1)[:,None]
    cover=np.clip(powers @ signs,0,1)
    cover[:SECTORS]=0.
    return cover


def average(rows):
    return {key:np.mean([r[key] for r in rows],axis=0).tolist()
            for key in ["theta","sectors","scores","template"]}
