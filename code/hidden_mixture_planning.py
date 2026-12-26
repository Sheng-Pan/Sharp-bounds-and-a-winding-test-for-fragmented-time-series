"""Frozen hidden-mixture study. Run from the project root; no manuscript outputs."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit
from scipy.stats import beta, binom

from learned_pairing_freeze import digest, fit, score
from learned_pairing_validate import modulated
from primary_entry_budget import COVER, D, LOW, TAU
from soft_pairing_budget import OUT, verify_frozen_menu
from study2_boundary_audit import count_probability

DEST = OUT.parent / "hidden_mixture_1200"
PROTOCOL = DEST / "protocol.json"
REPS = 131072
NSHORT_PILOT = 32
PAIR = (209, 86)
LONG = (232, 0)
SQRT3 = math.sqrt(3)
BOUND = (2 + SQRT3) * .016 + 1e-12


def target_pilots(rng, count, e):
    x = modulated(rng, count * NSHORT_PILOT, 3)
    typ = rng.random(len(x))
    inner = typ < LOW
    interleaved = (typ >= LOW) & (typ < LOW + (1-LOW)*e)
    x[inner] = rng.uniform(-.018, .018, (inner.sum(), 3))
    x[interleaved] = np.cos(rng.uniform(0, 2*np.pi, (interleaved.sum(), 3)))
    return x.reshape(count, NSHORT_PILOT, 3)


def plan(x):
    """The planner cannot access the mixture fraction or latent labels."""
    residual = np.abs(x[:,:,0] + x[:,:,2] - SQRT3*x[:,:,1])
    marked = (np.max(np.abs(x), axis=2) > .018) & (residual > BOUND)
    clean = ~marked.any(axis=1)
    coefficients = np.zeros((len(x), 2, 3))
    good = np.ones(len(x), dtype=bool)
    for direction, (pair, target) in enumerate(((x[:,:,1:], x[:,:,0]), (x[:,:,:2], x[:,:,2]))):
        mat = np.concatenate((np.ones((*target.shape, 1)), pair), axis=2)
        # Batched thin SVD gives the ordinary least squares solution.
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        usable = s > np.finfo(float).eps * NSHORT_PILOT * s[:,:1]
        good &= usable.all(axis=1)
        inv = np.divide(1., s, out=np.zeros_like(s), where=usable)
        coefficients[:,direction] = ((vh.transpose(0,2,1) *
                                      inv[:,None,:]) @ (u.transpose(0,2,1) @ target[:,:,None]))[:,:,0]
    return clean & good, coefficients, good


def batch_scores(x, coef):
    def left(a,b):
        c,d = coef[:,0,:,None],coef[:,1,:,None]
        l = np.abs(c[:,0] + c[:,1]*a + c[:,2]*b)
        r = np.abs(d[:,0] + d[:,1]*a + d[:,2]*b)
        return (l>=r) | ((l<=D)&(r<=D))
    a,b,c = x.transpose(2,0,1)
    return ((left(b,c) & (np.abs(a)<=D)).astype(np.uint8)
            + (~left(a,b) & (np.abs(c)<=D)).astype(np.uint8))


@njit
def integrated(scores_i,scores_s,scores_j,e,m,k,g,mass):
    # At each position the three potential triples are independent of the
    # planning sample and of the potentials at all other positions.
    output=np.empty(len(scores_i))
    for r in range(len(output)):
        pmf=np.zeros(k+1)
        pmf[0]=1.
        for t in range(m):
            probs=np.zeros(3)
            probs[scores_i[r,t]]+=LOW
            probs[scores_s[r,t]]+=(1-LOW)*(1-e)
            probs[scores_j[r,t]]+=(1-LOW)*e
            for j in range(k,-1,-1):
                w=pmf[j]*probs[0]
                if j>=1: w+=pmf[j-1]*probs[1]
                if j>=2: w+=pmf[j-2]*probs[2]
                pmf[j]=w
        v=0.
        for h in range(len(mass)):
            cut=k-3*h
            v+=mass[h]*(pmf[:cut].sum()+g*pmf[cut])
        output[r]=v
    return output


def power_ci(x):
    # Empirical Bernstein for bounded independent observations, two tails.
    t=np.log(4/(.025/18))
    width=math.sqrt(2*np.var(x,ddof=1)*t/len(x))+7*t/(3*(len(x)-1))
    return [max(0.,float(x.mean()-width)), min(1.,float(x.mean()+width))]


def main():
    prot=json.loads(PROTOCOL.read_text())
    assert prot["seed"]==741930417 and prot["pilot"]["records"]==NSHORT_PILOT
    archive=np.load(OUT/"frozen.npz")
    menu=json.loads((OUT/"m5_boundary_audit.json").read_text())
    verify_frozen_menu(OUT/"frozen.npz", menu["archive"])
    @lru_cache(None)
    def rule(design):
        n,m=design
        idx,=np.flatnonzero((archive["n"]==n)&(archive["m"]==m))
        k,g=int(archive["k"][idx]),float(archive["g"][idx])
        assert archive["size"][idx] <= .05 and 96+4*n+3*m<=1200
        h=np.arange(k//3+1)
        return m,k,g,binom.pmf(h,n,LOW)*COVER[n-h]
    _,k,g,mass=rule(LONG)
    plong=float(count_probability(*LONG,k,g,0.,0.,mass)[0])
    assert abs(plong-.901647370410743)<1e-10
    rows=[]
    for scenario,seed in zip(menu["scenarios"],np.random.SeedSequence(prot["seed"]).spawn(9),strict=True):
        e=scenario["e"]
        known=(scenario["n"],scenario["m"])
        pilot_rng,eval_rng=map(np.random.default_rng,seed.spawn(2))
        xr=np.full(REPS,plong); kr=xr.copy(); joint=np.empty(REPS,bool)
        rankfail=0
        for start in range(0,REPS,256):
            batch=min(256,REPS-start)
            x=target_pilots(pilot_rng,batch,e)
            use,coef,good=plan(x)
            rankfail+=int((~good).sum())
            if start==0:
                assert np.allclose(coef[:2],np.array([fit(v) for v in x[:2]]))
            joint[start:start+batch]=use
            needed=use | (good & (known[1]>0))
            if not np.any(needed): continue
            idx=np.flatnonzero(needed)
            nn=len(idx)
            mmax=max(PAIR[1] if np.any(use) else 0,known[1])
            dims=(nn,mmax,3)
            xi=eval_rng.uniform(-.018,.018,dims)
            xs=modulated(eval_rng,nn*mmax,3).reshape(dims)
            xj=np.cos(eval_rng.uniform(0,2*np.pi,dims))
            pools=tuple(batch_scores(z,coef[idx]) for z in (xi,xs,xj))
            if start==0:
                assert np.array_equal(pools[2][0], score(xj[0],coef[idx[0]]))
            if known[1]:
                kr[start+idx]=integrated(*pools,e,*rule(known))
            if np.any(use):
                if known==PAIR:
                    xr[start+np.flatnonzero(use)]=kr[start+np.flatnonzero(use)]
                else:
                    y=tuple(z[use[idx]] for z in pools)
                    xr[start+np.flatnonzero(use)]=integrated(*y,e,*rule(PAIR))
        hits=int(joint.sum())
        prob=hits/REPS
        tail=.025/(2*9)
        pci=[float(beta.ppf(tail,hits,REPS-hits+1)) if hits else 0.,
             float(beta.ppf(1-tail,hits+1,REPS-hits)) if hits<REPS else 1.]
        assert np.all((xr>=0)&(xr<=1)) and np.all((kr>=0)&(kr<=1))
        assert rankfail==0, "Verify oracle fallback accounting for singular OLS."
        row=dict(e=e,T=scenario["T"],joint_selections=hits,reps=REPS,rankfail=rankfail,
                 prob_joint=prob,prob_joint_ci=pci,mean_n=232-23*prob,mean_m=86*prob,
                 mean_readings=1024+166*prob,saving=23*prob,saving_ci=[23*v for v in pci],
                 power=float(xr.mean()),power_ci=power_ci(xr),mc_se=float(xr.std(ddof=1)/np.sqrt(REPS)),
                 power_given_joint=float(xr[joint].mean()) if hits else None,
                 known_allocation=known,known_power=float(kr.mean()),known_power_ci=power_ci(kr),
                 archive_known_median=scenario["held_median_point"],long_power=plong)
        rows.append(row)
        print(e,round(row["mean_n"],4),round(row["power"],7),row["power_ci"],round(row["known_power"],7),flush=True)
    data=dict(protocol_hash=digest(PROTOCOL),script_hash=digest(Path(__file__)),
              frozen_menu_hash=menu["archive"],rows=rows)
    (DEST/"results.json").write_text(json.dumps(data,indent=2)+"\n")

if __name__=="__main__":
    main()

