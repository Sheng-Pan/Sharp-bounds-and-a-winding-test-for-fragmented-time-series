"""Replay the Section 6 hummingbird designs with the pilot-selected local cover."""
import hashlib
import json
from zipfile import ZipFile

import numpy as np
from scipy.stats import binom

import hummingbird_turn_replay as hb
import hummingbird_winding as geom
from study1_local_cover import choose_bands, cover_scores, neighbours


def windows(raw, cfg):
    """Keep each contiguous trial segment separate when forming lag-three windows."""
    cuts = np.split(raw, np.flatnonzero(~np.isfinite(raw)))
    return [geom.f.windows((x - cfg["center"]) / cfg["scale"], cfg["step"])
            for part in cuts if len(x := part[np.isfinite(part)]) > 3 * cfg["step"]]


def triples(w, step):
    # Each distinct triple origin in a segment, including the final suffix-only origins.
    return np.vstack((w[:, :3], w[-step:, 1:]))


def components(train, t, radius):
    overlaps = np.vstack((t[:, 1:], t[:, :2]))
    (left, dl), (right, dr) = neighbours(train, overlaps, 1, True, True)
    f = np.arange(1, 32) / 32
    radii = np.vstack(([radius, -1.], [-1., radius], radius * np.sqrt(np.c_[f, 1-f])))
    bands = choose_bands(left, right, np.maximum(dl, dr), np.linalg.norm(overlaps, axis=1), radii, 1)
    l = (np.abs(t[:, 0]) <= bands[:len(t), 0] + 1e-14).astype(int)
    r = (np.abs(t[:, 2]) <= bands[len(t):, 1] + 1e-14).astype(int)
    assert np.array_equal(l+r, cover_scores(train, t, radius, [(1, True, True)])[(1, True, True)])
    return l, r


def segment_scores(train, w, cfg):
    step = min(cfg["step"], len(w))
    l, r = components(train, triples(w, step), cfg["radius"])
    pre, suf = (l+r)[:len(w)].copy(), (l+r)[step:].copy()
    pre[:step], suf[-step:] = 2*l[:step], 2*r[-step:]
    assert (pre.sum()+suf.sum()) == 2*(l[:len(w)].sum()+r[step:].sum())
    assert np.all(l[:len(w)] + r[step:] >= (np.hypot(w[:, 0], w[:, 3]) <= cfg["radius"]))
    return np.bincount(np.r_[pre, suf], minlength=3)


def binomial_rule(n, tau):
    c = int(binom.ppf(.05, n, tau))
    gamma = (.05 - binom.cdf(c-1, n, tau)) / binom.pmf(c, n, tau)
    return c, gamma


def pilot(archive, cfg):
    steps = cfg["step"]
    blocks = []
    for name in cfg["files"]:
        raw = hb.raw(archive, name)
        start = (len(raw)-64)//2
        w, = windows(raw[start:start+64], cfg)
        blocks.append(w)
    training = [triples(w, steps) for w in blocks]
    oof = [segment_scores(np.vstack([x for j,x in enumerate(training) if j != i]), w, cfg)
           for i,w in enumerate(blocks)]
    p = np.sum(oof, axis=0) / np.sum(oof)
    rule = cfg["designs"]["pair"]
    n,m,tau = rule["n"],rule["m"],cfg["tau"]
    c,g = binomial_rule(n, tau)
    theta1 = tau/2
    proj_bin = binom.cdf(c-1,n,theta1) + g*binom.pmf(c,n,theta1)
    assert rule["cutoff"] == 0
    # At zero the largest cellwise no-positive-score probability uses
    # the grid corner of the final interval of the 256-cell null envelope.
    mass0 = (1-tau)**n * (1-tau/2)**m
    # For m>0 the staggered grid uses q1=tau-v_g; the last right endpoint is tau/2.
    assert np.isclose(rule["gamma"]*mass0,.05,rtol=1e-7)
    proj_score = rule["gamma"]*(1-theta1)**n*p[0]**m
    selection = bool(m and proj_score > proj_bin)
    return np.vstack(training), dict(files=cfg["files"],triple_counts=list(map(len,training)),
        fold_counts=np.array(oof).tolist(), p=p.tolist(), tau=tau, theta1=theta1, n=n, m=m,
        gamma=rule["gamma"], cutoff=rule["cutoff"], binomial_cutoff=c, binomial_gamma=g,
        projected_binomial=float(proj_bin), projected_score=float(proj_score), use_score=selection)


def evaluate(group, train, cfg, plan, seed):
    rng = np.random.default_rng(seed)
    points, weights = [], []
    short = np.zeros(3)
    frames = 0
    for trials in group.values():
        for raw in trials:
            segs = windows(raw, cfg)
            total = sum(map(len,segs))
            trial_weight = 1/(len(group)*len(trials))
            for w in segs:
                points.append(w[:,[0,3]])
                weights.extend([trial_weight/total]*len(w))
                short += trial_weight*segment_scores(train,w,cfg)/(2*total)
            frames += len(raw)
    points, weights = np.vstack(points), np.array(weights)
    assert np.isclose(weights.sum(),1) and np.isclose(short.sum(),1)
    hit = np.linalg.norm(points,axis=1)<=cfg["radius"]
    # The small-disc archive has no entries; this permits integration over the
    # independent short scores and the coin conditional on each winding draw.
    assert not hit.any()
    n, m = plan["n"],plan["m"]
    designs = {"matched":n, "adaptive":n, "pilot_long":cfg["designs"]["long"]["n"], "budget_long":236}
    repetitions = geom.REPS
    witness = np.zeros(repetitions,dtype=int)
    for i in range(0,repetitions,500):
        ids = rng.choice(len(points),size=(500,max(designs.values())),p=weights)
        witness[i:i+500] = geom.first_witness(points,ids,cfg["offset"])
    short /= short.sum()
    short_zero = rng.binomial(m,1-short[0],repetitions)==0
    coin = rng.random(repetitions)
    decisions, rows = {}, {}
    for name,nn in designs.items():
        wind = witness<=nn
        if name=="adaptive" and plan["use_score"]:
            at_zero = plan["gamma"]
            rate = at_zero*short[0]**m
            rejected = wind & short_zero & (coin<at_zero)
            nonrandom = 0.
        else:
            c,g = binomial_rule(nn,cfg["tau"])
            rate = 1. if c>0 else g
            rejected = wind & (coin<rate)
            nonrandom = float(c>0)*wind.mean()
        decisions[name] = rejected
        rows[name] = dict(n=nn,witness=int(wind.sum()),randomised=float(rate*wind.mean()),
                          nonrandomised=float(nonrandom),direct_rejections=int(rejected.sum()))
    return dict(frames=frames, windows=len(points), min_radius=float(np.linalg.norm(points,axis=1).min()),
                p=short.tolist(), seed=seed, methods=rows,
                winding_152=int(sum(witness<=152)), winding_208=int(sum(witness<=208)),
                paired_wins=int(sum(decisions["adaptive"] & ~decisions["matched"])),
                paired_losses=int(sum(decisions["matched"] & ~decisions["adaptive"])))


def measurement_sensitivity(train, cfg, plan):
    """Use all possible nearest-neighbour candidates in each overlap error box."""
    from hummingbird_measurement_sensitivity import filtered_trials

    trials, tolerances = filtered_trials(cfg)
    ws = [geom.f.windows(x,cfg["step"]) for x in trials.values()]
    birds = [bird for bird, _ in trials]
    trial_weights = np.array([1/(len(set(birds))*birds.count(b)) for b in birds])
    points = np.vstack([w[:, [0,3]] for w in ws])
    weights = np.concatenate([np.full(len(w),v/len(w)) for w,v in zip(ws,trial_weights)])
    data = np.abs(np.vstack((train, train[:, ::-1])))
    endpoints, ids = np.unique(data[:, [0,2]], return_inverse=True)
    ids = ids.reshape(-1,2)
    k = len(endpoints)
    f = np.arange(1,32)/32
    radius = cfg["radius"]
    radii = np.vstack(([radius,-1.],[-1.,radius],radius*np.sqrt(np.c_[f,1-f])))
    bands = choose_bands(np.repeat(endpoints,k)[:,None],np.tile(endpoints,k)[:,None],
                         np.zeros(k*k),np.ones(k*k),radii,1).reshape(k,k,2)
    rows = []
    for eps in sorted({0., .01, .02, .03, tolerances["pilot_q95"], tolerances["pilot_max"], tolerances["evaluation_max"]}):
        delta = np.sqrt(2)*eps
        assert np.linalg.norm(points,axis=1).min() > radius+delta
        cv = geom.coverage(points,weights,cfg["offset"]-delta,730194)
        result=[]
        for w in ws:
            step=min(cfg["step"],len(w))
            if eps==0:
                counts=segment_scores(train,w,cfg)
                result.append(counts[0]/counts.sum())
                continue
            t=triples(w,step)
            pairs=np.vstack((t[:,1:],t[:,:2]))
            overlaps,inverse=np.unique(np.abs(pairs),axis=0,return_inverse=True)
            bound=[]
            for u in overlaps:
                # Every admissible absolute overlap lies in [lo,hi]. A site
                # farther than the smallest upper distance cannot be nearest.
                lo=np.maximum(0,u-eps)
                hi=u+eps
                sites=[]
                maxdist=0.
                for coords in (data[:,1:],data[:,:2]):
                    upper=np.linalg.norm(np.maximum(abs(coords-lo),abs(coords-hi)),axis=1).min()
                    lower=np.linalg.norm(np.maximum(np.maximum(lo-coords,coords-hi),0),axis=1)
                    sites.append(lower<=upper+1e-14)
                    maxdist=max(maxdist,upper)
                possible=bands[np.ix_(np.unique(ids[sites[0],0]),np.unique(ids[sites[1],1]))]
                rad=possible.max(axis=(0,1))
                if maxdist+1e-14>=np.linalg.norm(lo)/2:
                    rad[0]=radius
                bound.append(rad)
            rad=np.array(bound)[inverse]
            l=np.maximum(0,abs(t[:,0])-eps)<=rad[:len(t),0]+1e-14
            r=np.maximum(0,abs(t[:,2])-eps)<=rad[len(t):,1]+1e-14
            positive=l|r
            pre,suf=positive[:len(w)].copy(),positive[step:].copy()
            pre[:step],suf[-step:]=l[:step],r[-step:]
            result.append(1-(pre.mean()+suf.mean())/2)
        zero=float(np.dot(trial_weights,result))
        n,m=plan["n"],plan["m"]
        adaptive=(plan["gamma"]*zero**m if plan["use_score"] else plan["binomial_gamma"])*cv[n]
        rows.append(dict(epsilon=float(eps),zero=zero,adaptive=float(adaptive),
                         binomial=float(binomial_rule(212,cfg["tau"])[1]*cv[212]),equal_budget=float(cv[236]),
                         witness=[round(cv[x]*geom.REPS) for x in (n,212,236)]))
    return rows


def main():
    cfgs = json.loads((geom.DIR/"frozen.json").read_text())
    cfg=cfgs["0.45"]
    assert hashlib.sha256(hb.ZIP.read_bytes()).hexdigest() == cfg["sha256"]
    with ZipFile(hb.ZIP) as archive:
        _,large = pilot(archive,cfgs["0.65"])
        train,small = pilot(archive,cfg)
        groups,unused = {},{}
        for name in sorted(archive.namelist()):
            if not name.startswith("Data/Digitized_Points/") or not name.lower().endswith("xyzpts.csv"):
                continue
            bird,trial=name.split("/")[2:4]
            condition=trial.split("-")[0]
            if bird in hb.PILOT_IDS:
                if condition in ("0","1") and trial.endswith("-3"):
                    unused[bird]=[hb.raw(archive,name)]
            else:
                groups.setdefault(condition,{}).setdefault(bird,[]).append(hb.raw(archive,name))
    cohorts={"condition_"+k:v for k,v in sorted(groups.items())}
    cohorts.update({"bird_"+k:{k:v} for k,v in sorted(groups["1"].items())})
    cohorts["unused_pilot_trials"]=unused
    result=dict(reps=geom.REPS,archive_sha256=cfg["sha256"],pilot={"0.45":small,"0.65":large},
                cohorts={name:evaluate(group,train,cfg,small,632610+i) for i,(name,group) in enumerate(cohorts.items())})
    # All-zero rejection probability is min(1, alpha / null zero mass).
    # OOF and evaluation scores at this radius are all zero in normal hover.
    from scipy.optimize import brentq
    from retention_sensitivity import zero_mass
    pooled=result["cohorts"]["condition_1"]
    assert small["p"][0]==1 and np.isclose(pooled["p"][0],1) and small["use_score"]
    tau=cfg["tau"]
    alpha=.05-1e-10
    frontier={}
    for design in ("matched","adaptive"):
        previous=[]
        for n in range(1,237):
            m=(1200-256-4*n)//3 if design=="adaptive" else 0
            b=min(1.,.05/(1-tau)**n)
            v=min(1.,alpha/zero_mass(n,m,tau,0,0))
            # Below the first 90% crossing the cut is zero. At all-zero
            # pilot scores both projections share the same long zero mass.
            rate=max(v,b) if m else b
            if rate>=.9:
                w=pooled["winding_"+str(n)]
                frontier[design]=dict(n=n,m=m,rate=float(rate*w/geom.REPS),witness=w,
                                      max_smaller=float(max(previous)))
                break
            previous.append(rate)
    result["oracle_hover"]=frontier
    result["equal_retention_gap_95"]=brentq(
        lambda d: alpha/zero_mass(small["n"],small["m"],tau,d,d)-.95,0,tau)
    result["measurement_sensitivity"]=measurement_sensitivity(train,cfg,small)
    (geom.DIR/"adaptive_ccs.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
