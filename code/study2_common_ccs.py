"""Fixed-sample Study 2 replay and separate budget-cap planning/validation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from study1_common_sample import binomial_rule, fasy, geometry, markov_count, reject
import numpy as np
from scipy.stats import binom, binomtest
from learned_pairing_validate import modulated
from primary_entry_budget import COVER, D, LOW, TAU
from soft_pairing_budget import calibrate, short_cdfs, MAX_SCORE
from study1_local_cover import cover_scores
from study1_local_cover_trial import code_hashes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/study2_common_ccs"
FROZEN = json.loads((ROOT/"results/study1_local_cover/frozen.json").read_text())
RULE = tuple(FROZEN["selected"])
FIX = FROZEN["fixed"]
A = 2*np.arcsin(D)/np.pi
STAR = (TAU-LOW)/((1-LOW)*A)
GRID = (0., .01, .02, .03, .035, STAR, .05, .08, 1.)
XS = (TAU/(2*A), .02514178936, TAU/A)
BLOCK = 100
SEEDS = dict(power=62482013, boundary=62482014, rank=62482015,
             planning=62482016, validation=62482017)
REPS = dict(power=10000, boundary=10000, rank=10000, planning=5000, validation=20000)
BUDGET, R = 1200, FIX["r"]
MAX_M = (BUDGET-3*R-4*60)//3


def save(name, value):
    OUT.mkdir(exist_ok=True)
    dest = OUT/(name+".json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
    tmp.replace(dest)


def draw(rng, count, length, kind, fraction):
    """Draw episodes; latent labels are discarded before any fitting or testing."""
    rank = kind == "rank"
    central = max(0., TAU-fraction*A) if rank else (TAU if kind=="boundary" else LOW)
    interleaved = fraction if rank else (1-central)*fraction
    x = modulated(rng,count,length)
    label = rng.random(count)
    inner = label < central
    mixed = (label >= central) & (label < central+interleaved)
    z = mixed.sum()
    x[inner] = rng.uniform(-.018,.018,(inner.sum(),length))
    if z:
        phase = rng.uniform(0,2*np.pi,(z,3))
        x[mixed,:3] = np.cos(phase)
        if length == 4 and rank:
            u = rng.random(z)
            v = np.where(u<=A,A-u,u)
            x[mixed,0] = rng.choice([-1,1],z)*np.sin(np.pi*u/2)
            x[mixed,3] = rng.choice([-1,1],z)*np.sin(np.pi*v/2)
        elif length == 4:
            x[mixed,3] = np.cos(phase[:,0]+rng.choice([-1,1],z)*np.pi/2)
    return x


def fixed_block(task):
    kind, index, block = task
    k = (XS if kind=="rank" else GRID)[index]
    pp, pl, ps, coin, ph, mk = map(np.random.default_rng,
        np.random.SeedSequence([SEEDS[kind],index,block]).spawn(6))
    n,m,c,g = (FIX[key] for key in ("n","m","cutoff","gamma"))
    counts = np.zeros(10,dtype=np.int64)
    for _ in range(BLOCK):
        pilot = draw(pp,R,3,kind,k)
        long = draw(pl,n,4,kind,k)
        short = draw(ps,m,3,kind,k)
        y = cover_scores(pilot,short,D,[RULE])[RULE]
        exterior,h,w = geometry(long)
        u = coin.random()
        exact = w and reject(h,*binomial_rule(n),u)
        # The full persistence decision can reject only when its entry gate passes.
        full = exact and fasy(exterior,w,ph)[0][0][1]
        all_short = np.vstack((pilot,short))
        completed = markov_count(long,all_short,all_short[:0],h,mk)
        completion = w and reject(completed,*binomial_rule(n+len(all_short)),u)
        ccs = w and reject(3*h+y.sum(),c,g,u)
        counts += [exact,full,completion,ccs,w,h,y.sum(),completed-h,
                   ccs and not exact,exact and not ccs]
    return kind,index,counts


def fixed():
    tasks = [(kind,i,b) for b in range(REPS["power"]//BLOCK)
             for kind in ("power","boundary","rank") for i in range(len(XS if kind=="rank" else GRID))]
    totals = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for j,(kind,i,row) in enumerate(pool.map(fixed_block,tasks),1):
            totals[kind,i] = totals.get((kind,i),0)+row
            if j%300==0:
                print(j*BLOCK,"fixed-sample replications complete",flush=True)
    names = ("binomial","persistence","completion","ccs","witness","hits","score_sum",
             "imputed_hits","wins_vs_bin","losses_vs_bin")
    result = {}
    for (kind,i),row in totals.items():
        k = (XS if kind=="rank" else GRID)[i]
        c = dict(zip(names,map(int,row)))
        assert c["ccs"]-c["binomial"]==c["wins_vs_bin"]-c["losses_vs_bin"]
        assert c["persistence"]<=c["binomial"]<=c["witness"]<=REPS[kind]
        ci = {name:list(binomtest(c[name],REPS[kind]).proportion_ci()) for name in names[:4]}
        result.setdefault(kind,[]).append(dict(fraction=k,counts=c,ci95=ci))
    save("fixed",dict(frozen=FROZEN["fixed"],rule=RULE,code_sha256=code_hashes(),
                      seeds=SEEDS,reps=REPS,rows=result))


def menu():
    pairs = [(n,m) for n in range(60,233) for m in range((BUDGET-3*R-4*n)//3+1)]
    n,m = np.array(pairs).T.copy()
    v = np.linspace(0,TAU/2,257)
    cdf = short_cdfs(MAX_M,TAU-v[1:],v[:-1])
    h = np.arange(MAX_SCORE//3+1)
    mass = binom.pmf(h,np.arange(233)[:,None],TAU)
    c,g,size = calibrate(n,m,cdf,mass)
    assert np.all(c>=0) and np.all(size<=.05)
    match=(n==207)&(m==60)
    assert c[match].item()==FIX["cutoff"] and g[match].item()==FIX["gamma"]
    return n,m,c,g


def conditional_power(n,c,g,cap):
    # Integrate the independent long sample and the boundary coin exactly.
    n,c,g = [np.asarray(a).reshape(-1,1) for a in (n,c,g)]
    totals = np.arange(cap+1)
    out = np.zeros((len(n),cap+1))
    for h in range(int(c.max())//3+1):
        mass = binom.pmf(h,n,LOW)*COVER[n-h]
        stat = 3*h+totals
        out += mass*((stat<c)+g*(stat==c))
    return out


def prefix_block(task):
    kind,i,b,m,cap = task
    p,s = map(np.random.default_rng,np.random.SeedSequence([SEEDS[kind],i,b]).spawn(2))
    totals = np.zeros((m+1,cap+1),dtype=int)
    pos = np.arange(m+1)
    for _ in range(BLOCK):
        pilot,short = draw(p,R,3,"power",GRID[i]),draw(s,m,3,"power",GRID[i])
        y = cover_scores(pilot,short,D,[RULE])[RULE]
        totals[pos,np.minimum(cap,np.r_[0,y.cumsum()])] += 1
    return i,totals


def frontiers():
    n,m,c,g = menu()
    cap = int(c.max())+1
    val = conditional_power(n,c,g,cap)
    def accum(kind,ms):
        totals = {}
        tasks=[(kind,i,b,num,cap) for b in range(REPS[kind]//BLOCK)
               for i,num in enumerate(ms) if num]
        with ProcessPoolExecutor(max_workers=7) as pool:
            for i,row in pool.map(prefix_block,tasks):
                totals[i]=totals.get(i,0)+row
        return totals
    dev=accum("planning",[MAX_M]*len(GRID))
    selected=[]
    for i in range(len(GRID)):
        freq=dev[i][m]/REPS["planning"]
        mean=(freq*val).sum(axis=1)
        sd=np.sqrt(np.maximum(0,(freq*val**2).sum(axis=1)-mean**2))
        # Planning buffer; independent validation below supplies the confidence bounds.
        qual=mean-3*sd/np.sqrt(REPS["planning"])-.001*(m>0)>=.9
        selected.append(int(np.flatnonzero(qual)[0]))
    cfg=[dict(kappa=GRID[i],n=int(n[j]),m=int(m[j]),c=int(c[j]),gamma=g[j])
         for i,j in enumerate(selected)]
    save("allocations_frozen",dict(designs=cfg,seed=SEEDS["planning"],reps=REPS["planning"],
         validation_seed=SEEDS["validation"],criterion="mean - 3 MCSE - .001*(m>0) >= .90, then minimum n and m"))
    held=accum("validation",[q["m"] for q in cfg])
    rows=[]
    for i,j in enumerate(selected):
        freq=(held[i][-1]/REPS["validation"]) if m[j] else np.eye(1,cap+1)[0]
        mean=float(freq@val[j])
        var=max(0,float(freq@(val[j]**2))-mean**2)
        log=np.log(2*len(GRID)/.05)
        N=REPS["validation"]
        # One-sided empirical Bernstein, Bonferroni over the frozen designs.
        width=np.sqrt(2*var*log/(N-1))+7*log/(3*(N-1)) if m[j] else 0.
        rows.append(dict(**cfg[i],readings=int(3*R+4*n[j]+3*m[j]),saved=int(232-n[j]),
                         power=mean,simultaneous_lower=mean-width))
    save("savings",dict(rows=rows,menu_size=len(n),winding_upper_n59=COVER[59],
                        reps=REPS["validation"],seed=SEEDS["validation"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fixed","savings"])
    stage=parser.parse_args().stage
    assert FROZEN["code_sha256"]==code_hashes() and (R,FIX["n"],FIX["m"])==(64,207,60)
    fixed() if stage=="fixed" else frontiers()
