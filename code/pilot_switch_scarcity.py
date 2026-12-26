"""Long-record scarcity at a fixed reading budget with the frozen pilot switch."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from pilot_switch_studies import (BLOCK, CASES, D, FROZEN, R, REPS, RULE, TAU,
    binomial_rule, code_hashes, cover_scores, draw_study1, draw_study2, lookup,
    np, oof_counts, summarise)
from study1_literature import B, first_witness
from soft_pairing_budget import MAX_SCORE, calibrate, short_cdfs
from scipy.stats import binom

OUT = Path(__file__).resolve().parents[1]/"results/pilot_switch_scarcity"
NS = np.array([30, 60, 90, 120, 150, 180, 207])
MS = (1200 - 3*R - 4*NS)//3
SEED = 635814023


@lru_cache(None)
def rules():
    edges = np.linspace(0, TAU/2, 257)
    cdf = short_cdfs(MS.max(), TAU-edges[1:], edges[:-1])
    mass = binom.pmf(np.arange(MAX_SCORE//3+1), np.arange(NS.max()+1)[:,None], TAU)
    c,g,size = calibrate(NS, MS, cdf, mass)
    assert np.all((c>=0) & (size<=.05))
    assert (c[-1],g[-1]) == (FROZEN["fixed"]["cutoff"], FROZEN["fixed"]["gamma"])
    return c,g,size


@lru_cache(None)
def gates():
    c,g,_ = rules()
    thresholds = []
    for n,m,k,coin in zip(NS,MS,c,g):
        projected,baseline = lookup(n,m,k,coin)
        thresholds.append(projected>baseline)
    return np.array(thresholds)


def long_prefixes(long):
    points = long[:,[3,0]]
    hit = (points**2).sum(axis=1)<=D**2
    ext = np.ascontiguousarray(points[~hit])
    first = first_witness(ext,np.arange(len(ext)).reshape(1,-1),B)[0]
    h = np.cumsum(hit)[NS-1]
    return h,(NS-h>=first)


def run_block(task):
    case,block = task
    kind,level = CASES[case]
    def draw(rng,count,length):
        if kind=="study1":
            return draw_study1(rng,level,count,length)
        return draw_study2(rng,count,length,kind,level)
    rp,rl,rs,ru = map(np.random.default_rng,np.random.SeedSequence([SEED,case,block]).spawn(4))
    c,g,_ = rules()
    table = gates()
    bc,bg = np.array([binomial_rule(int(n)) for n in NS]).T
    counts = np.zeros((len(NS),2,2,2,2),dtype=int)
    for _ in range(BLOCK):
        pilot = draw(rp,R,3)
        ones,twos = oof_counts(pilot)
        enabled = table[:,ones,twos]
        h,w = long_prefixes(draw(rl,NS.max(),4))
        y = cover_scores(pilot,draw(rs,MS.max(),3),D,[RULE])[RULE]
        u = ru.random()
        s = 3*h+np.cumsum(y)[MS-1]
        exact = w & ((h<bc) | ((h==bc) & (u<bg)))
        cover = w & ((s<c) | ((s==c) & (u<g)))
        counts[np.arange(len(NS)),enabled.astype(int),w.astype(int),exact.astype(int),cover.astype(int)] += 1
    return case,counts


def main():
    assert code_hashes()==FROZEN["code_sha256"] and np.all(3*R+4*NS+3*MS==1200)
    cs,gs,sizes = rules()
    plan = [dict(n=int(n),m=int(m),cutoff=int(c),gamma=g,null_envelope=size)
            for n,m,c,g,size in zip(NS,MS,cs,gs,sizes)]
    OUT.mkdir(exist_ok=True)
    (OUT/"plan.json").write_text(json.dumps(dict(designs=plan,cases=CASES,seed=SEED,
        reps=REPS, block=BLOCK, r=R, folds=4, planning_rate=TAU/2),indent=2))
    counts = np.zeros((len(CASES),len(NS),2,2,2,2),dtype=int)
    tasks = [(case,b) for b in range(REPS//BLOCK) for case in range(len(CASES))]
    with ProcessPoolExecutor(max_workers=10) as pool:
        for i,(case,total) in enumerate(pool.map(run_block,tasks),1):
            counts[case] += total
            if i%580==0: print(f"{i*BLOCK:,} independent samples completed",flush=True)
    rows = [dict(kind=kind,level=level,**design,**summarise(data))
            for (kind,level),batch in zip(CASES,counts)
            for design,data in zip(plan,batch)]
    (OUT/"results.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
