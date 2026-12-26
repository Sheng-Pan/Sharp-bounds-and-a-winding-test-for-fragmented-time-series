"""Study 1/2 matched-fragment comparison. Leaves submission files untouched."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import csv
import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
import zipfile

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from numba import njit
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
if "MARKOV2_FROZEN" in os.environ:
    sys.path.insert(0, os.environ["MARKOV2_FROZEN"])
from pilot_switch_studies import CASES, lookup, oof_counts, draw_study1, draw_study2, RULE
from study1_literature import geometry, binomial_rule, reject, WIDTH, D
from study1_local_cover import cover_scores
from study1_disk_allocation import paired_interval

METHODS = ("binomial", "markov1", "markov2", "ccs")
SCENARIOS = [("study1","base"), ("study1","entry_null")]
SCENARIOS += [(kind,k) for kind in ("power","boundary") for k in (.01,.02,.035)]
SCENARIOS += [case for case in CASES if case[0] == "rank"]


@njit
def binned_hits(query, long, short, wl, ws, uniforms):
    # Preserve the original transition and weight order for the first-order replay.
    n, m = len(long), len(short)
    counts = np.zeros(2, dtype=np.int64)
    for order in (1,2):
        total = n*(4-order) + m*(3-order)
        bins = np.zeros((total, 2), dtype=np.int64)
        endpoint2, weight = np.empty(total), np.empty(total)
        pos = 0
        for source in range(2):
            words = long if source == 0 else short
            weights = wl if source == 0 else ws
            for i in range(len(words)):
                for t in range(words.shape[1]-order):
                    bins[pos,0] = int(np.floor(words[i,t]/WIDTH+.5))
                    if order == 2:
                        bins[pos,1] = int(np.floor(words[i,t+1]/WIDTH+.5))
                    endpoint2[pos] = words[i,t+order]**2
                    weight[pos] = weights[i]
                    pos += 1
        for i in range(len(query)):
            x2 = query[i,0]**2
            if x2>D**2:
                continue
            g0 = int(np.floor(query[i,3-order]/WIDTH+.5))
            g1 = int(np.floor(query[i,2]/WIDTH+.5)) if order==2 else 0
            nearest, denominator, numerator = 2**31-1, 0., 0.
            for v in range(total):
                gap=(bins[v,0]-g0)**2+(bins[v,1]-g1)**2
                if gap<nearest:
                    nearest,denominator,numerator=gap,0.,0.
                if gap==nearest:
                    denominator += weight[v]
                    if x2+endpoint2[v]<=D**2:
                        numerator += weight[v]
            counts[order-1] += uniforms[i]*denominator < numerator
    return counts


@lru_cache(None)
def config(panel):
    if panel=="A":
        n,m,c,g,ld,sd,seed=60,256,2,.4626854718001487,207,296,635814023
    else:
        n,m,c,g,ld,sd,seed=207,60,4,.5612818154758926,207,60,620126741
    screen, baseline=lookup(n,m,c,g)
    return n,m,c,g,ld,sd,seed,screen>baseline,binomial_rule(n),binomial_rule(n+64+m)


def run_block(task):
    panel,index,block = task
    kind,level=CASES[index]
    n,m,c,g,ld,sd,seed,gate,bc,mc=config(panel)
    rp,rl,rs,ru,_,rm=map(np.random.default_rng,np.random.SeedSequence([seed,index,block]).spawn(6))
    def draw(rng,size,length):
        if kind=="study1":
            return draw_study1(rng,level,size,length)
        return draw_study2(rng,size,length,kind,level)
    joint=np.zeros(16,dtype=np.int64)
    witness=0
    for _ in range(100):
        pilot=draw(rp,64,3)
        long=draw(rl,ld,4)[:n]
        eval_short=draw(rs,sd,3)[:m]
        coin=ru.random()
        _,h,w=geometry(long)
        if not w:
            joint[0]+=1
            continue
        witness+=1
        shorts=np.vstack((pilot,eval_short))
        imputed=np.zeros(2,dtype=np.int64)
        for fold in (0,1):
            l,s=long[1-fold::2],shorts[1-fold::2]
            hold=shorts[fold::2]
            imputed+=binned_hits(hold,l,s,rm.exponential(size=len(l)),rm.exponential(size=len(s)),rm.random(len(hold)))
        exact=reject(h,*bc,coin)
        ccs=exact
        if gate[oof_counts(pilot)]:
            y=cover_scores(pilot,eval_short,D,[RULE])[RULE]
            ccs=reject(3*h+y.sum(),c,g,coin)
        decisions=[exact, reject(h+imputed[0],*mc,coin),reject(h+imputed[1],*mc,coin),ccs]
        joint[sum(int(d)<<i for i,d in enumerate(decisions))]+=1
    return panel,index,joint,witness


def archive(panel):
    low=panel=="A"
    folder=ROOT/"results"/("pilot_switch_scarcity" if low else "pilot_switch_studies")
    rows=[r for r in json.loads((folder/"results.json").read_text()) if not low or r["n"]==60]
    shells=json.loads((folder/("shell_counts_n60.json" if low else "shell_counts.json")).read_text())
    return {(r["kind"],r["level"]):r for r in rows},{(r["kind"],r["level"]):r for r in shells}


def main():
    with tempfile.TemporaryDirectory() as frozen:
        packaged = ROOT / "code" / "frozen" / "study1_local_cover.py"
        if packaged.is_file():
            src = packaged.read_bytes()
        else:
            with zipfile.ZipFile(ROOT/"submission"/"replication.zip") as pack:
                src=pack.read("code/frozen/study1_local_cover.py")
        assert hashlib.sha256(src).hexdigest()=="5197f23b405b7943fa7eb6522a06408189f2b53557256d11056d282200a2c50f"
        (Path(frozen)/"study1_local_cover.py").write_bytes(src)
        os.environ["MARKOV2_FROZEN"]=frozen
        totals={}
        tasks=[(p,CASES.index(case),b) for b in range(100) for case in SCENARIOS for p in ("A","B")]
        with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("spawn")) as pool:
            for t,(p,i,j,w) in enumerate(pool.map(run_block,tasks,chunksize=2),1):
                joint,witness=totals.get((p,i),(np.zeros(16,dtype=np.int64),0))
                totals[p,i]=joint+j,witness+w
                if t%220==0:
                    print(f"{t}/{len(tasks)} blocks",flush=True)
    records=[]
    for p in ("A","B"):
        reference,shells=archive(p)
        for kind,level in SCENARIOS:
            joint,w=totals[p,CASES.index((kind,level))]
            masks=np.arange(16)
            counts={method:int(joint[(masks & (1<<i))!=0].sum()) for i,method in enumerate(METHODS)}
            old=reference[kind,level]
            assert (joint.sum(),w,counts["binomial"],counts["ccs"])==(10000,old["witness"]["count"],old["binomial"]["count"],old["switch"]["count"])
            if (kind,level) in shells:
                assert counts["markov1"]==shells[kind,level]["completion"]
            wins=int(joint[(masks&12)==4].sum())
            losses=int(joint[(masks&12)==8].sum())
            intervals={key:list(binomtest(value,10000).proportion_ci()) for key,value in counts.items()}
            records.append(dict(panel=p,kind=kind,level=level,witness=w,counts=counts,ci95=intervals,
                markov2_vs_ccs=dict(wins=wins,losses=losses,ci95=paired_interval(wins,losses,10000)),joint=joint.tolist()))
    (HERE/"results.json").write_text(json.dumps(dict(reps=10000,methods=METHODS,rows=records),indent=2))
    with (HERE/"rates.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(["panel","scenario","level","replications","witness_pct",*METHODS,"markov2_lower95_pct","markov2_upper95_pct","markov2_minus_ccs_pp","paired_lower95_pp","paired_upper95_pp"])
        for r in records:
            diff=r["markov2_vs_ccs"]
            writer.writerow([r["panel"],r["kind"],r["level"],10000,r["witness"]/100,
                *[r["counts"][key]/100 for key in METHODS],*[round(100*x,4) for x in r["ci95"]["markov2"]],
                (diff["wins"]-diff["losses"])/100,*[round(100*x,4) for x in diff["ci95"]]])
    print("All common-sample replay checks passed.",flush=True)


if __name__=="__main__":
    main()
