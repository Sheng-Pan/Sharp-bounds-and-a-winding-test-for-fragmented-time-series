"""Screen by unlabelled development-triple scores, freeze, then independently validate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from study1_common_sample import binomial_rule, geometry, reject, sample
import numpy as np
from scipy.stats import beta, binomtest
from conditional_pairing_budget import trajectory
from primary_entry_budget import D, TAU
from study1_local_cover import cover_scores
from study1_pilot_disk_cover import scores as original_scores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/study1_local_cover"
LAWS = ("base","fast","markov","entry_null","shift_boundary","markov_null")
MENU = [(k,mag,pool) for k in (1,3,7) for mag in (False,True) for pool in (False,True)]
DEV_SEED, VAL_SEED = 61304211, 61304212
BLOCK = 100
DEV_REPS, VAL_REPS = 800, 10000


def draw(rng, law, count, length):
    if law == "shift_boundary":
        return trajectory(rng,count,length,TAU,True,.03)[0]
    return sample(rng,law,count,length)


def code_hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), Path(__file__).with_name("study1_local_cover.py"))}


def save(name, data):
    OUT.mkdir(exist_ok=True)
    file = OUT/(name+".json")
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    temp.replace(file)


def run_block(task):
    stage,law,block,designs,fixed = task
    dev = stage == "develop"
    seed = DEV_SEED if dev else VAL_SEED
    rp,rs,rl,ru = map(np.random.default_rng,
        np.random.SeedSequence([seed,LAWS.index(law),block]).spawn(4))
    r,n,m = (fixed[k] for k in ("r","n","m"))
    total = np.zeros(len(designs) if dev else 12,dtype=np.int64)
    for _ in range(BLOCK):
        pilot = draw(rp,law,r,3)
        short = draw(rs,law,m,3)
        fits = cover_scores(pilot,short,D,designs)
        if dev:
            total += [int(fits[d].sum()) for d in designs]
            continue
        _,h,w = geometry(draw(rl,law,n,4))
        u = ru.random()
        new = fits[designs[0]]
        old = original_scores(pilot,short)[-1]
        c,g = fixed["cutoff"],fixed["gamma"]
        a = bool(w and reject(3*h+new.sum(),c,g,u))
        b = bool(w and reject(3*h+old.sum(),c,g,u))
        pure = bool(w and reject(h,*binomial_rule(n),u))
        total += [a,b,pure,a and not b,b and not a,w,new.sum(),old.sum(),
                  (new==1).sum(),(new==2).sum(),a and not pure,pure and not a]
    return law,total


def run(stage, laws, reps, designs, fixed):
    tasks = [(stage,law,i,designs,fixed) for i in range(reps//BLOCK) for law in laws]
    total = {law:0 for law in laws}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for law,counts in pool.map(run_block,tasks):
            total[law] += counts
    return total


def develop():
    fixed = json.loads((ROOT/"results/study1_disk_allocation/frozen.json").read_text())["fewest_longs"]
    fixed = {key:fixed[key] for key in ("r","n","m","cutoff","gamma")}
    totals = run("develop",LAWS[:3],DEV_REPS,MENU,fixed)
    # One global policy. Selection has no access to the generating law, latent
    # events, long observations, test decisions or validation data.
    pooled = sum(totals.values())
    i = int(np.argmin(pooled))
    result = dict(designs=MENU, criterion="minimum pooled observed evaluation score, menu order breaks ties",
                  totals=pooled.tolist(), totals_by_law={k:v.tolist() for k,v in totals.items()},
                  reps_per_law=DEV_REPS,development_seed=DEV_SEED, selected=MENU[i],fixed=fixed,
                  validation_seed=VAL_SEED,validation_laws=LAWS,validation_reps=VAL_REPS,
                  power_check="three simultaneous one-sided 95% exact lower bounds above 0.90",
                  code_sha256=code_hashes())
    save("frozen",result)
    print("Frozen",MENU[i],pooled[i],flush=True)


def validate():
    plan = json.loads((OUT/"frozen.json").read_text())
    assert plan["code_sha256"] == code_hashes()
    assert plan["validation_reps"] == VAL_REPS and plan["validation_seed"] == VAL_SEED
    assert tuple(plan["validation_laws"]) == LAWS and DEV_SEED != VAL_SEED
    totals = run("validate",LAWS,VAL_REPS,[tuple(plan["selected"])],plan["fixed"])
    keys = ("confirm","old_confirm","long_only","wins_old","losses_old","witness","short_total",
            "old_short_total","ones","twos","wins_long","losses_long")
    rows = {}
    for law,counts in totals.items():
        row = dict(zip(keys,map(int,counts)))
        a,b = row["confirm"],row["old_confirm"]
        assert a-b == row["wins_old"]-row["losses_old"]
        assert a-row["long_only"] == row["wins_long"]-row["losses_long"]
        assert row["short_total"] == row["ones"]+2*row["twos"]
        row["ci95"] = list(binomtest(a,VAL_REPS).proportion_ci())
        if law in LAWS[:3]:
            row["simultaneous_lower"] = beta.ppf(.05/3,a,VAL_REPS-a+1) if a else 0.
        rows[law] = row
    save("validation",dict(frozen=plan,counts=rows))
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("develop","validate"))
    args = parser.parse_args()
    develop() if args.stage=="develop" else validate()
