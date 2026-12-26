"""Run the locked Bondville external check with exact finite-roster calibration."""
import argparse
import hashlib
import json
import math
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import bondville_retention as source
from stream_temperature_benchmark import winds


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def short_pmf(size, ones, twos, m):
    # Draw the number of positives, then the number of twos among those positives.
    out = np.zeros(2*m + 1)
    pos = ones + twos
    for k in range(max(0, m-(size-pos)), min(pos, m)+1):
        prob = hypergeom.pmf(k, size, pos, m)
        if k == 0:
            out[0] += prob
            continue
        j = np.arange(max(0, k-ones), min(k, twos)+1)
        out[k+j] += prob * hypergeom.pmf(j, pos, twos, k)
    assert np.isclose(out.sum(), 1)
    return out


def null_calibration(N, M, n, m, tau, alpha):
    def floor_count(size):
        return int((Decimal(str(tau))*size).to_integral_value(rounding=ROUND_CEILING))
    long = hypergeom.pmf(np.arange(n+1), N, floor_count(N), n)
    if not m:
        laws = long[None, :]
    else:
        padded = np.zeros(3*n + 1)
        padded[::3] = long
        total = floor_count(M)
        # Every admissible histogram dominates one of these after lowering individual scores.
        laws = np.stack([np.convolve(padded, short_pmf(M, max(0,total-2*j), j, m))
                         for j in range((total+1)//2+1) if max(0,total-2*j)+j <= M])
    c = int(np.flatnonzero(laws.cumsum(axis=1).max(axis=0) >= alpha)[0])
    left = laws[:, :c].sum(axis=1)
    atom = laws[:, c]
    gamma = min(1., float(np.min((alpha-left[atom>0])/atom[atom>0])))
    size = float(np.max(left + gamma*atom))
    assert 0 <= gamma <= 1 and abs(size-alpha) < 1e-10
    return dict(c=c, gamma=gamma, nonrandom_size=float(left.max()), size=size,
                worst_zero_mass=float(laws[:,0].max()))


def pairing(triples, d, step):
    coef = 2*math.cos(2*math.pi*step/24)
    def left(u,v):
        l, r = np.abs(coef*u-v), np.abs(coef*v-u)
        return (l>=r) | ((l<=d)&(r<=d))
    a,b,c = triples.T
    return ((left(b,c)&(np.abs(a)<=d)).astype(int)
            + (~left(a,b)&(np.abs(c)<=d)).astype(int))


def endpoint_bounds(points, d):
    observed = np.isfinite(points)
    known = observed.all(axis=1)
    square = np.nansum(points**2, axis=1)
    hit = known & (square <= d*d)
    possible = ~known & (square <= d*d)
    return dict(total=len(points), both_read=int(known.sum()), hits=int(hit.sum()),
                unresolved=int(possible.sum()), lower=float(hit.mean()), upper=float((hit|possible).mean()))


def run():
    rd = source.OUT
    freeze = rd/"frozen.json"
    cfg = json.loads(freeze.read_text(encoding="utf-8"))
    assert digest(rd/"screen.json") == cfg["screen_sha256"]
    assert digest(rd/"counts.json") == cfg["counts_sha256"]
    assert digest(Path(source.__file__)) == cfg["reader_sha256"]
    counts = json.loads((rd/"counts.json").read_text(encoding="utf-8"))
    df, hashes = source.frame()
    assert hashes == counts["hashes"]
    idx,long,short,_ = source.masks(df)
    ss = source.disjoint(np.flatnonzero(short))
    occupied = np.zeros(len(df),dtype=bool)
    occupied[idx[ss]] = True
    ll = source.disjoint(np.flatnonzero(long & ~occupied[idx].any(axis=1)))
    assert len(np.unique(idx[np.r_[ss,ll]])) == 4*(len(ss)+len(ll))
    assert (len(ll), len(ss)) == (counts["disjoint_long_after_short"], counts["disjoint_short"])
    n,m,d,b,tau = (cfg[k] for k in ["n","m","d","b","tau"])
    rules = {label:null_calibration(len(ll), len(ss), n, k, tau, cfg["alpha"])
             for label,k in [("long",0),("paired",m)]}

    rng = np.random.Generator(np.random.PCG64(cfg["seed"]))
    ls = rng.choice(ll, n, replace=False)
    st = rng.choice(ss, m, replace=False)
    coin = float(rng.random())
    def normalize(v):
        return (v-cfg["center_wm2"])/cfg["scale_wm2"]
    x = normalize(df.primary.to_numpy())
    y = normalize(df["global"].to_numpy())
    pair_idx = idx[:, [3,0]]
    primary = x[pair_idx]
    reference = y[pair_idx]
    def hits(v):
        return (v*v).sum(axis=1)<=d*d
    def winding(v):
        good = v[np.isfinite(v).all(axis=1)]
        return bool(winds(good[~hits(good)], b))
    primary_w = winding(primary[ls])
    same_ref_w = winding(reference[ls])
    scores = pairing(x[idx[ss,:3]],d,cfg["step_hours"])
    short_sample = np.isin(ss, st)
    h = int(hits(primary[ls]).sum())
    cs = int(scores[short_sample].sum())
    for label,stat in [("long", h), ("paired",3*h+cs)]:
        rule=rules[label]
        rule.update(stat=int(stat),nonrandom=bool(primary_w and stat<rule["c"]),
                    randomised=bool(primary_w and (stat<rule["c"] or (stat==rule["c"] and coin<rule["gamma"]))))
    ref_bounds=endpoint_bounds(reference,d)
    valid=np.flatnonzero(np.isfinite(reference).all(axis=1))
    ref_rng=np.random.default_rng(cfg["reference_witness_seed"])
    ref_w=winding(reference[ref_rng.choice(valid,min(512,len(valid)),replace=False)])
    verdict=("entry null" if ref_bounds["lower"]>=tau else
             "loop and low entry" if ref_w and ref_bounds["upper"]<tau else "unresolved")
    both=np.isfinite(primary).all(axis=1)&np.isfinite(reference).all(axis=1)
    p_hit,r_hit=hits(primary[both]),hits(reference[both])
    residual=(df.primary-df["global"]).dropna().abs()
    floor_l=float(hits(primary[ll]).mean())
    floor_s=float(scores.mean())
    check=dict(long_entry=floor_l, short_mean=floor_s, short_hist=np.bincount(scores,minlength=3).tolist(),
               both_entry_branch_floors=bool(min(floor_l,floor_s)>=tau),
               geometry_certified_on_same_long_draw=same_ref_w,
               primary_reference_call_counts=dict(both_hit=int((p_hit&r_hit).sum()),
                   primary_only_hit=int((p_hit&~r_hit).sum()),reference_only_hit=int((~p_hit&r_hit).sum()),
                   neither=int((~p_hit&~r_hit).sum())),
               paired_readings=len(residual), median_abs_difference_wm2=float(residual.median()),
               p95_abs_difference_wm2=float(residual.quantile(.95)))
    audit = pd.DataFrame({"start_utc":df.index[ss], "missing_time_utc":df.index[ss+3*source.STRIDE],
        "sampled":short_sample,"primary_0":df.primary.to_numpy()[ss],
        "primary_1":df.primary.to_numpy()[ss+source.STRIDE],"primary_2":df.primary.to_numpy()[ss+2*source.STRIDE],
        "diffuse_3_missing":df.diffuse.isna().to_numpy()[ss+3*source.STRIDE],
        "direct_3_missing":df.direct.isna().to_numpy()[ss+3*source.STRIDE],
        "reference_0":df["global"].to_numpy()[ss],"reference_3":df["global"].to_numpy()[ss+3*source.STRIDE],
        "short_score":scores})
    audit["reference_hit"]=pd.array([bool(hits(v[None,:])[0]) if np.isfinite(v).all() else pd.NA for v in reference[ss]],dtype="boolean")
    out=dict(frozen_sha256=digest(freeze),scope="2025 station calendar; finite-roster draws", rules=rules, seed=cfg["seed"],
        coin=coin,hits_in_sample=h,short_score_sum=cs,primary_winding=primary_w,
        distinct_long_start_days=len(df.index[ls].normalize().unique()),distinct_short_start_days=len(df.index[st].normalize().unique()),
        reference=dict(calendar=ref_bounds, winding_certificate=ref_w, verdict=verdict,
                       natural_shorts=endpoint_bounds(reference[ss],d),sampled_shorts=endpoint_bounds(reference[st],d)),
        audit=check,long_sample_start_utc=df.index[ls].astype(str).tolist())
    return out,audit


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=source.OUT)
    path=parser.parse_args().output
    out,ledger=run()
    path.mkdir(exist_ok=True,parents=True)
    (path/"validation.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    ledger.to_csv(path/"natural_endpoints.csv",index=False,float_format="%.8f")
    print(json.dumps({k:v for k,v in out.items() if k!="long_sample_start_utc"},indent=2))
