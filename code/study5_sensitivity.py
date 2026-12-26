"""Section 5 sensitivity experiments. Run: python code/study5_sensitivity.py"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from hummingbird_winding import first_witness
from study1_local_cover import candidate_bands, neighbours, choose_bands
from soft_pairing_budget import MAX_SCORE, calibrate, short_cdfs

ROOT = Path(__file__).resolve().parents[1]
D, B, TAU = .65, .32, .02
SEED, REPS = 81640319, 4000
LAGS, NOISE = (2, 3, 4), (0., .025, .05, .10)
RATIOS, LONG_COUNTS = (.35, .55, .60, .65, .80, .99), (30, 60, 207)
VALUES = np.array([1., np.sqrt(3)/2, .5, 0., -.5, -np.sqrt(3)/2, -1.])
SMALL, ZERO = VALUES**2 <= D**2, VALUES == 0
LEFT = np.stack((SMALL, np.zeros(7, bool), ZERO))
RIGHT = np.stack((np.zeros(7, bool), SMALL, ZERO))


def population(j, eps):
    phase = np.arange(12)
    emissions = np.zeros((12, 7))
    for shift, prob in ((0, 1-eps), (-1, eps/2), (1, eps/2)):
        tick = (phase+shift) % 12
        emissions[phase, np.minimum(tick, 12-tick)] += prob
    words = emissions.copy()
    for step in range(1, j):
        words = (words[:, :, None]*np.roll(emissions, -step, axis=0)[:, None, :]).reshape(12, -1)
    mu = words.mean(axis=0)
    pairs = emissions.T @ np.roll(emissions, -j, axis=0) / 12
    assert np.allclose(mu.reshape(7,-1).sum(axis=0), mu.reshape(-1,7).sum(axis=1))
    return mu, pairs


def costs(mass):
    return LEFT @ mass.reshape(7, -1) + (mass.reshape(-1, 7) @ RIGHT.T).T


def score(rule, words, cells):
    left = LEFT[rule[words % cells], words // cells]
    right = RIGHT[rule[words // 7], words % 7]
    return left.astype(np.int8)+right


def calibration():
    n = 60
    ms = np.array(sorted({256, *[(1200-(j+1)*n)//j-64 for j in LAGS]}))
    edges = np.linspace(0, TAU/2, 257)
    cdf = short_cdfs(ms.max(), TAU-edges[1:], edges[:-1])
    long_mass = binom.pmf(np.arange(MAX_SCORE//3+1), np.arange(n+1)[:, None], TAU)
    cs, gs, sizes = calibrate(np.full(len(ms), n), ms, cdf, long_mass)
    assert min(cs) >= 0 and max(sizes) <= .05
    return {int(m):(int(c),float(g)) for m,c,g in zip(ms,cs,gs)}


def certificate(points, b):
    if len(points)<3:
        return False
    ids = np.arange(len(points)).reshape(1,-1)
    return bool(first_witness(np.ascontiguousarray(points), ids, b)[0] <= len(points))


def noise_experiment(j, eps_index, reps, critical):
    eps = NOISE[eps_index]
    mu, pairs = population(j, eps)
    costs_pop = costs(mu)
    oracle = costs_pop.argmin(axis=0)
    cells = len(oracle)
    T = float(costs_pop.min(axis=0).sum())
    alphabet_words = VALUES[np.stack(np.unravel_index(np.arange(7**j), (7,)*j), axis=1)]
    overlap_words = alphabet_words[:cells, 1:]
    active_overlaps = np.flatnonzero(mu.reshape(7, -1).sum(axis=0) > 0)
    queries, inverse = np.unique(np.abs(overlap_words[active_overlaps]), axis=0, return_inverse=True)
    norm = np.linalg.norm(queries, axis=1)
    radii = candidate_bands(D)
    pos = np.transpose(np.nonzero(pairs))
    pts = VALUES[pos]
    ep = pairs[tuple(pos.T)]
    inside = (pts**2).sum(axis=1) <= D**2
    theta = float(ep[inside].sum())
    assert theta <= T+1e-12
    oracle_mean = mu @ score(oracle, np.arange(len(mu)), cells)
    assert np.isclose(oracle_mean,T)
    rp, rl, rs, ru = map(np.random.default_rng, np.random.SeedSequence([SEED,j,eps_index]).spawn(4))
    n = 60
    equal_m = (1200-(j+1)*n)//j-64
    designs = sorted({256, equal_m})
    # Columns: oracle entry and joint; fitted entry and joint; witness.
    counts = {m:np.zeros(5,dtype=int) for m in designs}
    excess = np.empty((reps,2))
    long_hist = rl.multinomial(n, ep, size=reps)
    hit = long_hist[:,inside].sum(axis=1)
    wind_cache = {}
    for i in range(reps):
        words = rp.choice(len(mu),256,p=mu)
        for k,r in enumerate((64,256)):
            (left, dl), (right, dr) = neighbours(alphabet_words[words[:r]], queries, 1, True, True)
            local = choose_bands(left, right, np.maximum(dl, dr), norm, radii, 1)
            bands = np.zeros((cells, 2))
            bands[active_overlaps] = local[inverse]
            left_hits = np.abs(VALUES)[:, None] <= bands[:, 0] + 1e-14
            right_hits = np.abs(VALUES)[None, :] <= bands[:, 1, None] + 1e-14
            scores = left_hits.ravel().astype(np.int8) + right_hits.ravel()
            excess[i,k] = mu @ scores - T
            if k == 0:
                fitted_scores = scores
        active = long_hist[i,~inside]>0
        key = active.tobytes()
        if key not in wind_cache:
            wind_cache[key] = certificate(pts[~inside][active],B)
        wind = wind_cache[key]
        eval_words = rs.choice(len(mu),max(designs),p=mu)
        ys = [score(oracle, eval_words, cells).cumsum(), fitted_scores[eval_words].cumsum()]
        u = ru.random()
        for m in designs:
            c,g = critical[m]
            decisions=[]
            for cumulative in ys:
                total = 3*hit[i]+cumulative[m-1]
                decisions.append(bool(total<c or (total==c and u<g)))
            a,b=decisions
            counts[m] += [a,a and wind,b,b and wind,wind]
    assert (excess >= -1e-12).all()
    return dict(j=j,eps=eps,theta=theta,T=T,offset_winds=certificate(pts[~inside],B),
                excess=excess.mean(axis=0).tolist(),excess_mcse=(excess.std(axis=0,ddof=1)/np.sqrt(reps)).tolist(),
                designs=[dict(n=n,m=m,readings=j*(64+m)+(j+1)*n,cutoff=critical[m][0],
                              gamma=critical[m][1],counts=counts[m].tolist()) for m in designs])


def gap_experiment(reps):
    rows=[]
    # The angle of a lag pair has the uniform arc law; common uniforms pair gap controls.
    uniforms=np.random.default_rng([SEED,991]).random((reps,max(LONG_COUNTS)))
    for ratio in (0.,.60):
        g=np.arcsin(D*ratio)
        angles=np.pi/4+g+(2*np.pi-2*g)*uniforms
        for n in LONG_COUNTS:
            ang=np.sort(angles[:,:n],axis=1)
            maxgap=np.maximum(np.diff(ang,axis=1).max(axis=1),ang[:,0]+2*np.pi-ang[:,-1])
            for rho in RATIOS:
                b=D*rho
                passed = maxgap <= 2*np.arcsin(b)
                # Check the angular criterion against the paper's chord-graph algorithm.
                for a, target in zip(ang[:12],passed[:12]):
                    assert certificate(np.column_stack((np.cos(a),np.sin(a))), b)==target
                if rho <= ratio:
                    assert not passed.any()
                ws=int(passed.sum())
                # Zero entries in all episodes. Integrate the exact long-only boundary coin.
                at_zero=min(1.,.05/(1-TAU)**n)
                rows.append(dict(gap_ratio=ratio,n=n,b_over_d=rho,population=bool(rho>=ratio),
                                 winding=ws,joint=ws/reps*at_zero))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results/study5_sensitivity.json")
    args=parser.parse_args()
    critical=calibration()
    data=dict(seed=SEED,reps=REPS,d=D,b=B,tau=TAU,alpha=.05,pilot_sizes=[64,256],
              count_order=["oracle_entry","oracle_joint","fitted_entry","fitted_joint","winding"],
              noise=[noise_experiment(j,k,REPS,critical) for j in LAGS for k in range(len(NOISE))],
              geometry=gap_experiment(REPS))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

