"""Boundary size and threshold sensitivity of the archived Study 2 test.

All additional mixture scenarios use the original 64/64 fits and calibration.
The mixture fraction indexes a design scenario; it is never estimated from
the second half. No raw-trajectory replays are attributed to a new design.
"""
import json
import numpy as np
from scipy.stats import binom

from primary_entry_budget import COVER, D, LOW, TAU, TARGET
from soft_pairing_budget import OUT, powers, verify_frozen_menu

A = 2 * np.arcsin(D) / np.pi


def count_probability(n, m, k, gamma, positive, double, long_mass):
    """Vectorised over short tails; long_mass can include witness probabilities."""
    positive, double = np.broadcast_arrays(np.atleast_1d(positive), np.atleast_1d(double))
    cdf = np.ones((k + 1, positive.size))
    for _ in range(m):
        nxt = (1 - positive) * cdf
        nxt[1:] += (positive - double) * cdf[:-1]
        nxt[2:] += double * cdf[:-2]
        cdf = nxt
    ans = np.zeros(positive.size)
    for h, prob in enumerate(long_mass):
        j = k - 3 * h
        prev = cdf[j - 1] if j else 0.
        ans += prob * (prev + gamma * (cdf[j] - prev))
    return ans


def calibration_bracket(n, m, k, gamma, grid):
    # Lower = attained on the relaxed count-law boundary. Upper = monotone
    # rectangle cover. Neither number presupposes attainability by a path law.
    h = np.arange(k // 3 + 1)
    mass = binom.pmf(h, n, TAU)
    v = np.linspace(0, TAU / 2, grid + 1)
    lo = count_probability(n, m, k, gamma, TAU-v, v, mass)
    hi = count_probability(n, m, k, gamma, TAU-v[1:], v[:-1], mass)
    return [float(lo.max()), float(hi.max()), float(v[lo.argmax()])]


def boundary_audit(menu, index, rates, archive_bound):
    n,m,k,g = (x[index].item() for x in menu)
    h = np.arange(k//3+1)
    masses = binom.pmf(h, n, TAU)
    original = calibration_bracket(n,m,k,g,256)
    tight = calibration_bracket(n,m,k,g,16384)
    assert abs(original[1]-archive_bound)<1e-12 and tight[1] <= original[1]+1e-12
    # Q = i I + s S + x J*, i+x*a=tau. The triple marginal of J*
    # is iid arcsine. Its exact mean score is a for every single-endpoint
    # selector by independence and equality of the two overlap marginals.
    # The entire stochastic order does not follow from the mean alone.
    # For a certified lower bound with uncertain double rate, bound the
    # two upper tails independently by the simultaneous CP limits.
    cases = []
    # Choose one explicit stationary weight near the relaxed maximiser.
    # Use a fixed nominal arcsine double-score probability (0.13);
    # inference below uses the archived simultaneous intervals for each fit.
    target_weight = min(tight[2]/.13, TAU/A)
    for x in sorted({0., TAU/(2*A), TAU/A, target_weight}):
        i = max(0., TAU-x*A)
        s = 1-i-x
        # Given H=h, smooth long records are Bin(n-h,s/(1-tau)).
        # A smooth-only polygon is sufficient even if other exteriors contribute.
        smooth_frac = np.clip(s/(1-TAU), 0., 1.)
        w = np.array([binom.pmf(np.arange(n-j+1), n-j, smooth_frac) @ COVER[:n-j+1]
                      for j in h])
        dlo = x*rates[:,1,0,1]
        dhi = x*rates[:,1,2,1]
        # Partition each CP interval for v so positive=tau-v and double=v
        # vary together. The extrema at opposite corners enclose each slab.
        edges = np.linspace(dlo,dhi,65)
        left,right = edges[:-1].ravel(),edges[1:].ravel()
        lb = count_probability(n,m,k,g,TAU-left,right,masses*w).reshape(64,-1).min(axis=0)
        ub = count_probability(n,m,k,g,TAU-right,left,masses).reshape(64,-1).max(axis=0)
        ub = np.minimum(ub, tight[1])
        if x==0.: # exactly uniform unit-circle exterior in this case
            ub=lb
        cases.append(dict(jstar=x,inner=i,smooth=s,
                          smallest_fit_lower=float(lb.min()),largest_fit_lower=float(lb.max()),
                          smallest_fit_upper=float(ub.min()),largest_fit_upper=float(ub.max())))
    return dict(n=n,m=m,cut=k,gamma=g,calibrated=archive_bound,
                relaxed_grid_lower=tight[0],relaxed_grid_upper=tight[1],
                grid_maximizer_double=tight[2],stationary_boundary=cases)


def nondominated_upper(a):
    return [i for i, row in enumerate(a) if not np.any(
        np.all(a>=row,axis=1)&np.any(a>row,axis=1))]


def scalar_powers(menu, index, rates, e, bound):
    n,m,k,g = (x[index].item() for x in menu)
    positive,double=(LOW*np.array([1,0]) + (1-LOW)*e*rates[:,1,bound]).T
    h=np.arange(k//3+1)
    return count_probability(n,m,k,g,positive,double,binom.pmf(h,n,LOW)*COVER[n-h])


def main():
    validation=json.loads((OUT/'validation.json').read_text())
    archive=np.load(OUT/'frozen.npz')
    verify_frozen_menu(OUT/'frozen.npz', validation['frozen_hash'])
    rates=np.array(validation['all_rate_bounds'])
    assert np.all(rates[:,0]==0) and validation['certified_smooth']==128
    menu=tuple(archive[key] for key in ('n','m','k','g'))
    ns,ms,_,_=menu
    dev=rates[:64]; held=rates[64:]
    keep=nondominated_upper(dev[:,1,2])
    def ix(n,m):
        hit,=np.flatnonzero((ns==n)&(ms==m))
        return hit
    fixed=ix(209,86)
    ecrit=(TAU-LOW)/((1-LOW)*A)
    rows=[]
    for e in [0.,.01,.02,.03,.035,ecrit,.05,.08,1.]:
        floor=np.ones(len(ns))
        for i in (keep if e else [0]):
            tails=LOW*np.array([1,0])+(1-LOW)*e*dev[i,1,2]
            floor=np.minimum(floor,powers(menu,*tails,LOW))
        feasible=np.flatnonzero(floor>=TARGET)
        n=ns[feasible[0]]
        # Prefer m=0 on a tie; the archived menu is ordered by n then m.
        idx=feasible[0]
        assert np.all(ns[feasible]>=n) and np.all(ms[feasible[ns[feasible]==n]]>=ms[idx])
        lo=scalar_powers(menu,idx,held,e,2)
        points=scalar_powers(menu,idx,held,e,1)
        fixed_lo=scalar_powers(menu,fixed,held,e,2)
        fixed_point=scalar_powers(menu,fixed,held,e,1)
        rows.append(dict(e=e,T=LOW+(1-LOW)*e*A,n=int(n),m=int(ms[idx]),
                         cost=int(96+4*n+3*ms[idx]),development_lower=float(floor[idx]),
                         held_min_lower=float(lo.min()),held_successes=int(np.sum(lo>=TARGET)),
                         held_median_point=float(np.median(points)),saving=int(232-n),
                         frozen209_median=float(np.median(fixed_point)),
                         frozen209_min_lower=float(np.min(fixed_lo))))
    assert [(z['n'],z['m']) for z in rows[:2]]==[(158,157),(209,86)]
    report=dict(archive=validation['frozen_hash'],threshold_fraction=ecrit,scenarios=rows,
                boundary=[boundary_audit(menu,ix(n,m),held,float(archive['size'][ix(n,m)]))
                          for n,m in [(158,157),(209,86),(210,88),(232,0)]],
                existing_replay={"n":210,"m":88,"pilot_index":64,
                                 "values":validation["trajectory_check"]})
    dest=OUT/'m5_boundary_audit.json'
    dest.write_text(json.dumps(report,indent=2)+'\n')
    for r in rows: print(r['e'],r['n'],r['m'],r['held_successes'],r['held_min_lower'],r['frozen209_median'])
    for r in report['boundary']:
        print('boundary',r['n'],r['m'],r['relaxed_grid_lower'],r['relaxed_grid_upper'],
              [(round(v['smallest_fit_lower'],7),round(v['largest_fit_upper'],7)) for v in r['stationary_boundary']])


if __name__=='__main__':
    main()

