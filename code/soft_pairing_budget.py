"""Calibrate a double-tolerant pairing score and evaluate it after repeated independent fits."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.stats import beta, binom

from conditional_pairing_budget import trajectory
from learned_pairing_freeze import digest, fit, score
from learned_pairing_validate import modulated, modulated_certificate
from primary_entry_budget import ALPHA, COVER, D, LOW, TAU, TARGET, winding

OUT = Path(__file__).resolve().parents[1]/"results"/"soft_pairing_1200"
PROTOCOL = OUT/"protocol.json"
PREVIOUS = OUT.parent/"learned_pairing_1200"
MAX_SCORE = 32


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def frozen_menu_id(path):
    """Identify a reproduced version of the released menu, allowing numerical roundoff."""
    raw_hash = digest(path)
    reference_path = path.with_name("menu_reference.json.gz")
    if not reference_path.exists():
        return raw_hash
    with gzip.open(reference_path, "rt", encoding="utf-8") as source:
        reference = json.load(source)
    if raw_hash == reference["archive_sha256"]:
        return raw_hash
    arrays = reference["arrays"]
    with np.load(path, allow_pickle=False) as actual:
        if set(actual.files) != set(arrays):
            return raw_hash
        for name, values in arrays.items():
            expected = np.asarray(values)
            a = actual[name]
            if a.shape != expected.shape or a.dtype.kind != expected.dtype.kind:
                return raw_hash
            if expected.dtype.kind == "f":
                if not np.isfinite(a).all() or not np.allclose(a, expected, rtol=0, atol=1e-12):
                    return raw_hash
            elif not np.array_equal(a, expected):
                return raw_hash
        if np.any((actual["g"] < 0) | (actual["g"] > 1)) or np.any(actual["size"] >= ALPHA):
            return raw_hash
    return reference["archive_sha256"]


def verify_frozen_menu(path, expected_hash):
    # Also accept a historical result bound to these exact archive bytes.
    if digest(path) != expected_hash and frozen_menu_id(path) != expected_hash:
        raise ValueError("Frozen calibration menu differs from the one used for these results")


def short_cdfs(mmax, positive, double):
    # CDF recurrence for partial sums of iid {0,1,2} scores.
    positive, double = np.atleast_1d(positive), np.atleast_1d(double)
    c = np.zeros((mmax+1, MAX_SCORE+1, len(positive)))
    c[0] = 1.
    for m in range(1,mmax+1):
        c[m] = (1-positive)*c[m-1]
        c[m,1:] += (positive-double)*c[m-1,:-1]
        c[m,2:] += double*c[m-1,:-2]
    return c


def capped_cdfs(mmax,positive,double,allowed):
    """P(number positive <= k, number double <= allowed), with allowed 0 or 1."""
    positive,double = np.atleast_1d(positive),np.atleast_1d(double)
    out = np.zeros((mmax+1,MAX_SCORE+1,len(positive)))
    out[0] = 1.
    zero = out[0].copy()
    for m in range(1,mmax+1):
        out[m] = (1-positive)*out[m-1]
        out[m,1:] += (positive-double)*out[m-1,:-1]
        if allowed==1:
            out[m,1:] += double*zero[:-1]
            next_zero = (1-positive)*zero
            next_zero[1:] += (positive-double)*zero[:-1]
            zero = next_zero
    return out


@njit
def calibrate(ns, ms, cdf, long_mass, weight=3):
    # Maximise a monotone envelope over all null intervals, including boundary randomization.
    level = .05 - 1e-10
    g = np.empty(len(ns))
    cuts = np.full(len(ns),-1)
    sizes = np.empty(len(ns))
    V = cdf.shape[2]
    for i in range(len(ns)):
        n,m = ns[i],ms[i]
        prev = np.zeros(V)
        curr = np.empty(V)
        for k in range(cdf.shape[1]):
            for v in range(V):
                s = 0.
                for h in range(min(n,k//weight)+1):
                    s += long_mass[n,h]*cdf[m,k-weight*h,v]
                curr[v] = s
            if np.max(curr) >= level:
                gamma = 1.
                for v in range(V):
                    if curr[v]>prev[v]:
                        gamma = min(gamma,(level-prev[v])/(curr[v]-prev[v]))
                cuts[i] = k
                g[i] = max(0.,gamma)
                sizes[i] = np.max(prev+g[i]*(curr-prev))
                break
            prev,curr = curr,prev
    return cuts,g,sizes


def freeze():
    p = load(PROTOCOL)
    ss = np.random.SeedSequence(p["pilot_seed"]).spawn(p["pilots"])
    coefficients = []
    for s in ss:
        x,_ = trajectory(np.random.default_rng(s),32,3,LOW,True)
        coefficients.append(fit(x))
    avail = p["budget"]-p["pilot_readings"]
    allocations = [(n,m) for n in range(1,avail//4+1) for m in range((avail-4*n)//3+1)]
    ns,ms = np.array(allocations).T.copy()
    edges = np.linspace(0,TAU/2,257)
    cdf = short_cdfs(ms.max(), TAU-edges[1:], edges[:-1])
    long_mass = binom.pmf(np.arange(MAX_SCORE//3+1),np.arange(ns.max()+1)[:,None],TAU)
    k,g,envelope = calibrate(ns,ms,cdf,long_mass)
    assert np.all(k>=0) and envelope.max()<ALPHA
    np.savez_compressed(OUT/"frozen.npz",coef=coefficients,n=ns,m=ms,k=k,g=g,size=envelope,
                        protocol_hash=digest(PROTOCOL))
    print("frozen:",len(ss),"fits,", len(ns),"allocations; max null bound",envelope.max(),flush=True)


def count_categories(x,coeff):
    y = score(x,coeff)
    return np.array([np.count_nonzero(y),np.sum(y==2)])


def estimate_rates(coeffs,p):
    N = 2_000_000
    nfits = len(coeffs)
    seed = np.random.SeedSequence(p["validation_seed"]).spawn(4)
    tail = .001/(8*nfits)
    bounds = np.zeros((nfits,2,3,2))
    certs = []
    for coeff in coeffs:
        assert np.all(abs(coeff[:,0])+abs(coeff[:,1:]).sum(axis=1)*.018<D)
        certs.append(modulated_certificate(coeff))
    for half,idx in enumerate(np.array_split(np.arange(nfits),2)):
        for law in (0,1):
            use = idx if law else np.array([i for i in idx if certs[i]["undecided"]])
            if not len(use):
                continue
            rng = np.random.default_rng(seed[2*half+law])
            counts = np.zeros((len(use),2),dtype=int)
            for start in range(0,N,32768):
                size = min(32768,N-start)
                x = (np.cos(rng.uniform(0,2*np.pi,(size,3))) if law
                     else modulated(rng,size,3))
                for j,i in enumerate(use):
                    counts[j] += count_categories(x,coeffs[i])
            bounds[use,law,0] = np.where(counts>0,beta.ppf(tail,counts,N-counts+1),0.)
            bounds[use,law,1] = counts/N
            bounds[use,law,2] = np.where(counts<N,beta.ppf(1-tail,counts+1,N-counts),1.)
        print("validated rate estimates for half",half+1,flush=True)
    return bounds,certs


@njit
def rejection_probs(ns,ms,cuts,g,cdf,long,weight=3):
    ans = np.zeros(len(ns))
    for i in range(len(ns)):
        k = cuts[i]
        for h in range(min(k//weight,ns[i])+1):
            j = k-weight*h
            before = cdf[ms[i],j-1] if j else 0.
            ans[i] += long[ns[i],h]*(before+g[i]*(cdf[ms[i],j]-before))
    return ans


def powers(menu,positive,double,theta,allowed=None):
    n,m,k,g = menu
    weight = 3 if allowed is None else 1
    cdf = (short_cdfs(m.max(),positive,double) if allowed is None else
           capped_cdfs(m.max(),positive,double,allowed))[:,:,0]
    h = np.arange(MAX_SCORE//weight+1)
    count = np.arange(n.max()+1)[:,None]
    long = binom.pmf(h,count,theta)*COVER[np.maximum(0,count-h)]
    return rejection_probs(n,m,k,g,cdf,long,weight)


def record(menu,ix,power):
    n,m,k,g = menu
    return dict(n=int(n[ix]),m=int(m[ix]),cutoff=int(k[ix]),gamma=float(g[ix]),power=float(power))


def thresholds(menu,power,exact):
    cap = np.flatnonzero(power>=TARGET)[0]
    full = np.flatnonzero(exact & (power>=TARGET))[0]
    return [record(menu,j,power[j]) for j in (cap,full)]


def direct(rng,coeff,cfg,theta,frac,reps=20000,allowed=None):
    n,m,k,g = [cfg[s] for s in ("n","m","cutoff","gamma")]
    def sample(size,length):
        x = modulated(rng,size,length)
        mask = rng.random(size)<frac
        phase = rng.uniform(0,2*np.pi,(mask.sum(),3))
        x[mask,:3] = np.cos(phase)
        if length==4:
            sign = rng.choice([-1,1],len(phase))
            x[mask,3] = np.cos(phase[:,0]+sign*np.pi/2)
        center = rng.random(size)<theta
        x[center] = rng.uniform(-.018,.018,(center.sum(),length))
        return x
    passed = 0
    for start in range(0,reps,80):
        r = min(80,reps-start)
        x = sample(n*r,4)
        y = score(sample(m*r,3),coeff).reshape(r,m)
        h = (np.hypot(x[:,0],x[:,3])<=D).reshape(r,n)
        a = np.arctan2(x[:,0],x[:,3]).reshape(r,n)
        if allowed is None:
            s = 3*h.sum(axis=1)+y.sum(axis=1)
            gate = True
        else:
            s = h.sum(axis=1)+(y>0).sum(axis=1)
            gate = (y==2).sum(axis=1)<=allowed
        passed += int(np.sum(winding(a,h)&gate&((s<k)|((s==k)&(rng.random(r)<g)))))
    return dict(passed=passed,reps=reps,rate=passed/reps)


def evaluate():
    p = load(PROTOCOL)
    f = np.load(OUT/"frozen.npz")
    assert str(f["protocol_hash"])==digest(PROTOCOL)
    menu = tuple(f[key] for key in ("n","m","k","g"))
    n,m,k,g = menu
    exact = 4*n+3*m==p["budget"]-p["pilot_readings"]
    coef = f["coef"]
    rates,certs = estimate_rates(coef,p)
    samples=[]
    floor = np.ones(len(n))
    audit_ix = None
    audits = []
    for i,rs in enumerate(rates):
        row = {}
        for frac in p["fractions"]:
            outer = (1-frac)*rs[0]+frac*rs[1]
            bounds = LOW*np.array([1.,0.])+(1-LOW)*outer
            cases = {}
            for key,j in (("lower",2),("point",1),("upper",0)):
                powr = powers(menu,*bounds[j],LOW)
                cases[key] = thresholds(menu,powr,exact)
                if frac==.01 and key=="lower" and i<64:
                    floor=np.minimum(floor,powr)
                if frac==.01 and i>=64:
                    if key=="lower":
                        audits.append({})
                    audits[-1][key] = powr[audit_ix].tolist()
            row[str(frac)] = cases
        samples.append(row)
        if i==63:
            audit_ix=[np.flatnonzero(floor>=TARGET)[0],np.flatnonzero(exact & (floor>=TARGET))[0]]
    configs=[record(menu,j,floor[j]) for j in audit_ix]
    results=dict(protocol_hash=digest(PROTOCOL),frozen_hash=frozen_menu_id(OUT/"frozen.npz"),
                 max_null_envelope=float(f["size"].max()),distinct_fits=len(np.unique(coef,axis=0)),
                 certified_smooth=sum(c["undecided"]==0 for c in certs),
                 independent_validation_triples_per_half=2000000,all_rate_bounds=rates.tolist(),
                 convention_order=["cap","exact"],pilot_frontiers=samples,development_configs=configs,
                 audit=audits)
    # The weighted control has no pilot; use its validated, law-specific fixed-grid frontiers.
    cap = load(PREVIOUS/"cap.json")
    fixed = load(PREVIOUS/"validation.json")["scenarios"]
    results["weighted"]={v:[cap[v]["weighted"][1],fixed[v]["1200"]["weighted"][1]] for v in cap}
    rng = np.random.default_rng(np.random.SeedSequence(p["validation_seed"]).spawn(5)[4])
    spot = {}
    for theta in (LOW,TAU):
        outer = .99*rates[64,0,1]+.01*rates[64,1,1]
        pars = theta*np.array([1.,0.])+(1-theta)*outer
        spot[str(theta)]=dict(integrated=float(powers(menu,*pars,theta)[audit_ix[1]]),
                              mc=direct(rng,coef[64],configs[1],theta,.01))
    results["trajectory_check"] = spot
    save(OUT/"validation.json",results)
    for frac in samples[0]:
        print("mixture",frac)
        for j in (0,1):
            print("cap/exact",j,[(key,np.unique([s[frac][key][j]["n"] for s in samples],
                                                return_counts=True)) for key in ("lower","point","upper")])
    print("common",configs,"audit min/median/max",np.quantile([v["lower"] for v in audits],[0,.5,1],axis=0),
          "trajectory",spot,flush=True)


if __name__=="__main__":
    {"freeze":freeze,"evaluate":evaluate}[sys.argv[1]]()

