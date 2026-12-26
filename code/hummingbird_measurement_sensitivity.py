"""Finite-archive sensitivity of the normal-hover replay (Section 6 and supplement S4.8)."""
import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.signal import butter, filtfilt
from scipy.stats import binom

import hummingbird_turn_replay as hb
import hummingbird_winding as geom


def filtered_trials(cfg):
    """Filter whole trials at the archived marker-specific cutoffs before projection."""
    trials = {}
    pilot_residuals = []
    evaluation_residuals = []
    pilot_raw = []
    with ZipFile(hb.ZIP) as archive:
        with archive.open("Data/Scripts/filterfactor.csv") as file:
            factors = pd.read_csv(file).iloc[0].to_numpy()
        for name in sorted(archive.namelist()):
            if not name.startswith("Data/Digitized_Points/") or not name.lower().endswith("xyzpts.csv"):
                continue
            bird, trial = name.split("/")[2:4]
            pilot = name in cfg["files"]
            if not pilot and (bird in hb.PILOT_IDS or trial.split("-")[0] not in ("0", "1")):
                continue
            with archive.open(name) as file:
                markers = pd.read_csv(file)
            raw = hb.forewing_sweep(markers)
            filtered = markers.copy()
            for point in (1, 2, 4, 5, 7, 8):
                for axis, coord in enumerate("XYZ"):
                    column = f"pt{point}_{coord}"
                    cutoff = 40 * factors[3 * (point - 1) + axis]
                    b, a = butter(4, cutoff, fs=1000)
                    filtered[column] = filtfilt(b, a, markers[column])
            residual = np.abs(raw - hb.forewing_sweep(filtered)) / cfg["scale"]
            if not np.isfinite(residual).all():
                raise ValueError(f"Nonfinite hover coordinates in {name}")
            if pilot:
                start = (len(raw) - 64) // 2
                pilot_residuals.extend(residual[start:start + 64])
                pilot_raw.extend(raw[start:start + 64])
            else:
                trials[(bird, trial)] = (raw - cfg["center"]) / cfg["scale"]
                evaluation_residuals.extend(residual)
    quantiles = [.4, .5, .6, .7]
    center_q, = [q for q in quantiles if np.isclose(np.quantile(pilot_raw, q), cfg["center"])]
    assert np.isclose(np.diff(np.quantile(pilot_raw, [.05, .95]))[0] / 2, cfg["scale"])
    return trials, dict(center_quantile=center_q, pilot_q95=float(np.quantile(pilot_residuals, .95)),
                        pilot_max=float(max(pilot_residuals)), evaluation_max=float(max(evaluation_residuals)))


def feasible_branch(overlap, eps, domain, inequalities, strict):
    """Feasibility of affine inequalities on each overlap box, with the selector's tie rule."""
    rows = np.asarray(inequalities)
    slopes, intercepts = rows[:, 1:], rows[:, 0]
    lo = np.maximum(domain[0], overlap - eps)
    hi = np.minimum(domain[1], overlap + eps)
    nonempty = np.all(lo <= hi, axis=1)
    center = (lo + hi) / 2
    at_center = center @ slopes.T + intercepts
    upper = hi @ np.maximum(slopes, 0).T + lo @ np.minimum(slopes, 0).T + intercepts
    accepted = nonempty & np.all(at_center > 0 if strict else at_center >= 0, axis=1)
    possible = nonempty & np.all(upper > 0 if strict else upper >= 0, axis=1)
    # A common margin is positive exactly when all strict inequalities can hold together.
    matrix = np.column_stack((-slopes, np.ones(len(rows))))
    for i in np.flatnonzero(possible & ~accepted):
        bounds = [*zip(lo[i], hi[i]), (None, None)]
        sol = linprog([0, 0, -1], A_ub=matrix, b_ub=intercepts, bounds=bounds, method="highs")
        if not sol.success:
            raise RuntimeError(sol.message)
        accepted[i] = sol.x[-1] > 0 if strict else sol.x[-1] >= 0
    return accepted


def buffered_scores(triples, cfg, eps):
    """Positive sets of the two indicators in (11), using a common overlap in each branch."""
    left, right = np.asarray(cfg["coefficients"])
    radius = np.array([cfg["radius"], 0., 0.])
    domain = (np.array([-1., 1.]) - cfg["center"]) / cfg["scale"]
    leading = np.zeros(len(triples), bool)
    trailing = np.zeros(len(triples), bool)
    for sign in [-1, 1]:
        leading |= feasible_branch(triples[:, 1:], eps, domain,
                                   [sign * left - right, sign * left + right], False)
        trailing |= feasible_branch(triples[:, :2], eps, domain,
                                    [sign * right - left, sign * right + left, sign * right - radius], True)
    leading |= feasible_branch(triples[:, 1:], eps, domain,
                               [radius - left, radius + left, radius - right, radius + right], False)
    # The latent endpoint must lie in the state space and in the central interval.
    central_lo = max(domain[0], -cfg["radius"])
    central_hi = min(domain[1], cfg["radius"])
    endpoints = triples[:, [0, 2]]
    can_enter = np.maximum(endpoints - eps, central_lo) <= np.minimum(endpoints + eps, central_hi)
    leading &= can_enter[:, 0]
    trailing &= can_enter[:, 1]
    return leading.astype(int), trailing.astype(int)


def short_zero(windows, cfg, eps):
    step = cfg["step"]
    prefix_left, prefix_right = buffered_scores(windows[:, :3], cfg, eps)
    suffix_left, suffix_right = buffered_scores(windows[:, 1:], cfg, eps)
    prefix = prefix_left + prefix_right
    suffix = suffix_left + suffix_right
    prefix[:step] = 2 * prefix_left[:step]
    suffix[-step:] = 2 * suffix_right[-step:]
    return (np.mean(prefix == 0) + np.mean(suffix == 0)) / 2


def shared_fraction(windows, trial_weights, n, m, step):
    """Exact expected fraction of records sharing at least one read frame in the same trial."""
    offsets = [step * np.arange(4), step * np.arange(3), step * np.arange(1, 4)]
    expected = 0.
    for w, weight in zip(windows, trial_weights):
        starts = np.arange(len(w))[:, None]
        for role, frames in enumerate(offsets):
            hits = []
            for other in offsets:
                shifts = np.unique(frames[:, None] - other)
                valid = (starts + shifts >= 0) & (starts + shifts < len(w))
                hits.append(weight * valid.sum(axis=1) / len(w))
            alone = (1 - hits[0]) ** (n - int(role == 0))
            alone *= (1 - (hits[1] + hits[2]) / 2) ** (m - int(role != 0))
            expected += weight * (n if role == 0 else m / 2) * np.mean(1 - alone)
    return float(expected / (n + m))


def main():
    cfg = json.loads((geom.DIR / "frozen.json").read_text())["0.45"]
    if hashlib.sha256(hb.ZIP.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("Coordinate archive differs from the frozen design input")
    trials, residuals = filtered_trials(cfg)
    step = cfg["step"]
    ws = [geom.f.windows(x, step) for x in trials.values()]
    birds = [bird for bird, trial in trials]
    weights = np.array([1 / (len(set(birds)) * birds.count(bird)) for bird in birds])
    points = np.vstack([w[:, [0, 3]] for w in ws])
    point_weights = np.concatenate([np.full(len(w), weight / len(w)) for w, weight in zip(ws, weights)])
    pair, long = (cfg["designs"][method] for method in ("pair", "long"))
    assert pair["cutoff"] == long["cutoff"] == 0
    full_n = (1200 - 256) // 4
    # With no central entries, the full-budget binomial count gate always passes at zero.
    assert binom.pmf(0, full_n, cfg["tau"]) < .05
    rows = []
    eps_grid = sorted({0., .01, .02, .03, residuals["pilot_q95"], residuals["pilot_max"], residuals["evaluation_max"]})
    for eps in eps_grid:
        delta = np.sqrt(2) * eps
        assert np.min(np.linalg.norm(points, axis=1)) > cfg["radius"] + delta
        cover = geom.coverage(points, point_weights, cfg["offset"] - delta, 730194)
        zero = float(np.dot(weights, [short_zero(w, cfg, eps) for w in ws]))
        rows.append(dict(epsilon=eps, short_zero=zero,
                         witnesses=[int(round(geom.REPS * cover[n])) for n in (pair["n"], long["n"], full_n)],
                         pairing=float(pair["gamma"] * zero ** pair["m"] * cover[pair["n"]]),
                         binomial=float(long["gamma"] * cover[long["n"]]), full_budget=float(cover[full_n])))
    trial_witnesses = {}
    for i, (key, w) in enumerate(zip(trials, ws)):
        pts = w[:, [0, 3]]
        first = geom.first_witness(pts, np.arange(len(w))[None, :], cfg["offset"])[0]
        cover = geom.coverage(pts, np.full(len(w), 1 / len(w)), cfg["offset"], 730195 + i)
        trial_witnesses["/".join(key)] = dict(full_graph=bool(first <= len(w)),
                                             passes_164=int(round(geom.REPS * cover[pair["n"]])))
    by_bird = {}
    for bird in sorted(set(birds)):
        subset = [w for w, identity in zip(ws, birds) if identity == bird]
        by_bird[bird] = shared_fraction(subset, np.full(len(subset), 1 / len(subset)),
                                       pair["n"], pair["m"], step)
    # Recover pass counts from the original cohort replays, integrating the zero-count coin.
    archived = json.loads((geom.DIR / "replication.json").read_text())
    cohort_counts = {}
    for cohort in ["four_heldout_hover_birds", "unused_third_hover_trials", *["bird_" + b for b in sorted(set(birds))]]:
        powers = archived[cohort]["powers"]
        cohort_counts[cohort] = {}
        for method, design in [("long", long), ("pair", pair)]:
            estimate = powers[method][1]
            passes = round(geom.REPS * estimate / design["gamma"])
            assert np.isclose(design["gamma"] * passes / geom.REPS, estimate, rtol=0, atol=1e-12)
            cohort_counts[cohort][method] = passes
    result = dict(residuals=residuals, cohort_witnesses=cohort_counts, frames=sum(map(len, trials.values())), starts=len(points),
                  disjoint_spans=sum(len(x) // (3 * step + 1) for x in trials.values()),
                  shared_fraction=shared_fraction(ws, weights, pair["n"], pair["m"], step),
                  per_bird_shared_fraction=by_bird, trial_witnesses=trial_witnesses,
                  reps=geom.REPS, seed=730194,
                  full_budget_n=full_n, rows=rows)
    (geom.DIR / "measurement_sensitivity.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
