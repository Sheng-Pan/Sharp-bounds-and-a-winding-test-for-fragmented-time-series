"""Reproduce the finite-stock capacitating-condition flagellar example in Section S7."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import binom

from hummingbird_adaptive_ccs import binomial_rule
from hummingbird_winding import first_witness
from soft_pairing_budget import MAX_SCORE, calibrate, rejection_probs, short_cdfs
from study1_local_cover import cover_scores


OUT = Path(__file__).resolve().parents[1] / "results/flagellar_winding"
PILOT_DATES = {"CC": "2017-06-01", "NCC": "2021-07-02"}
D, B, TAU = .45, .32, .02
RULE = (1, True, True)
REPS = 16000


def read_angles(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != "f9e562547408a236a1c65ea27da0e047":
            raise ValueError("Expected the micrometre coordinate archive from Zenodo 15299846")
    angles = {}
    with ZipFile(path) as archive:
        names = sorted(k for k in archive.namelist() if k.startswith("traces_micrometers/")
                       and k.endswith("/X.csv"))
        assert len(names) == 135
        for name in names:
            _, folder, cell, _ = name.split("/")
            side = "NCC" if "(NCC)" in folder else "CC"
            date = folder[-10:]
            if side != "CC" and date != PILOT_DATES[side]:
                continue
            axes = []
            for axis in "XYZ":
                with archive.open(name[:-5] + axis + ".csv") as stream:
                    rows = [np.fromstring(row, sep=" ") for i, row in enumerate(stream)
                            if i in (350, 400, 450)]
                axes.append(rows)
            key = f"{side}/{date}/{cell}"
            if min(map(len, axes)) < 3:
                angles[key] = np.empty(0)
                continue
            xyz = np.stack(axes, axis=-1)
            a, b = np.diff(xyz, axis=0)
            valid = (np.isfinite(xyz).all(axis=(0, 2)) & (np.linalg.norm(a[:, :2], axis=1) > 0)
                     & (np.linalg.norm(b[:, :2], axis=1) > 0))
            angle = np.arctan2(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0],
                               a[:, 0]*b[:, 0] + a[:, 1]*b[:, 1])
            angles[key] = np.where(valid, angle, np.nan)
    return angles


def split_cells(angles):
    pilot = {date: [] for date in PILOT_DATES.values()}
    held = {}
    for name in angles:
        side, date, cell = name.split("/")
        x = angles[name]
        changes = np.diff(np.r_[False, np.isfinite(x), False].astype(int))
        spans = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
        if PILOT_DATES[side] == date:
            triples = [np.lib.stride_tricks.sliding_window_view(x[s:e], 3)
                       for s, e in spans if e-s >= 3]
            if triples:
                pilot[date].append(np.vstack(triples))
        else:
            shorts = [x[s:e] for s, e in spans if e-s == 3 and s > 0 and e < len(x)]
            longs = [x[i:i+4] for s, e in spans for i in range(s, e-3, 4)]
            held[cell] = (np.asarray(shorts).reshape(-1, 3), np.asarray(longs).reshape(-1, 4))
    return pilot, held


def fit(pilot):
    rng = np.random.default_rng(82219)
    shuffle = np.random.default_rng(10041)
    samples = []
    for date, cells in sorted(pilot.items()):
        ids = rng.integers(len(cells), size=32)
        triples = np.stack([cells[i][rng.integers(len(cells[i]))] for i in ids])
        samples.append(triples[shuffle.choice(32, 32, replace=False)])
    center = np.median(samples)
    scale = np.diff(np.percentile(samples, [5, 95]))[0]/2
    blocks = [(x-center)/scale for x in samples]
    oof = np.concatenate([cover_scores(blocks[1-i], x, D, [RULE])[RULE]
                          for i, x in enumerate(blocks)])
    return center, scale, np.vstack(blocks), np.bincount(oof, minlength=3)/len(oof)


def rules(n, m, all_long, prob):
    ns, ms = np.array([n]), np.array([m])
    edges = np.linspace(0, TAU/2, 257)
    hits = np.arange(MAX_SCORE//3+1)
    sizes = np.arange(n+1)[:, None]
    c, g, _ = calibrate(ns, ms, short_cdfs(m, TAU-edges[1:], edges[:-1]),
                        binom.pmf(hits, sizes, TAU))
    cdf = short_cdfs(m, prob[1:].sum(), prob[2])[:, :, 0]
    projected = rejection_probs(ns, ms, c, g, cdf, binom.pmf(hits, sizes, TAU/2))[0]
    cf, gf = binomial_rule(n, TAU)
    fixed = binom.cdf(cf-1, n, TAU/2) + gf*binom.pmf(cf, n, TAU/2)
    return [(int(c[0]), g[0]), (cf, gf), binomial_rule(all_long, TAU)], [projected, fixed]


def replay(angles):
    pilot, held = split_cells(angles)
    center, scale, train, prob = fit(pilot)
    paired = [pair for pair in held.values() if all(len(x) for x in pair)]
    shorts = (np.vstack([s for s, _ in paired])-center)/scale
    points = (np.vstack([v[:, [0, 3]] for _, v in paired])-center)/scale
    inside = np.linalg.norm(points, axis=1) <= D
    scores = cover_scores(train, shorts, D, [RULE])[RULE]
    blocks = min(4, len(shorts)//24, len(points)//59)
    n, m, all_long = 41*blocks, 24*blocks, 59*blocks
    cuts, projected = rules(n, m, all_long, prob)
    # An isolated vertex in place of each interior draw preserves all exterior cycles.
    graph = points.copy()
    graph[inside] = [np.abs(points).max()+2*B+10, 0]
    rng = np.random.default_rng(74301)
    totals = np.zeros((3, 3))
    min_hits = np.array([n, all_long])
    for _ in range(REPS//250):
        dl = np.stack([rng.choice(len(points), all_long, replace=False) for _ in range(250)])
        ds = np.stack([rng.choice(len(scores), m, replace=False) for _ in range(250)])
        first = first_witness(graph, dl, B)
        h = inside[dl[:, :n]].sum(axis=1)
        h_all = inside[dl].sum(axis=1)
        min_hits = np.minimum(min_hits, [h.min(), h_all.min()])
        values = [3*h+scores[ds].sum(axis=1), h, h_all]
        for i, (value, length, (c, g)) in enumerate(zip(values, (n, n, all_long), cuts)):
            cert = first <= length
            strict = (value < c) & cert
            totals[i] += [cert.sum(), strict.sum()+g*((value == c) & cert).sum(), strict.sum()]
    return dict(held=len(held), comparable=len(paired), short=len(shorts), long=len(points),
                pooled_entries=int(inside.sum()), pilot_cost=192, budget=192+4*all_long,
                n=n, m=m, all_long=all_long, reps=REPS, center=center, scale=scale,
                d=D, b=B, tau=TAU, min_entry_counts=min_hits.tolist(),
                critical_and_gamma=cuts, projected_combined_and_fixed=projected,
                selected="combined" if projected[0]>projected[1] else "fixed_binomial",
                columns=["witness_count", "randomised_rejections_integrated", "strict_rejections"],
                counts=dict(zip(("forced", "fixed_binomial", "budget_binomial"), totals.tolist())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="rebuild derived angles from the Zenodo coordinate ZIP")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    extract = OUT / "distal_angles.npz"
    if args.raw:
        np.savez_compressed(extract, **read_angles(args.raw))
    with np.load(extract, allow_pickle=False) as angles:
        result = replay(angles)
    (OUT/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(result, indent=2))
