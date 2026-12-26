"""Audit internal missing marks, phase coverage and frozen winding in Read hovering clips."""
import csv
import hashlib
import json
from collections import defaultdict
from io import StringIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import beta

import hummingbird_turn_replay as hb
from hummingbird_winding import DIR, first_witness
from hummingbird_winding_transfer import observed_scores


def phase_hist(midpoints, landmarks):
    """Pronation = 0, supination = 1/2; use only fully annotated cycles."""
    use = (midpoints >= landmarks[0]) & (midpoints < landmarks[-1])
    times = np.interp(midpoints[use], landmarks, np.arange(len(landmarks)) / 2)
    bins = np.floor(12 * (times % 1) + 1e-9).astype(int) % 12
    return {"counts": np.bincount(bins, minlength=12).tolist(),
            "outside_annotations": int((~use).sum())}


def trial_audit(archive, path, cfg):
    bird, trial = path.split("/")[2:4]
    table = pd.read_csv(archive.open(path))
    xyz = [f"pt{i}_{a}" for i in (1, 2, 4, 5) for a in "XYZ"]
    heading = [f"pt{i}_{a}" for i in (7, 8) for a in "XY"]
    observed = np.isfinite(table[xyz + heading].to_numpy()).all(axis=1)
    x = hb.raw(archive, path)
    usable = observed & np.isfinite(x)
    frames = len(x)
    span = np.lib.stride_tricks.sliding_window_view(usable, 7)
    # A complete 4 ms triple next to an internal missing reading (or gap
    # before the next reading); do not count recording boundaries.
    forward = span[:, :5].all(axis=1) & ~span[:, 5:].all(axis=1)
    backward = span[:, 2:].all(axis=1) & ~span[:, :2].all(axis=1)
    complete = span.all(axis=1)
    if not usable.all():
        raise ValueError(f"New mask in {path}: revisit conditional window scores.")
    pts, cp, _ = observed_scores(x, cfg)
    assert len(pts) == complete.sum() and cp.shape == (len(pts), 2)
    ps_file, = [p for p in archive.namelist()
                if p.startswith(path.rsplit("/", 1)[0] + "/") and p.endswith("ps.csv")]
    header, stamps = list(csv.reader(StringIO(archive.read(ps_file).decode())))
    assert header == ["p", "s"] * 5 + ["p"]
    marks = np.array(stamps, dtype=int) - 1
    assert np.all(np.diff(marks) > 0) and 0 <= marks[0] < marks[-1] < frames
    start = np.flatnonzero(complete)
    # Prefix and suffix are equally weighted. Their middle readings are
    # 2 and 4 ms after the complete start. Interior triples occur twice.
    mids = np.r_[start + 2, start + 4]
    phase = phase_hist(mids, marks)
    return {
        "bird": bird, "trial": trial, "file": path, "frames": frames,
        "planning_trial": path in cfg["files"],
        "all_coordinate_cells_nonfinite": int((~np.isfinite(table.to_numpy())).sum()),
        "required_marker_frames_missing": int((~observed).sum()),
        "unusable_sweep_frames": int((~usable).sum()),
        "natural_forward": int(forward.sum()), "natural_backward": int(backward.sum()),
        "natural_positive_rate": None, "natural_phase": None,
        "complete_starts": len(pts), "role_triples": int(cp.size),
        "unique_triples": len(np.unique(mids)),
        "short_score_counts": np.bincount(cp.ravel(), minlength=3).tolist(),
        "positive_prefix": int(np.count_nonzero(cp[:, 0])),
        "positive_suffix": int(np.count_nonzero(cp[:, 1])),
        "disc_entries": int(np.sum(np.hypot(*pts.T) <= cfg["radius"])),
        "phase": phase, "phase_if_frame_origin_shifted_one": phase_hist(mids, marks + 1),
        "wingbeats": (len(marks) - 1) // 2,
        "clip_edge_forward_extensions_absent": 2, "clip_edge_backward_extensions_absent": 2,
    }, pts


def replay(clouds, cfg, seed, comparisons, repeats=16000):
    # Equal bird, then equal trial; within trial sample a complete start.
    rng = np.random.default_rng(seed)
    points = np.vstack([pts for group in clouds for pts in group])
    weights = np.concatenate([np.full(len(pts), 1 / (len(clouds) * len(group) * len(pts)))
                              for group in clouds for pts in group])
    sizes = [cfg["designs"][k]["n"] for k in ("pair", "long")]
    hits = np.zeros(2, dtype=int)
    for first in range(0, repeats, 1000):
        count = min(1000, repeats - first)
        draws = rng.choice(len(points), p=weights, size=(count, max(sizes)))
        if np.any(np.linalg.norm(points, axis=1) <= cfg["radius"]):
            # Preserve inside hits in the sample size, omit them from the graph.
            for draw in draws:
                for j, n in enumerate(sizes):
                    exterior = draw[:n][np.linalg.norm(points[draw[:n]], axis=1) > cfg["radius"]]
                    if len(exterior):
                        hits[j] += first_witness(points, exterior[None, :], cfg["offset"])[0] <= len(exterior)
        else:
            first_hit = first_witness(points, draws, cfg["offset"])
            hits += (first_hit[:, None] <= sizes).sum(axis=0)
    tail = .05 / comparisons
    return {str(n): {"hits": int(k), "replays": repeats, "rate": k/repeats,
                     "simultaneous_95_lower": float(beta.ppf(tail, k, repeats-k+1)) if k else 0.}
            for n, k in zip(sizes, hits)}


def main():
    cfg = json.loads((DIR / "frozen.json").read_text())["0.45"]
    digest = hashlib.sha256(hb.ZIP.read_bytes()).hexdigest()
    assert digest == cfg["sha256"]
    rows = []
    samples = defaultdict(list)
    with ZipFile(hb.ZIP) as archive:
        for path in sorted(archive.namelist()):
            if not path.startswith("Data/Digitized_Points/") or not path.endswith("xyzpts.csv"):
                continue
            if path.split("/")[3].split("-")[0] not in {"0", "1"}:
                continue
            row, pts = trial_audit(archive, path, cfg)
            rows.append(row)
            samples[row["bird"]].append(pts)
    assert len(rows) == 18 and all(len(ts) == 3 for ts in samples.values())
    cohorts = {f"bird_{b}": [ts] for b, ts in samples.items()}
    cohorts["heldout"] = [ts for b, ts in samples.items() if b not in hb.PILOT_IDS]
    comparisons = 2*(len(rows)+len(cohorts))
    for j, row in enumerate(rows):
        t = int(row["trial"].split("-")[1]) - 1
        row["witness"] = replay([[samples[row["bird"]][t]]], cfg, 713010 + j, comparisons)
    group_replay = {k: replay(c, cfg, 714010 + j, comparisons) for j, (k,c) in enumerate(cohorts.items())}
    hold = [r for r in rows if r["bird"] not in hb.PILOT_IDS]
    assert sum(r["complete_starts"] for r in hold) == 1438
    bird_positive = sum(any(sum(r["short_score_counts"][1:]) for r in hold if r["bird"] == b)
                        for b in samples if b not in hb.PILOT_IDS)
    assert bird_positive == 0
    gamma = cfg["designs"]["pair"]["gamma"]
    m = cfg["designs"]["pair"]["m"]
    ans = {
        "archive_sha256": digest, "frozen_rule": cfg["designs"]["pair"],
        "phase": "12 bins, equal half-strokes; use middle reading, no extrapolation",
        "witness_mc": "50 one-sided Clopper-Pearson limits with Bonferroni family coverage 95%",
        "natural_rate_identification_interval": [0, 1],
        "bird_any_positive_upper95_if_iid_heldout_birds": float(1-.05**(1/4)),
        "necessary_natural_positive_ceiling_for_90": float(1-(.9/gamma)**(1/m)),
        "trials": rows, "group_witness": group_replay
    }
    (DIR / "natural_windows_audit.json").write_text(json.dumps(ans, indent=2))
    for r in rows:
        print(r["bird"], r["trial"], r["complete_starts"], r["short_score_counts"],
              r["phase"]["outside_annotations"], min(r["phase"]["counts"]),
              max(r["phase"]["counts"]), [v["hits"] for v in r["witness"].values()])
    for field in ("frames","role_triples","unique_triples","complete_starts"):
        print(field,"all",sum(r[field] for r in rows),"heldout",sum(r[field] for r in hold))
    print("heldout phase",np.sum([r["phase"]["counts"] for r in hold],axis=0))
    print("heldout replay", group_replay["heldout"])


if __name__ == "__main__":
    main()

