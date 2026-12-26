"""Generate the hummingbird endpoint figure (P5A_JRSSB_hummingbird_endpoints.pdf) from raw 1,000 fps 3D hummingbird data."""
import json
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "results" / "hummingbird_turn" / "Data.zip"
FROZEN_PATH = ROOT / "results" / "hummingbird_turn" / "winding" / "frozen.json"
OUT_PDF = ROOT / "manuscript" / "P5A_JRSSB_hummingbird_endpoints.pdf"
PILOT_IDS = ("175", "177")


def raw_projection(z: zipfile.ZipFile, path: str) -> np.ndarray:
    with z.open(path) as source:
        t = pd.read_csv(source)

    def xyz(i: int) -> np.ndarray:
        return t[[f"pt{i}_{axis}" for axis in "XYZ"]].to_numpy(dtype=float)

    head = xyz(7) - xyz(8)
    unit = head[:, :2] / np.linalg.norm(head[:, :2], axis=1)[:, None]
    projections = []
    for shoulder, tip in [(1, 2), (4, 5)]:
        wing = xyz(tip) - xyz(shoulder)
        projections.append((wing[:, :2] * unit).sum(axis=1) / np.linalg.norm(wing, axis=1))
    return np.mean(projections, axis=0)


def extract_windows(x: np.ndarray, center: float, scale: float, step: int = 2) -> np.ndarray:
    runs = np.split(x, np.flatnonzero(~np.isfinite(x)))
    all_w = []
    for run in runs:
        v = run[np.isfinite(run)]
        if len(v) > 3 * step:
            vn = (v - center) / scale
            n_starts = len(vn) - 3 * step
            idx = np.arange(n_starts)[:, None] + step * np.arange(4)[None, :]
            all_w.append(vn[idx])
    if not all_w:
        return np.empty((0, 4))
    return np.vstack(all_w)


def build_sample_winding_cycle(pts: np.ndarray, weights: np.ndarray, b: float, seed: int = 178) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pts), size=164, replace=True, p=weights)
    sub = pts[idx]
    ang = np.arctan2(sub[:, 1], sub[:, 0])
    sub = sub[np.argsort(ang)]
    target_angles = np.linspace(-np.pi, np.pi, 17)[:-1]
    chosen = []
    for ta in target_angles:
        diffs = np.abs(np.angle(np.exp(1j * (np.arctan2(sub[:, 1], sub[:, 0]) - ta))))
        chosen.append(sub[np.argmin(diffs)])
    chosen = np.array(chosen)
    diffs = np.linalg.norm(np.roll(chosen, -1, axis=0) - chosen, axis=1)
    assert np.all(diffs <= 2 * b), f"Max chord {diffs.max():.3f} > {2*b:.3f}"
    return np.vstack([chosen, chosen[0]])


def main() -> None:
    frozen = json.loads(FROZEN_PATH.read_text())
    cfg45 = frozen["0.45"]
    center = cfg45["center"]
    scale = cfg45["scale"]
    step = cfg45["step"]
    blocks = []
    block_birds = []
    with zipfile.ZipFile(ZIP_PATH) as z:
        for name in sorted(z.namelist()):
            if not name.startswith("Data/Digitized_Points/") or not name.lower().endswith("xyzpts.csv"):
                continue
            bird, trial = name.split("/")[2:4]
            if bird in PILOT_IDS or trial.split("-")[0] != "1":
                continue
            blocks.append(extract_windows(raw_projection(z, name), center, scale, step))
            block_birds.append(bird)

    hover_pts = np.vstack(blocks)[:, [3, 0]]
    assert set(block_birds) == {"178", "179", "180", "181"} and len(blocks) == 12
    assert len(hover_pts) == 1438 and np.all(np.linalg.norm(hover_pts, axis=1) > cfg45["radius"])
    weights = np.concatenate([
        np.full(len(w), 1 / (len(set(block_birds)) * block_birds.count(bird) * len(w)))
        for bird, w in zip(block_birds, blocks)
    ])
    cycle = build_sample_winding_cycle(hover_pts, weights, b=cfg45["offset"], seed=178)
    angles = np.arctan2(cycle[:, 1], cycle[:, 0])
    assert np.isclose(abs(np.diff(np.unwrap(angles)).sum()), 2 * np.pi)
    fig, ax = plt.subplots(figsize=(4.0, 3.75))
    ax.axhline(0, color="#d5d9de", lw=0.6, zorder=0)
    ax.axvline(0, color="#d5d9de", lw=0.6, zorder=0)
    ax.add_patch(Circle((0, 0), 0.45, facecolor="#eceff3", edgecolor="#2b2b2b", lw=1.1, ls="--", zorder=1))
    ax.scatter(hover_pts[:, 0], hover_pts[:, 1], s=7, c="#2b4c7e", alpha=0.38, edgecolors="none",
               label="Hovering pairs", zorder=3)
    ax.plot(cycle[:, 0], cycle[:, 1], color="#111111", lw=1.15, zorder=4, label=r"Sample $2b$-chord cycle")
    ax.scatter(cycle[:-1, 0], cycle[:-1, 1], s=14, c="#111111", zorder=5)
    ax.text(0, 0.02, r"$d=0.45$" + "\n(0 entries)", ha="center", va="center", fontsize=7.8, color="#222222", zorder=6)
    ax.set_xlabel(r"Normalised forewing sweep $X_{t+3}$ (+6 ms)")
    ax.set_ylabel(r"Normalised forewing sweep $X_t$")
    ax.set_xlim(-1.62, 1.62)
    ax.set_ylim(-1.35, 1.89)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95,
              edgecolor="#cfd4da", handletextpad=0.35, columnspacing=0.9)

    ax.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")


if __name__ == "__main__":
    main()
