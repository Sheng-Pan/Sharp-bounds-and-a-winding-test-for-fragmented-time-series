"""Reproduce the Study 2 reference-cover and paired results at 3.5% contamination."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAPPA = 0.035
ENTRY = 0.002


def read(folder, name):
    return json.loads((ROOT / "results" / folder / name).read_text(encoding="utf-8"))


def reference_law():
    a = 2 * math.asin(0.65) / math.pi
    t = 2 * math.asin(0.02) / math.pi
    weight = (1 - ENTRY) * KAPPA
    mean = ENTRY + weight * a
    two = weight * ((a**3 - t**3) / 3 + (1 - a) * a**2)
    return 1 - mean + two, mean - 2 * two, two


def bin_mass(n, h, p):
    return math.comb(n, h) * p**h * (1-p)**(n-h)


def winding(vertices):
    width = math.asin(0.32) / math.pi
    if vertices * width <= 1:
        return 0.0
    return math.fsum((-1)**i * math.comb(vertices, i) * (1-i*width)**(vertices-1)
                     for i in range(min(vertices, math.floor(1/width)) + 1))


def model_powers(design):
    n, m, c, gamma = (design[key] for key in ("n", "m", "cutoff", "gamma"))
    law = reference_law()
    mass = [1.] + [0.] * c
    for _ in range(m):
        mass = [sum(law[s] * mass[k-s] for s in range(min(k, 2)+1)) for k in range(c+1)]
    combined = 0.
    for h in range(c//3+1):
        residual = c - 3*h
        gate = sum(mass[:residual]) + gamma * mass[residual]
        combined += bin_mass(n, h, ENTRY) * winding(n-h) * gate
    alpha_left, baseline = 0.05, 0.
    for h in range(n+1):
        null_mass = bin_mass(n, h, 0.02)
        reject = min(1., alpha_left / null_mass)
        baseline += bin_mass(n, h, ENTRY) * winding(n-h) * reject
        if reject < 1:
            break
        alpha_left -= null_mass
    return combined, baseline


def panel(folder, n):
    plan = read(folder, "plan.json")
    design = plan["fixed"] if "fixed" in plan else next(d for d in plan["designs"] if d["n"] == n)
    row = next(r for r in read(folder, "results.json")
               if r["kind"] == "power" and r["level"] == KAPPA and r.get("n", n) == n)
    ref, pure = model_powers(design)
    selected = row["joint_counts"][1]
    counts = [[sum(w[b][c] for w in selected) for c in (0, 1)] for b in (0, 1)]
    wins, losses, both = counts[0][1], counts[1][0], counts[1][1]
    enabled = sum(sum(pair) for pair in counts)
    reps = plan["reps"]
    assert enabled == row["enabled"]["count"]
    assert (wins, losses) == (row["switch-binomial"]["wins"], row["switch-binomial"]["losses"])
    assert wins-losses == row["switch"]["count"] - row["binomial"]["count"]
    ci = row["switch-binomial"]["ci"]
    return [f"{100*ref:.2f}", f"{100*pure:.2f}", f"{enabled:,} ({100*enabled/reps:.2f}\\%)",
            f"{100*(wins+both)/enabled:.2f}", f"{100*(losses+both)/enabled:.2f}",
            f"{wins} / {losses}", f"{100*(wins-losses)/enabled:.2f}",
            f"{100*(wins-losses)/reps:.2f}", f"[{100*ci[0]:.2f}, {100*ci[1]:.2f}]"]


if __name__ == "__main__":
    names = [r"Oracle reference combined power (\%)", r"Exact binomial model power (\%)",
             r"Combined branch selected (\(\hat\xi=1\))", r"Fitted combined rejection among selected (\%)",
             r"Exact binomial rejection among selected (\%)", "Paired discordance (CCS only / binomial only)",
             "Difference among selected (pp)", "Overall paired difference (pp)", r"Overall paired 95\% CI (pp)"]
    left = panel("pilot_switch_scarcity", 60)
    right = panel("pilot_switch_studies", 207)
    for label, a, b in zip(names, left, right, strict=True):
        if label.endswith("(pp)"):
            a, b = rf"\({a}\)", rf"\({b}\)"
        print(f"{label} & {a} & {b} " + r"\\")
