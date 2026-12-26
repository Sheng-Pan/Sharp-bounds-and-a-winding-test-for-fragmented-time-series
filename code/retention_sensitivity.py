"""Reproduce the retention frontiers and the archived river-design feasibility check."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parents[1]
LEVEL = 0.05 - 1e-10  # Same numerical margin as soft_pairing_budget.calibrate.


def zero_mass(n, m, tau, delta_l, delta_s):
    long_floor = np.maximum(0, tau - delta_l)
    short_floor = np.maximum(0, tau - delta_s)
    return np.exp(n * np.log1p(-long_floor) + m * np.log1p(-short_floor / 2))


def hummingbird(output):
    archive = ROOT / "results/hummingbird_turn/winding"
    def read(name):
        return json.loads((archive / name).read_text(encoding="utf-8"))

    cohort = "four_heldout_hover_birds"
    frozen = read("frozen.json")["0.45"]
    replay = read("replication.json")[cohort]
    measurement = read("measurement_sensitivity.json")
    design = frozen["designs"]["pair"]
    n, m, tau = design["n"], design["m"], frozen["tau"]
    draw = replay["draw"]["pair"]
    coin = draw["coin"]
    assert replay["rates"]["theta"] == 0 and replay["rates"]["scores"] == [1, 0, 0]
    assert measurement["cohort_witnesses"][cohort]["pair"] == measurement["reps"]
    assert draw["witness"] and draw["total_score"] == 0 and draw["reject"]

    def gamma(long_gap, short_gap):
        return LEVEL / zero_mass(n, m, tau, long_gap, short_gap)

    assert design["cutoff"] == 0 and math.isclose(gamma(0, 0), design["gamma"], abs_tol=1e-12, rel_tol=0)
    def crossings(target):
        paths = {"long only": (1, 0), "short only": (0, 1), "equal": (1, 1)}
        result = {}
        for name, (l, s) in paths.items():
            if gamma(l * tau, s * tau) <= target:
                result[name] = 100 * brentq(lambda x: gamma(l * x, s * x) - target, 0, tau)
        return result

    target = 0.95
    planning = crossings(target)
    print("Selection-bias thresholds (100 x raw units)")
    print("95% rejection-rate target:", planning)
    print(f"Single uniform draw ({coin:.8f}):", crossings(coin))
    print("Zero bias, short bound zero, both bounds zero:", gamma(0, 0), gamma(0, tau), gamma(tau, tau))

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    for ax, threshold, xlim, ylim, title in [
        (axes[0], coin, 100*tau, 100*tau, f"(A) Single replicate (v = {coin:.4f})"),
        (axes[1], target, 1.3*planning["long only"], 1.3*planning["short only"],
         "(B) 95% rejection-rate target (enlarged)")
    ]:
        x = np.linspace(0, xlim, 320)
        y = np.linspace(0, ylim, 320)
        values = gamma(x[None, :] / 100, y[:, None] / 100)
        ax.contourf(x, y, values, levels=[0, threshold, 1], colors=["#f1f0ec", "#a1d8d2"])
        ax.contour(x, y, values, levels=[threshold], colors=["#12544f"], linewidths=1.8)
        ax.set(xlabel=r"Long-sample selection bias $100\Delta_L$",
               ylabel=r"Short-sample selection bias $100\Delta_S$")
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold", pad=9)
        ax.tick_params(labelsize=8)
    axes[0].text(0.14, 0.20, r"Rejects $H_{0,\tau}$", ha="center", transform=axes[0].transAxes)
    axes[0].text(0.66, 0.60, r"Fails to reject $H_{0,\tau}$", ha="center", transform=axes[0].transAxes)
    axes[0].set(xticks=[0, .4, .8, 1.2], yticks=[0, .4, .8, 1.2])
    axes[1].text(0.22, 0.20, r"Rejection rate $\geq$ 95%", ha="center", transform=axes[1].transAxes)
    axes[1].text(0.66, 0.60, "Below 95%", ha="center", transform=axes[1].transAxes)
    axes[1].set(xticks=[0, .001, .002, .003, .004], yticks=[0, .004, .008, .012])
    fig.savefig(output)
    plt.close(fig)


def river():
    sites_path = ROOT / "results/stream_temperature/heldout_sites.csv"
    with sites_path.open(encoding="utf-8-sig", newline="") as source:
        sites = [s for s in csv.DictReader(source) if s["status"] == "included"]
    tau = 0.02  # Article benchmark used for design diagnosis only.
    negative = [s for s in sites if s["reference_positive"] == "False"]
    for s in sites:
        assert (s["reference_positive"] == "True") == (int(s["entries"]) == 0 and s["exterior_winds"] == "True")
    below = sum(s["exterior_winds"] == "True" and int(s["entries"]) < tau * int(s["reference_pairs"])
                for s in negative)
    print(f"River reference: {len(sites)} sites, {len(negative)} negative, {below} negative with winding and rate < {tau}.")
    mass = zero_mass(60, 80, tau, 0, 0)
    print(f"River all-zero null envelope {mass:.8f}; randomised maximum {LEVEL / mass:.8f}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "manuscript/P5A_JRSSB_retention_sensitivity.pdf")
    args = parser.parse_args()
    hummingbird(args.output)
    river()
