"""Freeze a score and rejection menu using only independent planning triples."""
import hashlib
import json
from pathlib import Path

import numpy as np

from conditional_pairing_budget import pairing, trajectory
from primary_entry_budget import D, LOW, weighted_rule

OUT = Path(__file__).resolve().parents[1] / "results" / "learned_pairing_1200"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(x):
    def regress(pair, target):
        return np.linalg.lstsq(np.column_stack((np.ones(len(x)), pair)), target, rcond=None)[0]
    return np.array([regress(x[:, 1:], x[:, 0]), regress(x[:, :2], x[:, 2])])


def left(a, b, coefficients):
    c, f = coefficients
    l = abs(c[0] + c[1]*a + c[2]*b)
    r = abs(f[0] + f[1]*a + f[2]*b)
    return ((l <= D) & (r <= D)) | (l >= r)


def score(x, coefficients):
    a, b, c = x.T
    return ((left(b, c, coefficients) & (abs(a) <= D)).astype(int)
            + (~left(a, b, coefficients) & (abs(c) <= D)).astype(int))


def main():
    protocol = OUT / "protocol.json"
    p = json.loads(protocol.read_text(encoding="utf-8-sig"))
    pilot = p["pilot"]
    rng = np.random.default_rng(pilot["seed"])
    x, _ = trajectory(rng, pilot["short_records"], 3, LOW, True)
    coeff = fit(x)
    menus = {}
    for cost in (p["budget"], p["budget"] - x.size):
        menu = []
        for n in range(1, cost//4 + 1):
            m, remainder = divmod(cost-4*n, 3)
            if remainder:
                continue
            w = weighted_rule(n, m)
            _, k, gamma = pairing(n, [m])
            menu.append(dict(n=n, m=m, wp=w.cutoff, wg=w.gamma, pk=int(k[0]), pg=float(gamma[0])))
        menus[cost] = menu
    frozen = dict(protocol_sha256=digest(protocol), planning_readings=x.size,
                  pilot=x.tolist(), coefficients=coeff.tolist(), menus=menus)
    path = OUT / "frozen.json"
    path.write_text(json.dumps(frozen, indent=2)+"\n",encoding="utf-8")
    print(digest(path), coeff)


if __name__ == "__main__":
    main()

