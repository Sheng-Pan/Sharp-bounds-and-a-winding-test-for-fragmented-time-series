"""Reproduce the bounded-entry comparison in the main simulation table."""
import json
import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binom, binomtest

from oscillator_noisy_matched import B, D, OMEGA

ALPHA, TAU, LOW, TARGET = 0.05, 0.02, 0.002, 0.90
BUDGETS = (1200, 2400)
K, LONG, SHORT = 2, 4, 3
BATCHES, BLOCK, SEED = 40000, 160, 20261217
MAX_LONG = max(BUDGETS) // LONG


@lru_cache(maxsize=None)
def long_boundary_coin(n, cutoff):
    """Largest binary64 coin at or below the exact binomial boundary."""
    rate = Fraction(str(TAU))
    level = Fraction(str(ALPHA))
    def mass_units(h):
        return math.comb(n, h) * rate.numerator**h * (rate.denominator-rate.numerator)**(n-h)
    lower = sum(mass_units(h) for h in range(cutoff))
    ratio = (level * rate.denominator**n - lower) / mass_units(cutoff)
    assert 0 <= ratio <= 1
    coin = float(ratio)
    return math.nextafter(coin, 0.) if Fraction(coin) > ratio else coin


def circle_coverage(count):
    """Uniform circular spacings by inclusion-exclusion on their simplex."""
    width = math.asin(B) / math.pi
    if count * width <= 1:
        return 0.0
    terms = [(-1)**i * math.comb(count, i) * (1 - i * width)**(count - 1)
             for i in range(min(count, math.floor(1 / width)) + 1)]
    return min(1.0, max(0.0, math.fsum(terms)))


COVER = np.array([circle_coverage(i) for i in range(MAX_LONG + 1)])


@dataclass(frozen=True)
class Design:
    n: int
    m: int
    h: int
    k: int
    gamma: float
    power: float

    @property
    def cost(self):
        return LONG * self.n + SHORT * self.m


@lru_cache(None)
def long_tails(n):
    entries = np.arange(n + 1)
    mass_null = binom.cdf(entries, n, TAU)
    null_mass = binom.pmf(entries, n, TAU)
    alt_mass = binom.pmf(entries, n, LOW) * COVER[n - entries]
    return mass_null, null_mass, alt_mass, np.r_[0., np.cumsum(alt_mass)]


@lru_cache(None)
def short_tails(m):
    alarms = np.arange(m + 1)
    return binom.cdf(alarms, m, TAU / K), binom.cdf(alarms, m, LOW)


def best_rule(n, m):
    long_null, null_mass, alt_mass, alt_prefix = long_tails(n)
    short_null, short_alt = short_tails(m)
    # Allocate the available size to the long count conditional on the short cutoff.
    level = np.minimum(1., ALPHA / short_null)
    h = np.searchsorted(long_null, level)
    active = level < 1.
    h[~active] = n
    below = np.r_[0., long_null][h]
    gamma = np.ones(m + 1)
    gamma[active] = np.clip((level[active] - below[active]) / null_mass[h[active]], 0., 1.)
    power = short_alt * (alt_prefix[h] + gamma * alt_mass[h])
    k = int(np.argmax(power))
    if power[m] == power[k]:
        k = m  # Prefer an inactive short gate on ties.
    assert (below[k] + gamma[k] * null_mass[h[k]]) * short_null[k] <= ALPHA + 1e-12
    return Design(n, m, int(h[k]), k, float(gamma[k]), float(power[k]))


def exact_cost_mixed(budget, rule_for=best_rule):
    return [rule_for(n, (budget - LONG*n) // SHORT)
            for n in range(1, (budget - SHORT) // LONG + 1)
            if (budget - LONG*n) % SHORT == 0]


def first_mixed_under_cap(cap, rule_for=best_rule):
    # Minimum long count, then minimum reading cost. Even a perfect count gate
    # cannot reach the target when a full sample of n exterior points cannot.
    for n in range(1, (cap - SHORT) // LONG + 1):
        if COVER[n] < TARGET:
            continue
        for m in range(1, (cap - LONG*n) // SHORT + 1):
            rule = rule_for(n, m)
            if rule.power >= TARGET:
                return rule
    return None


def choose_designs():
    designs = {}
    for budget in BUDGETS:
        designs[f"long_{budget}"] = best_rule(budget // LONG, 0)
        designs[f"mixed_{budget}"] = best_rule(budget // (2*LONG), budget // (2*SHORT))
    cap = max(BUDGETS)
    designs["target_long"] = next(
        rule for n in range(1, MAX_LONG + 1)
        if (rule := best_rule(n, 0)).power >= TARGET)
    # Match the exact cost of the first long-only design reaching target.
    matched_cost = designs["target_long"].cost
    candidates = exact_cost_mixed(matched_cost)
    designs["target_equal"] = next((r for r in candidates if r.power >= TARGET),
                                   max(candidates, key=lambda r: r.power))
    # Smallest cost that both designs can spend exactly and attain target.
    for budget in range(matched_cost, cap + 1, LONG):
        long_rule = best_rule(budget // LONG, 0)
        if long_rule.power < TARGET:
            continue
        mixed_rule = next((r for r in exact_cost_mixed(budget) if r.power >= TARGET), None)
        if mixed_rule:
            designs["shared_long"] = long_rule
            designs["shared_mixed"] = mixed_rule
            break
    else:
        raise ValueError("No exact cost under the cap attains target in both designs")
    designs["target_mixed"] = first_mixed_under_cap(cap)
    if designs["target_mixed"] is None:
        raise ValueError("No mixed allocation reaches the target under the larger cap")
    # Retain the earlier 944-reading comparison as a distinct, fixed-budget check.
    legacy_budget = 944
    checks = {
        "first_mixed_under_matched_cap": first_mixed_under_cap(matched_cost),
        "first_mixed_under_shared_cap": first_mixed_under_cap(designs["shared_long"].cost),
        "legacy_long_exact": best_rule(legacy_budget // LONG, 0),
        "first_mixed_at_legacy_cost": next((r for r in exact_cost_mixed(legacy_budget)
                                            if r.power >= TARGET), None),
        "first_mixed_under_legacy_cap": first_mixed_under_cap(legacy_budget),
    }
    return designs, checks


def log_odds(p):
    return math.log(p) - math.log1p(-p)


WEIGHT_LONG = log_odds(TAU) - log_odds(LOW)
WEIGHT_SHORT = log_odds(TAU / K) - log_odds(LOW)


@lru_cache(None)
def score_grid():
    # The rectangle below the two marginal medians has null mass >= 1/4.
    # Its upper corner therefore bounds every 5% cutoff in the budget search.
    m_max = max(BUDGETS) // SHORT
    limit = (WEIGHT_LONG * binom.ppf(.5, MAX_LONG, TAU)
             + WEIGHT_SHORT * binom.ppf(.5, m_max, TAU / K))
    h, k = np.indices((int(limit / WEIGHT_LONG) + 2, int(limit / WEIGHT_SHORT) + 2))
    values = WEIGHT_LONG * h + WEIGHT_SHORT * k
    keep = values <= limit
    index = np.argsort(values[keep])
    return values[keep][index], h[keep][index], k[keep][index]


@lru_cache(None)
def score_long_mass(n, rate, witness):
    _, h, _ = score_grid()
    mass = binom.pmf(h, n, rate)
    if witness:
        mass *= COVER[np.maximum(n-h, 0)]
    return mass


@lru_cache(None)
def score_short_mass(m, rate):
    _, _, k = score_grid()
    return binom.pmf(k, m, rate)


@dataclass(frozen=True)
class ScoreDesign:
    n: int
    m: int
    cutoff: float
    gamma: float
    power: float
    corner_size: float
    count_only_power: float

    @property
    def cost(self):
        return LONG * self.n + SHORT * self.m


def score_tail(mass, left, right, gamma):
    return float(mass[:left].sum() + gamma * mass[left:right].sum())


def weighted_rule(n, m):
    scores, _, _ = score_grid()
    null = score_long_mass(n, TAU, False) * score_short_mass(m, TAU / K)
    index = np.searchsorted(np.cumsum(null), ALPHA)
    cutoff = float(scores[index])
    left, right = np.searchsorted(scores, cutoff), np.searchsorted(scores, cutoff, side="right")
    gamma = float(np.clip((ALPHA-null[:left].sum()) / null[left:right].sum(), 0., 1.))
    size = score_tail(null, left, right, gamma)
    assert abs(size - ALPHA) < 1e-12
    short = score_short_mass(m, LOW)
    power = score_tail(score_long_mass(n, LOW, True) * short, left, right, gamma)
    ungated = score_tail(score_long_mass(n, LOW, False) * short, left, right, gamma)
    return ScoreDesign(n, m, cutoff, gamma, power, size, ungated)


def weighted_budget_checks(designs):
    baseline = designs["target_long"]
    assert abs(weighted_rule(baseline.n, 0).power - baseline.power) < 1e-12
    matched = exact_cost_mixed(baseline.cost, weighted_rule)
    checks = {"best_at_long_only_cost": max(matched, key=lambda rule: rule.power),
              "first_under_long_only_cap": first_mixed_under_cap(baseline.cost, weighted_rule),
              "first_under_larger_cap": first_mixed_under_cap(max(BUDGETS), weighted_rule)}
    for cost in range(baseline.cost, max(BUDGETS)+1, LONG):
        candidates = exact_cost_mixed(cost, weighted_rule)
        mixed = next((d for d in candidates if d.power >= TARGET), None)
        if mixed and weighted_rule(cost // LONG, 0).power >= TARGET:
            checks["first_shared_exact_cost"] = mixed
            checks["first_under_shared_cap"] = first_mixed_under_cap(cost, weighted_rule)
            break
    return checks


def winding(angles, entries):
    # Filled episodes have no exterior vertex. For unit-circle points an
    # enclosing chord cycle exists iff all circular gaps are short enough.
    # Positive-quadrant control points cannot enclose the origin at any radius.
    phases = np.sort(np.where(entries, np.inf, angles), axis=1)
    counts = np.sum(~entries, axis=1)
    last = phases[np.arange(len(counts)), np.maximum(0, counts - 1)]
    finite = np.isfinite(phases)
    phases = np.where(finite, phases, last[:, None])
    usable = counts >= 3
    gaps_ok = np.zeros(len(counts), dtype=bool)
    if usable.any():
        points = phases[usable]
        interior = np.max(np.diff(points, axis=1), axis=1)
        wrap = 2*np.pi + points[:, 0] - last[usable]
        gaps_ok[usable] = np.maximum(interior, wrap) <= 2*math.asin(B)
    return gaps_ok


@dataclass(frozen=True)
class Oracle:
    cutoff: int
    gamma: float
    boundary_size: float
    power: float


def calibrate_oracle(n, m, require_witness):
    """Order the known loop laws by their likelihood ratio, a function of total zeros."""
    def masses(rate):
        if not require_witness:
            return binom.pmf(np.arange(n + m + 1), n + m, rate)
        i = np.arange(n + 1)
        long_mass = binom.pmf(i, n, rate) * COVER[n-i]
        return np.convolve(long_mass, binom.pmf(np.arange(m + 1), m, rate))

    null, alt = masses(TAU), masses(LOW)
    if null.sum() <= ALPHA:
        return Oracle(n+m, 1., float(null.sum()), float(alt.sum()))
    cutoff = int(np.searchsorted(np.cumsum(null), ALPHA))
    gamma = float(np.clip((ALPHA - null[:cutoff].sum()) / null[cutoff], 0., 1.))
    size = float(null[:cutoff].sum() + gamma * null[cutoff])
    power = float(alt[:cutoff].sum() + gamma * alt[cutoff])
    assert abs(size - ALPHA) < 1e-12
    return Oracle(cutoff, gamma, size, power)


def simulate(designs, oracles, weighted):
    laws = [("boundary_loop", TAU), ("low_loop", LOW), ("low_no_loop", LOW)]
    reports = {name: {} for name in designs}
    oracle_reports = {name: {tag: {} for tag in rules} for name, rules in oracles.items()}
    score_reports = {name: {} for name in designs}
    max_n = max(d.n for d in designs.values())
    short_sizes = sorted({d.m for d in designs.values() if d.m})
    for law_index, (law, theta) in enumerate(laws):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, law_index]))
        counts = {name: 0 for name in designs}
        oracle_counts = {name: dict.fromkeys(rules, 0) for name, rules in oracles.items()}
        score_counts = dict.fromkeys(designs, 0)
        for start in range(0, BATCHES, BLOCK):
            size = min(BLOCK, BATCHES - start)
            shape = (size, max_n)
            entries = rng.random(shape) < theta
            if law == "low_no_loop":
                x0 = rng.uniform(0.8, 1.0, shape)
                x3 = rng.uniform(0.8, 1.0, shape)
            else:
                phase = rng.uniform(0, 2*np.pi, shape)
                x0, x3 = np.cos(phase), np.cos(phase + 3*OMEGA)
            angles = np.arctan2(x0, x3) % (2*np.pi)
            # Measured squared radii are zero, one, or at least 2*(0.8**2).
            radius_sq = np.where(entries, 0., x0*x0 + x3*x3)
            harmonic_endpoint = (radius_sq > 0.) & (radius_sq < 1.2)
            # In all three laws exactly the zero-regime triples raise an alarm.
            alarms = {0: np.zeros(size, dtype=int)}
            previous = 0
            for m in short_sizes:
                alarms[m] = alarms[previous] + rng.binomial(m - previous, theta, size)
                previous = m
            boundary_coin = rng.random(size)
            for name, rule in designs.items():
                sub = entries[:, :rule.n]
                witness = winding(angles[:, :rule.n], sub)
                hits = sub.sum(axis=1)
                long_pass = (hits < rule.h) | ((hits == rule.h) & (boundary_coin < rule.gamma))
                passed = witness & long_pass & (alarms[rule.m] <= rule.k)
                counts[name] += int(passed.sum())
                sr = weighted[name]
                score = WEIGHT_LONG * hits + WEIGHT_SHORT * alarms[rule.m]
                score_pass = (score < sr.cutoff) | ((score == sr.cutoff) & (boundary_coin < sr.gamma))
                score_counts[name] += int((witness & score_pass).sum())
                total_zeros = hits + alarms[rule.m]
                compatible = harmonic_endpoint[:, :rule.n].any(axis=1)
                for tag, oracle in oracles[name].items():
                    count_pass = ((total_zeros < oracle.cutoff) |
                                  ((total_zeros == oracle.cutoff) & (boundary_coin < oracle.gamma)))
                    gate = witness if tag == "with_witness" else compatible
                    oracle_counts[name][tag] += int((gate & count_pass).sum())
        for name, rule in designs.items():
            count = counts[name]
            ci = binomtest(count, BATCHES).proportion_ci(confidence_level=0.95, method="exact")
            expected = 0.0
            if law != "low_no_loop" and rule.h >= 0:
                h = np.arange(rule.h + 1)
                mass = binom.pmf(h, rule.n, theta) * COVER[rule.n-h]
                mass[-1] *= rule.gamma
                expected = float(np.sum(mass) * binom.cdf(rule.k, rule.m, theta))
            if law == "low_no_loop":
                assert count == 0
            if law == "low_loop":
                assert abs(rule.power - expected) < 1e-10
            if law == "boundary_loop":
                assert expected <= ALPHA + 1e-12
            reports[name][law] = dict(count=count, rate=count/BATCHES,
                                      ci95=[ci.low, ci.high], exact=expected)
            sr = weighted[name]
            scores, _, _ = score_grid()
            score_mass = score_long_mass(sr.n, theta, True) * score_short_mass(sr.m, theta)
            weights = (scores < sr.cutoff) + sr.gamma * (scores == sr.cutoff)
            exact = 0. if law == "low_no_loop" else float(score_mass @ weights)
            if law == "boundary_loop":
                assert exact <= ALPHA + 1e-12
            if law == "low_no_loop":
                assert score_counts[name] == 0
            if law == "low_loop":
                assert abs(exact - sr.power) < 1e-12
            score_reports[name][law] = dict(count=score_counts[name], rate=score_counts[name]/BATCHES,
                                            exact=exact)
            for tag, oracle in oracles[name].items():
                exact = {"low_loop": oracle.power, "boundary_loop": oracle.boundary_size,
                         "low_no_loop": 0.}[law]
                hits = oracle_counts[name][tag]
                if law == "low_no_loop":
                    assert hits == 0
                oracle_reports[name][tag][law] = dict(count=hits, rate=hits/BATCHES, exact=exact)
    return reports, oracle_reports, score_reports


def main():
    designs, checks = choose_designs()
    score_checks = weighted_budget_checks(designs)
    shared_n = score_checks["first_shared_exact_cost"].cost // LONG
    if all((r.n, r.m) != (shared_n, 0) for r in designs.values()):
        designs["weighted_shared_long"] = best_rule(shared_n, 0)
    for name in ("first_shared_exact_cost", "first_under_larger_cap"):
        d = score_checks[name]
        if all((r.n, r.m) != (d.n, d.m) for r in designs.values()):
            designs["weighted_" + name] = best_rule(d.n, d.m)
    weighted = {name: weighted_rule(d.n, d.m) for name, d in designs.items()}
    oracles = {name: {"full": calibrate_oracle(d.n, d.m, False),
                      "with_witness": calibrate_oracle(d.n, d.m, True)}
               for name, d in designs.items()}
    for name, d in designs.items():
        full, gated = oracles[name]["full"], oracles[name]["with_witness"]
        # At every Table 2 allocation the full oracle's rejection region
        # guarantees a nonzero long record, so its endpoint identifies the law.
        assert full.cutoff < d.n
        assert d.power <= gated.power + 1e-12 and gated.power <= full.power + 1e-12
        assert weighted[name].power <= gated.power + 1e-12
    reports, oracle_reports, score_reports = simulate(designs, oracles, weighted)
    result = dict(seed=SEED, batches=BATCHES, alpha=ALPHA, tau=TAU,
                  low_entry=LOW, target=TARGET, budgets=BUDGETS, K=K,
                  b=B, d=D, omega=OMEGA,
                  score_weights=dict(long=WEIGHT_LONG, short=WEIGHT_SHORT),
                  weighted_budget_checks={s: dict(**asdict(d), readings=d.cost) if d else None
                                          for s, d in score_checks.items()},
                  budget_checks={s: dict(**asdict(d), readings=d.cost) if d else None
                                 for s, d in checks.items()},
                  designs={s: dict(**asdict(d), readings=d.cost, reaches_target=d.power >= TARGET,
                                   laws=reports[s],
                                   weighted=dict(**asdict(weighted[s]), laws=score_reports[s],
                                                 gap_pp=100*(oracles[s]["full"].power-weighted[s].power)),
                                   oracles={tag: dict(**asdict(rule), laws=oracle_reports[s][tag],
                                                      gap_pp=100*(rule.power-d.power))
                                            for tag,rule in oracles[s].items()})
                           for s, d in designs.items()})
    dest = Path(__file__).resolve().parents[1] / "results" / "primary_entry_budget.json"
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for s,d in designs.items():
        rates = [v["rate"] for v in reports[s].values()]
        print(s, d, "readings", d.cost, "rates", rates)
    print("Additional budget checks:", checks)


if __name__ == "__main__":
    main()

