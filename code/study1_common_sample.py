"""Study 1 common-sample comparison, replaying the frozen validation blocks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from study1_disk_allocation import BLOCK, LAWS as FROZEN_LAWS, OUT
from study1_literature import (
    LAWS, SUBSAMPLES, binomial_rule, fasy, geometry, markov_count, reject, sample,
)
from study1_pilot_disk_cover import scores
from primary_entry_budget import D
from study1_local_cover import cover_scores

STREAM_ORDER = FROZEN_LAWS + ("fast", "quadrant", "translated")
OUTPUT = Path(__file__).resolve().parents[1] / "results/study1_common_sample.json"


def run_block(task):
    law, block, seed, design, local = task
    r, n, m = (design[key] for key in ("r", "n", "m"))
    streams = np.random.SeedSequence([seed, STREAM_ORDER.index(law), block]).spawn(6)
    rp, rl, rs, ru, rph, rmk = map(np.random.default_rng, streams)
    exact_rule = binomial_rule(n)
    completion_rule = binomial_rule(n+r+m)
    counts = Counter()
    for _ in range(BLOCK):
        pilot = sample(rp, law, r, 3)
        # Replay the original 300-long draw. All four procedures see only its prefix.
        long = sample(rl, law, 300, 4)[:n]
        short = sample(rs, law, m, 3)
        triples = np.vstack((pilot, short))
        coin = ru.random()
        cloud, hits, winds = geometry(long)
        exact = reject(hits, *exact_rule, coin)
        completed = markov_count(long, triples, triples[:0], hits, rmk)
        score = 3*hits + scores(pilot, short)[-1].sum()
        disk = reject(score, design["cutoff"], design["gamma"], coin)
        decisions, ambiguous = fasy(cloud, winds, rph)
        counts.update(reps=1, witness=int(winds), binomial=int(winds and exact),
                      completion=int(winds and reject(completed, *completion_rule, coin)),
                      pairing=int(winds and disk), imputed_entries=int(completed-hits),
                      ambiguous=int(ambiguous))
        if local is not None:
            new_score = cover_scores(pilot, short, D, [local])[local].sum()
            new = winds and reject(3*hits+new_score, design["cutoff"], design["gamma"], coin)
            old = winds and disk
            counts.update(local_cover=int(new), local_only=int(new and not old),
                          regression_only=int(old and not new))
        for exponent, (bar, located) in zip(("85", "80", "90"), decisions):
            counts["geometry"+exponent] += int(bar)
            counts["located"+exponent] += int(located)
            counts["full"+exponent] += int(located and exact)
    return law, counts


def main(use_local=False):
    frozen = json.loads((OUT / "frozen.json").read_text())
    reference = json.loads((OUT / "validation.json").read_text())["laws"]
    design = frozen["fewest_longs"]
    seed, reps = frozen["validation_seed"], frozen["validation_reps"]
    assert (design["r"], design["n"], design["m"], reps) == (64, 207, 60, 10000)
    local = None
    destination = OUTPUT
    if use_local:
        from study1_local_cover_trial import OUT as local_out, code_hashes
        plan = json.loads((local_out / "frozen.json").read_text())
        assert code_hashes() == plan["code_sha256"]
        assert all(value == design[key] for key,value in plan["fixed"].items())
        assert seed not in (plan["development_seed"], plan["validation_seed"])
        local = tuple(plan["selected"])
        destination = local_out / "common_sample.json"
    counts = {law: Counter() for law in LAWS}
    tasks = [(law, block, seed, design, local) for block in range(reps//BLOCK) for law in LAWS]
    with ProcessPoolExecutor(max_workers=7) as pool:
        for i, (law, batch) in enumerate(pool.map(run_block, tasks), 1):
            counts[law].update(batch)
            if i % 70 == 0:
                print(f"{i * BLOCK:,} / {len(tasks) * BLOCK:,}", flush=True)
    for law, row in counts.items():
        assert row["reps"] == reps
        for exponent in ("80", "85", "90"):
            assert row["full"+exponent] <= row["binomial"] <= row["witness"]
            assert row["full"+exponent] <= row["located"+exponent] <= row["geometry"+exponent]
        if law in FROZEN_LAWS:
            assert row["pairing"] == reference[law]["fewest_longs"]["count"]
        if law in ("quadrant", "translated"):
            assert row["witness"] == row["pairing"] == row["completion"] == 0
    data = dict(seed=seed, stream_order=STREAM_ORDER, block_size=BLOCK, reps=reps,
                frozen_design=design, ph_subsamples=SUBSAMPLES, completion_folds=2,
                binomial_rule=binomial_rule(207), completion_rule=binomial_rule(331),
                counts=counts)
    if use_local:
        history = json.loads(OUTPUT.read_text())["counts"]
        for law,row in counts.items():
            assert all(row[key] == value for key,value in history[law].items())
            assert row["local_cover"] - row["pairing"] == row["local_only"] - row["regression_only"]
            assert row["local_cover"] <= row["witness"]
        data.update(primary_method="local_cover", regression_method="pairing", frozen_local=plan)
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    temp.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-cover", action="store_true", help="reproduce current Table 1 and paired regression comparison")
    main(parser.parse_args().local_cover)
