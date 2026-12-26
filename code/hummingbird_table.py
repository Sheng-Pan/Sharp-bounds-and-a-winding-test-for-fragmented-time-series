"""Render the Section 6 hovering table from the recorded pilot and evaluation results."""
import json
from pathlib import Path


def table_rows(result, validation):
    methods = result["cohorts"]["condition_1"]["methods"]
    initial = result["pilot"]["0.65"]
    initial_hover = validation["0.65"]["1"]["methods"]["long"]["frozen"]
    assert (initial_hover["n"], initial_hover["m"]) == (initial["n"], initial["m"])
    assert initial_hover["m"] == initial_hover["cutoff"] == 0
    assert initial["binomial_cutoff"] == 0
    # For a zero cutoff the archived rate is the boundary coin times P(M=0,W=1).
    zero_and_winding = initial_hover["power"] / initial_hover["gamma"]
    exploratory = result["pilot"]["0.45"]
    rows = [("0.65", "Exact binomial", initial["n"], 0,
             initial["binomial_gamma"] * zero_and_winding, 0.)]
    for label, key, short in (("CCS", "adaptive", exploratory["m"]),
                              ("Exact binomial", "matched", 0),
                              ("Exact binomial", "budget_long", 0)):
        method = methods[key]
        rows.append(("0.45", label, method["n"], short,
                     method["randomised"], method["nonrandomised"]))
    for radius, label, n, m, randomised, nonrandomised in rows:
        total = 64*len(result["pilot"][radius]["files"]) + 4*n + 3*m
        total_text = str(total) if total < 1000 else r"\(" + f"{total:,}".replace(",", "{,}") + r"\)"
        yield (f"{radius} & {label} & {n} & {m} & {total_text} & "
               f"{100*randomised:.2f} & {100*nonrandomised:.2f}" + r"\\")


if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[1] / "results/hummingbird_turn/winding"
    result = json.loads((directory / "adaptive_ccs.json").read_text(encoding="utf8"))
    validation = json.loads((directory / "validation.json").read_text(encoding="utf8"))
    print("\n".join(table_rows(result, validation)))

