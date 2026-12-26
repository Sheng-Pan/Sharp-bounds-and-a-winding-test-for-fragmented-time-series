"""Render the data rows of Supplementary Table S14 from paired decision counts."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table_rows():
    result = json.loads((HERE / "results.json").read_text())
    methods = result["methods"]
    reps = result["reps"]
    assert methods == ["binomial", "markov1", "markov2", "ccs"] and reps == 10000
    indexed = {}
    for row in result["rows"]:
        assert sum(row["joint"]) == reps
        counts = [sum(count for mask, count in enumerate(row["joint"]) if mask & (1 << i))
                  for i in range(len(methods))]
        assert counts == [row["counts"][method] for method in methods]
        indexed[row["panel"], row["kind"], row["level"]] = counts
    ranks = sorted(level for panel, kind, level in indexed if panel == "A" and kind == "rank")
    assert len(ranks) == 3 and len(indexed) == len(result["rows"]) == 22
    scenarios = []
    for kind, oscillator in [("power", "base"), ("boundary", "entry_null")]:
        scenarios.append(("Base oscillator", "study1", oscillator))
        for k in (0.01, 0.02, 0.035):
            scenarios.append((rf"Study 2, \(\kappa={100*k:g}\%\)", kind, k))
    scenarios.extend((rf"\(x={100*x:.3f}\%\)", "rank", x) for x in ranks)
    for label, kind, level in scenarios:
        cells = [f"{100*count/reps:.2f}" for panel in ("A", "B")
                 for count in indexed[panel, kind, level]]
        yield " & ".join([label, *cells]) + r" \\"


if __name__ == "__main__":
    print("\n".join(table_rows()))
