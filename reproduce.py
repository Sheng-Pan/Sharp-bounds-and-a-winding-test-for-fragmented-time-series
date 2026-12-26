"""Rebuild the manuscript or rerun a numerical experiment in a fresh directory."""
import argparse
import csv
import hashlib
import math
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MAIN = "main"
SUPP = "supplement"
FIGURES = ("P5A_JRSSB_study1_summary.pdf", "P5A_JRSSB_study2_power.pdf",
           "P5A_JRSSB_empirical_endpoints.pdf")
BIRD_SHA = "7643435db6484f4d1c8df6a69b0c7e1eef2a4c9c0ee2836f07e802e72cd40404"


def read_result(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def pilot_cost_rows(result):
    screen, widths = [], []
    costs = result["long_costs"]
    for design in result["settings"]:
        name = {0.: "Strong", .1: "Moderate", .5: "Weak"}[design["noise"]]
        for size, stats in design["screens"].items():
            rates = [100*stats["exclusions"][str(c)]/result["screen_pilots"] for c in costs]
            screen.append(" & ".join([name, f"{int(size):,}", *(f"{x:.2f}" for x in rates)]) + r" \\")
        for cost in costs:
            stats = design["widths"][str(cost)]
            ratio = str(Fraction(cost, result["short_cost"]))
            assert stats["n"] == result["budget"] // cost
            assert stats["m"] == result["budget"] // result["short_cost"]
            fields = [name, ratio, str(stats["n"])]
            for pred, actual in zip(stats["predicted"]["mean"][:3], stats["actual"]["mean"][:3], strict=True):
                fields.extend([f"{pred:.4f}", f"{actual:.4f}"])
            widths.append(" & ".join(fields) + r" \\")
    return screen, widths


def compare(actual, reference):
    if isinstance(reference, dict):
        assert actual.keys() == reference.keys()
        for k in reference:
            compare(actual[k], reference[k])
    elif isinstance(reference, list):
        for x, y in zip(actual, reference, strict=True):
            compare(x, y)
    elif isinstance(reference, float):
        assert math.isclose(actual, reference, abs_tol=1e-9, rel_tol=0)
    else:
        assert actual == reference



def check():
    manifest = ROOT / "SHA256SUMS"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        if digest(ROOT / name) != expected:
            raise ValueError("Checksum mismatch for " + name)
    manuscript = (ROOT / "manuscript/main.tex").read_text(encoding="utf-8")

    def table_rows(source, label):
        block = source.split(r"\label{" + label + "}", 1)[1]
        body = block.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
        return [[cell.strip() for cell in line.strip().rstrip("\\").split("&")]
                for line in body.splitlines() if " & " in line]

    printed_bird = table_rows(manuscript, "tab:hummingbird")
    bird = read_result("hummingbird_turn/winding/adaptive_ccs.json")
    initial = bird["pilot"]["0.65"]
    validation = read_result("hummingbird_turn/winding/validation.json")["0.65"]["1"]
    frozen = validation["methods"]["long"]["frozen"]
    assert validation["rates"]["theta"] == frozen["cutoff"] == initial["m"] == 0
    witness = frozen["power"] / frozen["gamma"]
    def empirical_row(n, m, budget, witness, rejection):
        return [str(n), str(m), f"{budget:,}", f"{100*witness:.2f}", f"{100*rejection:.2f}"]
    expected_bird = [empirical_row(initial["n"], 0, frozen["readings"], witness,
                                   initial["binomial_gamma"] * witness)]
    pilot = bird["pilot"]["0.45"]
    pilot_cost = 64 * len(pilot["files"])
    for condition, method in [(1, "adaptive"), (1, "matched"), (1, "pilot_long"),
                              (2, "adaptive"), (3, "adaptive"), (4, "adaptive"), (5, "adaptive")]:
        stats = bird["cohorts"][f"condition_{condition}"]["methods"][method]
        n, m = stats["n"], pilot["m"] if method == "adaptive" else 0
        expected_bird.append(empirical_row(n, m, pilot_cost + 4*n + 3*m,
                                           stats["witness"]/bird["reps"], stats["randomised"]))
    strict = bird["cohorts"]["condition_1"]["methods"]
    assert [strict[k]["nonrandomised"] for k in ("adaptive", "matched", "budget_long")] == [0, 0, 1]
    supplement = (ROOT / "manuscript" / (SUPP + ".tex")).read_text(encoding="utf-8")
    supplement = "\n".join(line.strip() for line in supplement.splitlines())
    reference_rows = subprocess.check_output(
        [sys.executable, str(ROOT / "code" / "study2_reference_cover.py")], text=True
    ).splitlines()
    reference_cells = [[c.strip() for c in row.rstrip("\\").split("&")] for row in reference_rows]
    assert len(reference_cells) == 9
    assert [r[1:] for r in reference_cells] == [r[1:] for r in table_rows(supplement, "tab:skappa35")]
    markov_rows = subprocess.check_output(
        [sys.executable, str(ROOT / "audit" / "markov2" / "table.py")], text=True
    ).splitlines()
    paired_rows = [[c.strip() for c in row.rstrip("\\").split("&")] for row in markov_rows]
    assert len(paired_rows) == 11
    assert table_rows(supplement, "tab:smarkovtwo") == [
        [r[0], *r[start:start+4]] for start in (1,5) for r in paired_rows]
    projection = read_result("lag_projection.json")
    assert projection["budget"] == 3*projection["m"] == 4*projection["n"]
    example = projection["example"]
    assert [round(x, 4) for x in example["projection"]] == [0.2054, 0.3001]
    assert [round(x, 4) for x in example["marginal"]] == [0.0, 0.5223]
    tab = supplement.split(r"\label{tab:sprojection}", 1)[1].split(r"\bottomrule", 1)[0]
    rows = [line.strip() for line in tab.splitlines()
            if line.startswith(("Strong &", "Moderate &", "Weak &"))]
    expected = []
    for setting in ("strong", "moderate", "weak"):
        fields = [setting.title()]
        for method in ("projection", "long_projection", "all_long"):
            stats = projection["designs"][setting][method]
            fields.extend([f"{100*stats['point_hits']/projection['reps']:.2f}", f"{stats['width']:.4f}"])
        expected.append(" & ".join(fields) + r" \\")
    assert rows == expected
    flag = read_result("flagellar_winding/results.json")
    assert flag["selected"] == "fixed_binomial"
    assert flag["budget"] == flag["pilot_cost"] + 4*flag["all_long"]
    assert flag["budget"] == flag["pilot_cost"] + 4*flag["n"] + 3*flag["m"]
    table = supplement.split(r"\label{tab:sflagella}", 1)[1].split(r"\bottomrule", 1)[0]
    rows = table.split(r"\midrule", 1)[1].strip().splitlines()
    designs = [("forced", flag["n"], flag["m"]), ("fixed_binomial", flag["n"], 0),
               ("budget_binomial", flag["all_long"], 0)]
    for idx, (row, (method, n, m)) in enumerate(zip(rows, designs, strict=True)):
        cert, reject, strict = [x/flag["reps"] for x in flag["counts"][method]]
        expected_bird.append(empirical_row(n, m, flag["pilot_cost"] + 4*n + 3*m, cert, reject))
        cut, gamma = flag["critical_and_gamma"][idx]
        minimum = flag["min_entry_counts"][int(n == flag["all_long"])]
        assert row.strip().rstrip("\\").strip().split(" & ")[1:] == [
            str(n), str(m), str(cut), f"{gamma:.4f}", str(minimum), f"{100*strict:.2f}"]
    assert [r[1:] for r in printed_bird] == expected_bird
    assert (flag["pooled_entries"], flag["long"]) == (180, 428)
    assert "180 pooled entries" in supplement and "428 disjoint quadruples" in supplement
    dates = ROOT / "audit/flagellar_exceedance_dates"
    day_result = json.loads((dates / "results.json").read_text(encoding="utf8"))
    assert day_result["input_sha256"] == digest(ROOT / "results/flagellar_winding/distal_angles.npz")
    inventory = list(day_result["inventory"].values())
    assert len(inventory) == 8 and sum(d["paired_cells"] > 0 for d in inventory) == 7
    assert [sum(d[k] for d in inventory) for k in
            ("all_cells", "paired_cells", "paired_videos", "shorts", "longs")] == [73, 26, 24, 68, 428]
    metadata = json.loads((dates / "metadata.json").read_text(encoding="utf8"))
    assert len(metadata["records"]) == 9 and len(metadata["notes"]) == 72
    assert not any(note["possible_linkage_fields"] or note["nonempty_comments"] for note in metadata["notes"])
    printed = (ROOT / "audit/flagellar_exceedance_dates/interval_rows.txt").read_text(encoding="utf8").splitlines()
    designs = [("short4", "Short-word projection", 0, 4), ("long3", "Long-word projection", 3, 0),
               ("bin3", "Direct binomial", 3, 0), ("combined", "Mixed projection", 3, 4),
               ("combined_bin", r"Short-word projection \(\cap\) direct binomial", 3, 4),
               ("long6", "Long-word projection", 6, 0), ("bin6", "Direct binomial", 6, 0)]
    for row, (key, label, n, m) in zip(printed, designs, strict=True):
        lo, hi = day_result["primary"]["intervals"][key]
        width = day_result["summaries"][key]["mean_width"]
        expected = [label, str(n), str(m), str(4*n + 3*m), rf"\([{lo:.4f},{hi:.4f}]\)", f"{width:.4f}"]
        assert row == " & ".join(expected) + r" \\", key
    costs = json.loads((ROOT / "audit/s12_pilot_costs/results.json").read_text(encoding="utf8"))
    for label, expected in zip(("tab:spilotscreen", "tab:spilotwidths"), pilot_cost_rows(costs), strict=True):
        table = supplement.split(r"\label{" + label + "}", 1)[1].split(r"\bottomrule", 1)[0]
        printed = [line for line in table.splitlines() if line.startswith(("Strong &", "Moderate &", "Weak &"))]
        assert printed == expected, label
    assert costs["s13"]["eligible_dates"] == 7
    assert [(d["short"], d["long"], d["dates"], d["feasible"]) for d in costs["s13"]["designs"]
            if d["readings"] == 24] == [(4, 3, 7, True), (0, 6, 6, True), (8, 0, 8, False)]
    table1 = supplement.split(r"\label{tab:sstudy1}", 1)[1].split(r"\bottomrule", 1)[0]
    study1_rows = [s.strip() for s in table1.splitlines()
                   if s.strip().startswith(("Exact binomial ", "Localised persistence ",
                                            "Markov completion ", "Adaptive CCS "))]
    table2 = supplement.split(r"\label{tab:sstudy2}", 1)[1].split(r"\bottomrule", 1)[0]
    study2_rows = [line.strip() for line in table2.splitlines()
                   if " & " in line and "shortstack" not in line]
    assert len(study1_rows) == 8 and len(study2_rows) == 14
    model_order = ("base", "fast", "markov", "entry_null", "markov_null", "quadrant", "translated")
    methods = ("binomial", "persistence", "completion", "switch")
    for panel, path in enumerate(("pilot_switch_scarcity/shell_counts_n60.json",
                                  "pilot_switch_studies/shell_counts.json")):
        counts = read_result(path)
        reps = read_result(path.split("/")[0] + "/plan.json")["reps"]
        assert reps == 10000
        models = {r["level"]: r for r in counts if r["kind"] == "study1"}
        for index, method in enumerate(methods):
            printed = study1_rows[4*panel + index].rstrip(" \\").split("&")[1:]
            assert [v.strip() for v in printed] == [f"{100*models[k][method]/reps:.2f}"
                                                    for k in model_order]
        power = [r for r in counts if r["kind"] == "power"]
        assert len(power) == 7
        for index, row in enumerate(power):
            kappa = row["level"]
            prefix = [r"\(\kappa_\star\)" if .039 < kappa < .041 else f"{100*kappa:g}",
                      f"{100*(.002+.998*kappa*2*math.asin(.65)/math.pi):.3f}"]
            assert study2_rows[7*panel + index].split(" & ")[:2] == prefix
            printed = study2_rows[7*panel + index].rstrip(" \\").split(" & ")[2:]
            assert printed == [f"{100*row[k]/reps:.2f}" for k in methods]
    trials = read_result("worm_natural_windows/results.json")["trials"]
    flags = read_result("worm_natural_windows/fourth_frame_flags.json")
    assert sum(t["natural"]["n"] for t in trials.values()) == 1338
    assert sum(t["complete"]["n"] for t in trials.values()) == 17133
    assert sum(t["maximal3"]["n"] for t in trials.values()) == 159
    assert sum(t["maximal3"]["positive"] for t in trials.values()) == 32
    assert sum(flags[k]["no_skeleton"] for k in trials) == 32
    assert sum(flags[k]["missing_mode_with_id"] for k in trials) == 13
    one = read_result("conditional_pairing_budget.json")["caps"]["1200"]["pairing"]
    assert (one["n"], one["m"]) == (63, 316)
    interval = read_result("pilot_interval_grid/product_check.json")["common"]
    assert all((r["n"], r["m"]) == (219, 17) for r in interval)
    bird = read_result("hummingbird_turn/winding/measurement_sensitivity.json")
    assert (bird["frames"], bird["starts"], bird["full_budget_n"]) == (1510, 1438, 236)
    assert bird["cohort_witnesses"]["bird_179"]["pair"] == 15999
    for label, kind, fields in [("tab:sequalsize", "boundary", ("binomial", "switch")),
                                ("tab:sequalbranch", "power", ("enabled",))]:
        body = supplement.split(r"\label{" + label + "}", 1)[1].split(r"\bottomrule", 1)[0]
        printed = [line.strip().rstrip(" \\").split(" & ") for line in body.splitlines()
                   if line.strip().startswith(("60 &", "207 &"))]
        expected = []
        for n, directory in [(60, "pilot_switch_scarcity"), (207, "pilot_switch_studies")]:
            for row in read_result(directory + "/results.json"):
                if row["kind"] != kind or row.get("n", n) != n:
                    continue
                kappa = row["level"]
                crossing = .039 < kappa < .041
                grid = (0., 1.) if kind == "boundary" else (0., .01, .02, .035, .08, 1.)
                if kappa in grid or crossing:
                    level = r"\(\kappa_\star\)" if crossing else f"{100*kappa:g}"
                    expected.append([str(n), level] + [f"{row[f]['count']/100:.2f}" for f in fields])
        assert printed == expected, label
    sensitivity = read_result("study5_sensitivity.json")
    assert len(sensitivity["noise"]) == 12 and len(sensitivity["geometry"]) == 36
    for row in sensitivity["noise"]:
        assert row["theta"] <= row["T"] + 1e-12
        assert any(d["readings"] == 1200 for d in row["designs"])
    def numeric_rows(label):
        table = supplement.split(r"\label{" + label + "}", 1)[1]
        body = table.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
        return [line.rstrip(" \\").split(" & ") for line in body.splitlines()
                if line[:1].isdigit()]

    printed_risk = numeric_rows("tab:snoisebounds")
    printed_power = numeric_rows("tab:snoisepower")
    expected_power = []
    for actual, row in zip(printed_risk, sensitivity["noise"], strict=True):
        key = [str(row["j"]), f"{100*row['eps']:g}"]
        values = [f"{100*x:.3f}" for x in (row["theta"], row["T"], row["T"]-row["theta"])]
        errors = [f"{100*x:.3f} ({100*se:.3f})"
                  for x, se in zip(row["excess"], row["excess_mcse"], strict=True)]
        assert actual == key + values + errors
        for design in row["designs"]:
            expected_power.append([key[0], str(design["m"]), key[1]] +
                                  [f"{100*x/sensitivity['reps']:.2f}" for x in design["counts"]])
    assert sorted(printed_power) == sorted(expected_power)
    for row in sensitivity["geometry"]:
        assert row["population"] == (row["b_over_d"] >= row["gap_ratio"])
        if row["b_over_d"] <= row["gap_ratio"]:
            assert row["winding"] == 0
    print(f"{len(lines)} checksums verified. Archived table checks passed.")


def run(work, scripts):
    for command in scripts:
        script, *args = command.split()
        print("Running", command, flush=True)
        subprocess.run([sys.executable, str(work / "code" / (script + ".py")), *args],
                       cwd=work, check=True)


def build(directory):
    for f in [MAIN + ".tex", SUPP + ".tex", "P5A_JRSSB_loop_test.bib", *FIGURES]:
        shutil.copy2(ROOT / "manuscript" / f, directory / f)
    for stem in (MAIN, SUPP):
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode", stem + ".tex"],
                       check=True, cwd=directory)
        if stem == MAIN:
            subprocess.run(["bibtex", stem], check=True, cwd=directory)
    for stem in [MAIN, SUPP] * 3:
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode", stem + ".tex"],
                       check=True, cwd=directory)
    for stem in (MAIN, SUPP):
        log = (directory / (stem + ".log")).read_text(errors="replace")
        if any(word in log for word in ["undefined references", "undefined citations",
                                         "Label(s) may have changed", "Overfull"]):
            raise RuntimeError("Inspect " + stem + ".log")


def fetch_bird(path, cache=None):
    if cache is not None:
        archive = cache / "Data.zip" if cache.is_dir() else cache
        if digest(archive) != BIRD_SHA:
            raise ValueError("Cached Data.zip does not match the archived Dryad file")
        shutil.copyfile(archive, path)
        return
    import requests
    url = "https://zenodo.org/api/records/4975036/files/Data.zip/content"
    with requests.get(url, headers={'User-Agent': 'JRSSB-loop-test-replication/1.0'}, stream=True, timeout=120) as response:
        response.raise_for_status()
        with path.open("wb") as target:
            for block in response.iter_content(1048576):
                target.write(block)
    if digest(path) != BIRD_SHA:
        raise ValueError("Data.zip does not match the archived Dryad file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "build", "study1", "simulation", "study2", "study5-sensitivity", "bird", "worm", "flagella", "flagella-dates", "lag-projection", "pilot-costs"])
    parser.add_argument("--work", type=Path, help="empty output directory")
    parser.add_argument("--cache", type=Path, help="bird ZIP or its directory, directory of worm HDF5 files, or the flagellar coordinate ZIP")
    args = parser.parse_args()
    if args.action == "check":
        check()
        return
    if args.work is None:
        parser.error("--work is required for this action")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        parser.error("--work must be empty to preserve prespecified and previous outputs")
    if args.action == "build":
        build(work)
        return
    shutil.copytree(ROOT / "code", work / "code", ignore=shutil.ignore_patterns("__pycache__"))
    if args.action == "pilot-costs":
        rel = Path("audit/s12_pilot_costs")
        (work / rel).mkdir(parents=True)
        for name in [rel / "verify.py", Path("audit/flagellar_exceedance_dates/results.json"),
                     Path("results/flagellar_winding/distal_angles.npz")]:
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, work / name)
        subprocess.run([sys.executable, str(work / rel / "verify.py")], cwd=work, check=True)
        output = rel / "results.json"
        compare(json.loads((work / output).read_text(encoding="utf8")),
                json.loads((ROOT / output).read_text(encoding="utf8")))
        print("Pilot exclusion rates, projected widths and date inventory reproduced.")
        return
    if args.action == "flagella-dates":
        rel = Path("audit/flagellar_exceedance_dates")
        (work / rel).mkdir(parents=True)
        shutil.copy2(ROOT / rel / "analysis.py", work / rel)
        inputs = Path("results/flagellar_winding")
        (work / inputs).mkdir(parents=True)
        for name in ["distal_angles.npz", "results.json"]:
            shutil.copy2(ROOT / inputs / name, work / inputs)
        subprocess.run([sys.executable, str(work / rel / "analysis.py")], cwd=work, check=True)

        output = rel / "results.json"
        compare(json.loads((work / output).read_text(encoding="utf8")),
                json.loads((ROOT / output).read_text(encoding="utf8")))
        print("Flagellar acquisition-date replay matched the archived report.")
        return
    if args.action == "lag-projection":
        run(work, ["lag_projection"])
        actual = json.loads((work / "results/lag_projection.json").read_text(encoding="utf8"))
        reference = read_result("lag_projection.json")
        for method, bounds in actual["example"].items():
            assert all(abs(x-y) < 1e-8 for x, y in zip(bounds, reference["example"][method], strict=True))
        for setting, methods in reference["designs"].items():
            assert actual["designs"][setting]["fallbacks"] == methods["fallbacks"]
            assert actual["designs"][setting]["long_fallbacks"] == methods["long_fallbacks"]
            assert actual["designs"][setting]["flip"] == methods["flip"]
            assert all(abs(x-y) < 1e-8 for x, y in
                       zip(actual["designs"][setting]["identified"], methods["identified"], strict=True))
            for method in ("projection", "long_projection", "all_long"):
                obs = actual["designs"][setting][method]
                target = methods[method]
                assert all(obs[k] == target[k] for k in ("point_hits", "set_hits"))
                assert all(abs(obs[k]-target[k]) < 1e-8 for k in ("width", "width_se"))
        return
    if args.action == "flagella":
        rel = Path("results/flagellar_winding")
        (work / rel).mkdir(parents=True)
        command = [sys.executable, str(work / "code/flagellar_winding.py")]
        if args.cache:
            command += ["--raw", str(args.cache.resolve())]
        else:
            shutil.copy2(ROOT / rel / "distal_angles.npz", work / rel)
        subprocess.run(command, cwd=work, check=True)
        actual = json.loads((work / rel / "results.json").read_text(encoding="utf8"))
        reference = read_result("flagellar_winding/results.json")
        for key in ("held", "comparable", "short", "long", "pooled_entries", "min_entry_counts",
                    "pilot_cost", "budget", "n", "m", "all_long", "reps", "selected", "counts"):
            if actual[key] != reference[key]:
                raise ValueError("Flagellar replay differs for " + key)
        return
    if args.action == "study5-sensitivity":
        run(work, ["study5_sensitivity"])
        return
    if args.action in ("study1", "study2"):
        for rel in ["study1_local_cover/frozen.json", "pilot_switch_scarcity/plan.json"]:
            output = work / "results" / rel
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "results" / rel, output)
        # Use the exact lag-three learner frozen for the original two-panel experiments.
        shutil.copy2(ROOT / "code/frozen/study1_local_cover.py", work / "code/study1_local_cover.py")
        run(work, ["pilot_switch_studies", "pilot_switch_scarcity",
                   "pilot_switch_shells", "pilot_switch_shells --n60"])
        return
    for original in (ROOT / "results").rglob("protocol.json"):
        target = work / original.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
    if args.action == "worm":
        folder = Path("results/worm_natural_windows")
        shutil.copy2(ROOT / folder / "sources.json", work / folder)
        cache = args.cache.resolve() if args.cache else work / "feature_cache"
        subprocess.run([sys.executable, str(work / "code/worm_prepare.py"), str(cache)],
                       cwd=work, check=True)
        run(work, ["worm_replay plan", "worm_replay evaluate", "worm_bounds"])
    elif args.action == "bird":
        folder = work / "results/hummingbird_turn"
        folder.mkdir(parents=True, exist_ok=True)
        (work / "manuscript").mkdir()
        fetch_bird(folder / "Data.zip", args.cache)
        run(work, ["hummingbird_turn_replay freeze", "hummingbird_winding freeze",
                   "hummingbird_winding replay", "hummingbird_winding_transfer",
                   "hummingbird_hover_crossings", "hummingbird_natural_windows",
                   "hummingbird_measurement_sensitivity", "hummingbird_adaptive_ccs",
                   "hummingbird_table", "make_hb_figure"])
    else:
        reference = Path("results/soft_pairing_1200/menu_reference.json.gz")
        shutil.copy2(ROOT / reference, work / reference)
        run(work, ["sharp_entry_check", "soft_pairing_budget freeze", "selective_fourth_calibration",
                   "conditional_pairing_budget", "full_interleaving_bound", "full_interleaving_tilt",
                   "learned_pairing_freeze", "learned_pairing_validate", "learned_pairing_cap",
                   "soft_pairing_budget evaluate",
                   "study2_boundary_audit", "hidden_mixture_planning", "check_hidden_mixture_planning",
                   "pilot_interval_grid", "pilot_interval_product_check", "slack_correction_factorial",
                   "slack_race_factorial", "slack_hidden_pilot freeze", "slack_hidden_pilot replay"])


if __name__ == "__main__":
    main()
