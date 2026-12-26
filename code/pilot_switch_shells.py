"""Replay the pilot-switch samples to fill the two original four-method shells."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

from pilot_switch_studies import (
    BLOCK, CASES, M, N, OUT, R, REPS, SEED, binomial_rule, draw_study1,
    draw_study2, geometry, np, reject,
)
from study1_common_sample import fasy, markov_count
from study2_common_ccs import A, GRID, LOW, STAR

FIRST = ["base", "fast", "entry_null", "quadrant", "translated", "markov", "markov_null"]
SECOND = [GRID[i] for i in (0,1,2,4,5,7,8)]
IDS = [CASES.index(("study1", level)) for level in FIRST]
IDS += [CASES.index(("power", level)) for level in SECOND]


def replay(task):
    index, block, low = task
    if low:
        from pilot_switch_scarcity import SEED as seed, NS, MS
        n, m, long_draw, short_draw = 60, 256, int(NS.max()), int(MS.max())
    else:
        n, m, long_draw, short_draw, seed = N, M, N, M, SEED
    kind, level = CASES[index]
    def draw(rng, count, length):
        if kind == "study1":
            return draw_study1(rng, level, count, length)
        return draw_study2(rng, count, length, kind, level)

    rp, rl, rs, ru, rph, rmk = map(np.random.default_rng,
        np.random.SeedSequence([seed, index, block]).spawn(6))
    totals = np.zeros(4, dtype=int)
    for _ in range(BLOCK):
        pilot = draw(rp, R, 3)
        long = draw(rl, long_draw, 4)[:n]
        shorts = np.vstack((pilot, draw(rs, short_draw, 3)[:m]))
        cloud, hits, winds = geometry(long)
        coin = ru.random()
        exact = winds and reject(hits, *binomial_rule(n), coin)
        persistence = exact and fasy(cloud, winds, rph)[0][0][1]
        completion = (winds and reject(markov_count(long, shorts, shorts[:0], hits, rmk),
                                        *binomial_rule(n+len(shorts)), coin))
        totals += [winds, exact, persistence, completion]
    return index, totals


def render_panels(low, high):
    methods = ("binomial","persistence","completion","switch")
    labels = ("Exact binomial","Persistence","Markov completion","Conditional cover score")
    for study,shell in enumerate(("study1","power"),1):
        cols = "lrrrrrrrr" if study==1 else "rrrrrr"
        caption = (r"Study~1 empirical rejection rates (\%): power under \(H_{1,\tau}\) and Type~I error under \(H_{0,\tau}\)."
                   if study==1 else r"Study~2 empirical power (\%) across the exterior contamination grid.")
        lines = [r"\begin{table}[!htbp]",r"\setstretch{1.35}",r"\centering",
                 r"\caption{"+caption+r" Each panel uses 10,000 independent replications per regime at nominal level \(0.05\) and \(1{,}200\) readings per replication.}\label{tab:sim"+str(study)+"}",
                 r"\setlength{\tabcolsep}{0pt}",r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+cols+"@{}}",r"\toprule"]
        if study==1:
            lines += [r" & Obs. & \multicolumn{2}{c}{Oscillator \(H_{1,\tau}\)} & \multicolumn{3}{c}{Null controls} & \multicolumn{2}{c}{Markov}\\",
                      r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
                      r"Method & used & Base & \(3\%\) shift & Entry & Non-encl. & Transl. & \(H_{1,\tau}\) & Entry \(H_{0,\tau}\)\\"]
        else:
            lines.append(r"\(\kappa\) (\%) & \(T(\mu)\) (\%) & Exact binomial & Persistence & \shortstack[r]{Markov\\completion} & \shortstack[r]{Conditional\\cover score}\\")
        for letter,n,m,batch in (("A",60,256,low),("B",207,60,high)):
            rows=[r for r in batch if r["kind"]==shell]
            assert [r["level"] for r in rows]==(FIRST if study==1 else SECOND)
            lines.extend([r"\midrule",r"\multicolumn{"+str(len(cols))+r"}{@{}l}{\textit{"+letter+
                          f". {n} long quadruples and {R+m} short triples"+r"}}\\"])
            if study==1:
                for key,label,budget in zip(methods,labels,(str(4*n),str(4*n),"1,200","1,200")):
                    lines.append(" & ".join([label,budget]+[f"{100*r[key]/REPS:.2f}" for r in rows])+r" \\")
            else:
                for r in rows:
                    k=r["level"]
                    prefix=[r"\(\kappa_\star\)" if k==STAR else f"{100*k:g}",f"{100*(LOW+(1-LOW)*k*A):.3f}"]
                    lines.append(" & ".join(prefix+[f"{100*r[key]/REPS:.2f}" for key in methods])+r" \\")
        note=(r"Within each replication all methods share the records and winding witness. Persistence \citep{fasy} reports the complete decision. Markov completion \citep{delaigle2016} cross-fits all short triples. The pilot switch \(\phi_{\mathrm{ccs}}\) uses 64 triples for four-fold planning at \(\theta_1=0.01\) and, when the cover is selected, 256 evaluation triples in A or 60 in B.")
        if study==1:
            note+=r" Readings used are maxima. The binomial branch of the switch uses 432 readings in A and 1,020 in B, including the pilot. Non-encl.\ and Transl.\ denote the non-enclosing process and translated ring."
        else:
            note+=r" The true entry rate is \(0.2\%\) throughout. At \(\kappa_\star\simeq4.004\%\), \(T(\mu)=\tau=2\%\)."
        lines += [r"\bottomrule",r"\end{tabular*}",r"\par\smallskip\raggedright Note. "+note,r"\end{table}"]
        (OUT/f"table{study}_panels.tex").write_text("\n".join(lines)+"\n",encoding="utf8")


def main(low=False):
    if low:
        from pilot_switch_scarcity import OUT as source
        rows = [r for r in json.loads((source/"results.json").read_text()) if r["n"]==60]
    else:
        source = OUT
        rows = json.loads((source/"results.json").read_text())
    counts = {i: np.zeros(4, dtype=int) for i in IDS}
    tasks = [(i, block, low) for block in range(REPS//BLOCK) for i in IDS]
    with ProcessPoolExecutor(max_workers=12) as pool:
        for j,(i,total) in enumerate(pool.map(replay,tasks),1):
            counts[i] += total
            if j % 140 == 0:
                print(f"{j*BLOCK:,} / {len(tasks)*BLOCK:,}", flush=True)
    output = []
    for i in IDS:
        row = rows[i]
        w,b,p,m = map(int,counts[i])
        assert CASES[i] == (row["kind"],row["level"])
        assert (w,b) == (row["witness"]["count"],row["binomial"]["count"])
        assert p <= b <= w and m <= w
        output.append(dict(kind=row["kind"],level=row["level"],binomial=b,persistence=p,
                           completion=m,switch=row["switch"]["count"]))
    (source/("shell_counts_n60.json" if low else "shell_counts.json")).write_text(json.dumps(output,indent=2), encoding="utf8")
    low_result=OUT.parent/"pilot_switch_scarcity/shell_counts_n60.json"
    high_result=OUT/"shell_counts.json"
    if low_result.exists() and high_result.exists():
        render_panels(json.loads(low_result.read_text()),json.loads(high_result.read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n60", action="store_true", help="replay the low-n scarcity samples")
    main(parser.parse_args().n60)
