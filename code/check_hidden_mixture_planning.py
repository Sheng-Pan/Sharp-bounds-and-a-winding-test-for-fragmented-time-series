"""Independent exact check of archived calibration; validate the raw pilot screen."""
import json
from fractions import Fraction
from math import comb

import numpy as np
from scipy.stats import beta

from hidden_mixture_planning import BOUND, DEST, LOW, OUT, SQRT3


def envelope(n, m, k, gamma):
    den = 25600
    g = Fraction.from_float(gamma)
    # Integer multinomial numerator for each short sum up through k.
    largest = 0
    for i in range(256):
        zero, one, two = den-511+i, 511-2*i, i
        weights = [0]*(k+1)
        for j in range(k+1):
            for b in range(j//2+1):
                a = j-2*b
                if a+b<=m:
                    weights[j] += comb(m,b)*comb(m-b,a)*zero**(m-a-b)*one**a*two**b
        total = 0
        for h in range(min(n,k//3)+1):
            j=k-3*h
            total += (comb(n,h)*49**(n-h) *
                      (g.denominator*sum(weights[:j])+g.numerator*weights[j]))
        largest=max(largest,total)
    return Fraction(largest, 50**n * den**m * g.denominator)


def main():
    evidence=json.loads((DEST/"results.json").read_text())
    archive=np.load(OUT/"frozen.npz")
    records=[]
    for n,m in sorted({tuple(r["known_allocation"]) for r in evidence["rows"]}):
        i,=np.flatnonzero((archive["n"]==n)&(archive["m"]==m))
        v=envelope(n,m,int(archive["k"][i]),float(archive["g"][i]))
        assert v<Fraction(1,20)
        records.append({"n":n,"m":m,"size_bound":float(v),"below_one_twentieth_exact":True})
    rng=np.random.default_rng(741930418)
    total=2000000
    detected=0
    for _ in range(total//20000):
        x=rng.uniform(0,2*np.pi,(20000,3))
        a,b,c=np.cos(x).T
        detected+=np.count_nonzero((np.maximum.reduce([abs(a),abs(b),abs(c)])>.018)
                                   & (np.abs(a+c-SQRT3*b)>BOUND))
    q=detected/total
    vals=[]
    for r in evidence["rows"]:
        p=(1-(1-LOW)*r["e"]*q)**32
        vals.append({"e":r["e"],"analytic_plug_in_joint_probability":p,
                     "observed_joint_probability":r["prob_joint"]})
    result={"integer_arithmetic_calibration":records,"arcsine_screen_hits":int(detected),
            "arcsine_triples":total,"arcsine_detection_rate":q,
            "arcsine_detection_ci95":[float(beta.ppf(.025,detected,total-detected+1)),
                                      float(beta.ppf(.975,detected+1,total-detected))],
            "selection_crosscheck":vals}
    (DEST/"checks.json").write_text(json.dumps(result,indent=2)+"\n")
    print(q,records)


if __name__=="__main__":
    main()

