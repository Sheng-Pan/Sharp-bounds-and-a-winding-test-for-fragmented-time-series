"""Bracket the first 90% crossing on the held-out hover frame using a fresh witness simulation."""
import json
from zipfile import ZipFile
import numpy as np
from scipy.stats import beta
import hummingbird_turn_replay as h
import hummingbird_winding as g

def verify():
    cfg=json.loads((g.DIR/"frozen.json").read_text())["0.45"]
    groups={}
    with ZipFile(h.ZIP) as z:
        for name in z.namelist():
            if not name.startswith("Data/Digitized_Points/") or not name.lower().endswith("xyzpts.csv"):continue
            bird,trial=name.split("/")[2:4]
            if bird not in h.PILOT_IDS and trial.split("-")[0] in ("1","0"):
                groups.setdefault(bird,[]).append(h.raw(z,name))
    r,pts,w=g.build_frame(groups,cfg)
    assert r["theta"]==0
    cv=g.coverage(pts,w,cfg["offset"],613570)
    out={}
    for method in ["long","template","pair"]:
        menu=h.make_menu(cfg,method)
        upper=g.power(r,menu,method,np.ones(len(cv)))
        n=menu[0][np.flatnonzero(upper>=.90)[0]]
        ix=np.flatnonzero(menu[0]==n)
        i=ix[np.argmax(upper[ix])]
        count=round(cv[n]*g.REPS)
        lower_w=beta.ppf(.05/3,count,g.REPS-count+1)
        lower=float(lower_w*upper[i])
        assert lower>.90
        out[method]=dict(**h.row(menu,upper,i),witnesses=count,replications=g.REPS,
                         power_lower=lower,upper_all_smaller=float(max(upper[menu[0]<n])))
    (g.DIR/"hover_crossings.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":verify()
