"""Screen, freeze and replay the independent SURFRAD station-years."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest

import bondville_retention as original
from bondville_validation import digest, endpoint_bounds, null_calibration, pairing
from stream_temperature_benchmark import winds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/surfrad_external_retention"
CACHE = Path(tempfile.gettempdir()) / "takens_surfrad_heldout"
CONFIG = original.OUT / "frozen.json"
YEARS = {2018: 2017, 2019: 2017, 2022: 2021, 2023: 2021}
COLS = {"DIR [W/m**2]": "direct", "DIF [W/m**2]": "diffuse", "SWD [W/m**2]": "global"}
N, M, D, B, TAU, ALPHA = 120, 80, .46, .42, .02, .05
SEED_SITE = {"FPK": "FPE", "PSU": "PSU", "DRA": "DRA", "BOS": "BOS", "GCR": "GCR", "SXF": "SXF"}


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save_new(name, value):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with (OUT / name).open("x", encoding="utf-8") as handle:
        handle.write(content)


def hashes():
    files = [OUT / name for name in ["protocol.json", "historical_protocol.json", "catalog.json", "screen.json"]]
    files += [CONFIG, original.OUT / "screen.json", Path(__file__)]
    files += [ROOT/"code"/name for name in ["bondville_retention.py","bondville_validation.py","stream_temperature_benchmark.py"]]
    return {v.name if v.parent==OUT else v.relative_to(ROOT).as_posix():digest(v) for v in files}


def seed(site, year, role):
    key = f"surfrad-heldout-v1|{SEED_SITE[site]}|{year}|{role}"
    return int.from_bytes(hashlib.sha256(key.encode("ascii")).digest()[:8], "big")


def get_month(site, month, doi):
    CACHE.mkdir(exist_ok=True)
    dest = CACHE / f"{site}_{month}.tab.gz"
    if not dest.exists():
        for attempt in range(5):
            try:
                response = requests.get(f"https://doi.pangaea.de/{doi}?format=textfile", timeout=(15,45))
                if response.status_code in (429,503):
                    time.sleep(max(int(response.headers.get("Retry-After","10")),10*(attempt+1)))
                response.raise_for_status()
                content = response.content
                if b"Date/Time\t" not in content[:65000]:
                    raise ValueError(f"{month} {doi}: missing data table")
                with tempfile.NamedTemporaryFile(dir=CACHE,delete=False) as tmp:
                    tmp.write(gzip.compress(content,compresslevel=1,mtime=0))
                os.replace(tmp.name,dest)
                break
            except requests.RequestException:
                if attempt==4:
                    raise
                time.sleep(3*(attempt+1))
    return gzip.decompress(dest.read_bytes())


def solar_cosine(grid, latitude, longitude):
    mid = grid - pd.Timedelta(seconds=30)
    hour = mid.hour + mid.minute/60 + mid.second/3600
    angle = 2*np.pi/365*(mid.dayofyear-1+(hour-12)/24)
    eq = 229.18*(.000075 + .001868*np.cos(angle) - .032077*np.sin(angle)
                 - .014615*np.cos(2*angle) - .040849*np.sin(2*angle))
    dec = (.006918 - .399912*np.cos(angle) + .070257*np.sin(angle)
           - .006758*np.cos(2*angle) + .000907*np.sin(2*angle)
           - .002697*np.cos(3*angle) + .00148*np.sin(3*angle))
    ha = np.deg2rad((hour*60+eq+4*longitude)/4-180)
    lat = np.deg2rad(latitude)
    return np.asarray(np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha))


class MissingChannel(ValueError):
    pass


def frame(site, year, months, blind):
    blocks, raw_hashes = [], {}
    for month,doi in sorted(months.items()):
        raw = get_month(site,month,doi)
        raw_hashes[month] = hashlib.sha256(raw).hexdigest()
        head,table = raw.decode("utf-8-sig").split("*/",1)
        event = re.search(r"Event\(s\):\s*(\w+).*?LATITUDE: ([\d.-]+) \* LONGITUDE: ([\d.-]+)",head)
        if not event or event[1]!=SEED_SITE[site] or doi.lower() not in head.lower():
            raise ValueError(f"{site} {month}: inconsistent site/DOI metadata")
        for param in ["SWD","DIR","DIF"]:
            if f"({param})" not in head:
                raise MissingChannel(f"{month}: {param} not archived")
        df = pd.read_csv(io.StringIO(table.lstrip()),sep="\t",usecols=["Date/Time",*COLS],
                         dtype=str).rename(columns=COLS)
        df.index = pd.to_datetime(df.pop("Date/Time"),utc=True)
        if not df.index.is_unique or not (df.index.strftime("%Y-%m")==month).all():
            raise ValueError(f"{site} {month}: invalid clock")
        df = df.loc[df.index.minute%15==0].apply(pd.to_numeric,errors="coerce")
        df = df.mask(df.isin([-999.,-9999.]))
        cosine=solar_cosine(df.index,float(event[2]),float(event[3]))
        if blind:
            ok=df.diffuse.notna() & ((cosine<=0)|df.direct.notna())
            df["primary"]=np.where(ok,1.,np.nan)
            df["global"]=np.where(df["global"].notna(),1.,np.nan)
        else:
            df["primary"]=df.diffuse+np.where(cosine>0,cosine*df.direct,0.)
        blocks.append(df[["primary","global"]])
    grid=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="15min",inclusive="left",tz="UTC")
    return pd.concat(blocks).reindex(grid),raw_hashes


def rosters(df):
    idx,long,short,ref=original.masks(df)
    ss=original.disjoint(np.flatnonzero(short))
    used=np.zeros(len(df),dtype=bool)
    used[idx[ss]]=True
    ll=original.disjoint(np.flatnonzero(long & ~used[idx].any(axis=1)))
    assert len(np.unique(idx[np.r_[ll,ss]]))==4*(len(ll)+len(ss))
    return idx,ll,ss,dict(scheduled=len(idx),raw_long=int(long.sum()),raw_short=int(short.sum()),
        N=len(ll),M=len(ss),reviewable_last=int(ref[ss,3].sum()),
        reviewable_pairs=int((ref[ss,0]&ref[ss,3]).sum()))


def witness(v):
    observed=v[np.isfinite(v).all(axis=1)]
    return bool(winds(observed[np.square(observed).sum(axis=1)>D**2], B))


def months_of(station,year):
    return {m:d for m,d in station["months"].items() if m.startswith(str(year))}


def screen():
    pilots,rows,inputs={},{},{}
    for site,station in read("catalog.json").items():
        for year in [2017,2021,2018,2019,2022,2023]:
            is_pilot=year in YEARS.values()
            key=f"{site}-{year}"
            months=months_of(station,year)
            row=dict(months=len(months))
            (pilots if is_pilot else rows)[key]=row
            if len(months)!=12:
                row["reason"]="incomplete monthly series"
                continue
            try:
                df,inputs[key]=frame(site,year,months,blind=not is_pilot)
            except MissingChannel as exc:
                row["reason"]=str(exc)
                continue
            idx,ll,ss,counts=rosters(df)
            row.update(counts)
            if is_pilot:
                if len(ll)>=N:
                    pts=(df.primary.to_numpy()[idx[ll][:,[3,0]]]-500)/500
                    rng=np.random.default_rng(seed(site,year,"pilot"))
                    k=sum(witness(pts[rng.choice(len(ll),N,replace=False)]) for _ in range(500))
                    ci=binomtest(k,500).proportion_ci(method="exact")
                    row.update(passes=k,draws=500,rate=k/500,mc95=[float(ci.low),float(ci.high)])
                continue
            row["pilot"]=f"{site}-{YEARS[year]}"
            if len(ll)<N or len(ss)<M:
                row["reason"]="insufficient disjoint roster"
                continue
            row["rules"]={label:null_calibration(len(ll),len(ss),N,k,TAU,ALPHA)
                          for label,k in [("long",0),("pair",M)]}
            if row["reviewable_last"]==0:
                row["reason"]="no independent missing endpoint"
            elif row["rules"]["pair"]["c"]<1:
                row["reason"]="zero cannot confirm without randomisation"
            elif pilots[row["pilot"]].get("passes",0)==0:
                row["reason"]="no pilot winding pass"
            else:
                row["reason"]="eligible"
            print(key,row["reason"],flush=True)
    save_new("screen.json",dict(pilots=pilots,candidates=rows,inputs=inputs))


def freeze():
    audit=read("screen.json")
    cfg=json.loads(CONFIG.read_text(encoding="utf-8"))
    assert (N,M,D,B,TAU,ALPHA,500,500,2)==tuple(cfg[k] for k in
        ["n","m","d","b","tau","alpha","center_wm2","scale_wm2","step_hours"])
    entries={}
    for key,row in audit["candidates"].items():
        if row["reason"]=="eligible":
            site,year=key.split("-")
            entries[key]=dict(draw=seed(site,year,"draw"),reference=seed(site,year,"reference"),
                              calibration=row["rules"])
    save_new("frozen.json",dict(utc=datetime.now(timezone.utc).isoformat(),files=hashes(),entries=entries,
        transferred_parameters={k:cfg[k] for k in ["n","m","d","b","tau","alpha","center_wm2","scale_wm2","step_hours","score"]}))


def validate():
    locked=read("frozen.json")
    if hashes()!=locked["files"]:
        raise ValueError("Frozen analysis files have changed")
    screening=read("screen.json")
    results,ledgers={},[]
    for key,entry in locked["entries"].items():
        site,year=key.split("-")
        months=months_of(read("catalog.json")[site],year)
        df,raw_hashes=frame(site,int(year),months,blind=False)
        if raw_hashes!=screening["inputs"][key]:
            raise ValueError(f"Monthly data changed for {key}")
        idx,ll,ss,counts=rosters(df)
        assert all(v==screening["candidates"][key][k] for k,v in counts.items())
        rng=np.random.default_rng(entry["draw"])
        ls=rng.choice(ll,N,replace=False)
        st=rng.choice(ss,M,replace=False)
        coin=float(rng.random())
        ep=idx[:,[3,0]]
        primary=(df.primary.to_numpy()-500)/500
        ref=(df["global"].to_numpy()-500)/500
        primary_pairs=primary[ep]
        ref_pairs=ref[ep]
        valid=np.flatnonzero(np.isfinite(ref_pairs).all(axis=1))
        ref_rng=np.random.default_rng(entry["reference"])
        ref_selection=ref_rng.choice(valid,min(512,len(valid)),replace=False)
        ref_w=witness(ref_pairs[ref_selection])
        annual=endpoint_bounds(ref_pairs,D)
        label=("negative" if annual["lower"]>=TAU else
               "positive" if annual["upper"]<TAU and ref_w else "unresolved")
        w=witness(primary_pairs[ls])
        scores=pairing(primary[idx[ss,:3]],D,2)
        selected=np.isin(ss,st)
        H=int((np.square(primary_pairs[ls]).sum(axis=1)<=D**2).sum())
        CS=int(scores[selected].sum())
        rule=entry["calibration"]
        long_pass=w and H<rule["long"]["c"]
        pair_pass=w and 3*H+CS<rule["pair"]["c"]
        both_ref=np.isfinite(ref_pairs[ss]).all(axis=1)
        distances=np.nansum(ref_pairs[ss]**2,axis=1)
        ledger=pd.DataFrame(dict(site_year=key,start_utc=df.index[ss],end_utc=df.index[ep[ss,0]],
            sampled=selected,score=scores,ref_first_wm2=df["global"].to_numpy()[ep[ss,1]],
            ref_last_wm2=df["global"].to_numpy()[ep[ss,0]],reference_call=np.where(
                distances>D**2,"out",np.where(both_ref,"entry","unresolved"))))
        ledgers.append(ledger)
        checks=dict(winding_same_reference_draw=witness(ref_pairs[ls]),
                    roster_long_entry=float((np.square(primary_pairs[ll]).sum(axis=1)<=D**2).mean()),
                    roster_short_mean=float(scores.mean()))
        checks["both_floors_met"]=min(checks["roster_long_entry"],checks["roster_short_mean"])>=TAU
        flip=bool(pair_pass and not long_pass)
        def randomised(stat,label):
            r=rule[label]
            return bool(w and (stat<r["c"] or (stat==r["c"] and coin<r["gamma"])))
        results[key]=dict(annual=annual,reference_witness=ref_w,reference_label=label,H=H,
            short_sum=CS,paired_stat=3*H+CS,primary_witness=w,long_confirm=bool(long_pass),
            paired_confirm=bool(pair_pass),nonrandom_flip=flip,
            classification=({"positive":"correct flip","negative":"incorrect flip","unresolved":"unadjudicated flip"}[label]
                            if flip else "no flip"),audit=checks,
            natural_reference=endpoint_bounds(ref_pairs[ss],D),sampled_reference=endpoint_bounds(ref_pairs[st],D),
            sample_long_starts=df.index[ls].astype(str).tolist(),sample_short_starts=df.index[st].astype(str).tolist(),
            long_randomised=randomised(H,"long"),pair_randomised=randomised(3*H+CS,"pair"),coin=coin)
    if ledgers:
        pd.concat(ledgers,ignore_index=True).to_csv(OUT/"natural_endpoints.csv",index=False,float_format="%.9g")
    save_new("validation.json",dict(freeze_sha256=digest(OUT/"frozen.json"),results=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["screen","freeze","validate"])
    stage=parser.parse_args().stage
    {"screen":screen,"freeze":freeze,"validate":validate}[stage]()
