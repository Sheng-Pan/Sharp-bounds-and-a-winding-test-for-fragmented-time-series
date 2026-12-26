"""Screen a complete BSRN calendar year. Outcome values are not used by the screen."""
import hashlib
import io
import json
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/bondville_retention"
CACHE = Path(tempfile.gettempdir()) / "takens_bsrn_bon_2025"
PLAN = json.loads((OUT / "screen.json").read_text(encoding="utf-8"))
STRIDE = PLAN["stride_minutes"] // PLAN["utc_grid_minutes"]


def read_month(item):
    month, doi = item
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (month + ".tab")
    if not path.exists():
        with requests.Session() as session:
            session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1)))
            response = session.get(f"https://doi.pangaea.de/{doi}?format=textfile", timeout=(12, 45))
            response.raise_for_status()
            if "*/\nDate/Time\t" not in response.text.replace("\r\n", "\n"):
                raise ValueError(f"Unexpected table for {month}")
            path.write_bytes(response.content)
    data = path.read_bytes()
    header, table = data.decode("utf-8-sig").split("*/", 1)
    if doi.lower() not in header.lower():
        raise ValueError(f"DOI mismatch for {month}")
    fields = ["Date/Time", "SWD [W/m**2]", "DIR [W/m**2]", "DIF [W/m**2]"]
    df = pd.read_csv(io.StringIO(table.lstrip()), sep="\t", usecols=fields, dtype=str)
    # Only published numeric measurements count as observations; never interpolate.
    df.index = pd.to_datetime(df.pop("Date/Time"), utc=True)
    if not df.index.is_unique or not all(df.index.strftime("%Y-%m") == month):
        raise ValueError(f"Time axis mismatch for {month}")
    df = df[df.index.minute % PLAN["utc_grid_minutes"] == 0]
    df = df.apply(pd.to_numeric, errors="coerce").rename(columns=dict(zip(fields[1:], ["global", "direct", "diffuse"])))
    return df, hashlib.sha256(data).hexdigest()


def frame():
    with ThreadPoolExecutor(max_workers=4) as pool:
        items = list(pool.map(read_month, PLAN["months"].items()))
    grid = pd.date_range("2025-01-01", "2026-01-01", freq="15min", inclusive="left", tz="UTC")
    df = pd.concat([item[0] for item in items]).reindex(grid)
    # NOAA fractional-year approximation, at the middle of the one-minute interval.
    mid = grid - pd.Timedelta(seconds=30)
    hour = mid.hour + mid.minute / 60 + mid.second / 3600
    angle = 2 * np.pi / 365 * (mid.dayofyear - 1 + (hour - 12) / 24)
    eq = 229.18 * (.000075 + .001868*np.cos(angle) - .032077*np.sin(angle)
        - .014615*np.cos(2*angle) - .040849*np.sin(2*angle))
    dec = (.006918 - .399912*np.cos(angle) + .070257*np.sin(angle)
        - .006758*np.cos(2*angle) + .000907*np.sin(2*angle)
        - .002697*np.cos(3*angle) + .00148*np.sin(3*angle))
    ha = np.deg2rad((hour*60 + eq + 4*PLAN["longitude"])/4 - 180)
    lat = np.deg2rad(PLAN["latitude"])
    cosine = np.asarray(np.sin(lat)*np.sin(dec) + np.cos(lat)*np.cos(dec)*np.cos(ha))
    df["primary"] = df["diffuse"] + np.where(cosine > 0, cosine*df["direct"], 0.)
    return df, dict(zip(PLAN["months"], [item[1] for item in items]))


def masks(df):
    idx = np.arange(len(df) - 3*STRIDE)[:, None] + STRIDE*np.arange(4)
    available = df.primary.notna().to_numpy()[idx]
    ref = df["global"].notna().to_numpy()[idx]
    long = available.all(axis=1)
    short = available[:, :3].all(axis=1) & ~available[:, 3]
    return idx, long, short, ref


def disjoint(starts):
    # Separate residue classes never share a reading. Earliest finish is optimal within each.
    selected = []
    for residue in range(STRIDE):
        last = -4*STRIDE
        for t in starts[starts % STRIDE == residue]:
            if t > last + 3*STRIDE:
                selected.append(t)
                last = t
    return np.array(sorted(selected), dtype=int)


def screen():
    df, hashes = frame()
    idx, long, short, ref = masks(df)
    endpoint_ref = ref[:, 0] & ref[:, 3]
    auditable = np.flatnonzero(short & endpoint_ref)
    ss = disjoint(np.flatnonzero(short))
    reserved = np.zeros(len(df), dtype=bool)
    reserved[idx[ss]] = True
    ll = disjoint(np.flatnonzero(long & ~reserved[idx].any(axis=1)))
    def days(starts):
        return len(df.index[starts].normalize().unique())
    tau, alpha = PLAN["tau"], PLAN["alpha"]
    n_alone = math.ceil(math.log(alpha)/math.log1p(-tau))
    m_needed = max(0, math.ceil((math.log(alpha)-120*math.log1p(-tau))/math.log1p(-tau/2)))
    return dict(hashes=hashes, scheduled=len(idx), long=int(long.sum()), natural_short=int(short.sum()),
        short_both_reference=len(auditable), short_missing_reference=int(short.sum())-len(auditable),
        short_days=days(auditable), short_endpoint_days=days(auditable + 3*STRIDE),
        consecutive_runs_of_reviewable_end_times_on_grid=int(np.count_nonzero(np.diff(np.r_[-2, auditable+3*STRIDE])>1)),
        disjoint_short=len(ss), disjoint_short_reviewable=int(endpoint_ref[ss].sum()), disjoint_long_after_short=len(ll), disjoint_long_days=days(ll),
        reference_complete_endpoint_pairs=int(endpoint_ref.sum()), n_long_only_at_zero=n_alone,
        m_needed_at_n120=m_needed, zero_mass_at_120_80=(1-tau)**120*(1-tau/2)**80, long_only_zero_mass_at_120=(1-tau)**120)


if __name__ == "__main__":
    result = screen()
    print(json.dumps(result, indent=2))
