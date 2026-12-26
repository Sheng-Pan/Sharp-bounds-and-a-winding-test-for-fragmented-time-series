"""Check public acquisition metadata for an anonymous subject/sample crosswalk."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


RECORDS = [11224072,11238009,11237174,11238630,11238481,11244698,11248030,11254480,11264343]


def fetch(url, binary=False):
    with requests.Session() as s:
        s.mount("https://", HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.5,
                status_forcelist=(429,500,502,503,504))))
        r=s.get(url,timeout=12)
        r.raise_for_status()
        return r.content if binary else r.json()


def listing(record):
    obj=fetch(f"https://zenodo.org/api/records/{record}")
    return record, obj["files"]


def inspect(item):
    rec, f=item
    raw=fetch(f["links"]["self"],True)
    assert f["checksum"]=="md5:"+hashlib.md5(raw).hexdigest()
    lines=raw.decode("latin1").splitlines()
    matches=[s.split(":",1)[0][:100] for s in lines if re.search(
        r"\b(?:donor|specimen|volunteer|patient|ejaculate|subject.code|sample.id)\b",s,re.I)]
    return dict(record=rec,file=f["key"],md5=f["checksum"],possible_linkage_fields=matches,
                nonempty_comments=sum(bool(re.match(r"^Comment:\s*\S",s,re.I)) for s in lines))


if __name__=="__main__":
    with ThreadPoolExecutor(4) as pool:
        items=dict(pool.map(listing,RECORDS))
        notes=list(pool.map(inspect,[(rec,f) for rec,files in items.items() for f in files
                                    if f["key"].lower().endswith(".txt")]))
    out=dict(records={str(k):[f["key"] for f in v] for k,v in items.items()},notes=notes)
    Path(__file__).with_name("metadata.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(len(items),len(notes),sum(bool(n["possible_linkage_fields"]) for n in notes),
          sum(n["nonempty_comments"] for n in notes))
