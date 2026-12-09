"""Acquire pinned research data and atomically construct a local full-text index."""
from contextlib import closing
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from urllib.parse import urlparse

import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/public/averitec"
REV = "9cb0950aa1efe1d7dcba909e0e1d075b0c42f392"
DIGEST = {"train":"41d08f99b3d3afbdbb81a655ccee23a4cddd3b4af4480100391e305300ee784f",
          "dev":"18e9397649d12f0a9b2e21b553c7b32e10b5cf58aff54c2a11e1ad6243af403d"}


def records(split):
    path = DATA/(split+".parquet")
    DATA.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        url=f"https://huggingface.co/datasets/pminervini/averitec/resolve/{REV}/data/{split}-00000-of-00001.parquet"
        reply=requests.get(url,timeout=60)
        reply.raise_for_status()
        if hashlib.sha256(reply.content).hexdigest()!=DIGEST[split]:
            raise ValueError("Unexpected download")
        path.write_bytes(reply.content)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST[split]:
        raise ValueError("Unexpected AVeriTeC version")
    return pq.read_table(path).to_pylist()


def original_url(value):
    return re.sub(r"^https?://web\.archive\.org/web/\d+(?:id_)?/(?=https?://)","",value or "")


def main():
    entries=set()
    for row in records("train"):
        url=original_url(row["fact_checking_article"])
        if urlparse(url).scheme in ("https","http") and urlparse(url).hostname and row["claim"]:
            entries.add((row["claim"],url,row["claim_date"] or ""))
    with tempfile.NamedTemporaryFile(dir=DATA,delete=False) as temp:
        path=Path(temp.name)
    try:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE VIRTUAL TABLE reviews USING fts5(claim, url UNINDEXED, claim_date UNINDEXED)")
            db.executemany("INSERT INTO reviews VALUES(?,?,?)",sorted(entries))
        os.replace(path,DATA/"reviews.sqlite3")
    finally:
        path.unlink(missing_ok=True)


if __name__=="__main__":
    main()
