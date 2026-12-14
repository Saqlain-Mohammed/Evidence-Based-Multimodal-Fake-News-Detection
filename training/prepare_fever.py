"""Index Wikipedia source leads from the FEVER training split without verdict labels."""
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import tempfile
from urllib.parse import quote

import requests

DATA = Path(__file__).resolve().parents[1]/'data/public/fever'
HASH = 'eba7e8f87076753f8494718b9a857827af7bf73e76c9e4b75420207d26e588b6'


def leads(data):
    for line in data.splitlines():
        row = json.loads(line)
        titles = {item[2] for group in row['evidence'] for item in group if item[2]}
        for title in sorted(titles):
            title = title.replace('-LRB-','(').replace('-RRB-',')').replace('-COLON-',':')
            yield row['claim'],'https://en.wikipedia.org/wiki/'+quote(title,safe='()_'),''


def main():
    DATA.mkdir(exist_ok=True,parents=True)
    path = DATA/'train.jsonl'
    if not path.exists():
        r = requests.get('https://fever.ai/download/fever/train.jsonl',timeout=90)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest()!=HASH:
            raise ValueError('Unexpected FEVER download')
        path.write_bytes(r.content)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HASH:
        raise ValueError('Unexpected FEVER revision')
    with tempfile.TemporaryDirectory(dir=DATA) as temp:
        target = Path(temp)/'fever.db'
        with closing(sqlite3.connect(target)) as db,db:
            db.execute('CREATE VIRTUAL TABLE reviews USING fts5(claim,url UNINDEXED,claim_date UNINDEXED)')
            db.executemany('INSERT INTO reviews VALUES (?,?,?)',leads(raw))
            print(db.execute('SELECT count(*),count(distinct url) FROM reviews').fetchone())
        target.replace(DATA/'leads.sqlite3')


if __name__=='__main__':
    main()
