"""Build a local noncommercial search index from original publisher ClaimReviews.

Source: Martino Mensio, MisinfoMe claimreview-data, CC BY-NC-SA 4.0.
The derived database is for noncommercial research, under the same license.
No benchmark files, inferred labels or mapped publisher ratings are imported.
"""
from contextlib import closing
from datetime import date
import hashlib
import json
from pathlib import Path
import os
import sqlite3
import sys
import tempfile
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
from claim_archive import ARCHIVE, HOSTS, SOURCE, SNAPSHOT, key

SHA256 = '30a8d32bd6b26d693f4ced384b98b37024388d3437a9684732d32b76e13836aa'


def stream_rows(source):
    # The pinned pretty-printed export has one two-space-indented object per entry.
    parts = []
    for line in source:
        if line == b'  {\n':
            parts = [line]
        elif line.rstrip() in (b'  },', b'  }'):
            yield json.loads(b''.join(parts) + b'}')
            parts = []
        elif parts:
            parts.append(line)
    if parts:
        raise ValueError('Incomplete archive')


def entry(row):
    url, claim = row.get('url'), row.get('claimReviewed')
    if (row.get('@type') != 'ClaimReview' or not isinstance(url, str)
            or not isinstance(claim, str) or not 12 <= len(claim) <= 1000):
        return
    try:
        p = urlsplit(url)
        if p.scheme != 'https' or p.netloc.removeprefix('www.') not in HOSTS or not p.path.strip('/'):
            return
        stamp = date.fromisoformat(str(row.get('datePublished'))[:10])
        if stamp > date.fromisoformat(SNAPSHOT.replace('_','-')):
            return
    except ValueError:
        return
    raw = row.get('reviewRating')
    rating = raw.get('alternateName') if isinstance(raw, dict) else None
    if not isinstance(rating, str) or not 1 <= len(rating) <= 100:
        return
    return (key(claim), claim, url, rating.strip(), stamp.isoformat())


def build():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    archive = ARCHIVE.parent / 'claimreview-20261214.zip'
    with tempfile.TemporaryDirectory(dir=ARCHIVE.parent) as tmp:
        if not archive.exists():
            path = Path(tmp)/'download.zip'
            with requests.get(SOURCE, stream=True, timeout=(6,45)) as response, path.open('wb') as f:
                response.raise_for_status()
                for block in response.iter_content(524288):
                    f.write(block)
            path.replace(archive)
        with archive.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != SHA256:
                raise ValueError('Wrong ClaimReview archive checksum')
        out = Path(tmp)/'build.db'
        with closing(sqlite3.connect(out)) as db, db, ZipFile(archive) as z:
            db.execute('CREATE TABLE source(normal,claim,url,rating,published, UNIQUE(normal,url,rating))')
            with z.open(SNAPSHOT+'/claim_reviews_raw.json') as stream:
                db.executemany('INSERT OR IGNORE INTO source VALUES(?,?,?,?,?)',
                               (result for row in stream_rows(stream) if (result := entry(row))))
            db.execute('CREATE INDEX exact ON source(normal)')
            db.execute('CREATE VIRTUAL TABLE lookup USING fts5(claim, content=source)')
            db.execute('INSERT INTO lookup(rowid,claim) SELECT rowid,claim FROM source')
            n = db.execute('SELECT COUNT(*) FROM source').fetchone()[0]
            if n < 1000:
                raise ValueError('Incomplete review index')
            print(n,'publisher records')
        os.replace(out, ARCHIVE)


if __name__ == '__main__':
    build()
