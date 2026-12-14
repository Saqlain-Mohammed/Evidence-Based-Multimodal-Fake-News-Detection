"""Noncommercial local index of original, dated publisher statements."""
from contextlib import closing
import html
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit
import unicodedata

SNAPSHOT = '2026_12_14'
ARCHIVE = Path(__file__).resolve().parents[1]/'data/public/news'/('claimreview-'+SNAPSHOT+'.sqlite3')
SOURCE = f'https://github.com/MartinoMensio/claimreview-data/releases/download/{SNAPSHOT}/{SNAPSHOT}.zip'
HOSTS = {'snopes.com','politifact.com','factcheck.org','fullfact.org','factly.in','factcheck.afp.com',
         'reuters.com','apnews.com','usatoday.com','boomlive.in','aap.com.au','misbar.com',
         'thequint.com','checkyourfact.com','healthfeedback.org','science.feedback.org'}


def key(value):
    value = unicodedata.normalize('NFC', html.unescape(value))
    value = value.translate(str.maketrans({'“':'"', '”':'"', '’':"'", '‘':"'"}))
    return ' '.join(value.casefold().split()).removesuffix('.')


def enabled():
    return not os.getenv('VERCEL') and os.getenv('CLAIMVEN_REVIEW_ARCHIVE', '1') == '1' and ARCHIVE.is_file()


def search(text, path=ARCHIVE, *, exact_only=False):
    normal = key(text)
    terms = set(re.findall(r'\w{3,}', normal))
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        rows = db.execute('SELECT claim,url,rating,published FROM source WHERE normal=? LIMIT 20',
                          (normal,)).fetchall()
        if not exact_only and not rows and len(terms) >= 2:
            query = ' OR '.join('"'+w+'"' for w in sorted(terms, key=lambda w:(-len(w), w))[:12])
            rows = db.execute('SELECT source.claim,url,rating,published FROM lookup JOIN source '
                              'ON source.rowid=lookup.rowid WHERE lookup MATCH ? ORDER BY rank LIMIT 6',
                              (query,)).fetchall()
    if len(rows) == 20:
        return []
    results = []
    for claim, url, rating, published in rows:
        # Do not pick an arbitrary rating if the snapshot contains corrections.
        if len({r[2] for r in rows if r[1] == url and key(r[0]) == key(claim)}) != 1:
            continue
        if key(claim) != normal and len(terms.intersection(key(claim).split())) < max(2,len(terms)*.35):
            continue
        results.append(dict(title=claim, url=url, source=urlsplit(url).hostname, kind='Archived ClaimReview',
                            reviewed_claim=claim, published=published,
                            archived_review=dict(label=rating, date=published) if key(claim) == normal else None,
                            attribution='MisinfoMe · Martino Mensio · CC BY-NC-SA 4.0 · 14 Dec 2026'))
    return results[:5]
