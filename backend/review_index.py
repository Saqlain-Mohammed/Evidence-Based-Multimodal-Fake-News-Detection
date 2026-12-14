"""Read-only historical review discovery for a locally built AVeriTeC research index."""
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

INDEX = Path(__file__).resolve().parents[1]/"data/public/averitec/reviews.sqlite3"


FEVER = INDEX.parent.parent/'fever/leads.sqlite3'


def search(claim, index=None):
    index = INDEX if index is None else index
    terms = list(dict.fromkeys(re.findall(r"\w+",claim.casefold())))[:32]
    if not terms or not index.is_file():
        return []
    from contextlib import closing
    query = " OR ".join('"'+term+'"' for term in terms)
    with closing(sqlite3.connect(index.as_uri()+"?mode=ro",uri=True)) as db:
        rows=db.execute("SELECT claim,url,claim_date FROM reviews WHERE reviews MATCH ? ORDER BY rank LIMIT 3",(query,)).fetchall()
    return [dict(title=reviewed, passage=reviewed, url=url, source=urlsplit(url).hostname,
                 claim_date=date, published="", kind="Historical fact-check") for reviewed,url,date in rows]


def fever(claim):
    from urllib.parse import unquote
    from evidence_models import rerank
    rows = search(claim, FEVER)
    scores = rerank(claim,[r['title'] for r in rows])
    if scores is None:
        return []
    # FEVER contains intentionally altered sentences. Discard the training text.
    return [dict(title=unquote(r['url'].split('/wiki/')[-1]).replace('_',' '),
                 url=r['url'],source='Wikipedia',kind='FEVER source lead',published='')
            for r,score in zip(rows,scores) if score>=0]


def enabled():
    return os.getenv("CLAIMVEN_RESEARCH_INDEX") == "1" and INDEX.is_file()
