"""Read-only historical review discovery for a locally built AVeriTeC research index."""
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

INDEX = Path(__file__).resolve().parents[1]/"data/public/averitec/reviews.sqlite3"


def search(claim):
    terms = list(dict.fromkeys(re.findall(r"\w+",claim.casefold())))[:32]
    if not terms or not INDEX.is_file():
        return []
    from contextlib import closing
    query = " OR ".join('"'+term+'"' for term in terms)
    with closing(sqlite3.connect(INDEX.as_uri()+"?mode=ro",uri=True)) as db:
        rows=db.execute("SELECT claim,url,claim_date FROM reviews WHERE reviews MATCH ? ORDER BY rank LIMIT 3",(query,)).fetchall()
    return [dict(title=reviewed, passage=reviewed, url=url, source=urlsplit(url).hostname,
                 claim_date=date, published="", kind="Historical fact-check") for reviewed,url,date in rows]


def enabled():
    return os.getenv("CLAIMVEN_RESEARCH_INDEX") == "1" and INDEX.is_file()
