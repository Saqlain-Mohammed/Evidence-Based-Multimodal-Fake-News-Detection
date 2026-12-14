"""Optional full-text discovery over publisher URL slugs. Never stores verdicts."""
from contextlib import closing
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

INDEX = Path(__file__).resolve().parents[1]/'data/public/news/publishers.sqlite3'
HOSTS = {'fullfact.org': 'Full Fact', 'factly.in': 'Factly'}


def search(query, path=INDEX):
    terms = set(re.findall(r'[a-z0-9]{2,}', query.casefold()))
    if len(terms) < 2:
        return []
    expression = ' OR '.join('"' + word + '"' for word in sorted(terms)[:32])
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        hits = db.execute('SELECT title,url FROM articles WHERE articles MATCH ? ORDER BY rank LIMIT 12',
                          (expression,)).fetchall()
    results = []
    for title, url in hits:
        host = urlsplit(url).hostname
        if host not in HOSTS or len(terms.intersection(title.split())) < 2:
            continue
        results.append(dict(title=title, url=url, source=HOSTS[host], kind='Publisher URL lead'))
    return results[:4]
