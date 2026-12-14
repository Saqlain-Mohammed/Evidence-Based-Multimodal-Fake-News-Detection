"""Historical publisher lookup test. Measures citation retrieval, never accuracy."""
from pathlib import Path
import json
import sys
import sqlite3
from urllib.parse import urlsplit
from contextlib import closing
from evaluation.news_external import cases, public_cases, inputs
from evaluation.news_trial import analyze, metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
import claim_archive as archive


def url_key(url):
    p = urlsplit(url)
    return p.hostname.removeprefix('www.'), p.path.rstrip('/')


def run():
    with closing(sqlite3.connect(archive.ARCHIVE.as_uri()+'?mode=ro',uri=True)) as db:
        n = db.execute('SELECT COUNT(*) FROM source').fetchone()[0]
    rows = json.loads(next(inputs(1)).read_bytes())
    matches, links = 0, 0
    for row in rows:
        hits = archive.search(row['claim'], exact_only=True)
        gold = {url_key(u) for u in row.get('snopes_url') or [] if u and urlsplit(u).hostname}
        matches += bool(hits)
        links += bool(gold & {url_key(h['url']) for h in hits})
    sample = list(cases()) + list(public_cases())
    results = [analyze(c, 8163, False) for c in sample]
    print(n, matches, links, metrics(results))
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(
        index_rows=n, scope='Exact wording in a publisher archive. Historical overlap expected.',
        mocheg_rows=len(rows), matched=matches, same_publisher_url=links,
        offline_api=metrics(results), results=results), indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    run()
