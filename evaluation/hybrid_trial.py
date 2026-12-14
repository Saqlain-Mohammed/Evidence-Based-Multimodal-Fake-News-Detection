"""Check known-source recall and unrelated-query abstention. No truth labels."""
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from hybrid_index import search, INDEX
from training.prepare_review_index import records,original_url


def main():
    with sqlite3.connect(INDEX.as_uri()+'?mode=ro',uri=True) as db:
        urls = {url for url, in db.execute('SELECT url FROM passages')}
        checks = db.execute('SELECT body,url FROM passages WHERE length(body) BETWEEN 90 AND 220 ORDER BY rowid LIMIT 8').fetchall()
    known = sum(url in {r['url'] for r in search(text)} for text,url in checks)
    cases = []
    for row in records('dev'):
        gold = {original_url(a['source_url']) for q in row['questions'] or [] for a in q['answers'] or []}
        if gold & urls:
            cases.append((row['claim'],gold))
    hits = 0
    returned = 0
    for claim,gold in cases[:32]:
        results = search(claim)
        hits += int(bool(gold & {r['url'] for r in results}))
        returned += bool(results)
    result = dict(index='AVeriTeC train annotations only',unique_urls=len(urls),
        exact_passage_checks=len(checks),exact_passage_hits=known,
        development_claims_with_indexed_source=len(cases),examined=min(32,len(cases)),
        returned_any=returned,matched_annotated_url=hits,
        scope='Offline retrieval diagnostic. Exact passage queries reuse indexed documents. URL overlap does not establish a verdict.')
    print(result)
    (ROOT/'evaluation/hybrid_trial.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
