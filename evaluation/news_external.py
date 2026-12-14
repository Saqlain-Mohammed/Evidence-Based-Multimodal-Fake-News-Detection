"""Reproducible live news evaluation. Send only the public claim to the detector."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

from evaluation.news_data import inputs
from evaluation.news_trial import analyze, metrics, public_cases
from training.prepare_review_index import records, original_url

BASE = Path(__file__).parent
EXPECTED = {'supported':'Genuine', 'refuted':'Fake', 'NEI':'Insufficient evidence'}


def key(s):
    return ' '.join(re.findall(r'\w+', s.casefold()))


def cases(limit=16):
    path, = inputs(1)
    rows = json.loads(path.read_bytes())
    indexed = records('train') + records('dev')
    seen = {key(x['claim']) for x in indexed}
    urls = {original_url(x['fact_checking_article']).rstrip('/') for x in indexed}
    ids = set()
    counts = dict.fromkeys(EXPECTED, 0)
    for row in sorted(rows, key=lambda r: sha256(str(r['claim_id']).encode()).digest()):
        ident, text, label = str(row['claim_id']), row['claim'], row['label']
        links = {s.rstrip('/') for s in row.get('snopes_url') or [] if s}
        if (counts[label] >= limit or ident in ids or key(text) in seen or links & urls
                or not text.strip() or len(text) > 1000):
            continue
        counts[label] += 1
        ids.add(ident)
        seen.add(key(text))
        urls.update(links)
        yield 'mo-'+ident, EXPECTED[label], text, None
    assert min(counts.values()) == limit


def run(port=8163):
    external = list(cases())
    earlier = list(public_cases())
    manifest = BASE/'news_external_cases.json'
    frozen = {i:sha256(s.encode()).hexdigest() for i, _, s, _ in external + earlier}
    if manifest.exists() and json.loads(manifest.read_bytes()) != frozen:
        raise ValueError('Benchmark membership changed')
    manifest.write_text(json.dumps(frozen, indent=2)+'\n', encoding='utf8')
    report = dict(utc=datetime.now(timezone.utc).isoformat(), results=[])
    with ThreadPoolExecutor(max_workers=2) as pool:
        report['results'] = list(pool.map(lambda c: analyze(c, port, True), external + earlier))
    mo, dev = report['results'][:len(external)], report['results'][len(external):]
    nei = [r for r in mo if r['expected'] == EXPECTED['NEI']]
    report.update(mocheg_binary=metrics([r for r in mo if r not in nei]), averitec=metrics(dev),
                  mocheg_nei=dict(n=len(nei), abstained=sum(r.get('verdict') == EXPECTED['NEI'] for r in nei),
                                   errors=sum('error' in r for r in nei),
                                   with_citations=sum(bool(r.get('citations')) for r in nei)))
    (BASE/'news_external_latest.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    print({k:v for k,v in report.items() if k != 'results'})


if __name__ == '__main__':
    run()
