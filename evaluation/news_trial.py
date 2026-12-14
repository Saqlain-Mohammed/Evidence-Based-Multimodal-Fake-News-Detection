"""Run against a local ClaimVen server. Only public dev claims use online retrieval."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import re
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import requests


def public_cases(limit=8):
    from training.prepare_review_index import records
    rows = records('dev')
    seen = set()
    for label, expected in [('Supported', 'Genuine'), ('Refuted', 'Fake')]:
        count = 0
        for i in sorted(range(len(rows)), key=lambda j: hashlib.sha256(rows[j]['claim'].encode()).digest()):
            claim = rows[i]['claim']
            key = ' '.join(claim.casefold().split())
            if rows[i]['label'] != label or key in seen:
                continue
            seen.add(key)
            yield f'dev-{i}', expected, claim, None
            count += 1
            if count == limit:
                break


def public_uploads(port):
    """Separate development examples, rendered as images or spoken with Windows TTS."""
    from evaluation.news_media_cases import speech
    import tempfile
    import cv2
    import numpy as np
    excluded = {name for name, *_ in public_cases()}
    counts = {'Genuine': 0, 'Fake': 0}
    with tempfile.TemporaryDirectory() as tmp:
        for name, label, text, _ in public_cases(100):
            if name in excluded or counts[label] == 4 or not text.isascii() or not 35 <= len(text) <= 135:
                continue
            if re.search(r'[.!?]\s', text):
                continue
            if counts[label] % 2:
                file = Path(tmp)/'audio.wav'
                speech(file, text)
            else:
                file = Path(tmp)/'image.png'
                frame = np.zeros((480, 1280, 3), np.uint8)
                size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0][0]
                scale = min(1.8, 1180/size)
                cv2.putText(frame, text, (40, 250), cv2.FONT_HERSHEY_SIMPLEX, scale,
                            (255, 255, 255), 2, cv2.LINE_AA)
                assert cv2.imwrite(str(file), frame)
            counts[label] += 1
            # Do not send the typed version or label to the server.
            row = analyze((name, label, '', file), port, True)
            row['input'] = file.stem
            words = lambda s: re.findall(r'\w+', s.casefold())
            row['exact_words'] = any(words(c['claim']) == words(text) for c in row.get('claims', []))
            row.pop('claims', None)
            yield row
    if min(counts.values()) != 4:
        raise RuntimeError('Missing public upload cases')


def analyze(case, port, live):
    name, expected, text, media = case
    data = dict(mode='news', save='false', text=text, live_evidence=str(live).lower())
    files = {'file': (media.name, media.read_bytes())} if media else None
    result = dict(case=name, expected=expected)
    start = perf_counter()
    try:
        response = requests.post(f'http://127.0.0.1:{port}/api/v2/analyze', data=data,
                                 files=files, timeout=(5, 240))
        response.raise_for_status()
        report = response.json()
        ev = report['evidence']
        speech = (report.get('news_inputs') or {}).get('speech', {})
        if speech.get('engine'):
            result['speech_engine'] = speech['engine']
        items = ev.get('items', [])
        claims = ev.get('claims', [])
        result.update(verdict=report['verdict'], citations=ev.get('cited_count', 0),
                      archive_hits=sum(row.get('kind') == 'Publisher URL lead' for row in items),
                      references=[dict(url=items[link['index']]['url'], relation=link['relation'])
                                  for claim in claims for link in claim.get('citations', [])],
                      pages=sum(row.get('link_status') == 'retrieved' for row in items),
                      leads=len(items), retrieval=ev.get('retrieval_status'),
                      providers={p['provider']: p['status'] for p in ev.get('providers', [])},
                      claims=[{k: c.get(k) for k in ('claim', 'origins', 'verdict')} for c in claims]
                             if media else len(claims))
    except (requests.RequestException, ValueError, KeyError) as exc:
        result['error'] = str(exc)[:150]
    result['seconds'] = round(perf_counter() - start, 3)
    print(name, result.get('verdict', result.get('error')), result['seconds'], flush=True)
    return result


def metrics(results):
    times = sorted(r['seconds'] for r in results)
    n = len(results)
    decided = [r for r in results if r.get('verdict', '').split(' · ')[-1] in ('Genuine', 'Fake')]
    correct = sum(r['verdict'].split(' · ')[-1] == r['expected'] for r in decided)
    return dict(n=n, correct=correct, errors=sum('error' in r for r in results), decided=len(decided),
                correct_over_all=correct/n, coverage=len(decided)/n,
                accuracy_decided=correct/len(decided) if decided else None,
                with_citations=sum(bool(r.get('citations')) for r in results),
                median_seconds=round(median(times), 3), p95_seconds=times[ceil(.95*n)-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('suite', choices=['public', 'media', 'uploads'])
    parser.add_argument('--port', type=int, default=8163)
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    if args.suite == 'public':
        scope = 'AVeriTeC development, 8 unique claims per binary label. Online sources can change.'
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda case: analyze(case, args.port, True), public_cases()))
    elif args.suite == 'uploads':
        scope = 'Additional short AVeriTeC claims rendered as images or synthetic speech. Online lookup.'
        results = list(public_uploads(args.port))
    else:
        from evaluation.news_media_cases import media_cases
        scope = 'Controlled English geography statements. Local reference. Includes scoped claim verdicts.'
        results = [analyze(case, args.port, False) for case in media_cases()]
    report = dict(utc=datetime.now(timezone.utc).isoformat(), scope=scope,
                  metrics=metrics(results), results=results)
    suffix = '_baseline' if args.baseline else ''
    Path(__file__).with_name(f'news_{args.suite}{suffix}.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(report['metrics'])


if __name__ == '__main__':
    main()
