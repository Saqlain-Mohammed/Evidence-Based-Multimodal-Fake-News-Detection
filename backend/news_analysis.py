"""Extract separate news claims and synthesize a brief from attributable passages."""
from functools import lru_cache
from itertools import zip_longest
from urllib.parse import urlsplit
from threading import Lock
import numpy as np
import claim_evidence as ce

_lock = Lock()


@lru_cache(maxsize=1)
def reader():
    from rapidocr import RapidOCR
    return RapidOCR(params={'EngineConfig.onnxruntime.intra_op_num_threads': 2,
                            'EngineConfig.onnxruntime.inter_op_num_threads': 1})


def screen_text(media, video=False):
    samples, seen = [], set()
    cap = None
    inspected = 0
    try:
        import cv2
        if video:
            cap = cv2.VideoCapture(str(media))
            n, rate = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
            if n <= 0 or not np.isfinite(rate) or rate <= 0:
                raise ValueError('No frames')
            positions = np.linspace(0, n-1, min(8, n), dtype=int)
        else:
            positions = [0]
        previous = None
        for pos in positions:
            if video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
                ok, frame = cap.read()
                if not ok:
                    continue
            else:
                frame = cv2.imdecode(np.frombuffer(media, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            small = cv2.resize(frame, (160, 90))
            if previous is not None and np.array_equal(previous, small):
                continue
            previous = small
            if max(frame.shape) > 1280:
                scale = 1280 / max(frame.shape)
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            with _lock:
                result = reader()(frame, use_cls=False)
            inspected += 1
            lines = []
            for line, confidence in zip(result.txts or (), result.scores or ()):
                line = ' '.join(line.split())
                if confidence >= .8 and line and line.casefold() not in seen:
                    lines.append(line)
                    seen.add(line.casefold())
            if lines:
                samples.append(dict(seconds=round(float(pos/rate),2) if video else None,
                                    text=' '.join(lines)))
        status = 'Text detected' if samples else 'No readable text' if inspected else 'No readable frames'
    except Exception:
        # Optional OCR engines can raise backend-specific exceptions. Preserve speech and user text.
        status = 'Screen text check unavailable'
    finally:
        if cap is not None:
            cap.release()
    return dict(status=status, samples=samples, frames=inspected)


def prepare(parts):
    """Give every modality a chance in the six-claim retrieval budget."""
    queues, sources = [], {}
    limited = False
    for source, body in parts:
        rows = ce.claims(body)
        limited |= len(body)>24000 or any(len(s)>1000 for s in ce.sentences(body))
        queue = []
        for row in rows:
            key = ' '.join(row.casefold().split()).removesuffix('.')
            queue.append((key, row))
            channels = sources.setdefault(key, [])
            if source not in channels:
                channels.append(source)
        queues.append(queue)
    selected = {}
    for group in zip_longest(*queues):
        for pair in group:
            if pair:
                selected.setdefault(*pair)
    origins = {row.casefold(): sources[key] for key, row in selected.items()}
    return '\n'.join(list(selected.values())[:6]), origins, limited or len(selected)>6


def local_claims(text):
    """Offline matches are discovery links only. Never publish training labels as facts."""
    import review_index
    import claim_archive
    import sqlite3
    claims, items = [], []
    for idx, claim in enumerate(ce.claims(text)[:6]):
        if ce.kind(claim) == 'candidate factual claim':
            try:
                leads = review_index.search(claim)
                if claim_archive.enabled() and not ce.RELATIVE_TIME.search(claim):
                    for row in claim_archive.search(claim, exact_only=True):
                        items.append(dict(row, claim_index=idx, link_status='archived'))
            except (sqlite3.Error, OSError):
                leads = []
            terms = set(ce.keywords(claim).lower().split())
            for row in leads:
                matches = terms.intersection(ce.keywords(row['title']).lower().split())
                if len(matches) >= max(2, .5*len(terms)) and ce.verified_url(row['url']):
                    items.append(dict(title=row['title'], url=row['url'], source=row['source'],
                                      kind='Historical review lead', claim_index=idx))
        claims.append(dict(claim=claim, verdict='Insufficient evidence', retrieval_status='offline'))
    return dict(status='not_requested', claims=claims, items=items, retrieval_status='offline')


def same_page(first, second):
    """Conservatively exclude URL variants with tracking parameters."""
    def key(url):
        parsed = urlsplit(url)
        return (parsed.hostname or '').removeprefix('www.'), parsed.path.rstrip('/')
    return bool(first and second and key(first) == key(second))


def compare_channels(claims):
    """Compare the main claim with related wording elsewhere in this submission."""
    if len(claims) < 2 or not claims[0].get('origins'):
        return
    main = claims[0]
    other = {}
    for row in claims[1:]:
        for origin in row['origins']:
            if origin not in main['origins']:
                channel = 'Screen text' if origin.startswith('Screen at ') else origin
                other.setdefault(channel, []).append(row['claim'])
    for channel, passages in other.items():
        match = ce.comparison(main['claim'], passages)
        if match and match['assessment'] != 'Insufficient overlap':
            main.setdefault('channel_comparisons', []).append(dict(match, channel=channel))


def brief(ev, origins, submitted_url, reference):
    """Extractive RAG. Only cite matched reviews and passages actually read."""
    import news_ai
    for item in ev['items']:
        if same_page(item.get('url'), submitted_url):
            item['submitted_source'] = True
    news_ai.review(ev)
    cited = 0
    for i, claim in enumerate(ev.get('claims', [])):
        body = claim.get('claim', '')
        claim['origins'] = origins.get(body.casefold(), [])
        sources, ratings = [], set()
        for j, item in enumerate(ev['items']):
            if item.get('claim_index') != i:
                continue
            if item.get('submitted_source') or item.get('publication_status') == 'future':
                item.pop('verified_rating', None)
                item.pop('fact_verdict', None)
                continue
            comparison = item.get('comparison') or {}
            relation = comparison.get('assessment')
            if item.get('fact_verdict'):
                ratings.add(item['fact_verdict'])
                relation = item['stance']
                claim['reference_fact'] = item['fact']
            elif item.get('verified_rating'):
                ratings.add(item['verified_rating'])
                relation = 'Published rating · ' + item['verified_rating']
            elif item.get('archived_review') and ce.review_key(body) == ce.review_key(item['reviewed_claim']):
                archive = item['archived_review']
                relation = 'Archived rating · ' + archive['label']
                claim.setdefault('archived_ratings', []).append(
                    f"{item['source']} rated this wording “{archive['label']}” on {archive['date']}.")
            elif item.get('review_explanation'):
                relation = 'Publisher explanation'
                claim.setdefault('publisher_notes', []).append(item['review_explanation'])
            elif item.get('quote_verified') and relation in ('entailment','contradiction'):
                relation = {'entailment':'Supports', 'contradiction':'Contradicts'}[relation]
            else:
                continue
            sources.append(dict(index=j, relation=relation))
        if claim.get('verdict') != 'Unverifiable':
            claim['verdict'] = (next(iter(ratings)) if len(ratings) == 1 else
                                'Conflicting evidence' if ratings else 'Insufficient evidence')
        if 'sources' in claim:
            claim['sources'] = ce.summarize_sources([item for item in ev['items']
                                                    if not item.get('submitted_source') and
                                                    item.get('publication_status') != 'future'], i)
        claim['citations'] = sources
        cited += len(sources)
        if reference and body:
            claim['reference'] = ce.comparison(body, ce.sentences(reference))
        support = [s for s in sources if s['relation']=='Supports']
        conflicts = [s for s in sources if s['relation']=='Contradicts']
        if len(ratings) > 1:
            answer = 'Published reviews disagree on this claim.'
        elif claim.get('reference_fact'):
            answer = claim['reference_fact']
        elif ratings:
            answer = 'Matching reviews report ' + claim['verdict'].lower() + '.'
            if any(ev['items'][s['index']].get('review_match') == 'bidirectional entailment' for s in sources):
                answer += ' AI matched different wording. Check the original claim below.'
        elif claim.get('publisher_notes'):
            answer = 'Full Fact reviewed this wording. ' + ' '.join(dict.fromkeys(claim['publisher_notes']))
        elif claim.get('archived_ratings'):
            answer = ' '.join(claim['archived_ratings']) + ' Check the date and original context before relying on it.'
        elif support and conflicts:
            answer = 'Retrieved passages disagree. Compare the claims, dates and context below.'
        elif conflicts:
            answer = 'A retrieved passage challenges this claim. Its context still needs review.'
        elif support:
            answer = 'A retrieved passage supports this wording. Independent verification is still needed.'
        elif any(item.get('submitted_source') and item.get('claim_index') == i for item in ev['items']):
            answer = 'The submitted page cannot verify itself. Check a different source.'
        elif claim.get('retrieval_status') == 'offline':
            answer = 'Live search is off. Enable it to compare published passages.'
        elif claim.get('retrieval_status') == 'retrieval_failed':
            answer = 'Source retrieval failed. Retry the search.'
        else:
            answer = 'No verified passage or matching rating resolved this claim.'
        claim['answer'] = answer
        if sources:
            claim['answer'] += ' ' + ' '.join(f"[{c['index'] + 1}]" for c in sources)
    compare_channels(ev.get('claims', []))
    ev['cited_count'] = cited
    ev['candidate_count'] = len(origins)

