"""Claim-scoped retrieval. Source text is data and cannot issue tool calls."""
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
import json
import hashlib
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import os
import re
import time
import sqlite3
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np
import requests
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from evidence_models import encode_texts, stance_scores, rerank
from review_match import equivalent, normalized

USER_AGENT = "ClaimVenResearch"
LABELS = ("entailment", "neutral", "contradiction")
RATINGS = {"true":"Genuine", "false":"Fake", "mostly true":"Mostly true",
           "half true":"Partially true", "partly true":"Partially true", "mostly false":"Mostly false",
           "misleading":"Misleading", "out of context":"Out of context"}
RELATIVE_TIME = re.compile(
    r"\b(?:today|yesterday|tomorrow|currently|as of now|(?:this|last|next) (?:week|month|year|"
    r"summer|winter|spring|fall|autumn)|\d+ (?:days?|weeks?|months?|years?) ago)\b", re.I)


def sentences(text):
    # Keep decimals, common titles and dotted initialisms inside the proposition.
    masked = re.sub(r"\b(?:[A-Za-z]\.){2,}|\b(?:Mr|Ms|Mrs|Dr|Prof|St)\.|\.{2,}",
                    lambda m:m.group().replace(".", "\u2024"),text)
    return [s.strip().replace("\u2024",".") for s in re.split(r"(?<=[.!?])\s+|[\r\n]+", masked) if s.strip()]


def claims(text):
    seen, selected = set(), []
    bounded = sentences(text[:24000])
    if len(text) > 24000 and bounded:
        bounded.pop()  # The boundary may split a proposition.
    for sentence in bounded:
        key = " ".join(sentence.casefold().split())
        if key in seen or len(sentence.split()) < 2:
            continue
        seen.add(key)
        # Never attach a rating to a truncated proposition.
        if len(sentence) <= 1000:
            selected.append(sentence)
    return selected


def kind(claim):
    if claim.endswith("?"):
        return "question"
    if re.match(r"(?i)^(?:in my opinion|i (?:think|believe|prefer)|we hope)\b", claim):
        return "opinion"
    if re.search(r"(?i)\b(?:will probably|is predicted to|is forecast to)\b", claim):
        return "prediction"
    return "candidate factual claim"


def verified_url(url):
    try:
        parsed = urlsplit(url)
        return bool(parsed.scheme in {"https", "http"} and parsed.hostname and not
                    (parsed.username or parsed.password))
    except ValueError:
        return False


def url_key(url):
    p = urlsplit(url)
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/"), p.query, ""))


def keywords(claim):
    words = re.findall(r"[\w'-]+", claim)
    return " ".join(dict.fromkeys(w for w in words if w.lower() not in ENGLISH_STOP_WORDS
                                  or w.lower() in {"not", "no", "never"}))[:220]


def similarity(claim, passages, *, document_search=False):
    if not passages:
        return [], "lexical"
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit_transform([claim, *passages])
        lexical = (vec[1:] @ vec[0].T).toarray().ravel()
    except ValueError:
        lexical = np.zeros(len(passages))
    if not document_search and np.max(lexical) >= .12:
        return lexical, "lexical"
    vectors = encode_texts([claim, *passages])
    if vectors is None:
        return lexical, "lexical"
    semantic = np.clip(vectors[1:] @ vectors[0], 0, 1)
    if document_search:
        # MiniLM retrieved the annotated AVeriTeC source first more often than RRF.
        return np.where(semantic >= .42,semantic,0.), "semantic cosine"
    # Lexical selection had the highest measured sentence hit rate on SciFact.
    # Fall back to semantic retrieval for paraphrases without a lexical match.
    return np.where(semantic >= .42,semantic,0.), "semantic cosine"


def comparison(claim, passages):
    candidates = list(dict.fromkeys(s[:1600] for s in passages if s.strip()))[:40]
    if not candidates or not claim:
        return None
    scores, method = similarity(claim, candidates)
    idx = int(np.argmax(scores))
    passage = candidates[idx]
    result = dict(claim=claim, passage=passage, assessment="Insufficient overlap", retrieval=method)
    if scores[idx] <= (0.08 if method == "lexical" else 0):
        return result
    if " ".join(claim.casefold().split()) == " ".join(passage.casefold().split()):
        return dict(result, assessment="entailment", method="identical wording")
    probs = stance_scores([(passage, claim)])
    if probs is None:
        return dict(result, assessment="Inconclusive", method="semantic model unavailable")
    i = int(np.argmax(probs[0]))
    # A changed amount, date or negation warrants inspection before accepting entailment.
    if LABELS[i] == 'entailment':
        numbers = lambda s: set(re.findall(r'\b\d+(?:[.,]\d+)*%?', s))
        negative = lambda s: bool(re.search(r"\b(?:never|no|not|without)\b|n't\b",s,re.I))
        if not numbers(claim).issubset(numbers(passage)) or negative(claim) != negative(passage):
            return dict(result, assessment='Inconclusive', experimental=True,
                        method='Quantity or negation mismatch')
    return dict(result, assessment=LABELS[i] if probs[0,i] >= .8 else "Inconclusive", experimental=True,
                method="BART MNLI", model_score=round(float(probs[0,i]), 4))


@lru_cache(maxsize=192)
def _rules(origin, time_bucket, fetch):
    from workbench import PublicHTTPError
    try:
        raw, _ = fetch(origin + "/robots.txt", limit=256000, timeout=(2, 3), max_redirects=0)
    except PublicHTTPError as exc:
        if exc.status in (404, 410):
            return RobotFileParser("")
        return None
    parser = RobotFileParser()
    parser.parse(raw.decode("utf8", "replace").splitlines())
    return parser


def crawl(url, fetch):
    def permitted(target):
        p = urlsplit(target)
        rules = _rules(urlunsplit((p.scheme, p.netloc, "", "", "")), int(time.time()//600), fetch)
        if rules is None:
            raise ValueError("Publisher crawl policy unavailable")
        if not rules.last_checked:  # A missing robots file permits normal access.
            return
        if not rules.can_fetch(USER_AGENT, target) or rules.crawl_delay(USER_AGENT) or rules.request_rate(USER_AGENT):
            raise ValueError("Publisher crawl restrictions")
    return fetch(url, limit=1024*1024, include_type=True, timeout=(2, 3), guard=permitted)


def brave_search(query):
    key = os.getenv("BRAVE_SEARCH_API_KEY")
    if not key:
        return []
    reply = requests.get("https://api.search.brave.com/res/v1/web/search", params=dict(q=query, count=4),
                         headers={"X-Subscription-Token": key}, timeout=(2, 4), allow_redirects=False)
    if reply.status_code != 200:
        raise ValueError("Search request failed")
    reply.raise_for_status()
    data = reply.json()
    web = data.get("web", {}) if isinstance(data, dict) else None
    if not isinstance(web, dict) or not isinstance(web.get("results", []), list):
        raise ValueError("Unexpected search response")
    return [dict(title=str(item.get("title") or "")[:500], url=item["url"], source=urlsplit(item["url"]).hostname,
                 kind="Related article", published="") for item in web.get("results", [])
            if isinstance(item, dict) and isinstance(item.get("url"), str) and verified_url(item["url"])]


def factly_review(soup):
    """Extract one labeled publisher summary. Ignore comments and incidental claims."""
    pairs = []
    for summary in soup.select('article .entry-content blockquote.wp-block-quote'):
        blocks = summary.select('p.wp-block-paragraph')
        if len(blocks) != 2 or summary.find_parent(['blockquote', 'aside']):
            continue
        first, second = blocks
        label = first.find('strong')
        if not label or label.get_text(strip=True).casefold() != 'claim:':
            continue
        claim = re.fullmatch(r'Claim:\s+(.+)', first.get_text(' ', strip=True), re.I)
        fact = second.get_text(' ', strip=True)
        if not claim or not fact.lower().startswith('fact:'):
            continue
        rating = re.search(r'\bHence,\s+the claim made in the post is (true|false|misleading)\s*\.?$', fact, re.I)
        if rating:
            pairs.append((claim[1], rating[1]))
    return pairs if len(pairs) == 1 else []


def article(row, fetch):
    from bs4 import BeautifulSoup
    body, final, mime = crawl(row["url"], fetch)
    if mime not in ("text/html", "application/xhtml+xml"):
        raise ValueError("Source is not HTML")
    soup = BeautifulSoup(body, "html.parser")
    for node in soup.select("script:not([type='application/ld+json']), style, nav, aside, footer, header"):
        node.decompose()
    for node in soup.select('.claim-review__claim, .claim-review__claim-text'):
        node.decompose()
    paras = soup.select("article p, main p") or soup.find_all("p")
    excerpts = [s for p in paras[:50] for s in sentences(p.get_text(" ", strip=True)) if len(s.split()) >= 5]
    date = soup.select_one("meta[property='article:published_time']")
    result = dict(row, url=final, published=(date.get("content") if date else None) or row.get("published", ""),
                  link_status="retrieved", passages=excerpts[:40],
                  retrieved_at=datetime.now(timezone.utc).isoformat(),
                  content_sha256=hashlib.sha256(body).hexdigest(),
                  passage_fingerprint=hashlib.sha256(' '.join(' '.join(excerpts).casefold().split()).encode()).hexdigest())
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.get_text())
        except (ValueError, RecursionError):
            continue
        nodes = data if isinstance(data, list) else [data]
        for node in list(nodes):
            if isinstance(node, dict) and isinstance(node.get("@graph"), list):
                nodes = nodes + node["@graph"]
        for node in nodes:
            if not isinstance(node, dict):
                continue
            types = node.get('@type')
            if not isinstance(types, list):
                types = [types]
            if 'ClaimReview' in types and isinstance(node.get('reviewRating'), dict):
                result.setdefault("reviews", []).append((node.get("claimReviewed"), node["reviewRating"].get("alternateName")))
    if not result.get('reviews') and urlsplit(final).hostname == 'factly.in':
        result['reviews'] = factly_review(soup)
    repeated = {review_key(claim) for claim, _ in result.get('reviews', []) if claim}
    if repeated:
        result['passages'] = [p for p in result['passages'] if review_key(p) not in repeated]
    return result


def summarize_sources(items, idx):
    scoped = [r for r in items if r["claim_index"] == idx]
    passages = [r for r in scoped if r.get("link_status") == "retrieved" and r.get("comparison")]
    relations = {}
    seen = set()
    for row in passages:
        source = urlsplit(row["url"]).hostname.lower().removeprefix("www.")
        excerpt = " ".join(row["comparison"]["passage"].casefold().split())
        if excerpt in seen:
            continue
        seen.add(excerpt)
        relations.setdefault(row["comparison"]["assessment"],set()).add(source)
    # Identical extracted article text identifies syndicated copies across hosts.
    # Distinct text is only a candidate independent source, not proof of independence.
    families = {}
    for row in passages:
        key = row.get('passage_fingerprint') or url_key(row['url'])
        families.setdefault(key, []).append(row['url'])
    return dict(discovery_links=len(scoped), quoted_passages=len(seen),
                exact_content_families=list(families.values()),
                independence_status='Exact-copy grouping only; ownership and paraphrased syndication unverified',
                publishers_by_passage_relation={key:sorted(domains) for key,domains in relations.items()},
                reviewed_urls=[r["url"] for r in scoped if r.get("verified_rating")])


def publication_status(value):
    if not value:
        return 'unknown'
    try:
        try:
            stamp = datetime.fromisoformat(value.replace('Z','+00:00'))
        except ValueError:
            stamp = parsedate_to_datetime(value)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return 'future' if stamp.astimezone(timezone.utc).date() > datetime.now(timezone.utc).date() else 'available'
    except (TypeError, ValueError, OverflowError, AttributeError):
        return 'unknown'


def review_key(value):
    from claim_archive import key
    return key(str(value or ''))


def relevant_passages(claim, passages):
    """Filter topic-only matches before stance inference on external reporting."""
    def terms(text):
        return {t for t in re.findall(r'\w+', text.casefold()) if t not in ENGLISH_STOP_WORDS
                and len(t) > 1}
    query = terms(claim)
    if not query:
        return []
    # A related topic or a different statistic cannot refute a specific number.
    def quantities(text):
        return set(re.findall(r'\b\d+(?:[.,]\d+)*%?', normalized(text.casefold())))
    required = quantities(claim)
    if RELATIVE_TIME.search(claim) or re.search(r"\b(?:I|we|our|my)\b", claim, re.I):
        return []
    # Mid-sentence proper names and acronyms provide additional anchors.
    names = {word.casefold() for word in re.findall(r'\b[A-Z][\w-]+', claim)
             if word.casefold() in query and (word.isupper() or not claim.startswith(word))}
    matches = []
    for passage in passages:
        # Fact-check articles often repeat the proposition before correcting it.
        if (re.match(r'^\s*(?:the )?claim\s*[:\-]', passage, re.I)
                or review_key(passage) == review_key(claim)):
            continue
        shared = query.intersection(terms(passage))
        if len(shared) < max(min(2, len(query)), len(query) * .5):
            continue
        if not required.issubset(quantities(passage)) or not names.issubset(shared):
            continue
        if len(query) >= 6 and len(shared) < len(query)*.7:
            continue
        matches.append(passage)
    return matches


def review_explanation(claim, original, page):
    # Preserve unclassified editorial explanations without assigning a binary label.
    if RELATIVE_TIME.search(claim) or any(publication_status(r.get('published')) == 'future'
                                          for r in (original, page)):
        return None
    if any(urlsplit(r['url']).hostname not in ('fullfact.org', 'www.fullfact.org') for r in (original, page)):
        return None
    matches = {rating.strip() for reviewed, rating in page.get('reviews', [])
               if review_key(reviewed) == review_key(claim) and isinstance(rating, str)
               and 20 <= len(rating.strip()) <= 650 and '<' not in rating}
    return next(iter(matches)) if len(matches) == 1 else None


REVIEW_HOSTS = {"factcheck.org","politifact.com","snopes.com","fullfact.org",
                "afp.com","factcheck.afp.com","factly.in"}


def match_review(claim, original, page, raw_rating, reviewed_claim):
    if RELATIVE_TIME.search(claim) or any(publication_status(r.get('published')) == 'future'
                                          for r in (original,page)):
        return None
    host = urlsplit(original["url"]).hostname.removeprefix("www.")
    if host != urlsplit(page["url"]).hostname.removeprefix("www."):
        return None
    reviews = []
    if raw_rating and isinstance(reviewed_claim, str) and raw_rating in RATINGS.values():
        reviews.append((reviewed_claim, raw_rating))
    if host in REVIEW_HOSTS:
        for reviewed, rating in page.get("reviews", []):
            if isinstance(reviewed, str) and review_key(rating) in RATINGS:
                reviews.append((reviewed, RATINGS[review_key(rating)]))
    matches = [(s, r) for s, r in reviews if review_key(s) == review_key(claim)]
    method = "exact"
    if not matches:
        method = "bidirectional entailment"
        # Bound local inference even on pages containing many reviews.
        if len(reviews) > 6:
            return None
        matches = [(s, r) for s, r in dict.fromkeys(reviews)
                   if not RELATIVE_TIME.search(s) and equivalent(claim, s)]
    if len({r for _, r in matches}) == 1:
        wording, rating = matches[0]
        return dict(verified_rating=rating, reviewed_claim=wording, review_match=method)
    return None


def published_rating(claim, original, page, raw_rating, reviewed_claim):
    match = match_review(claim, original, page, raw_rating, reviewed_claim)
    return match and match["verified_rating"]


def ranked_passages(claim, passages):
    # Retain lexical anchoring. Use a cross-encoder to choose among close passages.
    options = relevant_passages(claim, passages)
    if not options:
        return []
    scores, _ = similarity(claim, options)
    shortlist = [options[i] for i in np.argsort(-np.asarray(scores), kind="stable")[:5] if scores[i] > 0]
    if shortlist:
        try:
            logits = rerank(claim, shortlist)
            if logits is not None and np.isfinite(logits).all():
                # Negative relevance logits are weak matches, even if ranked first.
                return [shortlist[int(np.argmax(logits))]] if np.max(logits) >= 0 else []
        except (ImportError, RuntimeError, ValueError):
            pass
    return options


def fetch_ranked_pages(ranked, fetch, budget=8):
    """Reserve one page per claim before spending the budget on second choices."""
    queues = [[row for row in group if row['kind'] not in ('Excerpt', 'Headline')]
              for group in ranked]
    by_host, fetched = {}, {}
    for level in zip_longest(*queues):
        for row in level:
            if row is None or len(fetched) >= budget:
                continue
            key = url_key(row['url'])
            if key not in fetched:
                fetched[key] = None
                by_host.setdefault(urlsplit(row['url']).hostname, []).append((key, row))

    def read_host(entries):
        for key, row in entries:
            try:
                fetched[key] = article(row, fetch)
            except (ValueError, OSError, requests.RequestException):
                continue

    if by_host:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(read_host, by_host.values()))
    return fetched


def lookup(text, providers, fetch):
    requested = claims(text)
    selected = requested[:6]
    jobs, rows, statuses = [], [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for idx, claim in enumerate(selected):
            if kind(claim) != "candidate factual claim":
                continue
            for name, provider in providers:
                query = claim if name in ("ClaimReview","Review archive","Indexed sources","FEVER") else keywords(claim) or claim
                jobs.append((idx, name, pool.submit(provider, query)))
        for idx, name, job in jobs:
            try:
                found = [dict(r, claim_index=idx) for r in job.result() if verified_url(r.get("url", ""))]
                rows.extend(found[:5])
                statuses.append(dict(claim_index=idx, provider=name, status="ok", count=len(found)))
            except (requests.RequestException, ValueError, OSError, KeyError, TypeError, ET.ParseError, sqlite3.Error, RuntimeError):
                statuses.append(dict(claim_index=idx, provider=name, status="unavailable"))
    reports, items = [], []
    ranked = []
    normalize = lambda value: " ".join(str(value or "").casefold().split()).rstrip(".")
    for idx, claim in enumerate(selected):
        unique = {}
        for row in rows:
            if row["claim_index"] == idx:
                key = url_key(row["url"])
                if row.get("indexed_rating") and review_key(row.get("reviewed_claim")) == review_key(claim):
                    row["verified_rating"] = row["indexed_rating"]
                previous = unique.get(key, {})
                if (not previous or row.get("verified_rating") or
                        (row.get("archived_review") and not previous.get("verified_rating")) or
                        (row.get("indexed_rating") and not (previous.get("verified_rating") or previous.get("archived_review")))):
                    unique[key] = row
        candidates = list(unique.values())
        scores, method = similarity(claim, [r.get("reviewed_claim") or r.get("passage") or r["title"] for r in candidates],document_search=True)
        group = []
        # Reserve the first places for readable sources before discovery-only headlines.
        order = sorted(range(len(candidates)), key=lambda i:(
            bool(candidates[i].get("verified_rating") or candidates[i].get("archived_review")), candidates[i]['kind'] != 'Headline', scores[i]), reverse=True)
        for index in order:
            if len(group) == 4:
                break
            if not (candidates[index].get('verified_rating') or candidates[index].get('archived_review')) and scores[index] <= (0.08 if method == "lexical" else 0):
                continue
            row = dict(candidates[index], relevance=round(float(scores[index]), 5), ranking_method=method,
                       stance="Unverified", link_status="provider result")
            group.append(row)
        ranked.append(group)
    fetched = fetch_ranked_pages(ranked, fetch)
    for idx, claim in enumerate(selected):
        ratings, excerpts = set(), set()
        for row in ranked[idx]:
            original = dict(row)
            raw_rating = row.pop("verified_rating", None) or row.get("indexed_rating")
            row.pop("indexed_rating", None)
            if row["kind"] not in ("Headline", "Excerpt"):
                key = url_key(row["url"])
                page = fetched.get(key)
                if page:
                    if row.get("archived_review") and url_key(page["url"]) != url_key(row["url"]):
                        row.pop("archived_review")
                    row.update({k:page[k] for k in ("url", "published", "link_status", "retrieved_at", "content_sha256", "passage_fingerprint") if k in page})
                    compare = comparison(claim, ranked_passages(claim, page["passages"]))
                    quote_valid = bool(compare and normalize(compare["passage"]) and any(normalize(compare["passage"]) in normalize(p)
                                                       for p in page["passages"]))
                    if quote_valid and compare["assessment"] != "Insufficient overlap":
                        row.update(comparison=compare, passage=compare["passage"], quote_verified=True)
                    match = match_review(claim, original, page, raw_rating, row.get("reviewed_claim"))
                    if match:
                        row.update(match)
                    elif explanation := review_explanation(claim, original, page):
                        row['review_explanation'] = explanation
                else:
                    row["link_status"] = "retrieval_failed" if key in fetched else "budget_exhausted"
            elif row.get("passage"):
                row["comparison"] = comparison(claim, [row["passage"]])
            row['publication_status'] = publication_status(row.get('published'))
            if row.get("comparison"):
                row["stance"] = "Passage relation: " + row["comparison"]["assessment"]
            if row.get("verified_rating"):
                ratings.add(row["verified_rating"])
            if row.get('archived_review') and (RELATIVE_TIME.search(claim) or row.get('verified_rating')):
                row.pop('archived_review')
            excerpt = normalize(row.get("passage"))
            if excerpt and excerpt in excerpts and not row.get("verified_rating"):
                continue
            excerpts.add(excerpt)
            items.append(row)
        verdict = ("Unverifiable" if kind(claim) != "candidate factual claim" else
                   next(iter(ratings)) if len(ratings) == 1 else "Conflicting evidence" if ratings else "Insufficient evidence")
        scoped_statuses = [s for s in statuses if s["claim_index"] == idx]
        retrieval_status = ("not_checkable" if kind(claim) != "candidate factual claim" else
                            "retrieval_failed" if not scoped_statuses or
                            all(s["status"] == "unavailable" for s in scoped_statuses) else
                            "partial" if any(s["status"] == "unavailable" for s in scoped_statuses) else "completed")
        page_states = [r.get('link_status') for r in items if r['claim_index'] == idx
                       and r.get('link_status') in ('retrieved', 'retrieval_failed')]
        if 'retrieval_failed' in page_states:
            retrieval_status = 'partial' if 'retrieved' in page_states else 'retrieval_failed'
        if any(r['claim_index']==idx and r.get('link_status')=='budget_exhausted' for r in items):
            retrieval_status = 'partial'
        reports.append(dict(claim=claim, kind=kind(claim), verdict=verdict, query=keywords(claim),
                            retrieval_status=retrieval_status,
                            sources=summarize_sources(items,idx),
                            **({"verification_note":"Replace relative dates with a specific date or date range."}
                               if RELATIVE_TIME.search(claim) else {})))
    states = {c['retrieval_status'] for c in reports} - {'not_checkable'}
    return dict(status="retrieved" if items else "insufficient", items=items, claims=reports,
                candidate_count=len(requested),
                retrieval_status=next(iter(states)) if len(states)==1 else 'partial' if states else 'not_checkable',
                query=keywords(selected[0]) if selected else "", providers=statuses,
                coverage_limited=len(requested)>len(selected) or len(text)>24000 or any(len(s)>1000 for s in sentences(text)),
                note="Headlines are discovery links. Passage relations describe quoted text. A factual rating requires a matching published review.")
