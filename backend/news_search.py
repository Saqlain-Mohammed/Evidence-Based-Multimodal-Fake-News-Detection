"""Key-free discovery. Search responses supply links only, never verdicts."""
import html
import json
import os
import re
from urllib.parse import parse_qs, urlencode, urlsplit
import xml.etree.ElementTree as ET

import claim_archive
from claim_evidence import crawl, keywords, verified_url


def configured():
    return {
        'Review archive': claim_archive.enabled(),
        'Factly': os.getenv('CLAIMVEN_FACTLY_SEARCH', '1') == '1',
        'Bing News': os.getenv('CLAIMVEN_BING_NEWS', '1') == '1',
        'ClaimReview': bool(os.getenv('FACT_CHECK_TOOLS_KEY', '').strip()),
        'Brave Search': bool(os.getenv('BRAVE_SEARCH_API_KEY', '').strip()),
    }


def factly(query, fetch):
    # WordPress requires all search terms. Prefer named actors and distinctive nouns.
    skip = {'said','says','announced','claims','claim','video','photo','shows','viral',
            'shared','image','post','social','media','new','news','month','months','not',
            'year','years','celebration','passage'}
    tokens = list(dict.fromkeys(w for w in re.findall(r'\w+', keywords(query))
                                if len(w) >= 3 and w.casefold() not in skip))
    if not tokens:
        return []
    chosen = tokens if len(tokens) <= 3 else [tokens[0], *tokens[-2:]]
    params = urlencode(dict(search=' '.join(chosen), per_page=5, subtype='post'))
    raw, _, _ = crawl('https://factly.in/wp-json/wp/v2/search?' + params, fetch)
    entries = json.loads(raw)
    if not isinstance(entries, list):
        raise ValueError('Unexpected publisher response')
    return [dict(title=html.unescape(r['title'])[:500], url=r['url'], source='Factly',
                 kind='Publisher search result', published='')
            for r in entries[:5] if isinstance(r, dict) and r.get('subtype') == 'post'
            and isinstance(r.get('title'), str) and isinstance(r.get('url'), str)
            and r['url'].startswith('https://factly.in/')]


def bing_news(query, fetch):
    params = urlencode(dict(q=query[:220], format='rss'))
    raw, _, _ = crawl('https://www.bing.com/news/search?' + params, fetch)
    if b'<!DOCTYPE' in raw.upper():
        raise ValueError('Unexpected RSS document')
    channel = ET.fromstring(raw).find('channel')
    if channel is None:
        raise ValueError('Expected a news feed')
    results, seen = [], set()
    for item in channel.findall('item')[:16]:
        url = item.findtext('link', '')
        try:
            p = urlsplit(url)
            if p.hostname in ('www.bing.com', 'bing.com') and p.path == '/news/apiclick.aspx':
                url = parse_qs(p.query, max_num_fields=32).get('url', [''])[0]
                p = urlsplit(url)
            if (not verified_url(url) or p.scheme != 'https' or p.hostname == 'bing.com'
                    or p.hostname.endswith('.bing.com') or p.hostname in seen):
                continue
        except ValueError:
            continue
        seen.add(p.hostname)
        results.append(dict(title=item.findtext('title', '')[:500], url=url, source=p.hostname,
                            published=item.findtext('pubDate', ''), kind='Related article'))
        if len(results) == 5:
            break
    return results
