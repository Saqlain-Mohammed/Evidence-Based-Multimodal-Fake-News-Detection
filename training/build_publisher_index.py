"""Build local search over publisher article URLs without importing labels or test data."""
from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
from claim_evidence import crawl
from publisher_index import INDEX, HOSTS
from workbench import public_get


def sitemap(url):
    def fetch(target, **options):
        options.update(limit=6*1024*1024, timeout=(4, 12))
        return public_get(target, **options)
    body, _, _ = crawl(url, fetch)
    return [e.text for e in ET.fromstring(body).findall('./*/{*}loc') if e.text]


def build():
    maps = ['https://fullfact.org/sitemap.xml']
    maps += [url for url in sitemap('https://factly.in/sitemap_index.xml')
             if re.fullmatch(r'https://factly\.in/post-sitemap\d*\.xml', url)][:24]
    entries = {}
    for url in maps:
        for link in sitemap(url):
            parsed = urlsplit(link)
            if parsed.scheme != 'https' or parsed.netloc != urlsplit(url).netloc or parsed.netloc not in HOSTS:
                continue
            slug = unquote(parsed.path.rstrip('/').split('/')[-1]).casefold()
            terms = re.findall('[a-z0-9]+', slug)
            if len(terms) >= 3:
                entries[link] = ' '.join(terms)
        print(url, len(entries), flush=True)
        time.sleep(1)
    if not entries:
        raise ValueError('No article links found')
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=INDEX.parent) as tmp:
        path = Path(tmp)/'articles.db'
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE VIRTUAL TABLE articles USING fts5(title, url UNINDEXED)')
            db.executemany('INSERT INTO articles(url,title) VALUES (?,?)', entries.items())
        os.replace(path, INDEX)


if __name__ == '__main__':
    build()
