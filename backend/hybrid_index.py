"""Train-only source discovery. An annotated answer is never a publisher quotation."""
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

import numpy as np
from evidence_models import MODELS, encode_texts, rerank

INDEX = Path(__file__).resolve().parents[1]/'data/public/averitec/hybrid.sqlite3'


def build(path, documents):
    docs = sorted(set(documents))
    if not docs:
        raise ValueError('No usable source passages')
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE VIRTUAL TABLE passages USING fts5(body, url UNINDEXED)')
        db.execute('CREATE TABLE vectors(id INTEGER PRIMARY KEY, embedding BLOB)')
        db.execute('CREATE TABLE metadata(revision TEXT)')
        db.execute('INSERT INTO metadata VALUES(?)',(MODELS['retrieval'][1],))
        for offset in range(0,len(docs),128):
            batch = docs[offset:offset+128]
            vectors = encode_texts([body for body,url in batch])
            if vectors is None or not np.isfinite(vectors).all():
                raise ValueError('Provision MiniLM before indexing')
            for (body,url), vector in zip(batch,vectors,strict=True):
                idx = db.execute('INSERT INTO passages VALUES(?,?)',(body,url)).lastrowid
                db.execute('INSERT INTO vectors VALUES(?,?)',(idx,vector.astype('<f4').tobytes()))
    return len(docs)


@lru_cache(maxsize=1)
def matrix(path, stamp):
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        if db.execute('SELECT revision FROM metadata').fetchone()[0] != MODELS['retrieval'][1]:
            raise ValueError('Index revision mismatch')
        return np.stack([np.frombuffer(blob,dtype='<f4') for blob, in db.execute(
            'SELECT embedding FROM vectors ORDER BY id')])


def search(query, path=INDEX):
    terms = list(dict.fromkeys(re.findall(r'\w+',query.lower())))[:32]
    if not terms:
        return []
    try:
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
            lexical = [i for i, in db.execute('SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY rank LIMIT 32',
                       (' OR '.join('"'+t+'"' for t in terms),))]
            vector = encode_texts([query])
            similarity = None if vector is None else matrix(path,path.stat().st_mtime_ns) @ vector[0]
            dense = [] if similarity is None else (np.argsort(-similarity)[:32]+1).tolist()
            ranks = {}
            for sequence in (lexical,dense):
                for rank,idx in enumerate(sequence,1):
                    ranks[idx] = ranks.get(idx,0)+1/(60+rank)
            ids = sorted(ranks,key=ranks.get,reverse=True)[:12]
            hits = [db.execute('SELECT body,url FROM passages WHERE rowid=?',(idx,)).fetchone() for idx in ids]
    except sqlite3.Error as exc:
        raise ValueError('Source index unavailable') from exc
    scores = rerank(query,[body for body,url in hits])
    order = range(len(hits)) if scores is None else np.argsort(-scores)
    results = {}
    for i in order:
        body,url = hits[i]
        if scores is not None and (not np.isfinite(scores[i]) or scores[i] < 0):
            continue
        if similarity is not None and similarity[ids[i]-1] < .42:
            continue
        if scores is None and similarity is None and len(set(terms)&set(re.findall(r'\w+',body.lower())))<2:
            continue
        results.setdefault(url,dict(title=body[:180],url=url,source=urlsplit(url).hostname,
            kind='Indexed source', published='', retrieval_method=('hybrid' if dense else 'lexical')+
            (' + cross-encoder' if scores is not None else '')))
    return list(results.values())[:5]
