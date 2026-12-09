"""Claim-to-source retrieval over human-annotated AVeriTeC development answers."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"backend"),str(ROOT)]
from evidence_models import encode_texts
from training.prepare_review_index import records, original_url


def run():
    rows=records("dev")
    documents={}
    cases=[]
    for r in rows:
        urls=set()
        for question in r["questions"] or []:
            for a in question["answers"] or []:
                url=original_url(a["source_url"])
                passage=(a["answer"] or "").strip()
                if url.startswith(("https://","http://")) and len(passage.split()) >= 5:
                    documents.setdefault((url,passage),len(documents))
                    urls.add(url)
        if urls:
            cases.append((r["claim"],urls))
    texts=[key[1] for key in documents]
    urls=[key[0] for key in documents]
    claims=[claim for claim,_ in cases]
    vec=TfidfVectorizer(ngram_range=(1,2),stop_words="english")
    corpus=vec.fit_transform(texts)
    lexical=(vec.transform(claims) @ corpus.T).toarray()
    start=time.monotonic()
    dense=encode_texts(texts)
    if dense is None:
        raise RuntimeError("Provision the pinned MiniLM model before running")
    semantic=encode_texts(claims) @ dense.T
    results=defaultdict(list)
    for i,(_,gold) in enumerate(cases):
        rank=lambda v:np.argsort(np.argsort(-v,kind="stable"),kind="stable")+1
        fused=1/(60+rank(lexical[i]))+1/(60+rank(semantic[i]))
        for name,v in (("lexical",lexical[i]),("semantic",semantic[i]),("hybrid",fused)):
            top=list(dict.fromkeys(urls[j] for j in np.argsort(-v,kind="stable")))[:5]
            count=len(set(top)&gold)
            results[name].append((int(top[0] in gold),count/len(top),count/len(gold)))
    report=dict(dataset="AVeriTeC official dev; source ranking within pooled annotated answers",
                claims=len(cases),claims_without_usable_source=len(rows)-len(cases),passages=len(texts),
                unique_urls=len(set(urls)),semantic_elapsed_s=round(time.monotonic()-start,2),
                methods={k:dict(zip(["source_hit_at_1","source_precision_at_5","source_recall_at_5"],
                                    np.mean(v,axis=0))) for k,v in results.items()},
                scope="Known evidence pool. Links are annotated references; internet search, link availability and verdicts are evaluated separately.")
    (ROOT/"evaluation/averitec_trial.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run()
