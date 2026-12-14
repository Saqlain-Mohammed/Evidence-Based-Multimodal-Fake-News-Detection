"""External evidence retrieval and NLI diagnostics on the SciFact authors' dev split."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time

import joblib
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"backend"), str(ROOT)]
from evidence_models import encode_texts, stance_scores
from training.stance_features import encode


def run():
    path = ROOT/"data/public/scifact/data.tar.gz"
    if not path.exists():
        response = requests.get("https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz", timeout=60)
        response.raise_for_status()
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be":
        raise ValueError("Unexpected SciFact archive")
    with tarfile.open(path) as archive:
        read = lambda name: [json.loads(line) for line in archive.extractfile(f"data/{name}.jsonl")]
        corpus = {str(row["doc_id"]):row["abstract"] for row in read("corpus")}
        cases = read("claims_dev")
    labels, pairs, hits = [], [], {"lexical":[], "hybrid":[]}
    for case in cases:
        for doc, annotations in case["evidence"].items():
            abstract = corpus[doc]
            gold = {i for a in annotations for i in a["sentences"]}
            if not gold:
                continue
            claim = case["claim"]
            inputs = [claim, *abstract]
            tf = TfidfVectorizer(ngram_range=(1,2), stop_words="english").fit_transform(inputs)
            lex = (tf[1:] @ tf[0].T).toarray().ravel()
            vec = encode_texts(inputs)
            if vec is None:
                raise RuntimeError("Install pinned retrieval weights before benchmarking")
            semantic = vec[1:] @ vec[0]
            rank = lambda a: np.argsort(np.argsort(-a, kind="stable"), kind="stable")+1
            both = 1/(60+rank(lex)) + 1/(60+rank(semantic))
            for method, scores in (("lexical",lex),("hybrid",both)):
                hits[method].append(int(np.argmax(scores)) in gold)
            for a in annotations[:1]:
                pairs.append((" ".join(abstract[i] for i in a["sentences"]),claim))
                labels.append({"SUPPORT":0,"CONTRADICT":2}[a["label"]])
    base = joblib.load(ROOT/"models/public/evidence_stance/model.joblib")
    start = time.monotonic()
    old = base.predict(encode(pairs))
    baseline_time = time.monotonic()-start
    start = time.monotonic()
    probabilities = stance_scores(pairs)
    if probabilities is None:
        raise RuntimeError("Install pinned NLI weights before benchmarking")
    pred = probabilities.argmax(1)
    keep = probabilities.max(1) >= .80
    def diagnostics(p):
        return dict(accuracy=accuracy_score(labels,p), confusion=confusion_matrix(labels,p,labels=[0,1,2]).tolist())
    result = dict(split="SciFact official development; gold documents and separate gold-rationale relation task",
                  inputs=len(cases),gold_pairs=len(pairs), class_order=["support","neutral","contradiction"],
                  sentence_top1={k:float(np.mean(v)) for k,v in hits.items()}, lexical_stance=diagnostics(old),
                  bart_stance=diagnostics(pred), decisive_coverage=float(keep.mean()),
                  decisive_accuracy=float((pred[keep]==np.array(labels)[keep]).mean()),
                  baseline_seconds=baseline_time, bart_seconds=time.monotonic()-start)
    (ROOT/"evaluation/scifact_trial.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    run()
