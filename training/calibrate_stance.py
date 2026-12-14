"""Test calibration transfer from gold SciFact train rationales and MNLI neutral pairs."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"backend"),str(ROOT)]
from evidence_models import stance_scores, MODELS


def evaluate(y,p):
    pred=p.argmax(1)
    # An accepted directional statement is specifically support or contradiction.
    decisive=(p.max(1)>=.80)&(pred!=1)
    return dict(n=len(y),accuracy=accuracy_score(y,pred),log_loss=log_loss(y,p,labels=[0,1,2]),
                directional_coverage=float(decisive.mean()),directional_count=int(decisive.sum()),
                directional_precision=float((pred[decisive]==y[decisive]).mean()) if decisive.any() else None,
                confusion=confusion_matrix(y,pred,labels=[0,1,2]).tolist())


def main():
    with tarfile.open(ROOT/"data/public/scifact/data.tar.gz") as arc:
        read=lambda name:[json.loads(line) for line in arc.extractfile(f"data/{name}.jsonl")]
        corpus={str(r["doc_id"]):r["abstract"] for r in read("corpus")}
        train,dev=read("claims_train"),read("claims_dev")
    blocked_docs={d for r in dev for d in r["evidence"]}
    blocked_text={r["claim"].casefold() for r in dev}
    train=[r for r in train if not blocked_docs.intersection(r["evidence"]) and r["claim"].casefold() not in blocked_text]
    def gold(rows):
        return [((" ".join(corpus[doc][i] for i in anns[0]["sentences"]),r["claim"]),
                 0 if anns[0]["label"]=="SUPPORT" else 2)
                for r in rows for doc,anns in r["evidence"].items() if anns and anns[0]["sentences"]]
    def neutral(part, limit):
        rows=pq.read_table(ROOT/f"data/public/multinli/validation_{part}.parquet",columns=["premise","hypothesis","label"]).to_pylist()
        return [((r["premise"],r["hypothesis"]),1) for r in rows if r["label"]==1][:limit]
    sample=sorted(gold(train),key=lambda r:hashlib.sha256(str(r).encode()).digest())
    training=[r for label in (0,2) for r in [s for s in sample if s[1]==label][:80]]+neutral("matched",80)
    holdout=gold(dev)+neutral("mismatched",80)
    scores=lambda rows:stance_scores([r[0] for r in rows])
    p=scores(training)
    x=np.log(np.clip(p,1e-8,1))
    model=LogisticRegression(C=1,max_iter=300).fit(x,[r[1] for r in training])
    raw=scores(holdout)
    y=np.array([r[1] for r in holdout])
    recal=model.predict_proba(np.log(np.clip(raw,1e-8,1)))
    base,candidate=evaluate(y,raw),evaluate(y,recal)
    qualifies=(candidate["directional_precision"] is not None and candidate["directional_precision"]>=.9
               and candidate["directional_coverage"]>=.25 and candidate["log_loss"]<base["log_loss"])
    report=dict(training=len(training),raw=base,calibrated=candidate,passes_gate=bool(qualifies),
                scope="Gold scientific evidence plus genuine MNLI neutral pairs, document-disjoint across SciFact splits. Domain and label are correlated for neutral examples.")
    (ROOT/"evaluation/stance_calibration.json").write_text(json.dumps(report,indent=2)+"\n")
    if qualifies:
        (ROOT/"models/public/evidence_stance/calibration.json").write_text(json.dumps(dict(
            revision=MODELS["stance"][1],slopes=model.coef_.tolist(),intercepts=model.intercept_.tolist()),indent=2)+"\n")


if __name__=="__main__":
    main()
