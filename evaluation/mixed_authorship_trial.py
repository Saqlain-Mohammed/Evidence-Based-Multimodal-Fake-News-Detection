"""Train a boundary candidate on the official SemEval Task 8 subtask C split."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import requests
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
REV = "509a1a6a33f9ee7b0c48f9d27334086d3d8905c4"
HASHES = {
    "train":"2b166d373013d57616f4e4eb3e2f17225fadb7133914a432f435bd6db727d2cc",
    "dev":"ca0a8183188e27bd9940250d8f680f4a79f877a5b725726e4d719ccc76cf78d4",
    "test":"5b4fd8f664cb1bf117247e7bc6e675ed72bd1a5408ab1a8c6aeac1ea1169f1ac",
}


def examples(part, limit):
    path = ROOT/"data/public/semeval"/f"mixed-{part}.parquet"
    if not path.exists():
        url = f"https://huggingface.co/datasets/d0rj/SemEval2024-task8/resolve/{REV}/subtaskC/{part}-00000-of-00001.parquet"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[part]:
        raise ValueError(f"Unexpected revision for {part}")
    by_family = {}
    for row in pq.read_table(path).to_pylist():
        words = row["text"].split()
        label = int(row["label"])
        if len(words) >= 50 and 0 <= label < len(words):
            digest = hashlib.sha256(" ".join(words[:20]).casefold().encode()).hexdigest()
            by_family.setdefault(digest, (words, label))
    return dict(sorted(by_family.items())[:limit])


def describe(model, words):
    # Candidate boundaries at 8-word intervals. Index 0 represents fully generated.
    indexes = np.r_[0, np.arange(8, len(words)-7, 8)]
    left = [" ".join(words[max(0, i-48):i]) for i in indexes]
    right = [" ".join(words[i:i+48]) for i in indexes]
    probs = model.predict_proba(left+right)[:, list(model.classes_).index(1)]
    a, b = np.split(probs, 2)
    x = np.column_stack((a, b, b-a, indexes/len(words), indexes==0))
    return indexes, x


def main():
    train, dev, test = (examples("train",700),examples("dev",200),examples("test",500))
    train = {k:v for k,v in train.items() if k not in dev and k not in test}
    dev = {k:v for k,v in dev.items() if k not in test}
    path = ROOT/"artifacts/detection-reliability"
    # Subtask A and C share some upstream corpora. Train A's detector is therefore
    # excluded from this trial. HC3 is a separately acquired, older Q&A corpus.
    model = joblib.load(ROOT/"models/public/ai_text/model.joblib")["model"]
    def rows(part):
        return [(label,len(words),*describe(model,words)) for words,label in part.values()]
    train_rows, dev_rows, test_rows = map(rows, (train,dev,test))
    features = np.concatenate([x for _,_,_,x in train_rows])
    targets = np.concatenate([np.arange(len(i))==np.argmin(abs(i-y)) for y,_,i,_ in train_rows])
    verifier = LogisticRegression(class_weight="balanced",random_state=42).fit(features,targets)

    def metrics(data, method):
        actual=np.array([y for y,_,_,_ in data])
        predicted=np.array([method(size,index,x) for _,size,index,x in data])
        errors=np.abs(actual-predicted)
        return dict(n=len(data),mixed=int((actual>0).sum()),fully_generated=int((actual==0).sum()),
                    mean_absolute_error_words=float(errors.mean()),within_20_words=float((errors<=20).mean()),
                    mixed_mae=float(errors[actual>0].mean()),fully_generated_exact=float((predicted[actual==0]==0).mean()))
    methods = {"midpoint":lambda n,i,x:n//2, "hc3_largest_transition":lambda n,i,x:i[np.argmax(x[:,2])],
               "learned_boundary":lambda n,i,x:i[np.argmax(verifier.decision_function(x))]}
    report=dict(revision=REV,train=len(train),development=len(dev),
                development_results={k:metrics(dev_rows,m) for k,m in methods.items()},
                holdout_results={k:metrics(test_rows,m) for k,m in methods.items()},
                scope="One human-to-machine switch or fully generated. No pure human submissions or multiple switches.")
    (ROOT/"evaluation/mixed_authorship_trial.json").write_text(json.dumps(report,indent=2)+"\n")
    path.mkdir(parents=True,exist_ok=True)
    joblib.dump(verifier,path/"mixed-boundary.joblib")


if __name__=="__main__":
    main()
