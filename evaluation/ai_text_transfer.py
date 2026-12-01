"""Source-disjoint Ghostbuster transfer test. Run from repository root after downloading the pinned corpora."""
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/public/ghostbuster"
MODEL = ROOT / "models/public/ai_text"
REVISIONS = {
    "essay": "46156ee2984b883a9506275ef52227af2a2e54b0",
    "wp": "4cb95bc1e6eb5e92493a6c62f7e1f99aee5d42db",
    "reuter": "e0435c37bb8dade24fb98f330209c6c54d2eb0c6",
}


def load(domain):
    path = DATA / f"{domain}.parquet"
    if not path.exists():
        import requests
        DATA.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/acmc/ghostbuster_{domain}/resolve/{REVISIONS[domain]}/data/train-00000-of-00001.parquet"
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    frame = pd.read_parquet(path, columns=["text", "generated", "model"])
    return frame.drop_duplicates("text").sample(frac=1, random_state=42)


def measure(model, texts, labels):
    scores = model.predict_proba(texts)[:, 1]
    flags = scores >= .90
    return dict(n=len(labels), human=int(sum(~labels)), generated=int(sum(labels)),
                false_positive_rate=float(flags[~labels].mean()), recall=float(flags[labels].mean()),
                brier=float(brier_score_loss(labels, scores)),
                decisive_coverage=float(((scores <= .10) | flags).mean()))


def main():
    train, valid, test = (load(domain) for domain in ("essay", "wp", "reuter"))
    test_text = set(test.text)
    valid = valid[~valid.text.isin(test_text)]
    train = train[~train.text.isin(test_text | set(valid.text))]
    baseline = joblib.load(MODEL / "model.joblib")["model"]
    candidate = clone(baseline.estimator.estimator)
    candidate.fit(train.text, train.generated.astype(int))
    calibrated = CalibratedClassifierCV(FrozenEstimator(candidate), method="sigmoid")
    calibrated.fit(valid.text, valid.generated.astype(int))
    labels = test.generated.to_numpy(dtype=bool)
    short = [" ".join(text.split()[:50]) for text in test.text]
    human = test.loc[~labels, "text"].tolist()
    ai = test.loc[labels, "text"].tolist()
    mixed = [" ".join(a.split()[:50] + b.split()[:50]) for a, b in zip(human, ai)]
    report = dict(revisions=REVISIONS, train="essay", calibration="wp", holdout="reuter",
                  holdout_sha256=hashlib.sha256((DATA/"reuter.parquet").read_bytes()).hexdigest(),
                  seed=42, generators=test.model.value_counts().to_dict(), results={})
    for name, model in [("deployed", baseline), ("candidate", calibrated)]:
        scores = model.predict_proba(mixed)[:, 1]
        report["results"][name] = dict(article=measure(model, test.text, labels),
            short_excerpt=measure(model, short, labels),
            mixed_splices=dict(n=len(mixed), inconclusive_rate=float(((scores > .10) & (scores < .90)).mean())))
    (MODEL/"transfer_eval.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(report["results"], flush=True)


if __name__ == "__main__":
    main()
