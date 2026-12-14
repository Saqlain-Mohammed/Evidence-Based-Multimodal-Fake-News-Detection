"""Isolated SemEval Task 8 trial. Never replaces a deployed checkpoint."""
import hashlib
import json
from pathlib import Path
import re
import time

import joblib
import pandas as pd
import requests
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from evaluation.reliability_metrics import measure

ROOT = Path(__file__).resolve().parents[1]
REV = "509a1a6a33f9ee7b0c48f9d27334086d3d8905c4"
HASHES = {"train":"17d06e6b38a4e8668a0a42ce6d1f8ffebd96d0f02e5c745f62590d9e15b68bc5",
          "dev":"57937bcd9a633fe2dd848a84d425250e098d8292099ac08ef5493509f43a0c0d",
          "test":"c4c844ecb40ec602f55b2bb9476a24d3cf1e915a55a765415d4d9d562a8cb784"}


def data(split):
    path = ROOT / "data/public/semeval" / (split + ".parquet")
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        url = f"https://huggingface.co/datasets/d0rj/SemEval2024-task8/resolve/{REV}/subtaskA_monolingual/{split}-00000-of-00001.parquet"
        with requests.get(url, timeout=(10, 90), stream=True) as r, path.with_suffix(".part").open("wb") as out:
            r.raise_for_status()
            for block in r.iter_content(262144):
                out.write(block)
        path.with_suffix(".part").replace(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != HASHES[split]:
            raise ValueError(f"Unrecognized {split} dataset")
    frame = pd.read_parquet(path).dropna(subset=["text", "label"])
    frame["family"] = frame.text.map(lambda s: " ".join(re.findall(r"\w+", s.casefold())[:35]))
    return frame[frame.family.str.len() > 30].drop_duplicates("family", keep=False)


def main():
    # Freeze official Outfox test before fitting. Exclude shared prefixes across partitions.
    test, val, train = [data(s) for s in ("test", "dev", "train")]
    val = val[~val.family.isin(test.family)]
    train = train[~train.family.isin(set(test.family) | set(val.family))]
    sample = lambda df, n: df.groupby("label", group_keys=False).sample(n=n, random_state=311)
    train, val, test = sample(train, 5000), sample(val, 800), sample(test, 1000)
    out = ROOT / "artifacts/detection-reliability"
    out.mkdir(parents=True, exist_ok=True)
    baseline = joblib.load(ROOT / "models/public/ai_text/model.joblib")["model"]
    estimator = clone(baseline.estimator.estimator)
    estimator.fit(train.text, train.label)
    candidate = CalibratedClassifierCV(FrozenEstimator(estimator), method="sigmoid").fit(val.text, val.label)
    joblib.dump(candidate, out / "semeval-text.joblib", compress=3)
    result = dict(revision=REV, dataset_sha256=HASHES, train=len(train), calibration=len(val),
                  holdout_digest=hashlib.sha256("\n".join(test.family).encode()).hexdigest(),
                  generator_counts=test.model.value_counts().to_dict(), results={})
    for name, model in (("hc3", baseline), ("semeval", candidate)):
        start = time.monotonic()
        result["results"][name] = {"document":measure(test.label, model.predict_proba(test.text)[:, 1]),
            "first_50_words":measure(test.label, model.predict_proba(test.text.str.split().str[:50].str.join(" "))[:, 1]),
            "elapsed_s":round(time.monotonic()-start, 2)}
    (ROOT/"evaluation/semeval_trial.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
