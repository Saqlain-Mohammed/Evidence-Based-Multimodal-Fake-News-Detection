"""Evaluate fixed media candidates against deployed checkpoints on their original held-out sets."""
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]
from workbench import artifact, decode_video
from training.train_public import metrics
from training.train_audio_official import load_part


def mirror_scores(task, batches):
    net, blob = artifact(task)
    labels, before, after = [], [], []
    with torch.inference_mode():
        for x, y in batches:
            logits = net(x) / blob["temperature"]
            mirror = net(x.flip(-1)) / blob["temperature"]
            labels.extend(y)
            before.extend(logits.sigmoid().tolist())
            after.extend(((logits + mirror) / 2).sigmoid().tolist())
    return labels, before, after


def images():
    path = ROOT / "data/public/cifake/test.parquet"
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        rows = batch.to_pylist()
        pixels = [np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").resize((32,32))) for r in rows]
        yield torch.from_numpy(np.stack(pixels)).permute(0,3,1,2).float()/255, [1-r["label"] for r in rows]


def videos():
    for line in (ROOT/"data/prepared/uadfv/test.jsonl").read_text().splitlines():
        row = json.loads(line)
        frames, _ = decode_video(row["path"])
        yield frames.unsqueeze(0), [row["label"]]


def audio():
    train, y, _ = load_part("train")
    val, vy, _ = load_part("val")
    classifier = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=400, random_state=42))
    classifier.fit(train, y)
    calibration = LogisticRegression().fit(classifier.decision_function(val).reshape(-1,1), vy)
    test, labels, _ = load_part("test")
    candidate = dict(classifier=classifier, calibration=calibration)
    def score(model):
        return model["calibration"].predict_proba(model["classifier"].decision_function(test).reshape(-1,1))[:,1]
    return (labels, score(artifact("audio")), score(candidate)), candidate


def evaluate(task, scores):
    labels, baseline, candidate = map(np.asarray, scores)
    def measure(p):
        report = metrics(labels,p)
        report.update(false_positive_rate=float((p[labels==0]>=.5).mean()), recall=float((p[labels==1]>=.5).mean()))
        return report
    a,b = measure(baseline),measure(candidate)
    passed = b["false_positive_rate"] < a["false_positive_rate"] and b["recall"] >= a["recall"]-.01 and b["macro_f1"] > a["macro_f1"] and b["brier"] <= a["brier"]
    report = dict(task=task, baseline=a, candidate=b, passes_gate=bool(passed))
    print(task, report, flush=True)
    (ROOT/"models/public"/task/"candidate_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    return passed


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        evaluate("image_ai", mirror_scores("image_ai", images()))
        evaluate("video", mirror_scores("video", videos()))
        scores, model = audio()
        if evaluate("audio", scores):
            joblib.dump(model, ROOT/"artifacts/audio-release-candidate.joblib", compress=3)
