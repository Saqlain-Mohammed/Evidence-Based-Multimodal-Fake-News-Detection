"""Fixed ImageNet feature probes for CIFAKE images and UADFV temporal clips."""
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torchvision.models import resnet50, ResNet50_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"backend"), str(ROOT)]
from workbench import artifact, decode_video
from evaluation.reliability_metrics import measure
from training.temporal_features import describe


def collect_images():
    sets = {"train":[], "val":[], "test":[]}
    seen = set()
    for partition in ("test", "train"):
        rows = pq.read_table(ROOT/f"data/public/cifake/{partition}.parquet").to_pylist()
        rows.sort(key=lambda r: hashlib.sha256(r["image"]["bytes"]).digest())
        for row in rows:
            raw = row["image"]["bytes"]
            digest = hashlib.sha256(raw).digest()
            if digest in seen:
                continue
            seen.add(digest)
            split = "test" if partition=="test" else "val" if digest[-1] % 5 == 0 else "train"
            label = 1-row["label"]
            limit = 320 if split == "train" else 96
            if sum(ex[1]==label for ex in sets[split]) >= limit:
                continue
            image = np.array(Image.open(io.BytesIO(raw)).convert("RGB").resize((32,32)))
            sets[split].append((torch.from_numpy(image).permute(2,0,1).float()[None]/255, label))
    return sets


def collect_video():
    sets, groups = {}, set()
    for split in ("train","val","test"):
        rows = [json.loads(l) for l in (ROOT/f"data/prepared/uadfv/{split}.jsonl").read_text().splitlines()]
        current = {r["group"] for r in rows}
        if groups & current:
            raise ValueError("Video source overlaps partitions")
        groups |= current
        sets[split] = [(decode_video(row["path"])[0],row["label"]) for row in rows]
    return sets


def run(task):
    torch.set_num_threads(3)
    weights = ResNet50_Weights.IMAGENET1K_V2
    encoder = resnet50(weights=weights).eval()
    encoder.fc = torch.nn.Identity()
    transform = weights.transforms(crop_size=96,resize_size=112)
    network, metadata = artifact(task)
    sets = collect_images() if task == "image_ai" else collect_video()
    def extract(rows):
        features, previous, labels = [], [], []
        with torch.inference_mode():
            for start in range(0,len(rows),8):
                batch = rows[start:start+8]
                frames = torch.stack([r[0] for r in batch])
                inputs = frames[:,0] if task=="image_ai" else frames
                logits = (network(inputs)+network(inputs.flip(-1)))/2
                previous.extend((logits/metadata["temperature"]).sigmoid().reshape(-1).tolist())
                # In video use ordered frames, residuals and temporal feature differences.
                views = frames if task=="image_ai" else frames[:,::4]
                emb = encoder(transform(views.flatten(0,1))).reshape(len(batch),views.shape[1],-1)
                representation = emb.mean(1).numpy()
                if task=="video":
                    representation=np.concatenate((representation,emb.diff(dim=1).abs().mean(1).numpy(),
                                                   np.stack([describe(row[0]) for row in batch])),axis=1)
                features.extend(representation)
                labels.extend(row[1] for row in batch)
        return np.array(features), np.array(labels), previous
    start = time.monotonic()
    train, labels, _ = extract(sets["train"])
    val, targets, _ = extract(sets["val"])
    head = make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=500,random_state=42)).fit(train,labels)
    calibration = LogisticRegression().fit(head.decision_function(val)[:,None],targets)
    x,y,baseline = extract(sets["test"])
    candidate = calibration.predict_proba(head.decision_function(x)[:,None])[:,1]
    trial = dict(task=task, encoder=weights.name, n_train=len(labels), n_calibration=len(targets),
                 local_test_only=True, baseline=measure(y,baseline), candidate=measure(y,candidate),
                 elapsed_s=round(time.monotonic()-start,2))
    (ROOT/f"evaluation/{task}_transfer_trial.json").write_text(json.dumps(trial,indent=2)+"\n")
    out = ROOT/"artifacts/detection-reliability"
    out.mkdir(exist_ok=True,parents=True)
    joblib.dump((head, calibration), out/f"{task}-resnet50.joblib")


if __name__ == "__main__":
    for task in ("video","image_ai"):
        run(task)
