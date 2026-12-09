"""Research-only full-synthesis clip trial using the pinned FakeParts manifest."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import quote

import joblib
import numpy as np
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"backend"),str(ROOT)]
from evaluation.reliability_metrics import measure
from training.temporal_features import describe
from workbench import decode_video, artifact

REV = "2ee8f98a94ef41e25cf548b6763570d125ce0f5d"
BASE = f"https://huggingface.co/datasets/hi-paris/FakeParts/resolve/{REV}/"
DATA = ROOT/"data/public/fakeparts"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def manifest():
    DATA.mkdir(parents=True,exist_ok=True)
    path = DATA/"metadata.jsonl"
    if not path.exists():
        r = requests.get(BASE+path.name, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    selected = {}
    plan = {"train":(["cogvidx","hunyuanvid"],32), "val":(["ltx_video"],16), "test":(["mochi1","sora_720p"],24)}
    for i,(split,(methods,n)) in enumerate(plan.items()):
        selected[split] = []
        for method in ["youtube_vos_2019",*methods]:
            pool = []
            for row in rows:
                family = Path(row["file_name"]).stem
                if row["method"] == method and row["task"] in {"real","t2v"} and int(digest(family),16)%3 == i:
                    pool.append(row)
            count = n if method=="youtube_vos_2019" else n//len(methods)
            selection = sorted(pool,key=lambda r:digest(r["sample_id"]))[:count]
            if len(selection)!=count:
                raise ValueError(f"Missing clips for {method}")
            selected[split].extend(selection)
    return selected


def acquire(row):
    path = DATA/(digest(row["sample_id"])+".mp4")
    if not path.exists():
        # The public tree uses these directory aliases in this dataset revision.
        relative = row["file_name"]
        for recorded, directory in {"cogvidx":"cogvideox","hunyuanvid":"hunyuanvideo","mochi1":"mochi"}.items():
            relative = relative.replace(f"/{recorded}/",f"/{directory}/")
        url = BASE+quote(relative)
        for attempt in range(3):
            try:
                with requests.get(url,timeout=(10,35),stream=True) as r:
                    r.raise_for_status()
                    with path.with_suffix(".part").open("wb") as out:
                        for chunk in r.iter_content(65536):
                            out.write(chunk)
                            if out.tell()>24_000_000:
                                raise ValueError("Clip exceeds trial budget")
                path.with_suffix(".part").replace(path)
                break
            except requests.RequestException:
                if attempt==2:
                    raise
    return path


def main():
    import torch
    torch.set_num_threads(2)
    splits = manifest()
    all_rows = sum(splits.values(), [])
    with ThreadPoolExecutor(max_workers=5) as pool:
        paths = dict(zip([r["sample_id"] for r in all_rows],pool.map(acquire,all_rows)))
    # Remove every copy of repeated bytes before fitting, including cross-split copies.
    from collections import Counter
    digests = {key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in paths.items()}
    counts = Counter(digests.values())
    splits = {split:[r for r in rows if counts[digests[r["sample_id"]]] == 1]
              for split,rows in splits.items()}
    network, model_meta = artifact("video")
    previously_seen = set()
    def features(part):
        feats,labels,old = [],[],[]
        hashes = set()
        with torch.inference_mode():
            for row in splits[part]:
                path = paths[row["sample_id"]]
                fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
                if fingerprint in hashes or fingerprint in previously_seen:
                    raise ValueError("Duplicate clip")
                hashes.add(fingerprint)
                frames,_ = decode_video(path)
                feats.append(describe(frames))
                labels.append(int(row["label"]=="fake"))
                batch = frames[None]
                z = (network(batch)+network(batch.flip(-1)))/(2*model_meta["temperature"])
                old.append(z.sigmoid().item())
        previously_seen.update(hashes)
        return np.stack(feats),labels,old
    tr,y,_ = features("train")
    va,vy,_ = features("val")
    clf = make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight="balanced",random_state=42)).fit(tr,y)
    cal = LogisticRegression().fit(clf.decision_function(va)[:,None],vy)
    tx,ty,base = features("test")
    p = cal.predict_proba(clf.decision_function(tx)[:,None])[:,1]
    result = dict(dataset="FakeParts", revision=REV, sample_ids={s:[r["sample_id"] for r in rs] for s,rs in splits.items()},
                  train=len(y),calibration=len(vy), duplicate_members_removed=sum(n for n in counts.values() if n>1),
                  baseline_face_detector=measure(ty,base),temporal_candidate=measure(ty,p),
                  limitations="Small source cohort; generator-disjoint evaluation. Real clips share the YouTube-VOS distribution across splits. Camera frame cadence may confound detection.")
    (ROOT/"evaluation/generated_video_trial.json").write_text(json.dumps(result,indent=2)+"\n")
    target=ROOT/"artifacts/detection-reliability/generated-video.joblib"
    target.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(classifier=clf,calibration=cal),target)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
