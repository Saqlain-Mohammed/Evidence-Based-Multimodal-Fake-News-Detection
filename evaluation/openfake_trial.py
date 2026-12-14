"""Transfer the frozen CIFAKE models to a deterministic sample of OpenFake test previews."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
from collections import Counter

import joblib
import numpy as np
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
import torch
from torchvision.models import resnet50, ResNet50_Weights
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"backend"),str(ROOT)]
from workbench import artifact
from evaluation.reliability_metrics import measure

REV = "d55c35d7425ae688a161c5026000352e0e91d331"
DATA = ROOT/"data/public/openfake-previews"


def read_block(offset):
    marker=DATA/f"{offset}.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.5,
                      status_forcelist=(429,502,503,504))))
        params = dict(dataset="ComplexDataLab/OpenFake",config="core",split="test",offset=offset,length=4)
        r = session.get("https://datasets-server.huggingface.co/rows",params=params,timeout=35)
        r.raise_for_status()
        if r.headers.get("x-revision") != REV:
            raise ValueError("Dataset viewer revision changed; freeze a new trial")
        rows=[]
        for record in r.json()["rows"]:
            row=record["row"]
            reply=session.get(row["image"]["src"],timeout=30)
            reply.raise_for_status()
            key=hashlib.sha256(reply.content).hexdigest()
            Image.open(io.BytesIO(reply.content)).verify()
            (DATA/key).write_bytes(reply.content)
            rows.append(dict(id=row["row_id"],sha256=key,label=row["label"],model=row["model"]))
        marker.write_text(json.dumps(rows))
        return rows


def main():
    torch.set_num_threads(2)
    DATA.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        samples=sum(pool.map(read_block,np.linspace(0,91390,32,dtype=int).tolist()),[])
    samples=list({r["sha256"]:r for r in samples}.values())
    net, meta=artifact("image_ai")
    weights=ResNet50_Weights.IMAGENET1K_V2
    encoder=resnet50(weights=weights).eval()
    encoder.fc=torch.nn.Identity()
    transform=weights.transforms(crop_size=96,resize_size=112)
    head,cal=joblib.load(ROOT/"artifacts/detection-reliability/image_ai-resnet50.joblib")
    labels,base,candidate=[],[],[]
    with torch.inference_mode():
        for start in range(0,len(samples),8):
            rows=samples[start:start+8]
            frames=[]
            for row in rows:
                if row["label"] not in ("real","fake"):
                    raise ValueError("Unexpected image class "+row["label"])
                with Image.open(DATA/row["sha256"]) as im:
                    frames.append(np.asarray(im.convert("RGB").resize((32,32))))
                labels.append(int(row["label"]=="fake"))
            x=torch.tensor(np.stack(frames)).permute(0,3,1,2).float()/255
            base.extend(((net(x)+net(x.flip(-1)))/(2*meta["temperature"])).sigmoid().reshape(-1).tolist())
            z=head.decision_function(encoder(transform(x)).numpy())
            candidate.extend(cal.predict_proba(z[:,None])[:,1].tolist())
    report=dict(revision=REV,split="core/test; dataset viewer images",source_counts=dict(Counter(r["model"] for r in samples)),
                ids=[r["id"] for r in samples],baseline=measure(labels,base),candidate=measure(labels,candidate))
    (ROOT/"evaluation/openfake_trial.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
