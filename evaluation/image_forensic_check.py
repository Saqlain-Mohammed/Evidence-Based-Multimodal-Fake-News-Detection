"""Manipulation robustness and face-swap transfer. No threshold fitting."""
from pathlib import Path
from io import BytesIO
import json
import sys

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix,roc_auc_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
from training.forensic_features import features


def score(model,raw):
    decision=model['classifier'].decision_function(features(raw)[None]).reshape(-1,1)
    return float(model['calibration'].predict_proba(decision)[0,1])


def summarize(rows):
    y,p=np.array(rows).T
    return dict(n=len(y),accuracy=float(np.mean((p>=.5)==y)),auc=float(roc_auc_score(y,p)),
                confusion=confusion_matrix(y,p>=.5).tolist())


def main():
    model=joblib.load(ROOT/'models/public/image_manipulation/model.joblib')
    def test(folder):
        return [json.loads(s) for s in (ROOT/'data/prepared'/folder/'test.jsonl').read_text().splitlines()]
    rows=test('casia')
    output=dict(qualified=False,scope='CASIA test subset and one middle frame from each UADFV test clip')
    normal,compressed,faces=[],[],[]
    for label in [0,1]:
        group_ids=set()
        for row in sorted(rows,key=lambda r:r['sha256']):
            if row['label']!=label or row['group'] in group_ids:
                continue
            group_ids.add(row['group'])
            raw=Path(row['path']).read_bytes()
            normal.append([label,score(model,raw)])
            stream=BytesIO()
            with Image.open(BytesIO(raw)) as image:
                image.convert('RGB').save(stream,'JPEG',quality=75)
            compressed.append([label,score(model,stream.getvalue())])
            if len(group_ids)==100:
                break
    for row in test('uadfv'):
        cap=cv2.VideoCapture(row['path'])
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(cap.get(cv2.CAP_PROP_FRAME_COUNT))//2)
            ok,frame=cap.read()
            if not ok:
                raise ValueError('Undecodable test clip')
            faces.append([row['label'],score(model,cv2.imencode('.jpg',frame)[1].tobytes())])
        finally:
            cap.release()
    output.update(casia=summarize(normal),jpeg75=summarize(compressed),face_swap=summarize(faces))
    print(output)
    (ROOT/'artifacts/experiments/image-v53/forensics.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
