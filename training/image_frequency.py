"""CPU frequency and residual baseline. Keep the external OpenFake set out of training."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def features(raw):
    pixels = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError('Invalid image')
    rgb = cv2.resize(pixels,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    gray = cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    spectrum = np.log1p(np.abs(np.fft.rfft2(gray-gray.mean())))
    vector = []
    for plane in (*cv2.split(rgb),gray):
        noise = plane-cv2.GaussianBlur(plane,(3,3),0)
        for signal in (plane,noise,np.diff(plane,axis=0),np.diff(plane,axis=1)):
            vector.extend([signal.mean(),signal.std(),np.abs(signal).mean(),
                           np.mean(signal**3),np.mean(signal**4)])
        for shift in (1,2,4,8):
            vector.extend([(noise[:,shift:]*noise[:,:-shift]).mean(),
                           (noise[shift:]*noise[:-shift]).mean()])
    vector.extend(cv2.resize(spectrum[:16,:16],(8,8),interpolation=cv2.INTER_AREA).flatten())
    return vector


def run(out, limit=5000):
    cv2.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=False)
    with ZipFile(ROOT/'artifacts/colab/bundle/public.zip') as archive:
        rows = [r for r in json.loads(archive.read('manifest.json')) if r['task']=='image']
        exclude = {r['sha256'] for r in rows if r['split']!='train'}
        table = pq.read_table(ROOT/'data/public/cifake/train.parquet')
        names = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
        if names != ['FAKE','REAL']:
            raise ValueError('Unexpected class order')
        x,y,counts = [],[],[0,0]
        for i in np.random.default_rng(311).permutation(len(table)):
            label = 1-table['label'][int(i)].as_py()
            if counts[label]>=limit:
                continue
            raw = table['image'][int(i)].as_py()['bytes']
            key = hashlib.sha256(raw).hexdigest()
            if key in exclude:
                continue
            exclude.add(key)
            x.append(features(raw))
            y.append(label)
            counts[label]+=1
            if min(counts)==limit:
                break
        if min(counts)<limit:
            raise ValueError('Insufficient distinct images')
        model = ExtraTreesClassifier(n_estimators=120,min_samples_leaf=3,n_jobs=2,random_state=311)
        model.fit(x,y)
        joblib.dump(model,out/'image.joblib',compress=2)
        result = dict(training=len(y),qualified=False,regression={})
        for source in ['CIFAKE','OpenFake','combined']:
            tests = [r for r in rows if r['split']=='regression' and source in (r['source'],'combined')]
            truth = np.array([r['label'] for r in tests])
            scores = model.predict_proba([features(archive.read(r['path'])) for r in tests])[:,1]
            pred = scores>=.5
            result['regression'][source] = dict(n=len(tests),accuracy=float((pred==truth).mean()),
                recall=float(pred[truth==1].mean()),fpr=float(pred[truth==0].mean()),
                auc=float(roc_auc_score(truth,scores)))
        (out/'report.json').write_text(json.dumps(result,indent=2))
        print(result)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    run(parser.parse_args().output)
