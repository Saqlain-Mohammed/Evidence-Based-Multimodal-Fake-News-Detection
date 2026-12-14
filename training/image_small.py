"""Train a low-resolution specialist and reserve an extra CIFAKE replay set."""
import hashlib
import json
from zipfile import ZipFile
import numpy as np
import joblib
import pyarrow.parquet as pq
from sklearn.ensemble import ExtraTreesClassifier
from training.image_embeddings import ROOT,PACK
from training.image_frequency import features


def run(out,limit=15000):
    out.mkdir(exist_ok=False,parents=True)
    with ZipFile(PACK) as z:
        exclude = {r['sha256'] for r in json.loads(z.read('manifest.json')) if r['task']=='image'}
    rng = np.random.default_rng(817)
    for split,count in [('test',500),('train',limit)]:
        table = pq.read_table(ROOT/f'data/public/cifake/{split}.parquet')
        assert json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']==['FAKE','REAL']
        samples,targets,keys,counts = [],[],[],[0,0]
        for i in rng.permutation(len(table)):
            label = 1-table['label'][int(i)].as_py()
            if counts[label]>=count:
                continue
            raw = table['image'][int(i)].as_py()['bytes']
            key = hashlib.sha256(raw).hexdigest()
            if key in exclude:
                continue
            exclude.add(key)
            samples.append(features(raw))
            targets.append(label)
            keys.append(key)
            counts[label]+=1
            if len(keys)%5000==0:
                print(len(keys),flush=True)
            if min(counts)==count:
                break
        if min(counts)<count:
            raise ValueError('Insufficient distinct images')
        (out/f'{split}.json').write_text(json.dumps(keys))
        if split=='test':
            np.savez_compressed(out/'extra.npz',x=samples,y=targets)
        else:
            model=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=2,n_jobs=2,random_state=817)
            model.fit(samples,targets)
            joblib.dump(model,out/'small.joblib',compress=2)


if __name__=='__main__':
    run(ROOT/'artifacts/experiments/image-v2')
