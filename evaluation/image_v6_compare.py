"""Replay both local image policies on the frozen 1,000-file V5.3 evaluation."""
import json
from hashlib import sha256
from backend.image_v6 import classify, THRESHOLD
from evaluation.image_v5 import BASE, HASH, metrics
from evaluation.image_v5_external import DATA
from training.image_v52 import metrics as selective_metrics
import numpy as np


def main():
    folder = BASE / 'image-v6'
    folder.mkdir(exist_ok=True)
    manifest = json.loads((DATA / 'unused.json').read_text())
    assert len({r['key'] for r in manifest}) == len(manifest) == 1000
    assert sum(r['label'] for r in manifest) == 500
    scores = folder / HASH
    scores.mkdir(exist_ok=True)
    rows, previous = [], []
    for i, item in enumerate(manifest, 1):
        key = item['key']
        path = scores / (key + '.json')
        raw = (DATA / key).read_bytes()
        if sha256(raw).hexdigest() != key:
            raise ValueError('Evaluation input changed')
        if not path.exists():
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(classify(raw)['model_score']))
            tmp.replace(path)
        rows.append(dict(label=item['label'], score=json.loads(path.read_text())))
        previous.append(json.loads((BASE/'image-v53'/'scores'/(key+'.json')).read_text())['model_score'])
        if i % 100 == 0:
            print(i, flush=True)
    labels = np.array([r['label'] for r in rows])
    policy = json.loads((BASE/'image-v53'/'policy.json').read_text())
    result = dict(v6=metrics(rows, THRESHOLD),
                  v53=selective_metrics(labels, np.array(previous), policy['low'], policy['high']),
                  v53_forced=selective_metrics(labels, np.array(previous), .5, .5),
                  scope='Previously evaluated collection. Generator and source independence unverified.')
    (folder/'paired.json').write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == '__main__':
    main()
