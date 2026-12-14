"""Frozen second half of the public collection. No model fitting."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import time
import torch

from evaluation.image_v5_external import DATA,fetch,REPO,REV
from evaluation.image_v5 import BASE
from evaluation.image_v52_predict import Candidate
from evaluation.image_v5_overlap import fingerprint
from training.image_v52 import metrics
import numpy as np


def obtain(row):
    for attempt in range(4):
        try:
            if fetch(row):
                return
        except (OSError,TimeoutError):
            pass
        time.sleep(3*(attempt+1))
    raise RuntimeError('Retry the download for '+row['name'])


def manifest():
    import requests
    file=DATA/'unused.json'
    if not file.exists():
        response=requests.get(f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true',timeout=30)
        response.raise_for_status()
        seen={r['key'] for r in json.loads((DATA/'manifest.json').read_text())}
        extra=[]
        for item in response.json()['siblings']:
            name=item['rfilename']
            if name.endswith('.jpg') and item['lfs']['sha256'] not in seen:
                key=item['lfs']['sha256']
                seen.add(key)
                extra.append(dict(key=key,label=int('/ai/' in name),name=name))
        file.write_text(json.dumps(sorted(extra,key=lambda r:r['key'])))
    return json.loads(file.read_text())


def main():
    torch.set_num_threads(4)
    out=BASE/'image-v53'
    out.mkdir(exist_ok=True)
    rows=manifest()
    old=json.loads((DATA/'manifest.json').read_text())
    assert len(rows)==1000 and sum(r['label'] for r in rows)==500
    assert len({r['key'] for r in rows+old})==2000
    policy=json.loads((out/'policy.json').read_text())
    if sha256((BASE/'image-v52/full/candidate.joblib').read_bytes()).hexdigest()!=policy['model_sha256']:
        raise ValueError('Unexpected model')
    model=Candidate()
    dest=out/'scores'
    dest.mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        for i,(r,_) in enumerate(zip(rows,pool.map(obtain,rows)),1):
            raw=(DATA/r['key']).read_bytes()
            if sha256(raw).hexdigest()!=r['key']:
                raise ValueError('Hash mismatch')
            path=dest/(r['key']+'.json')
            if not path.exists():
                result=dict(model.inspect(raw),phash=fingerprint(raw))
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(result))
                tmp.replace(path)
            r.update(json.loads(path.read_text()))
            if i%50==0:
                print(i,flush=True)
    _,_,lo,hi=model.bundle
    y=np.array([r['label'] for r in rows])
    p=np.array([r['model_score'] for r in rows])
    seen=[fingerprint((DATA/r['key']).read_bytes()) for r in old]
    pairs=0
    for r in rows:
        pairs+=sum((v^r['phash']).bit_count()<=5 for v in seen)
        seen.append(r['phash'])
    report=dict(qualified=False,scope='New files, familiar collection, pretraining overlap unknown',near_pairs=pairs,
                forced=metrics(y,p,.5,.5),v52=metrics(y,p,lo,hi),
                v53=metrics(y,p,policy['low'],policy['high']))
    (out/'external.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    main()
