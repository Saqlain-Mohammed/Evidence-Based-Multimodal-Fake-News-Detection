"""Additional transfer check on V4-reserved generators, excluded from V5.1 fitting."""
import json
from io import BytesIO
from PIL import Image
from zipfile import ZipFile
from pathlib import Path
from hashlib import sha256
import numpy as np
import joblib
from training.image_v52 import transform, descriptors, combined, metrics
from evaluation.image_v5 import BASE,load,score
from evaluation.image_v3_cpu import SmallDetector
from training.image_v51_fit import predict


def main():
    import torch
    torch.set_num_threads(3)
    out=BASE/'image-v52'
    cache=out/'transfer'
    cache.mkdir(exist_ok=True)
    with ZipFile(Path.home()/'Downloads/ClaimVen-Image-V51.zip') as z:
        exclude={r['key'] for r in json.loads(z.read('scores.json'))}
        old=json.loads(z.read('fusion.json'))
    exclude.update(r['key'] for r in json.loads((BASE/'image-v5/transfer.json').read_text())['predictions'])
    exclude.update(json.loads((out/'specialist-keys.json').read_text()))
    exclude.update(r[0] for r in json.loads((BASE/'image-v3-manifest.json').read_text()))
    exclude.update(r['key'] for r in json.loads((BASE/'image-v51/pilot-plan.json').read_text()))
    manifest=json.loads((BASE/'image-v4/val.json').read_text())
    jobs=[]
    for g,count in [('Real',60),('Midjourney',30),('Wukong',30)]:
        chosen=sorted((r for r in manifest if r[1]==g and r[2]=='holdout' and r[-1] not in exclude),
                      key=lambda r:sha256(('cv52'+r[-1]).encode()).digest())[:count]
        if len(chosen)!=count:
            raise ValueError('Insufficient samples')
        for i,(name,source,_,y,key) in enumerate(chosen):
            jobs.append(dict(name=name,key=key,label=y,source=g,mode=['native','jpeg','screen','enlarged','tiny'][i%5]))
    if len({r['key'] for r in jobs})!=120:
        raise ValueError('Duplicate data')
    (out/'transfer-plan.json').write_text(json.dumps(jobs))
    tiny,large=None,None
    rows=[]
    with ZipFile(BASE/'image-v4/val.zip') as z:
        for i,j in enumerate(jobs,1):
            path=cache/(j['key']+'.json')
            if not path.exists():
                if tiny is None:
                    tiny,large=SmallDetector(),load()
                raw=transform(z.read(j['name']),j['mode'])
                vector=descriptors(raw)
                with Image.open(BytesIO(raw)) as image:
                    side=min(image.size)
                row=dict(j,x=vector.tolist(),side=side,
                         v3=float(tiny(raw)),detectra=score(large,raw))
                path.write_text(json.dumps(row))
            row=json.loads(path.read_text())
            if any(row[k]!=v for k,v in j.items()):
                raise ValueError('Wrong cache')
            rows.append(row)
            if i%20==0:
                print(i,flush=True)
    path=out/'full/candidate.joblib'
    if not path.exists():
        return
    small,head,lo,hi=joblib.load(path)
    x=np.array([r['x'] for r in rows])
    y=np.array([r['label'] for r in rows])
    p=head.predict_proba(combined(rows,x,small))[:,1]
    before=np.array([predict(old,r)['score'] for r in rows])
    result=dict(qualified=False,scope='120 V4 holdout files excluded from V5.1 and V5.2 training',
                v51=metrics(y,before,old['low'],old['high']),v52=metrics(y,p,lo,hi),forced=metrics(y,p,.5,.5),modes={})
    for mode in sorted({r['mode'] for r in rows}):
        m=np.array([r['mode']==mode for r in rows])
        result['modes'][mode]=metrics(y[m],p[m],lo,hi)
    (out/'full/transfer.json').write_text(json.dumps(result,indent=2))
    print(result['v51'],result['v52'])


if __name__=='__main__':
    main()
