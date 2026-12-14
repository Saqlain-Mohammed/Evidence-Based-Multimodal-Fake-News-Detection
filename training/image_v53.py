"""Freeze a stricter false-alarm policy for the V5.2 model, using calibration only."""
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import joblib
from evaluation.image_v5 import BASE
from training.image_v52 import combined, metrics


def policy(y,scores):
    real=np.sort(scores[y==0])
    ai=np.sort(scores[y==1])
    if min(len(real),len(ai))<100 or not np.isfinite(scores).all():
        raise ValueError('Invalid calibration set')
    # Reserve margin below 5% false flags. Permit up to 10% AI misses in calibration.
    high=max(.5,float(real[-1-int(.035*len(real))]))
    low=min(.5,float(ai[int(.10*len(ai))]))
    return low,high


def main():
    folder=BASE/'image-v52/full'
    out=BASE/'image-v53'
    out.mkdir(exist_ok=True)
    with ZipFile(Path.home()/'Downloads/ClaimVen-Image-V51.zip') as z:
        rows=json.loads(z.read('scores.json'))
    features={}
    for name in sorted({r['archive'] for r in rows}):
        jobs=[r for r in rows if r['archive']==name]
        key=sha256(json.dumps(jobs,sort_keys=True).encode()).hexdigest()
        with np.load(folder/'features'/(key+'.npz')) as data:
            features.update({r['key']:x for r,x in zip(jobs,data['x'],strict=True)})
    path=folder/'candidate.joblib'
    small,head,oldlow,oldhigh=joblib.load(path)
    x=np.stack([features[r['key']] for r in rows])
    y=np.array([r['label'] for r in rows])
    p=head.predict_proba(combined(rows,x,small))[:,1]
    cal,test=[np.array([r['split']==s for r in rows]) for s in ('calibrate','test')]
    lo,hi=policy(y[cal],p[cal])
    result=dict(qualified=False,model_sha256=sha256(path.read_bytes()).hexdigest(),low=lo,high=hi,
                calibration=metrics(y[cal],p[cal],lo,hi),test=metrics(y[test],p[test],lo,hi),
                baseline=metrics(y[test],p[test],oldlow,oldhigh),modes={})
    for mode in sorted({r['mode'] for r in rows}):
        m=test & np.array([r['mode']==mode for r in rows])
        result['modes'][mode]=metrics(y[m],p[m],lo,hi)
    frozen=out/'policy.json'
    if frozen.exists() and json.loads(frozen.read_text())!=result:
        raise ValueError('Frozen policy differs')
    frozen.write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    main()
