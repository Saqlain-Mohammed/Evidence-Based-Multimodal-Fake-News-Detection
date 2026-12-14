"""Exploratory post-hoc V5.2. No image inference or web hooks."""
from pathlib import Path
from zipfile import ZipFile
import json
from hashlib import sha256
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
from training.image_v51_fit import predict, evaluate
from evaluation.image_v5 import BASE


def bucket(r):
    # Only use dimensions available during inference, never the transformation label.
    return 'tiny' if r['side'] <= 64 else '384' if r['side']==384 else 'other'


def cutoffs(rows, score):
    bounds = {}
    for group in ('tiny','384','other'):
        by_class = [sorted(score(r) for r in rows if bucket(r)==group and r['label']==y) for y in (0,1)]
        if min(map(len,by_class)) < 20:
            raise ValueError('Small calibration group')
        real,ai = by_class
        high = real[-1-(len(real)-1)//20]
        low = ai[(len(ai)-1)//20]
        if low>high:
            low=high=(low+high)/2
        bounds[group]=[low,high]
    return bounds


def decide(r,score,bounds):
    low,high = bounds[bucket(r)]
    p=score(r)
    return 1 if p>high else 0 if p<low else -1


def stats(rows,score,bounds):
    y=np.array([r['label'] for r in rows])
    d=np.array([decide(r,score,bounds) for r in rows])
    count=int(sum(d>=0))
    return dict(n=len(rows),decided=count,correct=int(sum(y==d)),
                accuracy=float((y[d>=0]==d[d>=0]).mean()) if count else None,
                coverage=count/len(rows),fpr=float((d[y==0]==1).mean()),
                recall=float((d[y==1]==1).mean()),auc=float(roc_auc_score(y,[score(r) for r in rows])),
                confusion=[[int(sum((y==i)&(d==j))) for j in [0,1,-1]] for i in (0,1)])


def audit(path):
    with ZipFile(path) as z:
        jobs,rows,model,report=[json.loads(z.read(k+'.json')) for k in ('plan','scores','fusion','report')]
    if len({r['key'] for r in rows})!=len(rows) or len(rows)!=2800:
        raise ValueError('Expected 2800 distinct inputs')
    for job,row in zip(jobs,rows,strict=True):
        if any(row[k]!=v for k,v in job.items()):
            raise ValueError('Plan mismatch')
        predict(model,row)
    if Counter((r['split'],r['label']) for r in rows)!={(s,y):n for s,n in [('fit',600),('calibrate',400),('test',400)] for y in (0,1)}:
        raise ValueError('Split mismatch')
    cal=[r for r in rows if r['split']=='calibrate']
    test=[r for r in rows if r['split']=='test']
    original=evaluate(model,test)
    for k in ['v5','fusion','selective']:
        if original[k]!=report['overall'][k]:
            raise ValueError('Failed to reproduce original results')
    results=dict(qualified=False,scope='Post-hoc development comparison only',sha256=sha256(path.read_bytes()).hexdigest(),original=original)
    for name,score in [('fusion',lambda r:predict(model,r)['score']),('detectra',lambda r:r['detectra'])]:
        limits=cutoffs(cal,score)
        results[name]=dict(bounds=limits,overall=stats(test,score,limits),
            modes={mode:stats([r for r in test if r['mode']==mode],score,limits)
                   for mode in sorted({r['mode'] for r in test})})
    return results


if __name__=='__main__':
    results=audit(Path.home()/'Downloads/ClaimVen-Image-V51.zip')
    out=BASE/'image-v51'/'colab-audit.json'
    out.write_text(json.dumps(results,indent=2))
    for key in ('fusion','detectra'):
        print(key,results[key]['overall'])
        for mode,r in results[key]['modes'].items():
            print(mode,r['confusion'],round(r['auc'],3))
