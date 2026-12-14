"""Fit a separate experimental text calibrator without changing the saved head."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from training.cloud_train import Detector
from training.cloud_features import Features
from training.threshold_audit import measure


def run(folder, supplement, output):
    report = json.loads((folder/'report.json').read_text())
    with ZipFile(supplement) as z:
        data = json.loads(z.read('calibration.json'))
    if report['task']!='text' or report['scope']!='development regression' or data['manifest_sha256']!=report['manifest_sha256']:
        raise ValueError('Expected matching full text experiment')
    head = folder/'head.pt'
    if hashlib.sha256(head.read_bytes()).hexdigest()!=report['head_sha256']:
        raise ValueError('Changed head')
    rows = data['rows']
    seen = {r['sha256'] for r in report['predictions']}
    for r in rows:
        key = hashlib.sha256(r['text'].encode()).hexdigest()
        if key!=r['sha256'] or key in seen:
            raise ValueError('Repeated or changed input')
        seen.add(key)
    model = Detector('text',report['primary_width'],report['secondary_width'])
    model.load_state_dict(torch.load(head,map_location='cpu',weights_only=True))
    model.eval()
    features = Features('text')
    cache = output.parent/'calibration_features'
    cache.mkdir(parents=True,exist_ok=True)
    scores = []
    with torch.no_grad():
        for i,r in enumerate(rows,1):
            path = cache/(r['sha256']+'.pt')
            if not path.exists():
                pair = features(r['text'].encode())
                torch.save(pair,path.with_suffix('.tmp'))
                path.with_suffix('.tmp').replace(path)
            x,y = torch.load(path,weights_only=True,map_location='cpu')
            scores.append(model(x[None],y[None]).item())
            if i%50==0:
                print(i,'of',len(rows),flush=True)
    calibrator = LogisticRegression().fit(np.array(scores)[:,None],[r['label'] for r in rows])
    if calibrator.coef_[0,0]<=0:
        raise ValueError('Calibration reversed ranking')
    test = report['predictions']
    p = np.array([r['score'] for r in test])
    # Recover logits from the original invertible sigmoid without fitting to regression labels.
    if not np.all((p>0)&(p<1)) or not report['slope']:
        raise ValueError('Cannot recover original logits')
    raw = (logit(p)-report['intercept'])/report['slope']
    updated = calibrator.predict_proba(raw[:,None])[:,1]
    result = dict(qualified=False,calibration=len(rows),head_sha256=report['head_sha256'],
                  slope=float(calibrator.coef_[0,0]),intercept=float(calibrator.intercept_[0]),
                  previous=measure(test,.5),candidate=measure([dict(r,score=float(s)) for r,s in zip(test,updated)],.5))
    with output.open('x') as stream:
        json.dump(result,stream,indent=2)
    print(result)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','supplement','output'):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
