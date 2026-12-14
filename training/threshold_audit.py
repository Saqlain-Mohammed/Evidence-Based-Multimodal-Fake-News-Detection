"""Select decision thresholds from cached calibration features only."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import torch
from training.cloud_train import Detector


def cache_calibration(report, archive, cache):
    """Build or resume a dedicated calibration cache from installed local encoders."""
    from training.cloud_features import Features, REPOS
    task = report['task']
    if tuple(report['backbone']) != REPOS[task]:
        raise ValueError('Wrong encoder')
    failed = {r['sha256'] for r in report['failures']}
    cache.mkdir(parents=True,exist_ok=True)
    encoder = None
    with ZipFile(archive) as z:
        manifest = z.read('manifest.json')
        if hashlib.sha256(manifest).hexdigest()!=report['manifest_sha256']:
            raise ValueError('Manifest changed')
        for row in json.loads(manifest):
            key = row['sha256']
            if row['task']!=task or row['split']!='calibration' or key in failed:
                continue
            raw = z.read(row['path'])
            if hashlib.sha256(raw).hexdigest()!=key:
                raise ValueError('Sample changed')
            target = cache/(key+'.pt')
            if not target.exists():
                if encoder is None:
                    encoder = Features(task,local=True)
                temp = target.with_suffix('.tmp')
                torch.save(encoder(raw),temp)
                temp.replace(target)


def select_threshold(labels, scores, recall_floor=.90):
    if not 0 < recall_floor <= 1:
        raise ValueError('Recall floor must be in (0, 1]')
    y = np.asarray(labels)
    p = np.asarray(scores)
    if set(y.tolist()) != {0,1} or p.shape != y.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Expected both classes and finite probabilities')
    # Highest cutoff retaining the required calibration recall minimizes false positives.
    positives = np.sort(p[y==1])[::-1]
    return float(positives[int(np.ceil(len(positives)*recall_floor))-1])


def measure(rows, threshold):
    y = np.array([r['label'] for r in rows])
    p = np.array([r['score'] for r in rows], dtype=float)
    if not np.isfinite(p).all():
        raise ValueError('Unscored examples need separate coverage reporting')
    pred = p>=threshold
    return dict(n=len(y),accuracy=float((pred==y).mean()),fpr=float(pred[y==0].mean()),
                recall=float(pred[y==1].mean()),auc=float(roc_auc_score(y,p)))


def audit(report, head, archive, cache):
    task = report['task']
    with ZipFile(archive) as z:
        manifest = z.read('manifest.json')
    if hashlib.sha256(manifest).hexdigest()!=report['manifest_sha256'] or hashlib.sha256(head.read_bytes()).hexdigest()!=report['head_sha256']:
        raise ValueError('Experiment mismatch')
    rows = [r for r in json.loads(manifest) if r['task']==task]
    test = report['predictions']
    if sorted((r['sha256'],r['label']) for r in test)!=sorted((r['sha256'],r['label']) for r in rows if r['split']=='regression'):
        raise ValueError('Unexpected test records')
    held = {(r['source'],r['group']) for r in rows if r['split']=='regression'}
    if any((r['source'],r['group']) in held for r in rows if r['split']!='regression'):
        raise ValueError('Group leakage')
    failed = {r['sha256'] for r in report['failures']}
    cal = [r for r in rows if r['split']=='calibration' and r['sha256'] not in failed]
    if len(cal)!=report['calibration']:
        raise ValueError('Calibration size differs')
    model = Detector(task,report['primary_width'],report['secondary_width'])
    model.load_state_dict(torch.load(head,map_location='cpu',weights_only=True))
    model.eval()
    raw = []
    with torch.no_grad():
        for i in range(0,len(cal),16):
            pairs = [torch.load(cache/(r['sha256']+'.pt'),map_location='cpu',weights_only=True) for r in cal[i:i+16]]
            logits = model(*(torch.stack(v) for v in zip(*pairs))).numpy().astype(float)
            raw.extend(logits)
    labels = [r['label'] for r in cal]
    fitted = LogisticRegression().fit(np.asarray(raw)[:,None],labels)
    probs = expit(report['slope']*np.asarray(raw)+report['intercept'])
    delta = float(np.max(np.abs(probs-fitted.predict_proba(np.asarray(raw)[:,None])[:,1])))
    if delta > .01:
        raise ValueError(f'Calibration reconstruction differs by {delta:.4f}. Check the feature cache.')
    threshold = select_threshold(labels,probs)
    return dict(task=task,qualified=False,calibration_n=len(cal),threshold=threshold,
                calibration_max_delta=delta,baseline=measure(test,.5),candidate=measure(test,threshold),
                by_source={s:measure([r for r in test if r['source']==s],.5)
                           for s in sorted({r['source'] for r in test})
                           if len({r['label'] for r in test if r['source']==s})==2})


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('--build-cache',action='store_true')
    parser.add_argument('--archive',type=Path,default=Path('artifacts/colab/bundle/public.zip'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = json.loads((args.model/'report.json').read_text())
    if args.build_cache:
        cache_calibration(report,args.archive,args.cache)
    print(json.dumps(audit(report,args.model/'head.pt',args.archive,args.cache),indent=2))
