"""Train a two-expert fusion head and set abstention cutoffs on disjoint data."""
import json
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from evaluation.image_v5 import BASE


def vector(row):
    scores = np.array([row['v3'],row['detectra']],dtype=float)
    if not np.all((scores>=0)&(scores<=1)) or row['side']<=0:
        raise ValueError('Invalid features')
    a,b = logit(np.clip(scores,1e-5,1-1e-5))
    tiny = int(row['side']<=64)
    return [a,b,tiny,a*tiny,b*tiny,abs(a-b)]


def predict(model,row):
    p = float(expit(np.dot(model['weights'],vector(row))+model['bias']))
    verdict = 'generated' if p>model['high'] else 'real' if p<model['low'] else 'inconclusive'
    return dict(score=p,verdict=verdict)


def fit(train,cal):
    if {r['key'] for r in train} & {r['key'] for r in cal}:
        raise ValueError('Calibration overlap')
    head = LogisticRegression(C=.1,max_iter=1000).fit([vector(r) for r in train],[r['label'] for r in train])
    model = dict(weights=head.coef_[0].tolist(),bias=float(head.intercept_[0]),low=.5,high=.5)
    # Strict comparisons keep ties on the inconclusive side.
    for label in (0,1):
        scores = sorted(predict(model,r)['score'] for r in cal if r['label']==label)
        if len(scores)<20:
            raise ValueError('Insufficient calibration data')
        k = (len(scores)-1)//20
        if label==0:
            model['high'] = max(.5,scores[-1-k])
        else:
            model['low'] = min(.5,scores[k])
    return model


def evaluate(model,rows):
    y = np.array([r['label'] for r in rows])
    if set(y)!={0,1}:
        raise ValueError('Both classes required')
    base = np.array([r['v3']>=.5 if r['side']<=64 else r['detectra']>=.95 for r in rows])
    p = np.array([predict(model,r)['score'] for r in rows])
    def measure(positive,negative):
        decided = positive|negative
        correct = (positive & (y==1)) | (negative & (y==0))
        return dict(n=len(y),coverage=float(decided.mean()),correct=int(correct.sum()),
                    accuracy_decided=float(correct.sum()/decided.sum()) if decided.any() else None,
                    fpr=float(positive[y==0].mean()),recall=float(positive[y==1].mean()),
                    missed_ai=int(negative[y==1].sum()),abstained=int((~decided).sum()))
    return dict(v5=measure(base,~base),fusion=measure(p>=.5,p<.5),
                selective=measure(p>model['high'],p<model['low']),auc=float(roc_auc_score(y,p)))


def run(jobs,cache,output):
    if len({r['key'] for r in jobs})!=len(jobs):
        raise ValueError('Repeated original')
    groups = {'fit':[],'calibrate':[],'test':[]}
    for job in jobs:
        row = json.loads((cache/(job['key']+'.json')).read_text())
        if any(row[k]!=v for k,v in job.items()):
            raise ValueError('Checkpoint mismatch')
        groups[job['split']].append(row)
    model = fit(groups['fit'],groups['calibrate'])
    test = groups['test']
    report = dict(qualified=False, scope='GenImage development, SD15 held out from fusion fitting',
                  counts={k:len(v) for k,v in groups.items()},overall=evaluate(model,test),
                  modes={m:evaluate(model,[r for r in test if r['mode']==m]) for m in sorted({r['mode'] for r in test})})
    (output/'fusion.json').write_text(json.dumps(model,indent=2))
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['overall'],indent=2))
    return report


if __name__=='__main__':
    folder = BASE/'image-v51'
    run(json.loads((folder/'pilot-plan.json').read_text()),folder/'pilot',folder)
