"""Research only. Route by native resolution, never by source or expected label."""
import io
import json
from zipfile import ZipFile
import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss,confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from training.image_embeddings import CACHE,PACK,ROOT,records,read,encode
from training.image_frequency import features

OUT = ROOT/'artifacts/experiments/image-v2'


def small(size):
    return min(size)<=64


def metrics(y,p):
    y,p = np.asarray(y),np.asarray(p)
    if set(y.tolist())!={0,1} or p.shape!=y.shape or not np.isfinite(p).all() or min(p)<0 or max(p)>1:
        raise ValueError('Expected both classes and valid probabilities')
    tn,fp,fn,tp = map(int,confusion_matrix(y,p>=.5,labels=[0,1]).ravel())
    return dict(n=len(y),accuracy=(tn+tp)/len(y),fpr=fp/(tn+fp),recall=tp/(tp+fn),
                auc=float(roc_auc_score(y,p)),false_positives=fp,missed=fn)


def vector(embedding,raw,mode):
    if mode=='logit':
        return embedding[:1]
    if mode=='embedding':
        return embedding
    if mode=='joint':
        return np.concatenate([embedding,features(raw)])
    raise ValueError(mode)


def predict(raw,models,encoder=None):
    """Score one image with the saved research models and a frozen image encoder."""
    with Image.open(io.BytesIO(raw)) as image:
        if small(image.size):
            return float(models['small'].predict_proba([features(raw)])[0,1])
        if encoder is None:
            raise ValueError('Large images require the frozen vision encoder')
        import torch
        with torch.inference_mode():
            batch = encoder.transform(image.convert('RGB'))[None].to(encoder.device)
            embedding = encode(encoder,batch)[0]
    v = vector(embedding,raw,models['mode'])
    return float(models['large'].predict_proba([v])[0,1])


def fit(rows,z):
    def dataset(split,mode):
        data = [r for r in rows if r['split']==split]
        x = [vector(np.load(CACHE/(r['sha256']+'.npy')),read(r,z),mode) for r in data]
        return x,[r['label'] for r in data]
    candidates = {}
    scores = {}
    for mode in ('logit','embedding','joint'):
        x,y = dataset('train',mode)
        vx,vy = dataset('validation',mode)
        model = make_pipeline(StandardScaler(),LogisticRegression(C=1 if mode=='logit' else .01,max_iter=500))
        model.fit(x,y)
        p = model.predict_proba(vx)[:,1]
        scores[mode] = dict(metrics(vy,p),loss=float(log_loss(vy,p)))
        candidates[mode] = model
    mode = min(scores,key=lambda k:scores[k]['loss'])
    return dict(mode=mode,large=candidates[mode]),scores


def run():
    rows = records()
    with ZipFile(PACK) as z:
        large,validation = fit(rows,z)
        print(large['mode'],validation,flush=True)
        joblib.dump(large,OUT/'large.joblib')
        tiny = joblib.load(OUT/'small.joblib')
        regression = [r for r in rows if r['split']=='regression']
        groups = {}
        for r in regression:
            raw = read(r,z)
            with Image.open(io.BytesIO(raw)) as im:
                route = 'small' if small(im.size) else 'large'
            groups.setdefault(route,[]).append((r,raw))
        predictions = []
        for route,items in groups.items():
            if route=='small':
                p = tiny.predict_proba([features(raw) for r,raw in items])[:,1]
            else:
                x = [vector(np.load(CACHE/(r['sha256']+'.npy')),raw,large['mode']) for r,raw in items]
                p = large['large'].predict_proba(x)[:,1]
            predictions.extend(dict(source=r['source'],label=r['label'],sha256=r['sha256'],score=float(s),route=route)
                               for (r,_),s in zip(items,p,strict=True))
    summary = {}
    for source in ('CIFAKE','OpenFake','combined'):
        cohort = [r for r in predictions if source in (r['source'],'combined')]
        summary[source] = metrics([r['label'] for r in cohort],[r['score'] for r in cohort])
    with np.load(OUT/'extra.npz') as extra:
        summary['extra_cifake'] = metrics(extra['y'],tiny.predict_proba(extra['x'])[:,1])
    result = dict(qualified=False,scope='Development only. Resolution and source are confounded.',
                  selected=large['mode'],validation=validation,regression=summary,predictions=predictions)
    (OUT/'report.json').write_text(json.dumps(result,indent=2))
    print(summary)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        run()
