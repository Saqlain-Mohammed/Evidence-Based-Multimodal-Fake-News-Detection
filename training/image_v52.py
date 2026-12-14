"""V5.2 research. Pixel features and two frozen detector scores."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import logit
import joblib


def descriptors(raw):
    src=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if src is None or min(src.shape[:2])<4:
        raise ValueError('Unreadable or undersized image')
    gray=cv2.cvtColor(src,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    # Local curvature and periodicity at source scale indicate interpolation.
    quality=[float(min(gray.shape)<=64)]
    for axis in (0,1):
        d=np.diff(gray,axis=axis)
        curvature=np.diff(d,axis=axis)
        energy=np.abs(curvature).mean(axis=1-axis)
        power=np.abs(np.fft.rfft(energy-energy.mean()))
        quality.extend([float(d.std()),float(curvature.std()),float(np.mean(d==0)),
                        float(power.max()/(power.sum()+1e-6))])
    features=[]
    for side in (32,64,128):
        x=cv2.resize(gray,(side,side),interpolation=cv2.INTER_AREA)
        residual=x-cv2.GaussianBlur(x,(3,3),0)
        fft=np.log1p(np.abs(np.fft.rfft2(x-x.mean())))
        features.extend(cv2.resize(fft[:side//2],(6,6),interpolation=cv2.INTER_AREA).ravel())
        for z in (x,residual,np.diff(x,axis=0),np.diff(x,axis=1)):
            features.extend([z.std(),np.mean(np.abs(z)),np.mean(z**4)])
        for k in (1,2,4,8):
            features.extend([(residual[:,k:]*residual[:,:-k]).mean(),
                             (residual[k:]*residual[:-k]).mean()])
    return np.asarray(features+quality,dtype=float)


def collect(rows,folder,cache):
    cache.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    result={}
    for name in sorted({r['archive'] for r in rows}):
        jobs=[r for r in rows if r['archive']==name]
        if Path(name).name!=name or not name.endswith('.zip'):
            raise ValueError('Unexpected archive')
        key=sha256(json.dumps(jobs,sort_keys=True).encode()).hexdigest()
        dest=cache/(key+'.npz')
        if not dest.exists():
            vectors=[]
            with ZipFile(folder/name) as z:
                for r in jobs:
                    raw=transform(z.read(r['name']),r['mode'])
                    with Image.open(BytesIO(raw)) as im:
                        if min(im.size)!=r['side']:
                            raise ValueError('Wrong source image')
                    vectors.append(descriptors(raw))
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f,x=np.stack(vectors))
            tmp.replace(dest)
        with np.load(dest,allow_pickle=False) as packed:
            result.update({r['key']:v for r,v in zip(jobs,packed['x'],strict=True)})
        print(name,len(result),'features ready',flush=True)
    return np.stack([result[r['key']] for r in rows])


def specialist_data(archive, rows, excluded, per_family=100):
    buckets={g:[] for g in ('Real','ADM','BigGAN','GLIDE','VQDM')}
    seen=set(excluded)
    for name,g,split,y,key in sorted(rows,key=lambda r:r[-1]):
        if g in buckets and split=='train' and key not in seen:
            if y!=int(g!='Real'):
                raise ValueError('Unexpected class')
            buckets[g].append((name,key,y))
            seen.add(key)
    vectors,labels,keys=[],[],[]
    with ZipFile(archive) as z:
        for g,items in buckets.items():
            n=per_family*(4 if g=='Real' else 1)
            if len(items)<n:
                raise ValueError('Too few independent samples for '+g)
            for name,key,y in items[:n]:
                raw=z.read(name)
                for mode in ('tiny','enlarged'):
                    vectors.append(descriptors(transform(raw,mode)))
                    labels.append(y)
                keys.append(key)
    return np.stack(vectors),np.array(labels),keys


from training.image_variants import transform


def combined(rows,x,small):
    p=np.array([[r['v3'],r['detectra']] for r in rows])
    if not np.all((p>=0)&(p<=1)) or not np.isfinite(x).all():
        raise ValueError('Invalid scores or features')
    logits=logit(np.clip(np.column_stack((p,small.predict_proba(x)[:,1])),1e-5,1-1e-5))
    q=x[:,-9:]
    tiny=q[:,0:1]
    # Smoothness is computed from curvature, independent of the benchmark mode.
    smooth=np.exp(-20*(q[:,2:3]+q[:,6:7]))
    return np.column_stack((logits,q,logits*tiny,logits*smooth))


def metrics(y,p,lo,hi):
    pos=p>hi
    neg=p<lo
    covered=pos|neg
    correct=(pos&(y==1)) | (neg&(y==0))
    return dict(n=len(y),correct=int(correct.sum()),decided=int(covered.sum()),
                accuracy_decided=float(correct[covered].mean()) if covered.any() else None,
                fpr=float(pos[y==0].mean()),recall=float(pos[y==1].mean()),
                coverage=float(covered.mean()),false_flags=int(pos[y==0].sum()),
                missed_ai=int(neg[y==1].sum()))


def calibrate(y,p):
    real=np.sort(p[y==0])
    ai=np.sort(p[y==1])
    if min(len(real),len(ai))<20:
        raise ValueError('Insufficient calibration data')
    hi=real[-1-(len(real)-1)//20]
    lo=ai[(len(ai)-1)//20]
    if lo>hi:
        lo=hi=(lo+hi)/2
    return float(lo),float(hi)


def train(rows,x,a,b,keys,out):
    if len(set(keys))!=len(keys) or set(keys)&{r['key'] for r in rows} or len({r['key'] for r in rows})!=len(rows):
        raise ValueError('Overlapping originals')
    if len(a)!=2*len(keys) or len(b)!=len(a) or len(rows)!=len(x):
        raise ValueError('Incomplete data')
    y=np.array([r['label'] for r in rows])
    fit,cal,test=[np.array([r['split']==s for r in rows]) for s in ('fit','calibrate','test')]
    if not (fit|cal|test).all() or any(set(y[m])!={0,1} for m in (fit,cal,test)):
        raise ValueError('Invalid splits')
    small=ExtraTreesClassifier(n_estimators=200,min_samples_leaf=3,random_state=521,n_jobs=2).fit(a,b)
    z=combined(rows,x,small)
    head=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
    head.fit(z[fit],y[fit])
    p=head.predict_proba(z)[:,1]
    lo,hi=calibrate(y[cal],p[cal])
    report=dict(qualified=False,scope='Previously inspected development set. SD15 held out from fitting.',
                specialist_originals=len(keys),low=lo,high=hi,fit=int(fit.sum()),calibrate=int(cal.sum()),
                forced=metrics(y[test],p[test],.5,.5),selective=metrics(y[test],p[test],lo,hi),modes={})
    for mode in sorted({r['mode'] for r in rows}):
        m=test & np.array([r['mode']==mode for r in rows])
        report['modes'][mode]=metrics(y[m],p[m],lo,hi)
    out.mkdir(exist_ok=True,parents=True)
    joblib.dump((small,head,lo,hi),out/'candidate.joblib',compress=3)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'specialist-keys.json').write_text(json.dumps(list(keys)))
    print(report['forced'],report['selective'])
    return report


def predict(bundle,raw,v3,detectra):
    small,head,lo,hi=bundle
    z=combined([dict(v3=v3,detectra=detectra)],descriptors(raw)[None],small)
    p=float(head.predict_proba(z)[0,1])
    return dict(score=p,verdict='generated' if p>hi else 'real' if p<lo else 'inconclusive')
