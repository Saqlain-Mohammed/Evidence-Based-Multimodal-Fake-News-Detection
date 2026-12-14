"""Frozen research-only V5 candidate. Source https://huggingface.co/s-gehring/detectra-openfake (CC BY-NC 4.0)."""
from hashlib import sha256
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import json
import numpy as np
from PIL import Image, ImageOps
from scipy.special import expit
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/experiments'
OUT=BASE/'image-v5'
MODEL=ROOT/'data/public/image-v5/detectra.onnx'
REV='c84565e5bf8969d95908e12844f551e77ae87105'
HASH='b5bd0fd699469b721b00f6a5626a2616b2b0a34283eece124d90451147ab7fc6'


def load():
    import onnxruntime as ort
    if not MODEL.exists():
        import requests
        r=requests.get(f'https://huggingface.co/s-gehring/detectra-openfake/resolve/{REV}/model.onnx',timeout=120)
        r.raise_for_status()
        if sha256(r.content).hexdigest()!=HASH:
            raise ValueError('Model changed')
        MODEL.parent.mkdir(parents=True,exist_ok=True)
        MODEL.write_bytes(r.content)
    if sha256(MODEL.read_bytes()).hexdigest()!=HASH:
        raise ValueError('Unexpected model')
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=3
    return ort.InferenceSession(str(MODEL),opts,providers=['CPUExecutionProvider'])


def tensor(image,side):
    w,h=image.size
    w,h=w*side//min(w,h),h*side//min(w,h)
    resized=image.resize((w,h),Image.Resampling.BILINEAR)
    left,top=round((w-384)/2),round((h-384)/2)
    crop=resized.crop((left,top,left+384,top+384))
    pixels=np.array(crop,dtype=np.float32)/255
    pixels=(pixels-[.485,.456,.406])/[.229,.224,.225]
    return np.ascontiguousarray(pixels.transpose(2,0,1)[None],dtype=np.float32)


def score(session,raw):
    with Image.open(BytesIO(raw)) as im:
        image=ImageOps.exif_transpose(im).convert('RGB')
    def single(side):
        logit=session.run(['logits'],{'pixel_values':tensor(image,side)})[0].item()
        if not np.isfinite(logit):
            raise ValueError('Nonfinite inference')
        return float(expit(.552*logit+.1933))
    p=single(440)
    return max(p,single(576),single(768)) if .5<=p<.95 else p


def metrics(rows,threshold=.95):
    y=np.array([r['label'] for r in rows])
    p=np.array([r['score'] for r in rows])
    if set(y)!={0,1} or not np.isfinite(p).all():
        raise ValueError('Expected two classes and finite scores')
    tn,fp,fn,tp=map(int,confusion_matrix(y,p>=threshold).ravel())
    return dict(n=len(y),accuracy=(tn+tp)/len(y),recall=tp/(tp+fn),fpr=fp/(fp+tn),
                auc=float(roc_auc_score(y,p)),confusion=[[tn,fp],[fn,tp]])


def samples():
    with ZipFile(BASE/'image-v3-data.zip') as z:
        tests=[r for r in json.loads(z.read('manifest.json')) if r[2]=='test']
        for k,source,_,y in sorted(tests,key=lambda r:r[1],reverse=True):
            raw=z.read(k)
            if sha256(raw).hexdigest()!=k:
                raise ValueError('Replay hash mismatch')
            yield k,source,y,raw


def main():
    session=load()
    OUT.mkdir(parents=True,exist_ok=True)
    predictions=[]
    for key,source,label,raw in samples():
        predictions.append(dict(key=key,source=source,label=label,score=score(session,raw)))
        if len(predictions)%32==0:
            print(len(predictions),flush=True)
        if len(predictions)==128:
            print(metrics(predictions),flush=True)
            (OUT/'openfake.json').write_text(json.dumps(predictions))
    report={k:metrics([r for r in predictions if k in ('combined',r['source'])]) for k in ('CIFAKE','OpenFake','combined')}
    print(report)
    (OUT/'benchmark.json').write_text(json.dumps(dict(qualified=False,revision=REV,threshold=.95,
        scope='Development replay. Pretrained on OpenFake train.',metrics=report,predictions=predictions),indent=2))


if __name__=='__main__':
    main()
