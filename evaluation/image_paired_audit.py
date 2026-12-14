"""Replay the verified local V3 experiment against saved V4 OpenFake predictions."""
import hashlib
import io
import json
from zipfile import ZipFile

import joblib
import numpy as np
from PIL import Image
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from safetensors.torch import load_file
from sklearn.metrics import confusion_matrix, roc_auc_score
from training.image_embeddings import CACHE, ROOT

BASE = ROOT/'artifacts/experiments'


def compare(y, a, b):
    y, a, b = map(np.asarray, (y, a, b))
    both = {}
    for label, name in [(0,'genuine'), (1,'generated')]:
        mask = y==label
        both[name] = confusion_matrix(a[mask]>=.5,b[mask]>=.5,labels=[False,True]).tolist()
    result = {'v3_rows_v4_columns':both}
    for name,p in [('v3_cpu',a),('v4_colab',b),('average',(a+b)/2),('either',np.maximum(a,b))]:
        result[name] = dict(confusion=confusion_matrix(y,p>=.5).tolist(),accuracy=float(((p>=.5)==y).mean()),
                            recall=float((p[y==1]>=.5).mean()),fpr=float((p[y==0]>=.5).mean()),
                            auc=float(roc_auc_score(y,p)))
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    bundle = (BASE/'image-v3/47c17fba20c3/ClaimVen-Image-V3.zip').read_bytes()
    if hashlib.sha256(bundle).hexdigest()!='515bcff08889dabfd400163e4eb1940533848cfa58d172dacc8d4c0b635c6fbf':
        raise ValueError('Requires the verified V3 training archive')
    cnn=nn.Sequential(nn.Conv2d(3,24,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),nn.Conv2d(24,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(32,1)).eval()
    with ZipFile(io.BytesIO(bundle)) as z:
        fusion,calibrator=joblib.load(io.BytesIO(z.read('fusion.joblib')))
        cnn.load_state_dict(torch.load(io.BytesIO(z.read('residual.pt')),map_location='cpu',weights_only=True))
        original=json.loads(z.read('image-evaluation.json'))['OpenFake']
    with ZipFile(BASE/'image-v4/c1d8f108083b/ClaimVen-Image-V4.zip') as z:
        v4={r['key']:r for r in json.loads(z.read('predictions.json')) if r['source']=='OpenFake' and r['condition']=='test_clean'}
    dino=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,dynamic_img_size=True,num_classes=0).eval()
    dino.load_state_dict(load_file(str(BASE/'dino-v3.safetensors')))
    prep=T.Compose([T.Resize(256),T.CenterCrop(224),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    vectors=[]
    with ZipFile(BASE/'image-v3-data.zip') as z:
        rows=[r for r in json.loads(z.read('manifest.json')) if r[1:3]==['OpenFake','test']]
        assert len(rows)==len(v4)==128 and all(v4[r[0]]['label']==r[3] for r in rows)
        for i in range(0,len(rows),8):
            imgs,cf=[],[]
            for key,*_ in rows[i:i+8]:
                raw=z.read(key)
                assert hashlib.sha256(raw).hexdigest()==key
                with Image.open(io.BytesIO(raw)) as im:
                    imgs.append(prep(im.convert('RGB')))
                cache=np.load(CACHE/(key+'.npy'))
                cf.append(np.r_[cache[1:],cache[0]])
            x=torch.stack(imgs)
            pixels=F.interpolate(x,size=(32,32),mode='area')
            bands=F.adaptive_avg_pool2d(torch.fft.rfft2(pixels).abs().log1p(),(6,6)).flatten(1)
            pixels=pixels.half().float()
            noise=cnn(pixels-F.avg_pool2d(pixels,3,1,1,count_include_pad=False))
            vectors.append(np.column_stack([dino(x).numpy(),cf,bands.numpy(),noise.numpy()]))
    a=calibrator.predict_proba(fusion.decision_function(np.concatenate(vectors))[:,None])[:,1]
    report=compare([r[3] for r in rows],a,[v4[r[0]]['score'] for r in rows])
    report['original_v3_confusion']=original['confusion']
    if report['v3_cpu']['confusion']!=original['confusion']:
        raise ValueError('CPU replay differs from original predictions in aggregate')
    report['shared_miss_keys']=[r[0] for r,p in zip(rows,a,strict=True)
                                if r[3]==1 and p<.5 and v4[r[0]]['score']<.5]
    report['scope']='Previously inspected OpenFake only. Local V3 CPU replay with cached Community Forensics features versus original V4 scores.'
    print(report)
    (BASE/'image-paired-audit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
