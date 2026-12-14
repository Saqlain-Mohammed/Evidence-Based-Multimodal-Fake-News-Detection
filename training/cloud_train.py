"""Run one task at a time. The output is always a development candidate."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from training.cloud_features import Features, REPOS
from evaluation.qualification import assess_binary


class Detector(nn.Module):
    def __init__(self, task, width, extra):
        super().__init__()
        self.task = task
        if task=='video':
            self.project = nn.Linear(width+extra,128)
            self.position = nn.Parameter(torch.randn(1,8,128)*.02)
            self.temporal = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                128,4,256,batch_first=True),2)
            self.head = nn.Linear(128,1)
        elif task=='image':
            self.residual = nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),
                nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
            self.head = nn.Linear(width+32,1)
        else:
            self.primary = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.GELU(),nn.Dropout(.2))
            self.secondary = nn.Sequential(nn.Linear(extra,16),nn.GELU())
            self.head = nn.Linear(80,1)

    def forward(self,x,y):
        if self.task=='video':
            seq = self.project(torch.cat([x,y],-1))+self.position
            features = self.temporal(seq).mean(1)
        elif self.task=='image':
            noise = y-nn.functional.avg_pool2d(y,3,1,1,count_include_pad=False)
            features = torch.cat([x,self.residual(noise)],1)
        else:
            features = torch.cat([self.primary(x),self.secondary(y)],1)
        return self.head(features).flatten()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(task, archive, output, limit=0, epochs=6):
    torch.manual_seed(311)
    torch.set_num_threads(2)
    features = Features(task)
    device = features.device
    cache = output/'cache'/task/digest(Path(__file__).with_name('cloud_features.py').read_bytes())[:12]
    cache.mkdir(exist_ok=True,parents=True)
    with ZipFile(archive) as z:
        manifest = z.read('manifest.json')
        rows = [r for r in json.loads(manifest) if r['task']==task]
        groups, seen, counts, kept, failed = {},set(),{},[],[]
        for r in rows:
            key = (r['split'],r['label'])
            if limit and counts.get(key,0)>=limit:
                continue
            counts[key] = counts.get(key,0)+1
            raw = z.read(r['path'])
            if digest(raw)!=r['sha256'] or r['sha256'] in seen:
                raise ValueError('Missing integrity or repeated content')
            seen.add(r['sha256'])
            if groups.setdefault((r['source'],r['group']),r['split'])!=r['split']:
                raise ValueError('Group leakage')
            path = cache/(r['sha256']+'.pt')
            try:
                if not path.exists():
                    pair = features(raw)
                    if not all(torch.isfinite(v).all() for v in pair):
                        raise ValueError('Invalid features')
                    torch.save(pair,path.with_suffix('.tmp'))
                    path.with_suffix('.tmp').replace(path)
                kept.append((r,path))
            except (ValueError,OSError) as exc:
                failed.append(dict(r,error=type(exc).__name__))
            if len(seen)%50==0:
                print(task,len(seen),flush=True)
    del features
    if device=='cuda':
        torch.cuda.empty_cache()
    def dataset(split):
        records = [(r,p) for r,p in kept if r['split']==split]
        if {r['label'] for r,p in records}!={0,1}:
            raise ValueError(f'Missing usable classes in {split}')
        pairs = [torch.load(p,weights_only=True,map_location='cpu') for r,p in records]
        a,b = [torch.stack(items) for items in zip(*pairs)]
        return a,b,torch.tensor([r['label'] for r,p in records],dtype=torch.float32)
    x,y,labels = dataset('train')
    model = Detector(task,x.shape[-1],y.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002)
    scaler = torch.amp.GradScaler('cuda',enabled=device=='cuda')
    for epoch in range(epochs):
        batches = torch.randperm(len(x)).split(8)
        optimizer.zero_grad()
        for i,idx in enumerate(batches):
            with torch.autocast(device_type=device,enabled=device=='cuda'):
                logits = model(x[idx].to(device),y[idx].to(device))
                loss = nn.functional.binary_cross_entropy_with_logits(logits,labels[idx].to(device))
            scaler.scale(loss/min(4,len(batches)-4*(i//4))).backward()
            if i%4==3 or i==len(batches)-1:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
    model.eval()
    @torch.no_grad()
    def predict(split):
        a,b,truth = dataset(split)
        logits = torch.cat([model(u.to(device),v.to(device)).cpu() for u,v in zip(a.split(16),b.split(16))])
        return logits.numpy()[:,None],truth.numpy().astype(int)
    logits,truth = predict('calibration')
    calibration = LogisticRegression().fit(logits,truth)
    scores = calibration.predict_proba(predict('regression')[0])[:,1]
    tests = [dict(r,score=float(p),decision=int(p>=.5)) for (r,_),p in zip(
        [(r,path) for r,path in kept if r['split']=='regression'],scores,strict=True)]
    tests.extend(dict(r,score=None,decision=-1) for r in failed if r['split']=='regression')
    metrics = assess_binary([r['label'] for r in tests],[r['decision'] for r in tests],
                            [r['source']+'/'+r['group'] for r in tests],human_text=task=='text')
    per_source = {}
    for source in sorted({r['source'] for r in tests}):
        batch = [r for r in tests if r['source']==source]
        if {r['label'] for r in batch}=={0,1}:
            per_source[source] = assess_binary([r['label'] for r in batch],
                [r['decision'] for r in batch],[r['group'] for r in batch],human_text=task=='text')
    target = output/(task+('-smoke' if limit else ''))
    target.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),target/'head.pt')
    report = dict(task=task,scope='smoke test' if limit else 'development regression',qualified=False,
                  manifest_sha256=digest(manifest),head_sha256=digest((target/'head.pt').read_bytes()),
                  primary_width=x.shape[-1],secondary_width=y.shape[-1],epochs=epochs,
                  backbone=REPOS[task],secondary=REPOS['aasist'] if task=='audio' else None,
                  training=len(labels),calibration=len(truth),failures=failed,metrics=metrics,
                  slope=float(calibration.coef_[0,0]),intercept=float(calibration.intercept_[0]),
                  predictions=tests,per_source=per_source)
    (target/'report.json').write_text(json.dumps(report,indent=2))
    print(task,metrics)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',choices=['text','video','image','audio'])
    parser.add_argument('--archive',type=Path,default=Path('artifacts/colab/bundle/public.zip'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/colab/results'))
    parser.add_argument('--limit',type=int,default=0)
    args = parser.parse_args()
    run(**vars(args))
