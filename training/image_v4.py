"""ClaimVen image V4. Public development data only. No deployment hooks."""
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
import random
import shutil
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T

VERSION = '89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69'
FAMILIES = ['Real','ADM','BigGAN','GLIDE','Midjourney','SD14','SD15','VQDM','Wukong']
RESERVED = {'Midjourney','Wukong'}
V3 = '42c5ef1ca94047febe53499457f15ac7e7c71ed824b67589bf226916edd893e6'
CF = '6076002bf0d9dd37537f965ee2f06f826c333b61'
DINO = '4610ca143709d58a633b6397a74412c2c3842454'


def checksum(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def download(shard, path):
    import requests
    from time import sleep
    url = 'https://huggingface.co/datasets/TheKernel01/Tiny-GenImage/resolve/'+VERSION+'/'+shard['path']
    for i in range(4):
        try:
            with requests.get(url,stream=True,timeout=(20,120)) as r:
                r.raise_for_status()
                with path.open('wb') as f:
                    for chunk in r.iter_content(1024*1024):
                        f.write(chunk)
            if path.stat().st_size!=shard['size'] or checksum(path)!=shard['sha']:
                raise ValueError('Incomplete or changed GenImage shard')
            return
        except (requests.RequestException,ValueError):
            if i==3:
                raise
            sleep(3*2**i)


def pack_shard(src,dest,is_train):
    import pyarrow.parquet as pq
    parquet=pq.ParquetFile(src)
    fields=json.loads(parquet.schema_arrow.metadata[b'huggingface'])['info']['features']
    if fields['generator']['names']!=FAMILIES or fields['label']['names']!=['real','fake']:
        raise ValueError('Class order changed')
    rows=[]
    tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w') as z:
        for batch in parquet.iter_batches(batch_size=16):
            for item in batch.to_pylist():
                g=FAMILIES[item['generator']]
                y=item['label']
                if y!=int(g!='Real'):
                    raise ValueError('Inconsistent source label')
                if is_train and g in RESERVED:
                    continue
                raw=item['image']['bytes']
                key=sha256(raw).hexdigest()
                if is_train:
                    split='train'
                elif y:
                    split='holdout' if g in RESERVED else 'calibration'
                else:
                    split='holdout' if int(key[:8],16)%4==0 else 'calibration'
                with Image.open(io.BytesIO(raw)) as im:
                    image=ImageOps.exif_transpose(im).convert('RGB')
                image.thumbnail((512,512),Image.Resampling.LANCZOS)
                buf=io.BytesIO()
                image.save(buf,'JPEG',quality=95,subsampling=0)
                name=str(len(rows))
                z.writestr(name,buf.getvalue())
                rows.append([name,g,split,y,key])
    tmp.replace(dest)
    return rows


def prepare(root,work,pack,shards):
    """Use a local image store and restartable, checksummed Drive shards."""
    work.mkdir(exist_ok=True,parents=True)
    if checksum(pack)!=V3:
        raise ValueError('Select the original image-v3-data.zip')
    local=work/'v3.zip'
    shutil.copyfile(pack,local)
    with zipfile.ZipFile(local) as z:
        rows=[['v3.zip',k,g,s,y,k] for k,g,s,y in json.loads(z.read('manifest.json'))]
    for i,shard in enumerate(shards):
        name=f'gen-{i:02d}.zip'
        meta=root/(name+'.json')
        cached=root/name
        target=work/name
        if meta.exists() and cached.exists():
            info=json.loads(meta.read_text())
            if info['source']!=shard['sha'] or checksum(cached)!=info['sha']:
                raise ValueError(f'Checkpoint mismatch for {name}. Remove this cached shard and retry.')
            shutil.copyfile(cached,target)
        else:
            source=work/'source.parquet'
            download(shard,source)
            part=pack_shard(source,target,'/train-' in shard['path'])
            source.unlink()
            info=dict(source=shard['sha'],sha=checksum(target),rows=part)
            shutil.copyfile(target,cached)
            temp=meta.with_suffix('.tmp')
            temp.write_text(json.dumps(info))
            temp.replace(meta)
        rows.extend([[name,*r] for r in info['rows']])
        print('Prepared',i+1,'of',len(shards),flush=True)
    rows=partition(rows)
    (root/'manifest.json').write_text(json.dumps(rows))
    print(Counter((r[3],r[2]) for r in rows))
    return rows


def partition(rows):
    priority={'test':0,'holdout':1,'calibration':2,'train':3}
    unique={}
    for r in sorted(rows,key=lambda r:priority[r[3]]):
        if r[2] in RESERVED and r[3]!='holdout':
            raise ValueError('Reserved generator in development data')
        if r[2]=='OpenFake' and r[3]!='test':
            raise ValueError('OpenFake is for regression only')
        if r[5] in unique and unique[r[5]][4]!=r[4]:
            raise ValueError('Conflicting labels')
        unique.setdefault(r[5],r)
    return list(unique.values())


def epoch_rows(rows,epoch,n=8192):
    rng=random.Random(414+epoch)
    pools=defaultdict(list)
    for r in rows:
        if r[3]=='train':
            pools[r[2],r[4]].append(r)
    generated=sorted(g for g,y in pools if y and g in FAMILIES and g not in RESERVED)
    if len(generated)<2 or n%8:
        raise ValueError('Need multiple training generators and an epoch divisible by eight')
    out=[]
    def take(group,count):
        pool=pools[group]
        if not pool:
            raise ValueError(f'Missing training group {group}')
        out.extend(rng.sample(pool,min(count,len(pool))))
        if count>len(pool):
            out.extend(rng.choices(pool,k=count-len(pool)))
    for y in (0,1):
        take(('CIFAKE',y),n//8)
    k=3*n//8
    take(('Real',0),k)
    for j,g in enumerate(generated):
        take((g,1),k//len(generated)+int(j<k%len(generated)))
    rng.shuffle(out)
    return out


def degrade(im,mode):
    if mode in ('screen','social'):
        side=random.choice([160,192,256]) if mode=='screen' else 192
        im=im.resize((side,side),Image.Resampling.BILINEAR).resize((224,224),Image.Resampling.BICUBIC)
    if mode in ('social','jpeg'):
        buf=io.BytesIO()
        im.save(buf,'JPEG',quality=70 if mode=='social' else random.randint(52,95))
        im=Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
    return im


class Images(torch.utils.data.Dataset):
    def __init__(self,work,rows,mode):
        self.work,self.rows,self.mode=work,rows,mode
        self.handles={}
        self.crop=T.Compose([T.RandomResizedCrop(224,scale=(.62,1.)),T.RandomHorizontalFlip()]) if mode=='train' else T.Compose([T.Resize(256),T.CenterCrop(224)])
        self.tensor=T.Compose([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        path,key,g,s,y,h=self.rows[i]
        if path not in self.handles:
            self.handles[path]=zipfile.ZipFile(self.work/path)
        with Image.open(io.BytesIO(self.handles[path].read(key))) as im:
            rgb=self.crop(im.convert('RGB'))
        mode=random.choice(['clean','clean','jpeg','social','screen']) if self.mode=='train' else self.mode
        return self.tensor(degrade(rgb,mode)),float(y)


class Detector(nn.Module):
    def __init__(self,paths=None):
        super().__init__()
        import timm
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        if paths is None:
            paths=(hf_hub_download('timm/vit_small_patch14_dinov2.lvd142m','model.safetensors',revision=DINO),
                   hf_hub_download('OwensLab/commfor-model-384','model.safetensors',revision=CF))
        self.dino=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,dynamic_img_size=True,num_classes=0)
        self.dino.load_state_dict(load_file(str(paths[0])))
        self.cf=timm.create_model('vit_small_patch16_384.augreg_in21k_ft_in1k',pretrained=False,num_classes=1,dynamic_img_size=True)
        self.cf.load_state_dict({k.removeprefix('vit.'):v for k,v in load_file(str(paths[1])).items()})
        for encoder in (self.dino,self.cf):
            encoder.requires_grad_(False)
            encoder.eval()
            encoder.blocks[-1].requires_grad_(True)
        self.noise=nn.Sequential(nn.Conv2d(3,16,5,stride=2,padding=2),nn.GELU(),
                                 nn.Conv2d(16,32,3,stride=2,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.head=nn.Sequential(nn.LayerNorm(909),nn.Linear(909,128),nn.GELU(),nn.Dropout(.25),nn.Linear(128,1))

    def forward(self,x):
        a=self.dino(x)
        h=self.cf.forward_features(x)
        b=self.cf.forward_head(h,pre_logits=True)
        c=self.cf.forward_head(h)
        residual=x-F.avg_pool2d(x,3,1,1,count_include_pad=False)
        noise=self.noise(residual)
        with torch.autocast(device_type=x.device.type,enabled=False):
            spec=F.adaptive_avg_pool2d(torch.fft.rfft2(residual.float()).abs().log1p(),(6,6)).flatten(1)
        return self.head(torch.cat([a,b,c,noise,spec],1)).flatten()


def loader(work,rows,mode,batch,workers):
    return torch.utils.data.DataLoader(Images(work,rows,mode),batch_size=batch,num_workers=workers,
                                       pin_memory=torch.cuda.is_available())


def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def train(net,work,root,rows,epochs=4,n=8192,batch=16,workers=2):
    device=next(net.parameters()).device
    amp=device.type=='cuda'
    params={k:v for k,v in net.named_parameters() if v.requires_grad}
    backbone=[v for k,v in params.items() if k.startswith(('dino.','cf.'))]
    head=[v for k,v in params.items() if not k.startswith(('dino.','cf.'))]
    optimizer=torch.optim.AdamW([dict(params=backbone,lr=5e-6),dict(params=head,lr=3e-4)],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    history=[]
    identity=sha256(json.dumps([rows,n,batch]).encode()).hexdigest()
    checkpoint=root/'resume.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['identity']!=identity or set(state['weights'])!=set(params):
            raise ValueError('Checkpoint does not match data or architecture')
        net.load_state_dict(state['weights'],strict=False)
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        history=state['history']
    for epoch in range(len(history),epochs):
        torch.manual_seed(311+epoch)
        random.seed(311+epoch)
        selected=epoch_rows(rows,epoch,n)
        net.train()
        for enc in (net.dino,net.cf):
            enc.eval()
            enc.blocks[-1].train()
        total=0
        for step,(x,y) in enumerate(loader(work,selected,'train',batch,workers)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):
                loss=F.binary_cross_entropy_with_logits(net(x.to(device)),y.float().to(device))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(list(params.values()),1.)
            scaler.step(optimizer)
            scaler.update()
            total+=loss.item()*len(y)
            if step%100==0:
                print('Epoch',epoch+1,'batch',step,'loss',round(loss.item(),4),flush=True)
        history.append(total/len(selected))
        weights={k:p.detach().cpu() for k,p in params.items()}
        save(dict(weights=weights,optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                  history=history,identity=identity),checkpoint)
        print('Checkpoint',epoch+1,'mean loss',history[-1],flush=True)
    save({k:p.detach().cpu() for k,p in params.items()},root/'trainable.pt')
    (root/'training-history.json').write_text(json.dumps(history))
    return history


@torch.inference_mode()
def scores(net,work,rows,mode='clean',batch=16,workers=2):
    device=next(net.parameters()).device
    net.eval()
    results=[]
    for x,_ in loader(work,rows,mode,batch,workers):
        with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            results.extend(net(x.to(device)).float().cpu().tolist())
    if not np.isfinite(results).all():
        raise ValueError('Nonfinite output')
    return np.array(results)


def calibrate(net,work,root,rows,workers=2):
    from sklearn.linear_model import LogisticRegression
    cal=[r for r in rows if r[3]=='calibration']
    y=[r[4] for r in cal]
    s=scores(net,work,cal,workers=workers)
    model=LogisticRegression(class_weight='balanced').fit(s[:,None],y)
    if model.coef_[0,0]<=0:
        raise ValueError('Calibration failed. Check class order.')
    config=dict(slope=float(model.coef_[0,0]),intercept=float(model.intercept_[0]),threshold=.5,
                dino=DINO,community_forensics=CF,genimage=VERSION,calibration=len(y),qualified=False)
    (root/'config.json').write_text(json.dumps(config,indent=2))
    return config


def metrics(y,p):
    from sklearn.metrics import roc_auc_score, confusion_matrix
    y=np.array(y)
    p=np.array(p)
    if set(y)!={0,1} or not np.isfinite(p).all() or len(y)!=len(p):
        raise ValueError('Need both classes and finite predictions')
    tn,fp,fn,tp=map(int,confusion_matrix(y,p>=.5,labels=[0,1]).ravel())
    return dict(n=len(y),accuracy=(tn+tp)/len(y),balanced_accuracy=(tn/(tn+fp)+tp/(tp+fn))/2,
                fpr=fp/(tn+fp),recall=tp/(tp+fn),auc=float(roc_auc_score(y,p)),
                confusion=[[tn,fp],[fn,tp]])


def evaluate(net,work,root,rows,config,workers=2):
    from scipy.special import expit
    report=dict(qualified=False,scope='Development and generator holdout. Pretraining overlap unknown.')
    predictions=[]
    for split,mode in [('test','clean'),('holdout','clean'),('test','social')]:
        part=[r for r in rows if r[3]==split]
        p=expit(config['slope']*scores(net,work,part,mode,workers=workers)+config['intercept'])
        y=np.array([r[4] for r in part])
        group=np.array([r[2] for r in part])
        name=split+'_'+mode
        report[name]=metrics(y,p)
        for g in sorted(set(group)):
            if g=='Real':
                continue
            mask=(group==g) | (group=='Real')
            report[name+'/'+g]=metrics(y[mask],p[mask])
        predictions.extend(dict(key=r[5],source=r[2],label=r[4],score=float(s),condition=name) for r,s in zip(part,p))
        print(name,report[name],flush=True)
    (root/'predictions.json').write_text(json.dumps(predictions))
    (root/'image-evaluation.json').write_text(json.dumps(report,indent=2))
    return report
