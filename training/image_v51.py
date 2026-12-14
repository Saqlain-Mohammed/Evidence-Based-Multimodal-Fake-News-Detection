"""V5.1 fixed split and shared inference for the two frozen experts."""
import json
from io import BytesIO
from zipfile import ZipFile
from PIL import Image, ImageOps
from evaluation.image_v5 import BASE, score, load
from evaluation.image_v3_cpu import SmallDetector

MODES = ('native','jpeg','tiny','enlarged','screen')
TRAIN = ('ADM','BigGAN','GLIDE','VQDM')


def transform(raw, mode):
    if mode == 'native':
        return raw
    with Image.open(BytesIO(raw)) as src:
        image = ImageOps.exif_transpose(src).convert('RGB')
    if mode in ('tiny','enlarged'):
        size = tuple(round(n*32/min(image.size)) for n in image.size)
        image = image.resize(size,Image.Resampling.LANCZOS)
        if mode=='enlarged':
            image = image.resize(tuple(n*12 for n in size),Image.Resampling.BICUBIC)
    elif mode=='screen':
        thumb = ImageOps.contain(image,(480,480))
        image = Image.new('RGB',(512,512),(24,28,36))
        image.paste(thumb,((512-thumb.width)//2,(512-thumb.height)//2))
    elif mode!='jpeg':
        raise ValueError('Unknown variant')
    buf = BytesIO()
    image.save(buf,'JPEG' if mode=='jpeg' else 'PNG',quality=75)
    return buf.getvalue()


def plan(rows, scale, excluded):
    buckets = {g:[] for g in (*TRAIN,'Real','SD15')}
    seen = set(excluded)
    for archive,name,g,split,y,key in sorted(rows,key=lambda r:r[-1]):
        if split!='train' or g not in buckets or key in seen:
            continue
        if y!=int(g!='Real'):
            raise ValueError('Conflicting label')
        seen.add(key)
        buckets[g].append((archive,name,g,y,key))
    jobs = []
    for split,n in [('fit',60*scale),('calibrate',40*scale),('test',40*scale)]:
        for i in range(n):
            for group in ('Real','SD15' if split=='test' else TRAIN[(i//5+i%5)%4]):
                if not buckets[group]:
                    raise ValueError('Too few examples in '+group)
                archive,name,g,y,key = buckets[group].pop()
                jobs.append(dict(archive=archive,name=name,source=g,label=y,key=key,
                                 split=split,mode=MODES[i%5]))
    return jobs


def extract(jobs, directory, out, device='cpu'):
    import torch
    torch.set_num_threads(3)
    small,large = SmallDetector(device=device),load()
    handles = {}
    try:
        for i,row in enumerate(jobs,1):
            target = out/(row['key']+'.json')
            if target.exists():
                prior = json.loads(target.read_text())
                if any(prior[k]!=v for k,v in row.items()):
                    raise ValueError('Checkpoint mismatch')
                continue
            path = directory/row['archive']
            if path not in handles:
                handles[path] = ZipFile(path)
            raw = transform(handles[path].read(row['name']),row['mode'])
            with Image.open(BytesIO(raw)) as im:
                side = min(im.size)
            result = dict(row,side=side,v3=float(small(raw)),detectra=score(large,raw))
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(target)
            if i%20==0:
                print(i,'of',len(jobs),flush=True)
    finally:
        for h in handles.values():
            h.close()


if __name__=='__main__':
    folder = BASE/'image-v4'
    out = BASE/'image-v51'/'pilot'
    out.mkdir(parents=True,exist_ok=True)
    rows = [['first.zip',*r] for r in json.loads((folder/'first.json').read_text())]
    excluded = {r[0] for r in json.loads((BASE/'image-v3-manifest.json').read_text())}
    excluded.update(r['key'] for r in json.loads((BASE/'image-v5/transfer.json').read_text())['predictions'])
    excluded.update(r['key'] for r in json.loads((BASE.parents[1]/'data/public/image-v5/external/manifest.json').read_text()))
    jobs = plan(rows,1,excluded)
    (out.parent/'pilot-plan.json').write_text(json.dumps(jobs))
    extract(jobs,folder,out)
