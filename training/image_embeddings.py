"""Extract frozen ViT embeddings and logits for the large-image experiment."""
from hashlib import sha256
from pathlib import Path
import io
import json
from zipfile import ZipFile
import numpy as np
from PIL import Image
from training.image_calibration_data import DATA

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = 'b89f36275f3bf5e2b040eee36597a8f19db051bff9a473a9cf7b2466284fb387'
CACHE = ROOT/'artifacts/experiments'/('commfor-'+WEIGHT[:12])
PACK = ROOT/'artifacts/colab/bundle/public.zip'


def records():
    rows = []
    for block in range(10):
        for label in (0,1):
            for r in json.loads((DATA/f'{label}-{block}.json').read_text()):
                rows.append(dict(r,split='train' if block<8 else 'validation'))
    with ZipFile(PACK) as z:
        rows.extend(r for r in json.loads(z.read('manifest.json')) if r['task']=='image' and r['split']=='regression')
    if len({r['sha256'] for r in rows})!=len(rows) or len({(r['source'],r['group']) for r in rows})!=len(rows):
        raise ValueError('Repeated image or group across partitions')
    return rows


def read(r,z):
    raw = z.read(r['path']) if 'path' in r else (DATA/r['sha256']).read_bytes()
    if sha256(raw).hexdigest()!=r['sha256']:
        raise ValueError('Image hash mismatch')
    return raw


def encode(encoder,batch):
    import torch
    hidden = encoder.model.forward_features(batch)
    pooled = encoder.model.forward_head(hidden,pre_logits=True)
    scores = encoder.model.forward_head(hidden)
    return torch.cat([scores,pooled],dim=1).cpu().numpy()


def extract():
    import torch
    from training.cloud_features import Features
    torch.set_num_threads(3)
    path = ROOT/'data/cache/models--OwensLab--commfor-model-384/blobs'/WEIGHT
    if sha256(path.read_bytes()).hexdigest()!=WEIGHT:
        raise ValueError('Unexpected model weights')
    encoder = Features('image',local=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    with ZipFile(PACK) as z, torch.inference_mode():
        pending = []
        for r in records():
            raw = read(r,z)
            with Image.open(io.BytesIO(raw)) as im:
                if min(im.size)>64 and not (CACHE/(r['sha256']+'.npy')).exists():
                    pending.append(r)
        print(len(pending),'images pending',flush=True)
        for i in range(0,len(pending),4):
            batch = pending[i:i+4]
            tensors = []
            for r in batch:
                with Image.open(io.BytesIO(read(r,z))) as im:
                    tensors.append(encoder.transform(im.convert('RGB')))
            x = torch.stack(tensors).to(encoder.device)
            for r,v in zip(batch,encode(encoder,x),strict=True):
                dest = CACHE/(r['sha256']+'.npy')
                temp = dest.with_suffix('.tmp.npy')
                np.save(temp,v)
                temp.replace(dest)
            if i%32==0:
                print(i+len(batch),flush=True)


if __name__=='__main__':
    extract()
