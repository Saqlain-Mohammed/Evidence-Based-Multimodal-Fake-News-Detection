"""Reproduce the Colab V5.2 experiment locally from pinned public shards."""
from pathlib import Path
from zipfile import ZipFile
import json
import tempfile
import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageOps
from io import BytesIO
from hashlib import sha256
from training.image_v4 import download,FAMILIES,RESERVED
from training.image_v52 import collect,train
from training.make_image_v52 import build,OUT,ROOT


def subset(src,jobs,target):
    required={r['key']:r for r in jobs}
    with ZipFile(target,'w') as z:
        for batch in pq.ParquetFile(src).iter_batches(batch_size=16):
            for item in batch.to_pylist():
                raw=item['image']['bytes']
                key=sha256(raw).hexdigest()
                if key not in required:
                    continue
                r=required.pop(key)
                if FAMILIES[item['generator']]!=r['source'] or item['label']!=r['label']:
                    raise ValueError('Wrong label or source')
                with Image.open(BytesIO(raw)) as im:
                    image=ImageOps.exif_transpose(im).convert('RGB')
                image.thumbnail((512,512),Image.Resampling.LANCZOS)
                buf=BytesIO()
                image.save(buf,'JPEG',quality=95,subsampling=0)
                z.writestr(r['name'],buf.getvalue())
    if required:
        raise ValueError('Incomplete shard')


def main():
    out=OUT/'image-v52'/'full'
    out.mkdir(parents=True,exist_ok=True)
    shards=json.loads((ROOT/'training/image_v4_shards.json').read_text())
    previous=Path.home()/'Downloads/ClaimVen-Image-V51.zip'
    if sha256(previous.read_bytes()).hexdigest()!='e84ccb063ca7a0b99759398806a64b46a054fda50b67a159b661d874fd370fdd':
        raise ValueError('Archive mismatch')
    with ZipFile(previous) as z:
        rows=json.loads(z.read('scores.json'))
        baseline=json.loads(z.read('report.json'))['overall']
    by_key={}
    cache=out/'features'
    for i in range(1,10):
        name=f'gen-{i:02}.zip'
        jobs=[r for r in rows if r['archive']==name]
        key=sha256(json.dumps(jobs,sort_keys=True).encode()).hexdigest()
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            work=Path(tmp)
            if not (cache/(key+'.npz')).exists():
                download(shards[i],work/'src.parquet')
                subset(work/'src.parquet',jobs,work/name)
            x=collect(jobs,work,cache)
            by_key.update({r['key']:v for r,v in zip(jobs,x,strict=True)})
    x=np.stack([by_key[r['key']] for r in rows])
    with np.load(OUT/'image-v52/pilot.npz') as d:
        report=train(rows,x,d['a'],d['b'],d['keys'].tolist(),out)
    report['previous']=baseline
    (out/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
