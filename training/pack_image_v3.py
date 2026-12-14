"""Package only public images for the portable V3 notebook."""
from hashlib import sha256
import json
from zipfile import ZipFile, ZIP_DEFLATED
import pyarrow.parquet as pq
from training.image_embeddings import ROOT, PACK, records, read

OUT=ROOT/'artifacts/experiments'


def build():
    dest=OUT/'image-v3-data.zip'
    rows=[]
    seen=set()
    with ZipFile(dest.with_suffix('.tmp'),'w',ZIP_DEFLATED) as out:
        def add(raw,source,split,label,key):
            if sha256(raw).hexdigest()!=key or key in seen:
                raise ValueError('Repeated or modified image')
            seen.add(key)
            out.writestr(key,raw)
            rows.append([key,source,split,int(label)])
        wanted=set(json.loads((OUT/'image-v2/train.json').read_text()))
        table=pq.read_table(ROOT/'data/public/cifake/train.parquet')
        assert json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']==['FAKE','REAL']
        for r in table.to_pylist():
            raw=r['image']['bytes']
            key=sha256(raw).hexdigest()
            if key in wanted:
                add(raw,'CIFAKE','train',1-r['label'],key)
                wanted.remove(key)
        if wanted or len(rows)!=30000:
            raise ValueError('Incomplete CIFAKE subset')
        with ZipFile(PACK) as z:
            extra=[r for r in json.loads(z.read('manifest.json')) if r['task']=='image' and r['split']=='calibration']
            for r in records()+extra:
                split={'regression':'test','validation':'calibration'}.get(r['split'],r['split'])
                add(read(r,z),r['source'],split,r['label'],r['sha256'])
        manifest=json.dumps(rows,separators=(',',':'))
        out.writestr('manifest.json',manifest)
    dest.with_suffix('.tmp').replace(dest)
    (OUT/'image-v3-manifest.json').write_text(manifest)
    print(len(rows),dest.stat().st_size,sha256(dest.read_bytes()).hexdigest())


if __name__=='__main__':
    build()
