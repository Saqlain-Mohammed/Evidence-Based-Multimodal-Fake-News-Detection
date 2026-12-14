"""Cross-source V5 diagnostic, with exclusions for known development data."""
import json
from hashlib import sha256
from zipfile import ZipFile
from evaluation.image_v5 import BASE,OUT,ROOT,load,score,metrics


def cohort():
    d=ROOT/'data/public/openfake-image-v2'
    excluded={r[0] for r in json.loads((BASE/'image-v3-manifest.json').read_text())}
    for offset in [1471+11000*i for i in range(8)]:
        for r in json.loads((d/f'{offset}.json').read_text()):
            key=r['sha256']
            if key in excluded:
                continue
            raw=(d/key).read_bytes()
            if sha256(raw).hexdigest()!=key or r['label'] not in ('real','fake'):
                raise ValueError('Inconsistent image metadata')
            excluded.add(key)
            yield key,'OpenFake additional',r['model'],int(r['label']=='fake'),raw
    folder=BASE/'image-v4'
    with ZipFile(folder/'c1d8f108083b/ClaimVen-Image-V4.zip') as z:
        holdout={r['key']:r for r in json.loads(z.read('predictions.json')) if r['condition']=='holdout_clean'}
    rows=json.loads((folder/'val.json').read_text())
    with ZipFile(folder/'val.zip') as z:
        for family,count in [('Real',64),('Midjourney',32),('Wukong',32)]:
            eligible=sorted((r for r in rows if r[1]==family and r[4] in holdout),key=lambda r:r[4])
            if len(eligible)<count:
                raise ValueError('Missing holdout inputs')
            for name,g,split,y,key in eligible[:count]:
                if split!='holdout' or key in excluded or holdout[key]['label']!=y:
                    raise ValueError('Invalid split')
                excluded.add(key)
                yield key,'GenImage',g,y,z.read(name)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    net=load()
    rows=[]
    for key,source,g,y,raw in cohort():
        rows.append(dict(key=key,source=source,generator=g,label=y,score=score(net,raw)))
        if len(rows)%32==0:
            print(len(rows),flush=True)
    result={s:metrics([r for r in rows if r['source']==s]) for s in sorted({r['source'] for r in rows})}
    print(result)
    (OUT/'transfer.json').write_text(json.dumps(dict(qualified=False,metrics=result,predictions=rows),indent=2))
