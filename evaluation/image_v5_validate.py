"""External benchmark with resumable inference and no parameter fitting."""
import json
from hashlib import sha256
from evaluation.image_v5_external import DATA, REV
from evaluation.image_v5 import OUT, BASE, ROOT
from evaluation.image_v5_hybrid import Hybrid


def summarize(rows):
    counts = [[0,0],[0,0]]
    for row in rows:
        counts[row['label']][int(row['generated'])] += 1
    (tn,fp),(fn,tp) = counts
    return dict(n=len(rows), confusion=counts, accuracy=(tn+tp)/len(rows),
                fpr=fp/(tn+fp), recall=tp/(tp+fn))


def main():
    manifest = (DATA/'manifest.json').read_bytes()
    normalized = manifest.replace(b'\r\n', b'\n')
    if sha256(normalized).hexdigest() != '6ec4877982dd671a4ba84819cadc18037edff3c644a34980c7a420ee82464333':
        raise ValueError('Expected the frozen external manifest')
    rows = json.loads(manifest)
    keys = {r['key'] for r in rows}
    if len(keys)!=1000 or len(rows)!=1000 or sum(r['label'] for r in rows)!=500:
        raise ValueError('Expected 500 unique files per class')
    prior = {r[0] for r in json.loads((BASE/'image-v3-manifest.json').read_text())}
    prior.update(r['key'] for r in json.loads((OUT/'transfer.json').read_text())['predictions'])
    if prior & keys:
        raise ValueError('Known duplicate')
    net = Hybrid()
    # Separate caches when either model or the routing code changes.
    code = b''.join((ROOT/'evaluation'/name).read_bytes() for name in
                    ('image_v5_hybrid.py','image_v3_cpu.py','image_v5.py'))
    dest = OUT/('external-'+sha256(code).hexdigest()[:16])
    dest.mkdir(exist_ok=True)
    for i,row in enumerate(rows,1):
        path = DATA/row['key']
        output = dest/(row['key']+'.json')
        raw = path.read_bytes()
        if sha256(raw).hexdigest()!=row['key']:
            raise ValueError('Invalid image '+row['name'])
        if not output.exists():
            result = net.predict(raw)
            tmp = output.with_suffix('.tmp')
            tmp.write_text(json.dumps(result))
            tmp.replace(output)
        row.update(json.loads(output.read_text()))
        if i%100==0:
            print(i,flush=True)
    result = dict(qualified=False, dataset_revision=REV, manifest_hash=sha256(manifest).hexdigest(),
                  scope='External diagnostic. Group and pretraining overlap unknown.',
                  tiny_count=sum(r['branch']=='v3' for r in rows), **summarize(rows))
    print(result)
    (OUT/'external.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
