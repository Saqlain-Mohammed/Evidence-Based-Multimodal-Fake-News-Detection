"""Compare the V5 specialist to V4 on identical keys without changing cutoffs."""
import json
from zipfile import ZipFile
from io import BytesIO
from PIL import Image
from evaluation.image_v5 import BASE,OUT,metrics,samples


def resolution_projection(images, replay, v3_small):
    """Estimate only on the original 384. V3 has aggregate counts, not image scores."""
    by_key = {row['key']: row for row in replay}
    seen = set()
    large = []
    small_counts = [0, 0]
    for key, source, label, raw in images:
        row = by_key[key]
        if key in seen or row['label'] != label or row['source'] != source:
            raise ValueError('Invalid image join')
        seen.add(key)
        with Image.open(BytesIO(raw)) as image:
            tiny = min(image.size) <= 64
        if tiny != (source == 'CIFAKE'):
            raise ValueError('Cannot use aggregate V3 counts on mixed resolutions')
        if tiny:
            small_counts[label] += 1
        else:
            large.append(row)
    if len(seen) != len(replay) or small_counts != list(map(sum, v3_small)):
        raise ValueError('Incomplete resolution cohort')
    big = metrics(large)['confusion']
    combined = [[a+b for a,b in zip(x,y,strict=True)] for x,y in zip(v3_small,big,strict=True)]
    (tn,fp),(fn,tp) = combined
    return dict(scope='Post-hoc development estimate only. Size perfectly separates the sources.',
                n=len(seen), v3_small=sum(small_counts), specialist_large=len(large),
                accuracy=(tn+tp)/len(seen), recall=tp/(tp+fn), fpr=fp/(tn+fp), confusion=combined)


def comparison(audit, replay, transfer, v4):
    keys=set(audit['shared_miss_keys'])
    if len(keys)!=42:
        raise ValueError('Unexpected overlap cohort')
    subset=[r for r in replay if r['key'] in keys]
    if len(subset)!=len(keys) or {r['key'] for r in subset}!=keys or not all(r['label']==1 for r in subset):
        raise ValueError('Incomplete shared misses')
    results=dict(qualified=False,threshold=.95,shared_misses=len(keys),
                 recovered=sum(r['score']>=.95 for r in subset))
    previous={r['key']:r for r in v4 if r['condition'] in ('test_clean','holdout_clean')}
    if len({r['key'] for r in replay+transfer})!=len(replay+transfer):
        raise ValueError('Overlapping evaluation data')
    for source in ('OpenFake','CIFAKE','GenImage'):
        cohort=[r for r in replay+transfer if r['source']==source]
        old=[previous[r['key']] for r in cohort]
        if any(r['label']!=s['label'] for r,s in zip(cohort,old,strict=True)):
            raise ValueError('Conflicting labels')
        results[source]=dict(v4=metrics(old,.5),candidate=metrics(cohort))
    results['OpenFake additional']=metrics([r for r in transfer if r['source']=='OpenFake additional'])
    return results


if __name__=='__main__':
    with ZipFile(BASE/'image-v4/c1d8f108083b/ClaimVen-Image-V4.zip') as archive:
        old=json.loads(archive.read('predictions.json'))
    replay=json.loads((OUT/'benchmark.json').read_text())['predictions']
    report=comparison(json.loads((BASE/'image-paired-audit.json').read_text()),
                      replay,
                      json.loads((OUT/'transfer.json').read_text())['predictions'],old)
    with ZipFile(BASE/'image-v3/47c17fba20c3/ClaimVen-Image-V3.zip') as archive:
        small=json.loads(archive.read('image-evaluation.json'))['CIFAKE']['confusion']
    report['resolution_projection']=resolution_projection(samples(),replay,small)
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2))
    print(report)
