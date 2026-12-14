"""New OpenFake rows for a locked large-image comparison. Keep separate from old inputs."""
from concurrent.futures import ThreadPoolExecutor
import json
from training.image_embeddings import ROOT, records

FRESH = ROOT/'data/public/openfake-image-v2'
OFFSETS = [1471+11000*i for i in range(8)]


def samples():
    seen = {r['sha256'] for r in records()}
    cohort = []
    for offset in OFFSETS:
        for r in json.loads((FRESH/f'{offset}.json').read_text()):
            if r['sha256'] in seen:
                continue
            seen.add(r['sha256'])
            if r['label'] not in ('real','fake'):
                raise ValueError('Unknown label')
            cohort.append(r)
    return cohort


def acquire():
    import evaluation.openfake_trial as source
    FRESH.mkdir(exist_ok=True,parents=True)
    original = source.DATA
    try:
        source.DATA = FRESH
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(source.read_block, OFFSETS))
    finally:
        source.DATA = original
    print(len(samples()),'new, byte-distinct images')


def evaluate():
    from hashlib import sha256
    import joblib
    import torch
    from training.cloud_features import Features
    from training.image_router import OUT, metrics, predict
    from training.image_frequency import features
    torch.set_num_threads(3)
    models = joblib.load(OUT/'large.joblib')
    models['small'] = joblib.load(OUT/'small.joblib')
    previous = joblib.load(ROOT/'artifacts/experiments/frequency-v1/image.joblib')
    encoder = Features('image',local=True)
    cohort = samples()
    for r in cohort:
        raw = (FRESH/r['sha256']).read_bytes()
        if sha256(raw).hexdigest()!=r['sha256']:
            raise ValueError('Unexpected image hash')
        r['candidate'] = predict(raw,models,encoder)
        r['baseline'] = float(previous.predict_proba([features(raw)])[0,1])
    y = [int(r['label']=='fake') for r in cohort]
    result = {k:metrics(y,[r[k] for r in cohort]) for k in ('baseline','candidate')}
    print(result)
    (OUT/'fresh.json').write_text(json.dumps(dict(qualified=False,metrics=result,rows=cohort),indent=2))


if __name__=='__main__':
    import sys
    if '--evaluate' in sys.argv:
        evaluate()
    else:
        acquire()
