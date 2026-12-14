"""Re-encode samples at a common resolution to test dependence on input size."""
import io
import json
from zipfile import ZipFile
import joblib
import numpy as np
from PIL import Image
from training.image_embeddings import ROOT, PACK, read
from training.image_frequency import features
from training.image_router import metrics, OUT


def jpeg(raw,size):
    with Image.open(io.BytesIO(raw)) as im:
        image = im.convert('RGB')
        if size:
            image = image.resize((size,size),Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        image.save(buf,'JPEG',quality=80)
    return buf.getvalue()


def run():
    previous = joblib.load(ROOT/'artifacts/experiments/frequency-v1/image.joblib')
    current = joblib.load(OUT/'small.joblib')
    result = {}
    with ZipFile(PACK) as z:
        test = [r for r in json.loads(z.read('manifest.json')) if r['task']=='image' and r['split']=='regression']
        for source in ('CIFAKE','OpenFake'):
            rows = [r for r in test if r['source']==source]
            y = [r['label'] for r in rows]
            x = [features(jpeg(read(r,z),32)) for r in rows]
            result[source] = {name:metrics(y,model.predict_proba(x)[:,1]) for name,model in
                              [('previous',previous),('current',current)]}
    (OUT/'jpeg32.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    run()
