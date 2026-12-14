"""Check exact overlaps and screen external images for close perceptual hashes."""
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from evaluation.image_v5 import BASE, OUT, samples
from evaluation.image_v5_external import DATA


def fingerprint(raw):
    with Image.open(BytesIO(raw)) as im:
        thumbnail = ImageOps.exif_transpose(im).convert('L').resize((32,32),Image.Resampling.LANCZOS)
        block = dctn(np.asarray(thumbnail,dtype=float),norm='ortho')[:8,:8]
    return int.from_bytes(np.packbits(block>np.median(block)).tobytes(),'big')


def audit():
    reference = {k:fingerprint(raw) for k,_,_,raw in samples()}
    known = {r[0] for r in json.loads((BASE/'image-v3-manifest.json').read_text())}
    with ZipFile(BASE/'image-v4/c1d8f108083b/ClaimVen-Image-V4.zip') as archive:
        known.update(r['key'] for r in json.loads(archive.read('predictions.json')))
    known.update(r['key'] for r in json.loads((OUT/'transfer.json').read_text())['predictions'])
    pairs = []
    rows = json.loads((DATA/'manifest.json').read_text())
    for row in rows:
        key = row['key']
        raw = (DATA/key).read_bytes()
        if sha256(raw).hexdigest()!=key or key in known:
            raise ValueError('Image integrity or known overlap failure')
        value = fingerprint(raw)
        for previous, other in reference.items():
            distance = (value ^ other).bit_count()
            if distance<=5:
                pairs.append([key,previous,distance])
        reference[key] = value
        known.add(key)
    report = dict(files=len(rows),flagged_pairs=pairs, max_distance=5,
                  scope='Perceptual hash screen within external and against 384 development images only')
    (OUT/'overlap.json').write_text(json.dumps(report,indent=2))
    print(len(rows),'files,',len(pairs),'possible near-duplicate pairs')


if __name__=='__main__':
    audit()
