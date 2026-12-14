"""Paired perturbations on a fixed subset. Never count derivatives as new samples."""
from io import BytesIO
import json
from PIL import Image, ImageOps
from evaluation.image_v5 import OUT, samples
from evaluation.image_v5_external import DATA
from evaluation.image_v5_hybrid import Hybrid
from evaluation.image_v5_validate import summarize


def variants(raw):
    with Image.open(BytesIO(raw)) as image:
        photo = ImageOps.exif_transpose(image).convert('RGB')
    yield 'native', raw
    def encoded(im, fmt='PNG'):
        buf = BytesIO()
        im.save(buf, format=fmt, quality=75)
        return buf.getvalue()
    yield 'jpeg75', encoded(photo, 'JPEG')
    def scale(side):
        return photo.resize(tuple(round(n*side/min(photo.size)) for n in photo.size),
                            Image.Resampling.LANCZOS)
    yield 'small32', encoded(scale(32))
    yield 'large384', encoded(scale(384))
    surface = Image.new('RGB',(640,640),(24,28,36))
    content = ImageOps.contain(photo,(576,576))
    surface.paste(content, ((640-content.width)//2,(640-content.height)//2))
    yield 'simulated_screen', encoded(surface)


def stress():
    import torch
    torch.set_num_threads(3)
    model = Hybrid()
    output = {}
    external = json.loads((DATA/'manifest.json').read_text())
    for source in ('external','CIFAKE','OpenFake'):
        if source == 'external':
            data = ((r['key'],r['label'],(DATA/r['key']).read_bytes()) for r in external)
        else:
            data = ((key,y,raw) for key,s,y,raw in samples() if s==source)
        counts = [0,0]
        grouped = {}
        for key,y,raw in data:
            if counts[y]>=12:
                continue
            counts[y]+=1
            for mode,variant in variants(raw):
                grouped.setdefault(mode,[]).append(dict(key=key,label=y,**model.predict(variant)))
            if min(counts)==12:
                break
        if counts!=[12,12]:
            raise ValueError('Incomplete paired set')
        output[source] = {mode:summarize(rows) for mode,rows in grouped.items()}
        print(source,output[source],flush=True)
        (OUT/(source+'-stress-rows.json')).write_text(json.dumps(grouped))
    (OUT/'stress.json').write_text(json.dumps(dict(qualified=False,results=output),indent=2))


if __name__=='__main__':
    stress()
