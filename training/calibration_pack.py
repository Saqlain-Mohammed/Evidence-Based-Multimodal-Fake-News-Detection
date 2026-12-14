"""Create a public text calibration supplement disjoint from the original experiment."""
import hashlib
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def family(text):
    words = re.findall(r'\w+',text.casefold())
    return ' '.join(words[:35]), ' '.join(words[-35:])


def build(out, per_generator=125):
    occupied = set()
    with ZipFile(ROOT/'artifacts/colab/bundle/public.zip') as z:
        manifest = z.read('manifest.json')
        for r in json.loads(manifest):
            if r['task']=='text':
                occupied.update(family(z.read(r['path']).decode()))
    # Reserve all official evaluation and development prefixes/suffixes as well.
    for split in ('dev','test'):
        for batch in pq.ParquetFile(ROOT/f'data/public/semeval/{split}.parquet').iter_batches(columns=['text'],batch_size=512):
            for text in batch.column(0).to_pylist():
                if text:
                    occupied.update(family(text))
    rng = random.Random(311)
    goals = {m:per_generator for m in ('davinci','chatGPT','dolly','cohere')}
    goals['human'] = sum(goals.values())
    table = pq.read_table(ROOT/'data/public/semeval/train.parquet')
    ids = list(range(len(table)))
    rng.shuffle(ids)
    counts = Counter()
    selected = []
    for i in ids:
        model = table['model'][i].as_py()
        if counts[model]>=goals.get(model,0):
            continue
        text = table['text'][i].as_py()
        if not text or len(text.split())<20:
            continue
        keys = family(text)
        if occupied.intersection(keys):
            continue
        y = table['label'][i].as_py()
        if y!=int(model!='human'):
            raise ValueError('Unexpected SemEval label')
        occupied.update(keys)
        counts[model]+=1
        selected.append(dict(text=text,model=model,label=y,source=table['source'][i].as_py(),
                             sha256=hashlib.sha256(text.encode()).hexdigest()))
        if counts==goals:
            break
    if counts!=goals:
        raise ValueError('Insufficient unique samples')
    out.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(out,'x',compression=ZIP_DEFLATED) as z:
        z.writestr('calibration.json',json.dumps(dict(scope='calibration only',
                   manifest_sha256=hashlib.sha256(manifest).hexdigest(),rows=selected)))
    print(counts,hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':
    build(ROOT/'artifacts/experiments/text-supplement.zip')
