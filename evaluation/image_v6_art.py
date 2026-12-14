"""Deterministic cross-source test on human paintings and generated art."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import requests
from backend.image_v6 import THRESHOLD, classify
from evaluation.image_v5 import BASE, metrics

REPO = 'DataScienceProject/Art_Images_Ai_And_Real_'
REV = '976bda27fb3116dfb40a64bb6abe2a88a4926af7'


def download(name):
    url = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}'
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=35)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise


def main():
    folder = BASE/'image-v6'/'art'
    folder.mkdir(parents=True, exist_ok=True)
    meta = requests.get(f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}',timeout=30)
    meta.raise_for_status()
    names = [s['rfilename'] for s in meta.json()['siblings']]
    plan = []
    for label in ('fake', 'real'):
        options = [p for p in names if p.startswith(f'datasets/test_set/{label}/') and p.lower().endswith(('.png','.jpg','.jpeg'))]
        if len(options) < 50:
            raise ValueError('Incomplete test split')
        plan.extend(sorted(options,key=lambda p:sha256(p.encode()).digest())[:50])
    rows = []
    with ThreadPoolExecutor(5) as pool:
        for name,raw in zip(plan,pool.map(download,plan),strict=True):
            rows.append(dict(name=name,key=sha256(raw).hexdigest(),label=int('/fake/' in name),
                             score=classify(raw)['model_score']))
    if len({r['key'] for r in rows}) != len(rows):
        raise ValueError('Duplicate art samples')
    result = dict(revision=REV,threshold=THRESHOLD,**metrics(rows,THRESHOLD))
    (folder/'evaluation.json').write_text(json.dumps(dict(result=result,rows=rows),indent=2))
    print(result)


if __name__ == '__main__':
    main()
