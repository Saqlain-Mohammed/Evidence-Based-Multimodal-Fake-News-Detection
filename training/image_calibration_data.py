"""Fetch public training previews only. Do not use OpenFake for fitting."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import io
import json
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image

DATA = Path(__file__).resolve().parents[1]/'data/public/image-calibration'
REPOS = [('jxie/flickr8k','56f58c967835f7c508d684f36bd7897cca9d7634'),
         ('elsaEU/ELSA_D3','d980a1702f9cfe0f5a367a83ccf377eb6d95a88f')]


def fetch(item):
    label, block = item
    repo, revision = REPOS[label]
    dest = DATA/f'{label}-{block}.json'
    if dest.exists():
        return
    offset = block*97
    with requests.Session() as session:
        session.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.6,status_forcelist=(429,500,502,503,504))))
        r = session.get('https://datasets-server.huggingface.co/rows',params=dict(
            dataset=repo,config='default',split='train',offset=offset,length=8),timeout=40)
        r.raise_for_status()
        if r.headers.get('x-revision')!=revision:
            raise ValueError('Review dataset revision')
        rows = []
        for i, entry in enumerate(r.json()['rows']):
            row = entry['row']
            field = 'image_gen'+str(i%4) if label else 'image'
            url = row[field]['src']
            if not url.startswith('https://datasets-server.huggingface.co/cached-assets/'):
                raise ValueError('Unexpected host')
            image = session.get(url,timeout=30)
            image.raise_for_status()
            raw = image.content
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            key = sha256(raw).hexdigest()
            (DATA/key).write_bytes(raw)
            rows.append(dict(source=repo,revision=revision,label=label,sha256=key,
                             group=str(row.get('id',entry['row_idx'])),offset=entry['row_idx'],
                             model=row.get('model_gen'+str(i%4),'photo')))
        if len(rows)!=8:
            raise ValueError('Incomplete block')
        dest.write_text(json.dumps(rows,indent=2))
        print(repo,offset,flush=True)


if __name__=='__main__':
    DATA.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch,[(label,i) for i in range(10) for label in (0,1)]))
