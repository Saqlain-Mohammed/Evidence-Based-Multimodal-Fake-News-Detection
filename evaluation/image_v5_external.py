"""Freeze a public external diagnostic before scoring. Never fit on these files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import requests
from evaluation.image_v5 import ROOT

REPO = 'eddyfox8812/ai-vs-real-2k-images'
REV = '57609fdb2c9d0893f5bdc7181d09fead498e80e5'
DATA = ROOT/'data/public/image-v5/external'


def fetch(row):
    path = DATA/row['key']
    if path.exists() and sha256(path.read_bytes()).hexdigest() == row['key']:
        return True
    response = requests.get(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{row['name']}", timeout=60)
    if response.status_code in (429, 502, 503, 504):
        return False
    response.raise_for_status()
    if sha256(response.content).hexdigest() != row['key']:
        raise ValueError('Unexpected file')
    path.write_bytes(response.content)
    return True


def freeze():
    DATA.mkdir(exist_ok=True, parents=True)
    response = requests.get(f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true', timeout=30)
    response.raise_for_status()
    files = {f['rfilename']:f['lfs']['sha256'] for f in response.json()['siblings'] if f['rfilename'].endswith('.jpg')}
    rows = []
    seen = set()
    for label, folder in enumerate(['real','ai']):
        names = sorted((n for n in files if n.split('/')[1] == folder), key=lambda n:sha256(n.encode()).digest())
        for name in names:
            if files[name] in seen:
                continue
            rows.append(dict(key=files[name], name=name, label=label))
            seen.add(files[name])
            if len(rows) == 500*(label+1):
                break
    if len(rows) != 1000:
        raise ValueError('Insufficient unique files')
    rows.sort(key=lambda r:r['key'])
    manifest = DATA/'manifest.json'
    content = json.dumps(rows, indent=2)
    if manifest.exists() and manifest.read_text() != content:
        raise ValueError('Manifest changed')
    manifest.write_text(content)
    return rows


if __name__ == '__main__':
    with ThreadPoolExecutor(6) as pool:
        for i, ok in enumerate(pool.map(fetch, freeze()),1):
            if not ok:
                raise RuntimeError('Download interrupted. Retry later to resume.')
            if i%100==0:
                print(i,flush=True)
