"""Bounded prefix samples for development. Never read public test files here."""
import csv
import io
from pathlib import Path
import requests

REVISIONS = {'yaful/MAGE':'342663f0a2b775455c023f5d36a1341ff0ec5402',
             'liamdugan/raid':'865cac74188466cb0c3b7574a10204007b57a459'}


def rows(repo):
    size = (32 if repo=='yaful/MAGE' else 8)*1024*1024
    path = Path('data/public')/repo.split('/')[-1]/(REVISIONS[repo]+str(size)+'.csv.part')
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        url = f'https://huggingface.co/datasets/{repo}/resolve/{REVISIONS[repo]}/train.csv'
        old = path.parent/(REVISIONS[repo]+'.csv.part')
        if old.exists() and old.stat().st_size==size:
            old.replace(path)
    if not path.exists():
        with requests.get(url,headers={'Range':f'bytes=0-{size-1}'},timeout=90,stream=True) as r:
            if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes 0-{size-1}/'):
                raise ValueError('Unexpected CSV range')
            data = r.content
            if len(data)!=size:
                raise ValueError('Incomplete download')
            path.write_bytes(data)
    reader = csv.DictReader(io.StringIO(path.read_bytes().decode('utf-8-sig',errors='ignore')))
    records = list(reader)[:-1]
    return records


if __name__=='__main__':
    from collections import Counter
    for repo in REVISIONS:
        print(repo,Counter((r.get('src'),r.get('label'),r.get('model')) for r in rows(repo)).most_common(10))
