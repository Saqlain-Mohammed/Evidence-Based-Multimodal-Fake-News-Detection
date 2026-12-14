"""Fetch only pinned public examples. Never upload submitted images."""
from pathlib import Path
import json
from hashlib import sha256
import requests
from backend.image_review import INDEX, fingerprint


def main():
    sources=json.loads((INDEX.parent/'media_sources.json').read_text())
    hashes={}
    for key,item in sources.items():
        if item['kind']!='image':
            continue
        response=requests.get(item['url'],timeout=30)
        response.raise_for_status()
        if sha256(response.content).hexdigest()!=key:
            raise ValueError('Reference changed. Verify the publication before updating.')
        hashes[key]=format(fingerprint(response.content),'016x')
    INDEX.write_text(json.dumps(hashes,indent=2))
    print('Indexed',len(hashes))


if __name__=='__main__':
    main()
