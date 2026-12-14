"""Install or verify the exact speech checkpoint used by the local audio endpoint."""
import hashlib
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
from voice_generation import DIGEST, MODEL

REPO = 'SpeechAntiSpoofingBenchmarks/W2V2-AASIST'
REVISION = '28cd1839f4b5c85ba7c5f09c2e12c3b1a835c4cc'
SIZE = 1264789106


def verify(path):
    with path.open('rb') as stream:
        if path.stat().st_size != SIZE or hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Unexpected speech model digest')


def install():
    if MODEL.exists():
        verify(MODEL)
        return
    meta = requests.get(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}',
                        params={'blobs': 'true'}, timeout=30)
    meta.raise_for_status()
    filename, = [item['rfilename'] for item in meta.json()['siblings']
                 if (item.get('lfs') or {}).get('sha256') == DIGEST]
    url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}'
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=MODEL.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with requests.get(url, stream=True, timeout=(15, 90)) as response, tmp.open('wb') as out:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                out.write(chunk)
                if out.tell() > SIZE:
                    raise ValueError('Unexpected speech model size')
        verify(tmp)
        os.replace(tmp, MODEL)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    install()
    print('Verified W2V2-AASIST')
