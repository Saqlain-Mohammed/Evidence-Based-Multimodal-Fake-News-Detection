"""Install the pinned GPTTrace v8 frame graph (nakas, CC BY-SA 4.0)."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

REVISION = '871aa986c6df888d35b6e7747d3d6b5eeac65226'
DIGEST = 'ef347d40d026370900653ab707e1dd66087af5686593eecb0b19a6b1c5d90819'
SOURCE = 'https://huggingface.co/nakas/gpttrace-video-v8'
MODEL = Path(__file__).resolve().parents[1] / 'data/public/gpttrace-v8/frames_fp16w.onnx'


def verify(path):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Unexpected video model digest')


def install():
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    if MODEL.exists():
        verify(MODEL)
        return
    url = f'{SOURCE}/resolve/{REVISION}/onnx/{MODEL.name}'
    with NamedTemporaryFile(dir=MODEL.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with requests.get(url, stream=True, timeout=(15, 90)) as response, tmp.open('wb') as out:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                out.write(chunk)
                if out.tell() > 633574709:
                    raise ValueError('Unexpected video model size')
        verify(tmp)
        os.replace(tmp, MODEL)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    install()
    print('Verified', MODEL)
