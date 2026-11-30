"""ImageNet subject suggestions, kept separate from authenticity inference."""
from functools import lru_cache
import io
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

ASSETS = Path(__file__).parent / 'resources' / 'vision'
LOCK = Lock()


@lru_cache(maxsize=1)
def load():
    import cv2
    return cv2.dnn.readNetFromONNX(str(ASSETS / 'squeezenet.onnx')), (ASSETS / 'classes.txt').read_text().splitlines()


def describe_image(raw):
    with Image.open(io.BytesIO(raw)) as image:
        rgb = ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'), (224,224), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.float32) / 255
    array = ((array - [0.485,0.456,0.406]) / [0.229,0.224,0.225]).astype(np.float32)
    with LOCK:
        net, labels = load()
        net.setInput(array.transpose(2,0,1)[None])
        scores = net.forward().flatten()
    if not (scores.min() >= 0 and np.isclose(scores.sum(),1,atol=1e-4)):
        scores = np.exp(scores-scores.max())
        scores /= scores.sum()
    top = int(scores.argmax())
    return {'model':'ImageNet SqueezeNet 1.1', 'subject':labels[top] if scores[top] >= .5 else None,
            'note':'The center crop is compared with 1,000 object categories. This contextual check does not identify events or validate captions.'}
