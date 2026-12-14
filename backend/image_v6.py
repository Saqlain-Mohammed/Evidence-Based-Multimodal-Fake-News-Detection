"""Local noncommercial image classifier using one pinned Detectra model."""
from functools import lru_cache
from io import BytesIO
from threading import Lock

from PIL import Image
import hashlib
import os
from pathlib import Path
import numpy as np
from PIL import ImageOps
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ('models/public/image_ai/detectra.onnx' if os.getenv('VERCEL') == '1'
                else 'data/public/image-v5/detectra.onnx')
# s-gehring/detectra-openfake (CC BY-NC 4.0), revision c84565e5bf8969d95908e12844f551e77ae87105
HASH='b5bd0fd699469b721b00f6a5626a2616b2b0a34283eece124d90451147ab7fc6'


def load():
    import onnxruntime as ort
    with MODEL.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != HASH:
            raise ValueError('Unexpected image model digest')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2 if os.getenv('VERCEL') else 3
    return ort.InferenceSession(str(MODEL), opts, providers=['CPUExecutionProvider'])


def tensor(image,side):
    w,h=image.size
    w,h=w*side//min(w,h),h*side//min(w,h)
    resized=image.resize((w,h),Image.Resampling.BILINEAR)
    left,top=round((w-384)/2),round((h-384)/2)
    crop=resized.crop((left,top,left+384,top+384))
    pixels=np.array(crop,dtype=np.float32)/255
    pixels=(pixels-[.485,.456,.406])/[.229,.224,.225]
    return np.ascontiguousarray(pixels.transpose(2,0,1)[None],dtype=np.float32)


def score(session,raw):
    with Image.open(BytesIO(raw)) as im:
        image=ImageOps.exif_transpose(im).convert('RGB')
    def single(side):
        logit=session.run(['logits'],{'pixel_values':tensor(image,side)})[0].item()
        if not np.isfinite(logit):
            raise ValueError('Nonfinite inference')
        return float(expit(.552*logit+.1933))
    p=single(440)
    return max(p,single(576),single(768)) if .5<=p<.95 else p

THRESHOLD = 0.95
_lock = Lock()


class UnsupportedImage(ValueError):
    """An image outside the classifier's input limits."""


@lru_cache(maxsize=1)
def _session():
    if not MODEL.is_file():
        raise FileNotFoundError("V6 Detectra weights are missing")
    return load()


def classify(raw):
    with Image.open(BytesIO(raw)) as image:
        short, long = sorted(image.size)
        if image.format not in ('JPEG', 'PNG', 'WEBP') or getattr(image, 'is_animated', False):
            raise UnsupportedImage("Choose a still JPEG, PNG or WebP image.")
        if short < 16 or long > 8 * short or short * long > 25_000_000:
            raise UnsupportedImage("V6 accepts images of at least 16 pixels per side and up to an 8-to-1 aspect ratio and 25 megapixels.")
    with _lock:
        value = score(_session(), raw)
    verdict = 'Likely AI-generated' if value >= THRESHOLD else 'Likely non-AI'
    explanation = (f"The V6 visual score was {value:.2%}. Scores of {THRESHOLD:.0%} or higher "
                   "select the AI-generated class.")
    if short <= 64:
        explanation += " Detail is limited. V6 scored 50% on the tiny CIFAKE image test."
    return dict(id='image_ai', name='V6 image classifier', version='6', status='analyzed',
                revision=HASH, qualified=False, model_score=value, probability=value,
                decision_threshold=THRESHOLD, verdict=verdict, explanation=explanation)
