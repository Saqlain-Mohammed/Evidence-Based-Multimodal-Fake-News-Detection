"""Local noncommercial image classifier using one pinned Detectra model."""
from functools import lru_cache
from io import BytesIO
from threading import Lock

from PIL import Image
from evaluation.image_v5 import HASH, MODEL, load, score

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
