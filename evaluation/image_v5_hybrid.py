"""Local research only. Each branch has its own decision threshold."""
from io import BytesIO
from functools import cached_property
from PIL import Image
from evaluation.image_v5 import load, score


class Hybrid:
    @cached_property
    def large(self):
        return load()

    @cached_property
    def tiny(self):
        from evaluation.image_v3_cpu import SmallDetector
        return SmallDetector()

    def predict(self, raw):
        with Image.open(BytesIO(raw)) as image:
            small = min(image.size) <= 64
        value = float(self.tiny(raw) if small else score(self.large, raw))
        if not 0 <= value <= 1:
            raise ValueError('Invalid detector score')
        threshold = .5 if small else .95
        return dict(branch='v3' if small else 'detectra', score=value,
                    threshold=threshold, generated=value >= threshold)
