"""Run the local V5.2 experiment on one file. Research only."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import joblib
from PIL import Image
from evaluation.image_v5 import BASE,load,score
from evaluation.image_v3_cpu import SmallDetector
from training.image_v52 import predict


class Candidate:
    def __init__(self):
        # Only load locally trained bundles, never user-submitted model files.
        self.bundle=joblib.load(BASE/'image-v52/full/candidate.joblib')
        self.v3=SmallDetector()
        self.detectra=load()

    def inspect(self,raw):
        if len(raw)>20*1024*1024:
            raise ValueError('Image exceeds 20 MiB')
        with Image.open(BytesIO(raw)) as im:
            if im.format not in ('JPEG','PNG','WEBP') or getattr(im,'is_animated',False):
                raise ValueError('Expected a still JPEG, PNG or WebP')
            if min(im.size)<16 or max(im.size)>8*min(im.size) or im.width*im.height>25000000:
                raise ValueError('Unsupported dimensions for this experiment')
            im.verify()
        prediction=predict(self.bundle,raw,self.v3(raw),score(self.detectra,raw))
        return dict(qualified=False,scope='Experimental image generation signal only',
                    model_score=prediction['score'],verdict=prediction['verdict'])


if __name__=='__main__':
    import torch
    torch.set_num_threads(3)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    args=parser.parse_args()
    with args.image.open('rb') as image:
        raw=image.read(20*1024*1024+1)
    print(json.dumps(Candidate().inspect(raw),indent=2))
