"""Frozen Community Forensics regression on the existing OpenFake preview set.

Run with python -m evaluation.community_forensics_trial. This reused test set
cannot qualify a new model. No thresholds are fitted here.
"""
import hashlib
import json
from pathlib import Path
import time

from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import timm
import torch
from torchvision import transforms

from evaluation.reliability_metrics import measure
from evaluation.qualification import assess_binary

ROOT = Path(__file__).resolve().parents[1]
REVISION = '6076002bf0d9dd37537f965ee2f06f826c333b61'


def main():
    torch.set_num_threads(2)
    path = hf_hub_download('OwensLab/commfor-model-384', 'model.safetensors',
                           revision=REVISION, cache_dir=ROOT/'data/cache')
    model = timm.create_model('vit_small_patch16_384.augreg_in21k_ft_in1k',
                              pretrained=False, num_classes=1).eval()
    state = load_file(path)
    model.load_state_dict({key.removeprefix('vit.'): value for key, value in state.items()}, strict=True)
    transform = transforms.Compose([
        transforms.Resize(440), transforms.CenterCrop(384), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])
    data = ROOT/'data/public/openfake-previews'
    expected = json.loads((ROOT/'evaluation/openfake_trial.json').read_text())['ids']
    rows = {row['id']: row for p in data.glob('*.json') for row in json.loads(p.read_text())}
    samples = [rows[key] for key in expected]
    predictions = []
    started = time.monotonic()
    with torch.inference_mode():
        for index, row in enumerate(samples):
            raw = (data/row['sha256']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row['sha256']:
                raise ValueError('Frozen input hash mismatch')
            with Image.open(data/row['sha256']) as image:
                score = float(model(transform(image.convert('RGB')).unsqueeze(0)).sigmoid().item())
            predictions.append(dict(id=row['id'], generator=row['model'],
                                    label=int(row['label'] == 'fake'), score=score))
            if (index + 1) % 16 == 0:
                print(f'Processed {index + 1}/{len(samples)}', flush=True)
    labels = [r['label'] for r in predictions]
    scores = [r['score'] for r in predictions]
    result = dict(model='OwensLab/commfor-model-384', revision=REVISION,
                  checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                  scope='Previously inspected OpenFake previews; regression only',
                  seconds=time.monotonic()-started, metrics=measure(labels, scores),
                  diagnostics=assess_binary(labels, (np.asarray(scores) >= .5).astype(int), expected),
                  predictions=predictions)
    target = ROOT/'evaluation/community_forensics_trial.json'
    target.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result['metrics'], indent=2))


if __name__ == '__main__':
    main()
