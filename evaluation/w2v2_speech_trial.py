"""Pinned W2V2-AASIST external regression; raw score ranking, no test calibration."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))
from speech_probe import waveform

REVISION = '28cd1839f4b5c85ba7c5f09c2e12c3b1a835c4cc'
DIGEST = '837169def567cd68d94f7b5a6bd7ef55a7b64ea9cec61364944bcb66521e92d3'


def main():
    model = ROOT/'data/cache/models--SpeechAntiSpoofingBenchmarks--W2V2-AASIST/blobs'/DIGEST
    with model.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Checkpoint hash mismatch')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])
    data = ROOT/'data/public/in-the-wild-viewer'
    expected = json.loads((ROOT/'evaluation/wild_speech_trial.json').read_text())['sample_ids']
    rows = {r['id']:r for p in data.glob('*.json') for r in json.loads(p.read_text())}
    predictions = []
    started = time.monotonic()
    for i, identifier in enumerate(expected):
        row = rows[identifier]
        path = data/(row['sha256']+'.wav')
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Input hash mismatch')
        wave = waveform(path)
        if wave is None:
            raise ValueError('Unsupported silent recording in frozen regression')
        logits = session.run(['logits'], {'wav':wave[None]})[0]
        # Upstream evaluates the bona-fide logit. Reverse it for positive=synthetic.
        predictions.append(dict(id=identifier, speaker=row['speaker'], label=row['label'],
                                synthetic_ranking_score=-float(logits[0,1])))
        print(f'Processed {i+1}/{len(expected)}', flush=True)
    labels = [r['label'] for r in predictions]
    scores = [r['synthetic_ranking_score'] for r in predictions]
    fpr, tpr, _ = roc_curve(labels, scores)
    eer = brentq(lambda rate: 1-rate-interp1d(fpr,tpr)(rate), 0, 1)
    result = dict(model='W2V2-AASIST', revision=REVISION, checkpoint_sha256=DIGEST,
                  n=len(labels), seconds=time.monotonic()-started,
                  scope='Previously inspected In-the-Wild windows; ranking regression only',
                  roc_auc=roc_auc_score(labels,scores), equal_error_rate=float(eer),
                  accuracy=None, qualification='experimental; no calibrated deployment threshold',
                  predictions=predictions)
    (ROOT/'evaluation/w2v2_speech_trial.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k != 'predictions'})


if __name__ == '__main__':
    main()
