"""Calibrate on ASVspoof development audio, then score cached external predictions."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression

from evaluation.qualification import fixed_fpr_threshold
from evaluation.reliability_metrics import measure
from evaluation.w2v2_speech_trial import DIGEST, REVISION

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))
from speech_probe import waveform


def main():
    model = ROOT/'data/cache/models--SpeechAntiSpoofingBenchmarks--W2V2-AASIST/blobs'/DIGEST
    with model.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Checkpoint hash mismatch')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])
    rows = sorted((json.loads(line) for line in (ROOT/'data/prepared/asvspoof/val.jsonl').read_text().splitlines()),
                  key=lambda row: row['sha256'])
    rows = [row for label in (0, 1) for row in [r for r in rows if r['label'] == label][:128]]
    external = json.loads((ROOT/'evaluation/w2v2_speech_trial.json').read_text())
    if external['checkpoint_sha256'] != DIGEST:
        raise ValueError('External scores use another checkpoint')
    raw = []
    for index, row in enumerate(rows):
        path = Path(row['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Calibration input hash mismatch')
        wave = waveform(path)
        if wave is None:
            raise ValueError('Unsupported calibration waveform')
        raw.append(-float(session.run(['logits'], {'wav':wave[None]})[0][0, 1]))
        if (index + 1) % 32 == 0:
            print(f'Calibrated inputs {index+1}/{len(rows)}', flush=True)
    labels = np.array([r['label'] for r in rows])
    cal = LogisticRegression().fit(np.array(raw)[:,None], labels)
    development = cal.predict_proba(np.array(raw)[:,None])[:,1]
    test = external['predictions']
    test_labels = np.array([r['label'] for r in test])
    scores = cal.predict_proba(np.array([r['synthetic_ranking_score'] for r in test])[:,None])[:,1]
    points = []
    for rate in (.01, .02, .05):
        threshold = fixed_fpr_threshold(development[labels == 0], rate)
        pred = scores >= threshold
        points.append(dict(calibration_fpr_target=rate, threshold=threshold,
                           external_accuracy=float((pred == test_labels).mean()),
                           external_fpr=float(pred[test_labels == 0].mean()),
                           external_recall=float(pred[test_labels == 1].mean())))
    result = dict(revision=REVISION, checkpoint_sha256=DIGEST,
                  scope='ASVspoof development calibration; reused external regression, not qualification',
                  calibration_count=len(rows), calibration_hashes=[r['sha256'] for r in rows],
                  slope=float(cal.coef_[0,0]), intercept=float(cal.intercept_[0]),
                  external_metrics=measure(test_labels, scores), operating_points=points)
    (ROOT/'evaluation/w2v2_calibration_trial.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(points,indent=2))


if __name__ == '__main__':
    main()
