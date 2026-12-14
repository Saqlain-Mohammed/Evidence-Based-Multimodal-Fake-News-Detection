"""Fit on inspected In-the-Wild data and test transfer to fixed CVoiceFake IDs."""
import hashlib
import json
from collections import Counter

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

from evaluation.w2v2_speech_trial import ROOT, DIGEST, waveform


def metrics(y, pred):
    return dict(n=len(y), genuine=int(sum(y == 0)), synthetic=int(sum(y == 1)),
                accuracy=float(np.mean(y == pred)),
                false_alarms=int(sum((y == 0) & (pred == 1))),
                missed=int(sum((y == 1) & (pred == 0))))


def main():
    folder = ROOT/'evaluation'
    source = json.loads((folder/'w2v2_speech_trial.json').read_text())
    if source['checkpoint_sha256'] != DIGEST:
        raise ValueError('Unexpected source checkpoint')
    train = source['predictions']
    x = np.array([[r['synthetic_ranking_score']] for r in train])
    y = np.array([r['label'] for r in train])
    groups = [r['speaker'] for r in train]
    cv = np.full(len(y), -1)
    for fit, test in LeaveOneGroupOut().split(x, y, groups):
        if len(set(y[fit])) == 2:
            cv[test] = LogisticRegression(class_weight='balanced').fit(x[fit], y[fit]).predict(x[test])
    model = LogisticRegression(class_weight='balanced').fit(x, y)
    external = json.loads((folder/'multilingual_speech_trial.json').read_text())
    data = ROOT/'data/public/cvoicefake-viewer'
    samples = {r['id']:r for p in data.glob('*.json') for r in json.loads(p.read_text())}
    rows = [samples[key] for key in external['ids']]
    if len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('Duplicate recording')
    checkpoint = ROOT/'data/cache/models--SpeechAntiSpoofingBenchmarks--W2V2-AASIST/blobs'/DIGEST
    with checkpoint.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Unexpected model')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(checkpoint), options, providers=['CPUExecutionProvider'])
    for i, r in enumerate(rows):
        path = data/(r['sha256']+'.mp3')
        if hashlib.sha256(path.read_bytes()).hexdigest() != r['sha256']:
            raise ValueError('Input hash mismatch')
        wave = waveform(path)
        if wave is None:
            r['prediction'] = -1
            continue
        score = -float(session.run(['logits'], {'wav':wave[None]})[0][0,1])
        r.update(score=score, prediction=int(model.predict([[score]])[0]))
        if i % 10 == 0:
            print(i, len(rows), flush=True)
    def summarize(batch):
        return metrics(np.array([r['label'] for r in batch]), np.array([r['prediction'] for r in batch]))
    result = dict(scope='Development regression only. Reused samples, first window, no qualification.',
                  checkpoint=DIGEST, dataset_revision=external['revision'],
                  speakers=len(Counter(groups)), leave_one_speaker_out=metrics(y,cv),
                  slope=float(model.coef_[0,0]), intercept=float(model.intercept_[0]),
                  external=summarize(rows), by_language={lang:summarize([r for r in rows if r['language']==lang])
                  for lang in sorted({r['language'] for r in rows})})
    print(result)
    (folder/'speech_transfer.json').write_text(json.dumps(dict(result,predictions=rows),indent=2)+'\n')


if __name__ == '__main__':
    main()
