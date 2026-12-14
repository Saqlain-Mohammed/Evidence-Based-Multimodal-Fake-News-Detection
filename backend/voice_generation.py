"""SpeechAntiSpoofingBenchmarks/W2V2-AASIST with ClaimVen's frozen ITW calibration."""
from functools import lru_cache
import hashlib
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.special import expit
import soundfile as sf

from speech_probe import waveform

ROOT = Path(__file__).resolve().parents[1]
DIGEST = '837169def567cd68d94f7b5a6bd7ef55a7b64ea9cec61364944bcb66521e92d3'
MODEL = ROOT/'data/cache/models--SpeechAntiSpoofingBenchmarks--W2V2-AASIST/blobs'/DIGEST
VERSION = 'w2v2-aasist-itw-1'
WINDOW = 64600 / 16000
LOCK = Lock()


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort
    with MODEL.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
            raise RuntimeError('Invalid voice detector weights')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return ort.InferenceSession(str(MODEL), options, providers=['CPUExecutionProvider'])


def score(wave):
    with LOCK:
        logits = session().run(['logits'], {'wav': wave[None]})[0]
    raw = -float(logits[0, 1])
    if not np.isfinite(raw):
        raise RuntimeError('Nonfinite speech model output')
    # Frozen class-balanced fit from evaluation/speech_transfer.py.
    return float(expit(0.9375116301582082 * raw - 3.0661360442638346))


def classify(path):
    info = sf.info(str(path))
    if not 8000 <= info.samplerate <= 192000 or info.channels > 8:
        raise ValueError('Use speech recorded at 8–192 kHz with up to eight channels.')
    total = info.duration
    if not np.isfinite(total) or total < 0:
        raise ValueError('Audio duration is unavailable.')
    last = max(0, total - WINDOW)
    starts = np.linspace(0, last, min(5, max(1, int(np.ceil(total / WINDOW)))))
    windows, peaks = [], []
    for start in starts:
        duration = min(total - start, WINDOW)
        wave = waveform(path, float(start)) if duration >= 1 else None
        value = None
        if wave is not None and np.std(wave) >= .0001:
            value = score(wave)
            if not peaks:
                actual = wave[:round(duration * 16000)]
                peaks = [float(np.max(np.abs(chunk))) for chunk in np.array_split(actual, 96)]
                peaks = (np.array(peaks) / max(peaks)).round(3).tolist()
        windows.append(dict(start_seconds=float(start), end_seconds=float(start + duration), probability=value))
    valid = [w for w in windows if w['probability'] is not None]
    base = dict(id='audio', name='Synthetic speech', version=VERSION, revision=DIGEST,
                windows=windows, recording_seconds=total, qualified=False)
    if not valid:
        return dict(base, status='insufficient_input', probability=None, verdict='More speech needed',
                    explanation='The samples were too quiet or short. Upload at least one second of clear speech.')
    scores = [w['probability'] for w in valid]
    median = float(np.median(scores))
    first = valid[0]
    return dict(base, status='analyzed', decision_threshold=.5, probability=median, model_score=median,
                verdict='Likely synthetic speech' if median >= .5 else 'Likely recorded speech',
                start_seconds=first['start_seconds'], analyzed_seconds=first['end_seconds']-first['start_seconds'],
                waveform=peaks, window_score_range=[min(scores), max(scores)],
                explanation=f'{sum(p >= .5 for p in scores)} of {len(scores)} usable samples reached the synthetic speech threshold. '
                            'The median sets the acoustic prediction. Realistic AI voices can score low. This score cannot confirm a human recording.')
