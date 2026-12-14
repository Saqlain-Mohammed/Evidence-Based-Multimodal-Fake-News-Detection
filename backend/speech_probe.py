"""Optional, locally provisioned AASIST raw-waveform probe."""
from functools import lru_cache
import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.special import expit
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/"data/public/aasist/aasist.onnx"
CALIBRATION = ROOT/"models/public/audio/aasist_calibration.json"
DIGEST = "130e536266b7c537f9a13029e1612a9f392fd1cc827783683b6d1c062a3db5e1"


@lru_cache(maxsize=1)
def session():
    if not MODEL.exists() or hashlib.sha256(MODEL.read_bytes()).hexdigest() != DIGEST:
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL),options,providers=["CPUExecutionProvider"])


def waveform(path, start=0, narrowband=False):
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        stream.seek(min(len(stream), round(start * rate)))
        wave = stream.read(int(np.ceil(64600*rate/16000)), dtype="float32", always_2d=True).mean(1)
    if not len(wave) or not np.isfinite(wave).all() or np.max(np.abs(wave)) < 1e-6:
        return None
    if rate != 16000:
        div = gcd(16000,rate)
        wave = resample_poly(wave,16000//div,rate//div)
    if narrowband:
        wave = resample_poly(resample_poly(wave,1,2),2,1)
    return np.resize(wave,64600).astype("float32")


def logits(waves):
    out = session().run(["logits"], {"wav":np.stack(waves)})[0]
    return out[:,0] - out[:,1]  # Upstream class 1 means bona fide.


def inspect_window(path, start):
    if not CALIBRATION.is_file() or session() is None:
        return None
    policy = json.loads(CALIBRATION.read_text())
    if policy.get("sha256") != DIGEST:
        return None
    wave = waveform(path,start)
    if wave is None:
        return None
    raw = logits([wave])[0]
    return dict(model="AASIST", start_seconds=start, score=float(expit(policy["slope"]*raw+policy["intercept"])),
                scope="ASVspoof LA, balanced calibration prior; up to 4.04 seconds of speech")
