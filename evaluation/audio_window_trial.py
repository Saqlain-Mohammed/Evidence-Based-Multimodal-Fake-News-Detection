"""Replay the fixed public audio regression set with one or three windows."""
import hashlib
import json
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import joblib
import numpy as np
import soundfile as sf
import torch
from threadpoolctl import threadpool_limits

from training.audio_features import spectral_features
from training.threshold_audit import measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from workbench import decode_audio


def offsets(duration):
    end = max(0,duration-6)
    return sorted({0,end/2,end})


def run():
    model = joblib.load(ROOT/'data/prepared/asvspoof/official-candidate.joblib')
    examples = []
    with TemporaryDirectory() as folder, ZipFile(ROOT/'artifacts/colab/bundle/public.zip') as z:
        for r in json.loads(z.read('manifest.json')):
            if r['split']!='regression' or r['task']!='audio':
                continue
            raw = z.read(r['path'])
            if hashlib.sha256(raw).hexdigest()!=r['sha256']:
                raise ValueError('Audio changed')
            path = Path(folder)/'decoded.wav'
            # Decode once before seeking, avoiding partial MP3 frames at window boundaries.
            subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-y','-i','pipe:0',
                            '-ac','1','-ar','16000','-c:a','pcm_f32le',str(path)],
                           input=raw, check=True, timeout=30)
            windows = [decode_audio(path,start=i)[0].numpy() for i in offsets(sf.info(str(path)).duration)]
            logits = model['classifier'].decision_function(spectral_features(np.stack(windows)))
            scores = model['calibration'].predict_proba(logits[:,None])[:,1]
            examples.append(dict(source=r['source'],label=r['label'],first=float(scores[0]),
                                 mean=float(scores.mean()),windows=len(scores)))
    result = dict(qualified=False,multiple_windows=sum(r['windows']>1 for r in examples))
    for source in ['combined',*sorted({r['source'] for r in examples})]:
        rows = [r for r in examples if source in ('combined',r['source'])]
        result[source] = {key:measure([dict(r,score=r[key]) for r in rows],.5) for key in ('first','mean')}
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        print(json.dumps(run(),indent=2))
