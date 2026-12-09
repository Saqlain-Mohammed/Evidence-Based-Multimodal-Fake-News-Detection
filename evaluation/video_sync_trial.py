"""Controlled audio shift test with the Oxford SyncNet cropped-face example."""
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from python_speech_features import mfcc
import requests
import torch

from evaluation.vendor.syncnet.model import S

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "example.avi": ("https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/example.avi",
                    "1724121b3a50141cfc9e77c034f7de914024d015b92762ae12d3e1a7151b8621"),
    "model.pt": ("https://huggingface.co/saracen9/syncnet-v2/resolve/9c080c3c236bd986e4c43b54fc2791dfd295f9b9/syncnet_v2.model",
                 "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"),
}


def acquire(name):
    path = ROOT/"data/public/syncnet"/name
    url, digest = ASSETS[name]
    if not path.exists():
        response = requests.get(url,timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError("Unexpected SyncNet download")
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected SyncNet fixture")
    return path


def main():
    torch.set_num_threads(3)
    model = S().eval()
    state = model.load_state_dict(torch.load(acquire("model.pt"),map_location="cpu",weights_only=True),strict=False)
    if state.unexpected_keys or any(not key.endswith(".num_batches_tracked") for key in state.missing_keys):
        raise ValueError(f"Unexpected SyncNet state {state}")
    path = acquire("example.avi")
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if cap.get(cv2.CAP_PROP_FPS) != 25:
            raise ValueError("Expected 25 fps")
        for _ in range(250):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    audio = subprocess.run([get_ffmpeg_exe(),"-nostdin","-v","error","-protocol_whitelist","file",
                            "-f","avi","-i",str(path),"-vn","-ar","16000","-ac","1","-t","10","-f","s16le","-"],
                           capture_output=True,check=True,timeout=25)
    samples = np.frombuffer(audio.stdout,dtype="<i2")
    count = min(len(frames),len(samples)//640)-5
    base_indexes = np.arange(22,count-22,3)
    with torch.inference_mode():
        crops = torch.from_numpy(np.stack([
            np.stack(frames[i:i+5]).transpose(3,0,1,2) for i in base_indexes])).float()
        visual = torch.cat([model.forward_lip(chunk) for chunk in crops.split(6)])
        def measure(wave):
            coeff = mfcc(wave,samplerate=16000).T
            windows = torch.tensor(np.array([coeff[:,i*4:i*4+20] for i in range(count)]))[:,None].float()
            acoustic = torch.cat([model.forward_aud(chunk) for chunk in windows.split(32)])
            offsets = np.arange(-18,19)
            curve = np.array([torch.linalg.vector_norm(visual-acoustic[base_indexes+step],dim=1).mean().item()
                              for step in offsets])
            return int(offsets[curve.argmin()]),float(np.median(curve)-curve.min())
        baseline, strength = measure(samples)
        results=[]
        for step in (-12,-8,-4,0,4,8,12):
            shift = abs(step)*640
            shifted = np.zeros_like(samples)
            if step>0:
                shifted[shift:] = samples[:-shift]
            elif step<0:
                shifted[:-shift] = samples[shift:]
            else:
                shifted = samples
            measured,separation = measure(shifted)
            results.append(dict(injected_frames=step,relative_estimate=measured-baseline,
                                error_frames=abs(measured-baseline-step),distance_separation=separation))
    report=dict(assets=ASSETS,reference_offset_frames=baseline,reference_distance_separation=strength,
                cases=results,mean_absolute_error_frames=float(np.mean([r["error_frames"] for r in results])),
                scope="Seven offsets derived from one pre-cropped speaker clip. The original file may itself have a delay. No estimates on arbitrary videos or authenticity verdicts.")
    (ROOT/"evaluation/video_sync_trial.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
