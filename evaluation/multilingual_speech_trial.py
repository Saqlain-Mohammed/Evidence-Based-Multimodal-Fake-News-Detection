"""Frozen CVoiceFake viewer sample, scored using the existing ASVspoof calibration."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from evaluation.reliability_metrics import measure
from training.audio_features import spectral_features

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"backend"))
from speech_probe import inspect_window
from workbench import artifact, decode_audio

REV = "d8fb5a7c63609c0678442fb0193c3d21ac7c9ec0"
DATASET = "SpeechAntiSpoofingBenchmarks/CVoiceFake_small"
DATA = ROOT/"data/public/cvoicefake-viewer"
OFFSETS = {"de":(500,6000,17000,33500), "en":(44500,45000,50000,61000),
           "fr":(72000,72500,77500,88500), "it":(94000,94500,99500,105000),
           "zh-CN":(116000,116500,121500,132500)}


def acquire(offset):
    cached = DATA/f"{offset}.json"
    if cached.is_file():
        return json.loads(cached.read_text())
    rows = []
    with requests.Session() as session:
        session.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.4,
                      status_forcelist=(429,502,503,504))))
        resp = session.get("https://datasets-server.huggingface.co/rows",params={
            "dataset":DATASET,"config":"default","split":"test","offset":offset,"length":4},timeout=35)
        resp.raise_for_status()
        if resp.headers.get("x-revision") != REV:
            raise ValueError("CVoiceFake viewer revision changed")
        for entry in resp.json()["rows"]:
            row = entry["row"]
            clip = session.get(row["audio"][0]["src"],timeout=30)
            clip.raise_for_status()
            digest = hashlib.sha256(clip.content).hexdigest()
            (DATA/f"{digest}.mp3").write_bytes(clip.content)
            notes = json.loads(row["notes"])
            rows.append(dict(id=notes["utterance_id"], language=notes["language"], label=int(row["label"]),
                             generator=notes["system_id"], sha256=digest))
    cached.write_text(json.dumps(rows))
    return rows


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    specs = [(language,offset) for language,offsets in OFFSETS.items() for offset in offsets]
    with ThreadPoolExecutor(max_workers=4) as pool:
        lists = list(pool.map(acquire,[offset for _,offset in specs]))
    samples = {}
    for (language,_), rows in zip(specs,lists):
        for row in rows:
            if row["language"] == language:
                samples.setdefault(row["sha256"],row)
    import torch
    torch.set_num_threads(2)
    spectral = artifact("audio")
    by_language, scored = defaultdict(list), []
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"sample.wav"
        for digest,row in samples.items():
            source = DATA/f"{digest}.mp3"
            subprocess.run([get_ffmpeg_exe(),"-nostdin","-v","error","-y","-protocol_whitelist","file",
                            "-f","mp3","-i",str(source),"-ar","16000","-ac","1","-t","6",str(target)],
                           check=True,timeout=12,capture_output=True)
            result = inspect_window(target,0)
            if result is None:
                raise RuntimeError("AASIST and its calibration must be provisioned and the input must contain samples")
            tensor,_ = decode_audio(target)
            features = spectral_features(tensor.unsqueeze(0).numpy())
            decision = spectral["classifier"].decision_function(features).reshape(-1,1)
            baseline = spectral["calibration"].predict_proba(decision)[0,1]
            by_language[row["language"]].append((row["label"],baseline,result["score"]))
            scored.append(row["id"])
    metrics = {}
    for lang,pairs in by_language.items():
        y,baseline,probe = np.array(pairs).T
        metrics[lang] = {"spectral":measure(y,baseline),"aasist":measure(y,probe)}
    report = dict(dataset=DATASET,revision=REV,cohort="Fixed viewer offsets. English plus four other languages.",
                  n=len(scored),ids=scored,per_language=metrics,
                  scope="Small research sample. Checkpoint and calibration were frozen before download. Per-language sample counts are too small for release claims.")
    (ROOT/"evaluation/multilingual_speech_trial.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
