"""External transfer test using the published In-the-Wild benchmark viewer audio."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"backend"),str(ROOT)]
from speech_probe import inspect_window
from training.audio_features import spectral_features
from evaluation.reliability_metrics import measure
from workbench import artifact, decode_audio

DATA = ROOT/"data/public/in-the-wild-viewer"
REV = "de7a37f6f222afbce26f96cc99390343c82b9645"


def block(offset):
    index=DATA/f"{offset}.json"
    if index.exists():
        return json.loads(index.read_text())
    with requests.Session() as session:
        session.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.4,status_forcelist=(429,502,503,504))))
        r=session.get("https://datasets-server.huggingface.co/rows",params=dict(
            dataset="SpeechAntiSpoofingBenchmarks/InTheWild",config="default",split="test",offset=offset,length=3),timeout=30)
        r.raise_for_status()
        if r.headers.get("x-revision")!=REV:
            raise ValueError("Review new dataset version")
        rows=[]
        for item in r.json()["rows"]:
            row=item["row"]
            source=next(option for option in row["audio"] if option["type"]=="audio/wav")
            response=session.get(source["src"],timeout=30)
            response.raise_for_status()
            digest=hashlib.sha256(response.content).hexdigest()
            (DATA/f"{digest}.wav").write_bytes(response.content)
            notes=json.loads(row["notes"])
            rows.append(dict(id=notes["utterance_id"],speaker=notes["speaker"],label=int(row["label"]),sha256=digest))
        index.write_text(json.dumps(rows))
        return rows


def main():
    import torch
    torch.set_num_threads(2)
    DATA.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=sum(pool.map(block,np.linspace(0,31774,24,dtype=int).tolist()),[])
    rows=list({r["sha256"]:r for r in rows}.values())
    model=artifact("audio")
    baseline,secondary,y=[],[],[]
    for row in rows:
        path=DATA/(row["sha256"]+".wav")
        candidate=inspect_window(path,0)
        if candidate is None:
            continue
        spec,duration=decode_audio(path)
        if duration < .5:
            continue
        features=spectral_features(spec.unsqueeze(0).numpy())
        z=model["classifier"].decision_function(features).reshape(-1,1)
        baseline.append(model["calibration"].predict_proba(z)[0,1])
        secondary.append(candidate["score"])
        y.append(row["label"])
    report=dict(dataset="In-the-Wild viewer audio",revision=REV,downloaded=len(rows),scored=len(y),
                distinct_speakers=len({r["speaker"] for r in rows}),sample_ids=[r["id"] for r in rows],
                spectral=measure(y,baseline),aasist=measure(y,secondary))
    (ROOT/"evaluation/wild_speech_trial.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
