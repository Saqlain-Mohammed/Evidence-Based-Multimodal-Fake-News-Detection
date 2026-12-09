"""Calibrate independent raw-waveform scores on ASVspoof dev; evaluate on eval IDs."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import requests
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"backend"),str(ROOT)]
import speech_probe as probe
from workbench import artifact
from training.audio_features import spectral_features
from evaluation.reliability_metrics import measure


def run():
    if not probe.MODEL.is_file():
        url = "https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST/resolve/a8efb6cab7018908f7c96857c36aeba11f2ba2a2/aasist.onnx"
        response = requests.get(url,timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != probe.DIGEST:
            raise ValueError("Unexpected AASIST bytes")
        probe.MODEL.parent.mkdir(parents=True,exist_ok=True)
        probe.MODEL.write_bytes(response.content)
    if probe.session() is None:
        raise RuntimeError("Install onnxruntime and verify the AASIST checkpoint")
    def partition(name):
        path = ROOT/f"data/prepared/asvspoof/{name}.jsonl"
        rows = sorted((json.loads(s) for s in path.read_text().splitlines()),key=lambda r:r["sha256"])
        return [r for label in (0,1) for r in [r for r in rows if r["label"]==label][:128]]
    dev, test = partition("val"), partition("test")
    # Eval audio is packed in Parquet; source_row indexes the original audio bytes.
    import pyarrow.parquet as pq
    for partition_rows in (dev,test):
        if Path(partition_rows[0]["path"]).suffix == ".parquet":
            wanted = {r["source_row"]:r for r in partition_rows}
            offset = 0
            parquet = pq.ParquetFile(partition_rows[0]["path"])
            for group in range(parquet.num_row_groups):
                end = offset + parquet.metadata.row_group(group).num_rows
                selected = [i for i in wanted if offset <= i < end]
                if selected:
                    audio = parquet.read_row_group(group,columns=["audio"]).column("audio")
                    for i in selected:
                        raw = audio[i-offset].as_py()["bytes"]
                        if hashlib.sha256(raw).hexdigest()!=wanted[i]["sha256"]:
                            raise ValueError("Audio manifest hash mismatch")
                        wanted[i]["recording"] = raw
                offset=end
    for field in ("group","sha256"):
        if {r[field] for r in dev} & {r[field] for r in test}:
            raise ValueError("Partitions overlap on "+field)
    def score(rows, narrow=False):
        return np.concatenate([probe.logits([probe.waveform(io.BytesIO(r["recording"]) if "recording" in r else r["path"],narrowband=narrow) for r in rows[i:i+4]])
                               for i in range(0,len(rows),4)])[:,None]
    calibration = LogisticRegression().fit(score(dev),[r["label"] for r in dev])
    y = [r["label"] for r in test]
    x = np.load(test[0]["tensor_path"],mmap_mode="r")
    features = spectral_features(x[[r["tensor_index"] for r in test]])
    existing = artifact("audio")
    old = existing["calibration"].predict_proba(existing["classifier"].decision_function(features)[:,None])[:,1]
    report = dict(dataset="ASVspoof 2019 LA; hash-ordered balanced subset",calibration=len(dev),
                  attack_counts={a:sum(r["attack"]==a for r in test) for a in sorted({r["attack"] for r in test})},
                  baseline=measure(y,old), aasist=measure(y,calibration.predict_proba(score(test))[:,1]),
                  aasist_8khz=measure(y,calibration.predict_proba(score(test,True))[:,1]))
    (ROOT/"evaluation/audio_transfer_trial.json").write_text(json.dumps(report,indent=2)+"\n")
    # Retain an independently described secondary score only if the frozen criteria pass.
    if report["aasist"]["false_positive_rate"] <= report["baseline"]["false_positive_rate"] and report["aasist"]["recall"] >= report["baseline"]["recall"] and report["aasist"]["brier"] < report["baseline"]["brier"]:
        probe.CALIBRATION.write_text(json.dumps(dict(sha256=probe.DIGEST,slope=float(calibration.coef_[0,0]),
                                                      intercept=float(calibration.intercept_[0])),indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
