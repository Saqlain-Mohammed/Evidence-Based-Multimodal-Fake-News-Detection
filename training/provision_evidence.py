"""Provision optional research worker weights before starting the API."""
import argparse
import hashlib
from pathlib import Path
import sys

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"backend"))
from evidence_models import MODELS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("models",nargs="+",choices=["retrieval","stance","speech"])
    args=parser.parse_args()
    for task in args.models:
        if task=="speech":
            from speech_probe import MODEL, DIGEST
            if MODEL.exists() and hashlib.sha256(MODEL.read_bytes()).hexdigest()==DIGEST:
                continue
            url="https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST/resolve/a8efb6cab7018908f7c96857c36aeba11f2ba2a2/aasist.onnx"
            response=requests.get(url,timeout=60)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest()!=DIGEST:
                raise ValueError("Unrecognized AASIST model")
            MODEL.parent.mkdir(exist_ok=True,parents=True)
            MODEL.write_bytes(response.content)
        else:
            from huggingface_hub import snapshot_download
            repo,rev=MODELS[task]
            snapshot_download(repo,revision=rev,allow_patterns=["config.json","model.safetensors","tokenizer*.json",
                              "special_tokens_map.json","merges.txt","vocab.*"])


if __name__=="__main__":
    main()
