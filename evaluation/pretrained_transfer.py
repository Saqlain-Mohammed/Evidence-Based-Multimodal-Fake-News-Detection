"""Evaluate two frozen specialist checkpoints on the fixed external cohorts."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from transformers import (AutoImageProcessor, AutoModelForImageClassification,
                          AutoModelForSequenceClassification, AutoTokenizer)
from huggingface_hub import snapshot_download

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.reliability_metrics import measure
from training.transfer_text import data


def main():
    torch.set_num_threads(3)
    result={}
    repo="Organika/sdxl-detector"
    rev="b37fede8562cb72b89ec201c0987f96ba21b518a"
    folder=ROOT/"data/public/sdxl-detector"
    if not (folder/"model.safetensors").exists():
        snapshot_download(repo,revision=rev,local_dir=folder,allow_patterns=["config.json","preprocessor_config.json","model.safetensors"])
    reader=AutoImageProcessor.from_pretrained(folder,local_files_only=True)
    model=AutoModelForImageClassification.from_pretrained(folder,local_files_only=True,use_safetensors=True).eval()
    column=next(int(k) for k,v in model.config.id2label.items() if v.lower() in {"artificial","fake"})
    image_dir=ROOT/"data/public/openfake-previews"
    records={r["id"]:r for f in image_dir.glob("*.json") for r in json.loads(f.read_text())}
    ids=json.loads((ROOT/"evaluation/openfake_trial.json").read_text())["ids"]
    p,y=[],[]
    start=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(ids),4):
            imgs=[]
            for key in ids[i:i+4]:
                row=records[key]
                with Image.open(image_dir/row["sha256"]) as im:
                    imgs.append(im.convert("RGB"))
                y.append(int(row["label"]=="fake"))
            p.extend(model(**reader(images=imgs,return_tensors="pt")).logits.softmax(-1)[:,column].tolist())
    result["image"]=dict(model=repo,revision=rev,seconds=time.monotonic()-start,metrics=measure(y,p))
    del model
    repo="openai-community/roberta-base-openai-detector"
    rev="6cba99c003b711c7fe94f8a3aa2be35a792cb6fa"
    tokenizer=AutoTokenizer.from_pretrained(repo,revision=rev)
    model=AutoModelForSequenceClassification.from_pretrained(repo,revision=rev,use_safetensors=True).eval()
    column=next(int(k) for k,v in model.config.id2label.items() if v.lower()=="fake")
    # Same official partition and seed as the 2,000-document trial. Fixed subset for CPU runtime.
    test=data("test").groupby("label",group_keys=False).sample(n=1000,random_state=311)
    test=test.groupby("label",group_keys=False).sample(n=96,random_state=13)
    p=[]
    start=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(test),4):
            inp=tokenizer(test.text.iloc[i:i+4].tolist(),max_length=384,truncation=True,padding=True,return_tensors="pt")
            p.extend(model(**inp).logits.softmax(-1)[:,column].tolist())
    result["text"]=dict(model=repo,revision=rev,seconds=time.monotonic()-start,metrics=measure(test.label,p),
                        test_ids_digest=hashlib.sha256("\n".join(test.family).encode()).hexdigest())
    (ROOT/"evaluation/pretrained_transfer.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
