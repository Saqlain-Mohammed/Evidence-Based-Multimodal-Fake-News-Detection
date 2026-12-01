"""Paired original/re-encoded checks on small, balanced subsets of existing test manifests."""

import json
from pathlib import Path
import hashlib
import requests
import subprocess
import sys
import tempfile

import pyarrow.parquet as pq
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app import app


def samples(folder):
    rows = [json.loads(line) for line in (ROOT/"data/prepared"/folder/"test.jsonl").read_text().splitlines()]
    if folder == 'casia':
        rows = [r for r in rows if Path(r['path']).suffix.lower() in {'.png','.jpg','.jpeg'}]
    return [row for label in (0, 1) for row in [r for r in rows if r["label"] == label][:2]]


def main():
    results = {}
    client = TestClient(app)
    for mode, folder, task in [("image","casia","image_manipulation"), ("video","uadfv","video"), ("audio","asvspoof","audio")]:
        rows = samples(folder)
        observations = []
        with tempfile.TemporaryDirectory() as tmp:
            for row in rows:
                source = Path(row["path"])
                if mode == "audio":
                    parquet = pq.ParquetFile(source)
                    index = row["source_row"]
                    for group in range(parquet.num_row_groups):
                        size = parquet.metadata.row_group(group).num_rows
                        if index < size:
                            raw = parquet.read_row_group(group, columns=["audio"]).slice(index,1).to_pylist()[0]["audio"]["bytes"]
                            break
                        index -= size
                    source = Path(tmp)/"original.flac"
                    source.write_bytes(raw)
                suffix = {"audio":".ogg","image":".jpg","video":".mp4"}[mode]
                output = Path(tmp)/("reencoded"+suffix)
                if mode == "image":
                    with Image.open(source) as im:
                        im.convert("RGB").save(output, quality=65)
                else:
                    options = ["-c:v","libx264","-crf","30","-an"] if mode == "video" else ["-c:a","libvorbis","-q:a","2"]
                    subprocess.run(["ffmpeg","-loglevel","error","-y","-i",str(source),*options,str(output)], check=True)
                item = {"source_sha256":row["sha256"],"label":row["label"]}
                for key, path in [("original", source), ("reencoded",output)]:
                    response = client.post("/api/v2/analyze",data={"mode":mode,"save":"false"},files={"file":(path.name,path.read_bytes())})
                    if response.status_code != 200:
                        print(mode, path.name, response.text[:200], flush=True)
                    response.raise_for_status()
                    item[key] = next(s["probability"] for s in response.json()["signals"] if s["id"]==task)
                observations.append(item)
        results[task] = dict(dataset=folder, n=len(rows), samples=observations)
        print(task, observations, flush=True)
    # Generator showcase samples test transfer only. A synthetic video can lack the face edits targeted by UADFV.
    examples = [
        ("image", "image_ai", "https://raw.githubusercontent.com/black-forest-labs/flux/main/assets/schnell_grid.jpg"),
        ("audio", "audio", "https://swivid.github.io/F5-TTS/audios/zero_shot/seedtts_ref_en_1_gen_en.wav"),
        ("video", "video", "https://cdn.openai.com/tmp/s/scaling_2.mp4"),
    ]
    results["external_examples"] = []
    for mode, task, url in examples:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        raw = response.content
        scored = client.post("/api/v2/analyze", data={"mode":mode, "save":"false"},
                             files={"file":(url.rsplit("/",1)[1],raw)})
        scored.raise_for_status()
        score = next(row["probability"] for row in scored.json()["signals"] if row["id"] == task)
        results["external_examples"].append(dict(mode=mode, source=url, sha256=hashlib.sha256(raw).hexdigest(), model_score=score))
    (ROOT/"evaluation/media_reencoding.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
