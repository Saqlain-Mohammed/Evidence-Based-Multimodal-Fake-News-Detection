"""Measure checkpoint stability after controlled image and video re-encoding."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"backend"),str(ROOT)]
from workbench import artifact, decode_video, image_tensor
from evaluation.reliability_metrics import measure


def compared(labels, first, second):
    before, after = np.asarray(first), np.asarray(second)
    return {"original":measure(labels,before),"reencoded":measure(labels,after),
            "mean_absolute_score_shift":float(np.abs(before-after).mean()),
            "midpoint_changes":int(np.count_nonzero((before>=.5)!=(after>=.5)))}


def run_images():
    folder = ROOT/"data/public/openfake-previews"
    rows = {r["id"]:r for f in folder.glob("*.json") for r in json.loads(f.read_text())}
    ids = json.loads((ROOT/"evaluation/openfake_trial.json").read_text())["ids"]
    model, meta = artifact("image_ai")
    inputs, transformed, labels = [], [], []
    def predictions(items):
        return torch.cat([((model(x)+model(x.flip(-1)))/(2*meta["temperature"])).sigmoid()
                          for x in torch.cat(items).split(16)]).flatten().tolist()
    for key in ids:
        row = rows[key]
        raw = (folder/row["sha256"]).read_bytes()
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((512,512))
            out = io.BytesIO()
            rgb.save(out,"WEBP",quality=60)
        labels.append(int(row["label"]=="fake"))
        inputs.append(image_tensor(raw,meta.get("size",32)))
        transformed.append(image_tensor(out.getvalue(),meta.get("size",32)))
    return dict(transform="WebP quality 60 at maximum edge 512 px", **compared(labels,predictions(inputs),predictions(transformed)))


def run_video():
    dataset = json.loads((ROOT/"evaluation/generated_video_trial.json").read_text())
    ids = dataset["sample_ids"]["test"]
    labels, before, after = [], [], []
    model, meta = artifact("video")
    def score(path):
        x = decode_video(path,meta.get("frames",16),meta.get("size",64))[0][None]
        return ((model(x)+model(x.flip(-1)))/(2*meta["temperature"])).sigmoid().item()
    # Use the full frozen subset selected for the previous full-synthesis comparison.
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"encoded.mp4"
        for key in ids:
            path=ROOT/"data/public/fakeparts"/(hashlib.sha256(key.encode()).hexdigest()+".mp4")
            subprocess.run([get_ffmpeg_exe(),"-nostdin","-v","error","-y","-protocol_whitelist","file",
                            "-f","mov","-i",str(path),"-vf","fps=15,scale=320:-2","-c:v","libx264","-crf","30",
                            "-threads","1","-an",str(target)],check=True,capture_output=True,timeout=20)
            labels.append(int(key.startswith("fake:")))
            before.append(score(path))
            after.append(score(target))
    return dict(transform="H.264 CRF 30 at 320 px width and 15 fps",**compared(labels,before,after))


if __name__=="__main__":
    torch.set_num_threads(3)
    with torch.inference_mode():
        result = {"image":run_images(),"video":run_video()}
    (ROOT/"evaluation/codec_robustness_trial.json").write_text(json.dumps(result,indent=2)+"\n")
