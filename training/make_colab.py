"""Embed the reviewed training sources in a notebook. Keep public data separate."""
import base64
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'artifacts/colab/bundle'
CELLS=[]


def cell(source,kind='code'):
    item=dict(cell_type=kind,id='claimven-'+str(len(CELLS)),metadata={},source=source.strip().splitlines(True))
    if kind=='code':
        item.update(execution_count=None,outputs=[])
    CELLS.append(item)


def main():
    with (FOLDER/'public.zip').open('rb') as stream:
        expected=hashlib.file_digest(stream,'sha256').hexdigest()
    cell("""# ClaimVen • Public model experiments
Select **Runtime → Change runtime type → T4 GPU** if a free GPU is available.
Run setup and upload the accompanying public.zip once. Choose one detector at a time.
Run the small check before the full experiment. Download each result before disconnecting.
The frozen encoders feed trainable detector heads. These experiments use inspected
public samples. Independent qualification and real device tests remain separate.
The notebook never contacts the production app or uploads data to a repository.""",'markdown')
    cell("""import torch
print(torch.__version__)
assert torch.cuda.is_available(), 'Select an available GPU runtime before continuing'
print(torch.cuda.get_device_name())
from packaging.version import Version
assert Version(torch.__version__.split('+')[0]) >= Version('2.6'), 'Use a current Colab runtime'
# DeBERTa v3 needs SentencePiece. Avoid conversion through tiktoken.
%pip -q install "transformers==4.57.6" "timm>=1.0.15,<2" sentencepiece==0.2.1 soundfile onnxruntime-gpu safetensors opencv-python-headless""")
    files={name:base64.b64encode((ROOT/name).read_bytes()).decode() for name in
           ['training/cloud_features.py','training/cloud_train.py','evaluation/qualification.py']}
    cell("""from pathlib import Path
import base64, sys, subprocess, hashlib, json, shutil
from google.colab import files
base = Path('/content/claimven')
base.mkdir(exist_ok=True)
sources = """+repr(files)+"""
for name, encoded in sources.items():
    target = base/name
    target.parent.mkdir(exist_ok=True)
    (target.parent/'__init__.py').touch()
    target.write_bytes(base64.b64decode(encoded))
archive = base/'public.zip'
if not archive.exists():
    print('Select public.zip')
    uploaded = files.upload()
    if len(uploaded)!=1:
        raise ValueError('Select only the accompanying public.zip')
    archive.write_bytes(next(iter(uploaded.values())))
    del uploaded
with archive.open('rb') as stream:
    checksum = hashlib.file_digest(stream,'sha256').hexdigest()
if checksum != '"""+expected+"""':
    raise ValueError('Archive mismatch. Use the matching public.zip in /content/claimven or restart the runtime.')
def train(task, limit=0):
    cmd = [sys.executable,'-u','-m','training.cloud_train',task,'--archive',str(archive),'--output','results','--limit',str(limit)]
    with subprocess.Popen(cmd, cwd=base, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
    if process.returncode:
        raise RuntimeError(f'{task} training stopped (exit {process.returncode}). See the output above.')
    result = base/'results'/(task+('-smoke' if limit else ''))
    if not limit:
        files.download(shutil.make_archive(str(result),'zip',root_dir=result))""")
    for task,label in [('text','DeBERTa-v3 and writing style'),('image','Community Forensics and residual CNN'),
                       ('video','SigLIP, face crops and temporal transformer'),('audio','XLS-R and W2V2-AASIST')]:
        cell('## '+label,'markdown')
        cell(f"train('{task}', limit=4)")
        cell(f"train('{task}')")
    cell("""## Interpreting results
Each archive contains a trained head and a report with calibration coefficients,
sample IDs, predictions, coverage, errors, false positives and confidence intervals.
Smoke checks only validate execution. The fixed 0.5 development threshold is experimental.
The full runs reuse previously inspected data. Keep them out of production.
A disconnected runtime can lose its local feature cache and checkpoints.
News retrieval and source matching run in the local FastAPI service.""",'markdown')
    doc=dict(nbformat=4,nbformat_minor=5,cells=CELLS,metadata=dict(accelerator='GPU',
             kernelspec=dict(name='python3',display_name='Python 3',language='python')))
    (ROOT/'training/ClaimVen.ipynb').write_text(json.dumps(doc,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
