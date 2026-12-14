"""Package a self-contained, public-only Colab recalibration run."""
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    artifacts = ROOT/'artifacts/experiments'
    paths = {p:p for p in ['training/cloud_train.py','training/cloud_features.py',
                            'training/threshold_audit.py','training/recalibrate_text.py',
                            'evaluation/qualification.py']}
    sources = {key:base64.b64encode((ROOT/value).read_bytes()).decode() for key,value in paths.items()}
    sources['training/__init__.py'] = sources['evaluation/__init__.py'] = ''
    for name in ('head.pt','report.json'):
        sources['baseline/'+name] = base64.b64encode((artifacts/'baseline-v1/text'/name).read_bytes()).decode()
    expected = hashlib.sha256((artifacts/'text-supplement.zip').read_bytes()).hexdigest()
    cells = []
    def cell(code,kind='code'):
        entry = dict(cell_type=kind,source=code.strip().splitlines(True),metadata={},id='cal-'+str(len(cells)))
        if kind=='code':
            entry.update(outputs=[],execution_count=None)
        cells.append(entry)
    cell("""# ClaimVen • Text calibration experiment
Select a free GPU. Run the setup cell, upload text-supplement.zip and run the last cell.
This reuses the saved public text head. It produces a separate development report.
The original 200 examples are a regression check. They do not qualify a production model.""",'markdown')
    cell("""import torch
assert torch.cuda.is_available(), 'Select a GPU first'
print(torch.cuda.get_device_name())
%pip -q install transformers==4.57.6 sentencepiece==0.2.1""")
    cell("""from google.colab import files
from pathlib import Path
import sys, subprocess, base64, hashlib
root = Path('/content/claimven-cal-"""+expected[:12]+"""')
root.mkdir(exist_ok=True)
sources = """+repr(sources)+"""
for key, encoded in sources.items():
    dest = root/key
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(base64.b64decode(encoded))
pack = root/'text-supplement.zip'
if not pack.exists():
    print('Select text-supplement.zip')
    payload = files.upload()
    if len(payload)!=1:
        raise ValueError('Select one ZIP')
    pack.write_bytes(next(iter(payload.values())))
assert hashlib.sha256(pack.read_bytes()).hexdigest()=='"""+expected+"""', 'Wrong supplement. Remove the mismatched ZIP before retrying.'""")
    cell("""result = root/'recalibrated.json'
if not result.exists():
    cmd = [sys.executable,'-u','-m','training.recalibrate_text','baseline',pack.name,result.name]
    with subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
    if proc.returncode:
        raise RuntimeError('See the error above')
print(result.read_text())
files.download(str(result))""")
    doc = dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(accelerator='GPU',
                kernelspec=dict(name='python3',display_name='Python 3',language='python')))
    (artifacts/'ClaimVen-Calibrate.ipynb').write_text(json.dumps(doc,indent=1),encoding='utf8')


if __name__=='__main__':
    build()
