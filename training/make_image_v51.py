"""Build a self-contained Colab experiment from the local research modules."""
import json
from pathlib import Path
from hashlib import sha256
from training.image_embeddings import WEIGHT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/experiments'


def build():
    modules = {f:(ROOT/f).read_text(encoding='utf-8-sig') for f in (
        'training/image_v51.py','training/image_v51_fit.py',
        'evaluation/image_v3_cpu.py','evaluation/image_v5.py')}
    modules['training/image_embeddings.py'] = 'WEIGHT='+repr(WEIGHT)
    shards = json.loads((ROOT/'training/image_v4_shards.json').read_text())[1:10]
    excluded = {r['key'] for r in json.loads((ROOT/'data/public/image-v5/external/manifest.json').read_text())}
    for file in ('image-v5/transfer.json','image-v5/benchmark.json'):
        excluded.update(r['key'] for r in json.loads((OUT/file).read_text())['predictions'])
    excluded.update(r['key'] for r in json.loads((OUT/'image-v51/pilot-plan.json').read_text()))
    config = json.dumps([modules,shards,sorted(excluded)],sort_keys=True)
    tag = sha256(config.encode()).hexdigest()[:12]
    cells = []
    def md(s):
        cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
    def step(title,s):
        md('## '+str((len(cells)+1)//2)+'. '+title)
        if not s.startswith('%'):
            compile(s,title,'exec')
        cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),outputs=[],execution_count=None))
    md("""# ClaimVen Image V5.1 • Learned fusion
CPU or T4 GPU. Run in order with the Google Drive account used for V3 and V4. This experiment reads existing checkpoints and writes a separate Image-V51 folder. Rerun in order to resume interrupted feature extraction.

2,800 distinct GenImage files from nine V4 training shards. One treatment per original. SD 1.5 is held out from the fusion head. The V4 model is never used. Pretraining overlap is unknown. No deployment or production qualification.

Research only. [Detectra](https://huggingface.co/s-gehring/detectra-openfake) is CC BY-NC 4.0. [Tiny GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) is CC BY-NC-SA 4.0. Check the source terms before sharing.""")
    step('Check runtime',"""import torch
print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU mode. Progress will be saved to Drive.')""")
    step('Install dependencies','%pip -q install "timm>=1.0.15,<2" safetensors onnxruntime "scikit-learn==1.6.1"')
    step('Connect Google Drive',"""from google.colab import drive
from pathlib import Path
import json, sys, shutil, hashlib, zipfile, os
drive.mount('/content/drive')
base=Path('/content/drive/MyDrive/ClaimVen-AI-Training')
v4=base/'Image-V4/c1d8f108083b'
v3=base/'Image-V3/47c17fba20c3/ClaimVen-Image-V3.zip'
for path in (v3,v4/'manifest.json'):
    if not path.exists():
        raise FileNotFoundError(f'Check your Drive account and original checkpoint at {path}')
output=base/'Image-V51'/'"""+tag+"""'
cache=output/'features'
cache.mkdir(exist_ok=True,parents=True)
work=Path('/content/claimven51')/output.name
work.mkdir(exist_ok=True,parents=True)
print(output)""")
    step('Restore the experiment code',"""modules,shards,excluded=json.loads("""+repr(config)+""")
for name,code in modules.items():
    target=work/name
    target.parent.mkdir(exist_ok=True,parents=True)
    (target.parent/'__init__.py').touch()
    target.write_text(code)
sys.path.insert(0,str(work))
from training.image_v51 import plan, extract
from training.image_v51_fit import run
from evaluation.image_v5 import BASE
from training.image_embeddings import WEIGHT
print('Ready')""")
    step('Load verified model files',"""from huggingface_hub import hf_hub_download
model=BASE/'image-v3/47c17fba20c3/ClaimVen-Image-V3.zip'
model.parent.mkdir(parents=True,exist_ok=True)
shutil.copyfile(v3,model)
for repo,rev,dest in [
 ('timm/vit_small_patch14_dinov2.lvd142m','4610ca143709d58a633b6397a74412c2c3842454',BASE/'dino-v3.safetensors'),
 ('OwensLab/commfor-model-384','6076002bf0d9dd37537f965ee2f06f826c333b61',work/'data/cache/models--OwensLab--commfor-model-384/blobs'/WEIGHT)]:
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(hf_hub_download(repo,'model.safetensors',revision=rev),dest)
print('Model files ready')""")
    step('Freeze training, calibration and test groups',"""from collections import Counter
rows=json.loads((v4/'manifest.json').read_text())
exclude=set(excluded)|{r[-1] for r in rows if r[0]=='v3.zip' or r[3]!='train'}
jobs=plan([r for r in rows if r[0] in {f'gen-{i:02}.zip' for i in range(1,10)}],10,exclude)
frozen=output/'plan.json'
if frozen.exists() and json.loads(frozen.read_text())!=jobs:
    raise ValueError('Plan changed. Do not mix runs.')
frozen.write_text(json.dumps(jobs))
print(Counter(r['split'] for r in jobs))
for i,shard in enumerate(shards,1):
    name=f'gen-{i:02}.zip'
    info=json.loads((v4/(name+'.json')).read_text())
    if info['source']!=shard['sha']:
        raise ValueError('Wrong dataset version')
    shutil.copyfile(v4/name,work/name)
    if hashlib.sha256((work/name).read_bytes()).hexdigest()!=info['sha']:
        raise ValueError('Incomplete shard '+name)
    print(name,'ready')""")
    step('Score both experts and checkpoint to Drive',"""import torch
device='cuda' if torch.cuda.is_available() else 'cpu'
done=len({p.stem for p in cache.glob('*.json')} & {r['key'] for r in jobs})
print(device, done, 'of', len(jobs), 'saved files found. Checking and resuming...',flush=True)
extract(jobs,work,cache,device=device)
print('Features ready')""")
    step('Train fusion, calibrate and compare with V5',"""report=run(jobs,cache,output)
for mode,m in report['modes'].items():
    print(mode,m['selective'])""")
    step('Save and download the report and fusion head',"""from google.colab import files
bundle=output/'ClaimVen-Image-V51.zip'
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in ('plan.json','fusion.json','report.json'):
        z.write(output/name,name)
    z.writestr('scores.json',json.dumps([json.loads((cache/(r['key']+'.json')).read_text()) for r in jobs]))
print('Saved to',bundle)
files.download(str(bundle))""")
    for i,cell in enumerate(cells):
        cell['id']=f'cv51-{i}'
    notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3')))
    target=OUT/'ClaimVen-Image-V51.ipynb'
    target.write_text(json.dumps(notebook,indent=1),encoding='utf8')
    print(target,tag)


if __name__=='__main__':
    build()
