"""Generate the portable Colab notebook from the tested V4 training module."""
import json
from hashlib import sha256
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/experiments'


def build():
    code=(ROOT/'training/image_v4.py').read_text(encoding='utf-8-sig')
    shards=json.loads((ROOT/'training/image_v4_shards.json').read_text())
    run_id=sha256((code+json.dumps(shards)).encode()).hexdigest()[:12]
    cells=[]
    def md(text):
        cells.append(dict(cell_type='markdown',source=text.splitlines(True),metadata={}))
    def step(title,source):
        md('## '+str(len(cells)//2+1)+' • '+title)
        compile(''.join(s for s in source.splitlines(True) if not s.startswith('%')),title,'exec')
        cells.append(dict(cell_type='code',source=source.splitlines(True),metadata={},outputs=[],execution_count=None))
    md("""# ClaimVen • Image V4
Research experiment. Select a T4 GPU and run the cells in order. Authorize Drive in step 3. The previous V3 pack is reused. If it is missing, supply image-v3-data.zip. No model ZIP is required.

Allow about 5 GB free in Drive and 10 GB on the runtime. The first run downloads 8.36 GB of [Tiny GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) from Hugging Face. This subset is marked CC BY-NC-SA 4.0. Keep the experiment noncommercial. Check the original data and weight terms before any redistribution.

After disconnection, rerun from the top. Completed dataset shards and epochs resume automatically. Wait for the final cell before disconnecting. The report separates the V3 replay, a compression check and generator families excluded from V4 fitting.""")
    step('Check GPU',"""import torch
assert torch.cuda.is_available(), 'Select Runtime > Change runtime type > T4 GPU'
print(torch.cuda.get_device_name(0))""")
    step('Install dependencies','%pip -q install "timm>=1.0.15,<2" safetensors pyarrow matplotlib')
    step('Connect Drive and isolate V4 checkpoints',"""from google.colab import files,drive
from pathlib import Path
import os,sys,json,shutil,zipfile
drive.mount('/content/drive')
base=Path('/content/drive/MyDrive/ClaimVen-AI-Training')
root=base/'Image-V4'/'"""+run_id+"""'
work=Path('/content/claimven-v4')/root.name
for path in (root,work):
    path.mkdir(parents=True,exist_ok=True)
print('Output folder',root)""")
    step('Load the training code',"""import importlib.util,sys
module=work/'image_v4.py'
module.write_text("""+repr(code)+""",encoding='utf8')
spec=importlib.util.spec_from_file_location('image_v4',module)
v4=importlib.util.module_from_spec(spec)
sys.modules['image_v4']=v4
spec.loader.exec_module(v4)
shards="""+repr(shards)+"""
print('Training code loaded.',len(shards),'dataset files')""")
    step('Find your existing V3 dataset',"""pack=next((p for p in [root/'image-v3-data.zip',*sorted((base/'Image-V3').glob('*/image-v3-data.zip'))] if p.exists() and v4.checksum(p)==v4.V3),None)
if pack is None:
    print('Choose image-v3-data.zip from your computer')
    uploaded=files.upload()
    if len(uploaded)!=1 or v4.sha256(next(iter(uploaded.values()))).hexdigest()!=v4.V3:
        raise ValueError('Use the original image-v3-data.zip')
    pack=root/'image-v3-data.zip'
    pack.write_bytes(next(iter(uploaded.values())))
    del uploaded
print('Dataset found',pack)""")
    step('Download and verify training data',"""rows=v4.prepare(root,work,pack,shards)
sample=v4.epoch_rows(rows,0)
print('Examples per epoch',len(sample),v4.Counter(r[2] for r in sample))""")
    step('Initialize both encoders',"""import torch
if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU runtime, then rerun steps 1 through 6 to restore checkpoints.')
if not all(k in globals() for k in ('v4','work','root','rows')):
    raise RuntimeError('Session state missing. Rerun steps 3 through 6 to restore your dataset.')
torch.manual_seed(311)
net=v4.Detector().cuda()
print('Trainable parameters',sum(p.numel() for p in net.parameters() if p.requires_grad))""")
    step('Train four balanced epochs',"""history=v4.train(net,work,root,rows,epochs=4,n=8192,batch=16)
print('Training loss by epoch',history)""")
    step('Calibrate separately',"""config=v4.calibrate(net,work,root,rows)
print('Calibration examples',config['calibration'])""")
    step('Evaluate held-out generators and replay V3',"""report=v4.evaluate(net,work,root,rows,config)
print(json.dumps(report,indent=2))""")
    step('Plot mistakes',"""import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
fig,axes=plt.subplots(1,3,figsize=(13,4))
for ax,name in zip(axes,['test_clean','holdout_clean','test_social']):
    ConfusionMatrixDisplay(np.array(report[name]['confusion']),display_labels=['Photo','Generated']).plot(ax=ax,colorbar=False)
    ax.set_title(name)
fig.tight_layout()
fig.savefig(root/'confusion-matrix.png')
plt.show()""")
    step('Save and download the experiment',"""result=root/'ClaimVen-Image-V4.zip'
with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as out:
    for name in ['trainable.pt','config.json','image-evaluation.json','predictions.json','training-history.json','confusion-matrix.png','manifest.json']:
        out.write(root/name,name)
    out.write(module,'image_v4.py')
    out.writestr('shards.json',json.dumps(shards))
    out.writestr('README.txt','Research only. Trainable parameters require both pinned backbones. See config.json. Tiny GenImage by TheKernel01, CC BY-NC-SA 4.0, https://huggingface.co/datasets/TheKernel01/Tiny-GenImage. Derived preprocessing and training by ClaimVen.')
with zipfile.ZipFile(result) as z:
    assert z.testzip() is None
print('Saved to',result)
files.download(str(result))""")
    for i,c in enumerate(cells):
        c['id']=f'cv4-{i}'
    doc=dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'ClaimVen-Image-V4.ipynb').write_text(json.dumps(doc,indent=1),encoding='utf8')


if __name__=='__main__':
    build()
