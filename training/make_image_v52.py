"""Build the CPU notebook using the frozen V5.1 score archive."""
from pathlib import Path
from hashlib import sha256
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/experiments'


def build():
    code=(ROOT/'training/image_v52.py').read_text().replace(
        'from training.image_variants import transform',(ROOT/'training/image_variants.py').read_text())
    pilot=[r['key'] for r in json.loads((OUT/'image-v51/pilot-plan.json').read_text())]
    sources=[r['sha'] for r in json.loads((ROOT/'training/image_v4_shards.json').read_text())[:10]]
    version=sha256((code+repr(pilot)+repr(sources)).encode()).hexdigest()[:12]
    cells=[]
    def md(text):
        cells.append(dict(cell_type='markdown',source=text.splitlines(True),metadata={}))
    def step(title,body):
        md(f'## {(len(cells)+1)//2}. {title}')
        compile(body,title,'exec')
        cells.append(dict(cell_type='code',source=body.splitlines(True),metadata={},execution_count=None,outputs=[]))
    md("""# ClaimVen Image V5.2 • CPU experiment

Run these six cells in order with your V4 and V5.1 Google Drive account. A standard CPU runtime is sufficient. This experiment uses the existing V5.1 scores and reads ten compressed V4 shards one at a time. It saves separate checkpoints under Image-V52. Reconnect and rerun from the beginning if interrupted.

The low-resolution classifier uses 800 other originals, with a tiny and an enlarged copy of each. The fusion head uses the previous 1,200 training and 800 calibration files. The 800 test files have already been examined, so the comparison measures development progress only. Screens are simulations. No deployment.

For noncommercial research under the terms of [Tiny GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) and [Detectra](https://huggingface.co/s-gehring/detectra-openfake).""")
    step('Connect Drive and locate saved results',"""from google.colab import drive, files
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
import json, shutil, sklearn
drive.mount('/content/drive')
base=Path('/content/drive/MyDrive/ClaimVen-AI-Training')
v4=base/'Image-V4/c1d8f108083b'
previous=base/'Image-V51/e6968d8b733d/ClaimVen-Image-V51.zip'
output=base/'Image-V52'/'"""+version+"""'
work=Path('/content/claimven52')/output.name
for folder in (work,output):
    folder.mkdir(parents=True,exist_ok=True)
if not previous.exists():
    print('Select the previously downloaded ClaimVen-Image-V51.zip')
    uploaded=files.upload()
    previous=work/'previous.zip'
    previous.write_bytes(next(iter(uploaded.values())))
if sha256(previous.read_bytes()).hexdigest()!='e84ccb063ca7a0b99759398806a64b46a054fda50b67a159b661d874fd370fdd':
    raise ValueError('Expected the original V5.1 archive from this run.')
with ZipFile(previous) as z:
    rows=json.loads(z.read('scores.json'))
    baseline=json.loads(z.read('report.json'))['overall']
assert len(rows)==2800 and len(set(r['key'] for r in rows))==2800
print('Loaded',len(rows),'saved scores. Output folder',output)""")
    step('Load pixel analysis and fusion code',code)
    step('Verify source files and restore the low-resolution training set',"""sources="""+repr(sources)+"""
pilot=set("""+repr(pilot)+""")
def stage(i):
    name=f'gen-{i:02}.zip'
    meta=json.loads((v4/(name+'.json')).read_text())
    if meta['source']!=sources[i]:
        raise ValueError('Unexpected shard '+name)
    path=work/name
    if not path.exists() or sha256(path.read_bytes()).hexdigest()!=meta['sha']:
        shutil.copyfile(v4/name,path)
    if sha256(path.read_bytes()).hexdigest()!=meta['sha']:
        raise ValueError('Incomplete copy of '+name)
    return path,meta['rows']
manifest=json.loads((v4/'manifest.json').read_text())
excluded=pilot|{r['key'] for r in rows}|{r[-1] for r in manifest if r[0]=='v3.zip' or r[3]!='train'}
special=output/'small.npz'
if not special.exists():
    path,part=stage(0)
    a,b,keys=specialist_data(path,part,excluded)
    tmp=output/'small.tmp'
    with tmp.open('wb') as f:
        np.savez_compressed(f,a=a,b=b,keys=keys)
    tmp.replace(special)
with np.load(special,allow_pickle=False) as data:
    a,b,keys=data['a'],data['b'],data['keys'].tolist()
assert len(keys)==800 and not set(keys)&excluded
print(len(keys),'originals and',len(a),'training views')""")
    step('Extract frequency, noise and interpolation features',"""cache=output/'features'
by_key={}
for i in range(1,10):
    name=f'gen-{i:02}.zip'
    jobs=[r for r in rows if r['archive']==name]
    if not jobs:
        continue
    key=sha256(json.dumps(jobs,sort_keys=True).encode()).hexdigest()
    if not (cache/(key+'.npz')).exists():
        path,part=stage(i)
        lookup={r[0]:r for r in part}
        for r in jobs:
            if lookup[r['name']] != [r['name'],r['source'],'train',r['label'],r['key']]:
                raise ValueError('Image identity mismatch')
    matrix=collect(jobs,work,cache)
    by_key.update({r['key']:vec for r,vec in zip(jobs,matrix,strict=True)})
    print('Completed',len(by_key),'of',len(rows))
x=np.stack([by_key[r['key']] for r in rows])
assert x.shape==(2800,177) and np.isfinite(x).all()""")
    step('Train and compare on identical test images',"""report=train(rows,x,a,b,keys,output)
report['previous']=baseline
report['sklearn']=sklearn.__version__
(output/'report.json').write_text(json.dumps(report,indent=2))
print('V5.1 selective',baseline['selective'])
print('V5.2 selective',report['selective'])
for mode,values in report['modes'].items():
    print(mode,values)""")
    step('Save and download the experiment',"""bundle=output/'ClaimVen-Image-V52.zip'
with ZipFile(bundle,'w',compression=ZIP_DEFLATED) as z:
    for name in ('report.json','candidate.joblib','specialist-keys.json'):
        z.write(output/name,name)
    z.write(previous,'previous.zip')
    for path in cache.glob('*.npz'):
        z.write(path,'features/'+path.name)
print('Saved to',bundle)
files.download(str(bundle))""")
    for i,c in enumerate(cells):
        c['id']=f'cv52-{i}'
    target=OUT/'ClaimVen-Image-V52.ipynb'
    target.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,
        metadata=dict(kernelspec=dict(name='python3',display_name='Python 3'))),indent=1),encoding='utf8')
    return target


if __name__=='__main__':
    print(build())
