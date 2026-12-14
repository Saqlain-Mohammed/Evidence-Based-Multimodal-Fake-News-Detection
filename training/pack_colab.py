"""Make a local, public-data-only development pack. Never include user history."""
import hashlib
import json
from pathlib import Path
import random
import re
import zipfile
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
OUT = ROOT/'artifacts/colab/bundle'
PARTS = ('train','calibration','regression')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(311)
    seen = set()
    rows = []
    with zipfile.ZipFile(OUT/'public.tmp','w',compression=zipfile.ZIP_DEFLATED) as z:
        def add(task, source, part, group, label, raw, ext):
            key = digest(raw)
            if key in seen:
                return
            seen.add(key)
            name = f'{task}/{key}.{ext}'
            z.writestr(name, raw)
            rows.append(dict(task=task,source=source,split=part,group=str(group),
                             label=int(label),sha256=key,path=name))

        families = set()
        for split,part,limit in [('test','regression',100),('dev','calibration',100),('train','train',400)]:
            records = pq.read_table(DATA/f'public/semeval/{split}.parquet',columns=['text','label']).to_pylist()
            rng.shuffle(records)
            counts = [0,0]
            for r in records:
                y = r['label']
                if counts[y]>=limit:
                    continue
                text = r['text'] or ''
                prefix = ' '.join(re.findall(r'\w+',text.casefold())[:35])
                if len(prefix)<30 or prefix in families:
                    continue
                families.add(prefix)
                add('text','SemEval',part,digest(prefix.encode()),y,text.encode(),'txt')
                counts[y]+=1
                if min(counts)>=limit:
                    break
        for file in sorted((DATA/'public/ghostbuster').glob('*.parquet')):
            records = pq.read_table(file,columns=['text','generated']).to_pylist()
            rng.shuffle(records)
            counts = [0,0]
            for r in records:
                y = int(r['generated'])
                text = r['text'] or ''
                prefix = ' '.join(re.findall(r'\w+',text.casefold())[:35])
                if counts[y]<100 and len(prefix)>30 and prefix not in families:
                    families.add(prefix)
                    add('text','Ghostbuster-'+file.stem,'train',digest(prefix.encode()),y,text.encode(),'txt')
                    counts[y]+=1
        from training.sample_writing import rows as sample
        sources = {
            'RAID': [(r['source_id'],int(r['model']!='human'),r['generation']) for r in sample('liamdugan/raid')],
            'MAGE': [(r['src'],1-int(r['label']),r['text']) for r in sample('yaful/MAGE')],
            'HC3': [],
        }
        for line in (DATA/'public/hc3/all.jsonl').read_text(encoding='utf8').splitlines():
            r = json.loads(line)
            for y,key in enumerate(('human_answers','chatgpt_answers')):
                if r[key]:
                    sources['HC3'].append((r['question'],y,r[key][0]))
        for source,records in sources.items():
            rng.shuffle(records)
            counts=[0,0]
            for group,y,text in records:
                if counts[y]>=100 or not text or len(text.split())<20:
                    continue
                prefix=' '.join(re.findall(r'\w+',text.casefold())[:35])
                if prefix not in families:
                    families.add(prefix)
                    add('text',source,'train',digest(str(group).encode()),y,text.encode(),'txt')
                    counts[y]+=1
            if min(counts)<100:
                raise ValueError('Insufficient balanced writing samples')
        for split in ('test','train'):
            records = pq.read_table(DATA/f'public/cifake/{split}.parquet').to_pylist()
            rng.shuffle(records)
            counts = [0,0]
            for r in records:
                y = 1-r['label']
                if counts[y] >= (128 if split=='test' else 512):
                    continue
                raw = r['image']['bytes']
                part = 'regression' if split=='test' else 'calibration' if counts[y]<128 else 'train'
                add('image','CIFAKE',part,digest(raw),y,raw,'img')
                counts[y]+=1
        for split,part in [('train','train'),('val','calibration')]:
            records = [json.loads(s) for s in (DATA/f'prepared/asvspoof/{split}.jsonl').read_text().splitlines()]
            rng.shuffle(records)
            for label in (0,1):
                for row in [r for r in records if r['label']==label][:128 if split=='train' else 48]:
                    path = Path(row['path']).resolve()
                    if not path.is_relative_to((DATA/'prepared/asvspoof/flac').resolve()):
                        raise ValueError('Unknown recording path')
                    raw = path.read_bytes()
                    if digest(raw)!=row['sha256']:
                        raise ValueError('Recording changed')
                    add('audio','ASVspoof',part,row['group'],label,raw,'flac')
        folder = DATA/'public/in-the-wild-viewer'
        for f in sorted(folder.glob('*.json')):
            for row in json.loads(f.read_text()):
                raw = (folder/(row['sha256']+'.wav')).read_bytes()
                if digest(raw)!=row['sha256']:
                    raise ValueError('Recording changed')
                add('audio','In-the-Wild','regression',row['speaker'],row['label'],raw,'wav')
        for task,source,subdir,ext in [('image','OpenFake','openfake-previews',''),
                                       ('audio','CVoiceFake','cvoicefake-viewer','.mp3')]:
            folder = DATA/'public'/subdir
            for f in sorted(folder.glob('*.json')):
                for row in json.loads(f.read_text()):
                    raw = (folder/(row['sha256']+ext)).read_bytes()
                    if digest(raw)!=row['sha256']:
                        raise ValueError('External sample changed')
                    if task=='image':
                        if row['label'] not in ('real','fake'):
                            raise ValueError('Unexpected OpenFake label')
                        label = row['label']=='fake'
                    else:
                        label = row['label']
                    add(task,source,'regression',row['id'],label,raw,ext.lstrip('.') or 'img')
        clips = json.loads((ROOT/'evaluation/generated_video_trial.json').read_text())['sample_ids']
        for split,part in zip(('train','val','test'),PARTS):
            for key in clips[split]:
                raw = (DATA/'public/fakeparts'/(digest(key.encode())+'.mp4')).read_bytes()
                add('video','FakeParts',part,key.split(':')[-1],not key.startswith('real:'),raw,'mp4')
        groups = {}
        for r in rows:
            if groups.setdefault((r['source'],r['group']),r['split']) != r['split']:
                raise ValueError('Group leakage')
        z.writestr('manifest.json',json.dumps(rows,sort_keys=True))
    (OUT/'public.tmp').replace(OUT/'public.zip')
    from collections import Counter
    print(Counter((r['task'],r['split'],r['label']) for r in rows))


if __name__=='__main__':
    build()
