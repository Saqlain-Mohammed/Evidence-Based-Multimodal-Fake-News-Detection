"""Install one Colab result into a new local research directory, without activating it."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

from training.cloud_features import REPOS


def install(archive, bundle, destination):
    with zipfile.ZipFile(bundle) as inputs:
        data = inputs.read('manifest.json')
    with zipfile.ZipFile(archive) as results:
        if results.namelist().count('report.json')!=1 or results.namelist().count('head.pt')!=1:
            raise ValueError('Expected one report and one head')
        if any(results.getinfo(name).file_size>32*1024*1024 for name in ('report.json','head.pt')):
            raise ValueError('Unexpected artifact size')
        report = json.loads(results.read('report.json'))
        head = results.read('head.pt')
    task = report['task']
    if task not in ('text','image','video','audio') or tuple(report['backbone'])!=REPOS[task]:
        raise ValueError('Unexpected backbone')
    if report['scope']!='development regression' or report['qualified'] is not False:
        raise ValueError('Only development experiments can be imported')
    if hashlib.sha256(data).hexdigest()!=report['manifest_sha256']:
        raise ValueError('Training manifest mismatch')
    if hashlib.sha256(head).hexdigest()!=report['head_sha256']:
        raise ValueError('Head hash mismatch')
    ids = {r['sha256']:r['label'] for r in json.loads(data) if r['task']==task and r['split']=='regression'}
    predictions = report['predictions']
    if not ids or len(predictions)!=len(ids) or {r['sha256']:r['label'] for r in predictions}!=ids:
        raise ValueError('Missing or altered regression samples')
    destination.mkdir(parents=True,exist_ok=True)
    target = destination/task
    if target.exists():
        raise FileExistsError('Use a new versioned destination to preserve rollback')
    with tempfile.TemporaryDirectory(dir=destination) as folder:
        temp = Path(folder)/'candidate'
        temp.mkdir()
        (temp/'head.pt').write_bytes(head)
        (temp/'report.json').write_text(json.dumps(report,indent=2))
        temp.rename(target)
    return target


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--bundle',type=Path,default=Path('artifacts/colab/bundle/public.zip'))
    print(install(**vars(parser.parse_args())))
