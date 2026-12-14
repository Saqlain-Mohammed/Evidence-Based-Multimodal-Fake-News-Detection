import json
from collections import Counter
from pathlib import Path
import pytest
pytest.importorskip('torch')
pytest.importorskip('torchvision')
from training.image_v4 import partition,epoch_rows,metrics,RESERVED
from training.make_image_v4 import build,OUT


def row(group,label,split='train',key='a'):
    return ['shard','file',group,split,label,key]


def test_exclusion():
    assert partition([row('Real',0),row('OpenFake',0,'test')])==[row('OpenFake',0,'test')]
    with pytest.raises(ValueError):
        partition([row('Real',0),row('ADM',1)])
    for g in RESERVED|{'OpenFake'}:
        with pytest.raises(ValueError):
            partition([row(g,1)])


def test_balanced_epoch_no_holdout():
    rows=[row(g,y,key=str(i)) for i,(g,y) in enumerate([('Real',0),('ADM',1),('BigGAN',1),('CIFAKE',0),('CIFAKE',1)])]
    rows.extend([row('Wukong',1,'holdout'),row('OpenFake',0,'test')])
    sample=epoch_rows(rows,2,80)
    assert sample==epoch_rows(rows,2,80)
    assert Counter(r[2] for r in sample)=={'CIFAKE':20,'Real':30,'ADM':15,'BigGAN':15}
    assert sum(r[4] for r in sample)==40


def test_metric_order():
    assert metrics([0,0,1,1],[.1,.2,.3,.7])['confusion']==[[2,0],[1,1]]
    with pytest.raises(ValueError):
        metrics([1],[.3])


def test_portable_notebook(tmp_path,monkeypatch):
    monkeypatch.setattr('training.make_image_v4.OUT',tmp_path)
    build()
    doc=json.loads((tmp_path/'ClaimVen-Image-V4.ipynb').read_text())
    cells=[''.join(c['source']) for c in doc['cells'] if c['cell_type']=='code']
    assert len(cells)==12
    ns=dict(work=tmp_path,Path=Path)
    exec(cells[3],ns)
    assert len(ns['shards'])==18
    assert ns['v4'].RESERVED==RESERVED
