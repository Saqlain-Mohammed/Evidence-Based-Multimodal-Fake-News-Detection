import json
import pytest
from io import BytesIO
from PIL import Image
from training.image_v51 import plan, transform, MODES, TRAIN
from training.image_v51_fit import fit, predict, evaluate, run


def fixture():
    rows=[]
    for g in ('Real','SD15',*TRAIN):
        for i in range(160):
            rows.append(['a',str(i),g,'train',int(g!='Real'),g+str(i)])
    return plan(rows,1,{'Real99'})


def test_split_and_balance():
    rows=fixture()
    assert len(rows)==len({r['key'] for r in rows})==280
    assert all(r['key']!='Real99' for r in rows)
    for split,n in [('fit',12),('calibrate',8),('test',8)]:
        for mode in MODES:
            for y in [0,1]:
                part=[r for r in rows if r['split']==split and r['mode']==mode and r['label']==y]
                assert len(part)==n
                if y:
                    assert all((r['source']=='SD15')==(split=='test') for r in part)


def test_variants():
    b=BytesIO()
    Image.new('RGB',(200,120)).save(b,'PNG')
    sides=[min(Image.open(BytesIO(transform(b.getvalue(),m))).size) for m in MODES]
    assert sides==[120,120,32,384,512]


def test_fit_and_replay(tmp_path):
    jobs=fixture()
    for r in jobs:
        p=.99 if r['label'] else .1
        (tmp_path/(r['key']+'.json')).write_text(json.dumps(dict(r,side=200,v3=p,detectra=p)))
    result=run(jobs,tmp_path,tmp_path)
    assert result['overall']['fusion']['accuracy_decided']==1
    assert result['overall']['selective']['coverage']==1
    with pytest.raises(ValueError):
        run(jobs+[jobs[0]],tmp_path,tmp_path)
    with pytest.raises(ValueError):
        fit(jobs,jobs)


def test_abstention_and_recall():
    model=dict(weights=[0]*6,bias=0,low=.2,high=.8)
    rows=[dict(side=32,label=i,v3=i,detectra=.5) for i in [0,1]]
    report=evaluate(model,rows)
    assert report['selective']['accuracy_decided'] is None
    assert report['selective']['recall']==report['selective']['coverage']==0
    assert report['v5']['recall']==1
    with pytest.raises(ValueError):
        predict(model,dict(rows[0],v3=float('nan')))
