from io import BytesIO
import json
from zipfile import ZipFile

import joblib
import numpy as np
import pytest
from PIL import Image
from training import image_v52 as v
from training.image_v51 import transform as previous


def photo():
    buf=BytesIO()
    Image.new('RGB',(80,70),'white').save(buf,'PNG')
    return buf.getvalue()


@pytest.mark.parametrize('mode',['native','jpeg','screen','tiny','enlarged'])
def test_features(mode):
    raw=v.transform(photo(),mode)
    assert raw==previous(photo(),mode)
    features=v.descriptors(raw)
    assert features.shape==(177,) and np.isfinite(features).all()
    assert features[-9]==int(mode=='tiny')


def test_resume(tmp_path):
    with ZipFile(tmp_path/'input.zip','w') as z:
        z.writestr('a',photo())
    rows=[dict(archive='input.zip',name='a',mode='native',key='1',side=70)]
    matrix=v.collect(rows,tmp_path,tmp_path/'cache')
    assert np.array_equal(matrix,v.collect(rows,tmp_path/'elsewhere',tmp_path/'cache'))
    with pytest.raises(ValueError):
        v.collect([dict(rows[0],side=60)],tmp_path,tmp_path/'cache')


def test_train_and_reload(tmp_path):
    rows=[]
    for i in range(120):
        y=i%2
        rows.append(dict(key=str(i),mode='tiny',label=y,v3=y,detectra=.5,
                         split=['fit','calibrate','test'][i//40]))
    x=np.zeros((120,177))
    a=np.zeros((40,177))
    b=np.arange(40)%2
    keys=['other'+str(i) for i in range(20)]
    with pytest.raises(ValueError):
        v.train(rows,x,a,b,['0']+keys[1:],tmp_path)
    report=v.train(rows,x,a,b,keys,tmp_path)
    assert report['forced']['correct']==40
    model=joblib.load(tmp_path/'candidate.joblib')
    assert v.predict(model,photo(),1,.5)['verdict']=='generated'
    with pytest.raises(ValueError):
        v.predict(model,photo(),float('nan'),.5)


def test_abstain():
    summary=v.metrics(np.array([1,0]),np.array([.55,.4]),.3,.8)
    assert summary['accuracy_decided'] is None and summary['coverage']==0
    assert summary['recall']==0


def test_invalid_input():
    from evaluation.image_v52_predict import Candidate
    model=object.__new__(Candidate)
    with pytest.raises(ValueError,match='20 MiB'):
        model.inspect(bytes(20*1024*1024+1))
    buf=BytesIO()
    Image.new('RGB',(512,20)).save(buf,'PNG')
    with pytest.raises(ValueError,match='dimensions'):
        model.inspect(buf.getvalue())
