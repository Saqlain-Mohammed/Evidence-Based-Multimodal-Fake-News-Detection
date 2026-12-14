import numpy as np
import pytest
from PIL import Image
from io import BytesIO
from evaluation.image_v5 import metrics,score,tensor


class FakeSession:
    def __init__(self,*values):
        self.values=list(values)
    def run(self, outputs, args):
        assert outputs==['logits']
        assert args['pixel_values'].shape==(1,3,384,384)
        return [np.asarray([[self.values.pop(0)]])]


def test_input():
    image=Image.new('RGB',(500,300),'white')
    x=tensor(image,440)
    assert x.dtype==np.float32 and x.flags.c_contiguous
    np.testing.assert_allclose(x[0,:,0,0],(1-np.array([.485,.456,.406]))/[.229,.224,.225],rtol=1e-6)


def test_crops():
    stream=BytesIO()
    Image.new('RGB',(80,60),'white').save(stream,format='PNG')
    assert score(FakeSession(-4),stream.getvalue())<.5
    assert score(FakeSession(0,9,-1),stream.getvalue())>.95
    assert score(FakeSession(9),stream.getvalue())>.95
    with pytest.raises(ValueError):
        score(FakeSession(np.nan),stream.getvalue())


def test_metrics():
    rows=[dict(label=i,score=p) for i,p in [(0,.1),(0,.95),(1,.94),(1,.99)]]
    assert metrics(rows)['confusion']==[[1,1],[1,1]]
    with pytest.raises(ValueError):
        metrics(rows[:2])


def test_resolution_projection():
    from evaluation.image_v5_compare import resolution_projection

    def png(size):
        stream = BytesIO()
        Image.new('RGB', (size, 100)).save(stream, format='PNG')
        return stream.getvalue()

    images = [(str(i), 'CIFAKE' if i < 2 else 'OpenFake', i % 2,
               png(64 if i < 2 else 65)) for i in range(4)]
    replay = [dict(key=k, source=s, label=y, score=.96) for k,s,y,_ in images]
    counts = [[1,0],[0,1]]
    result = resolution_projection(images, replay, counts)
    assert result['confusion'] == [[1,1],[0,2]]
    assert result['accuracy'] == .75
    with pytest.raises(ValueError, match='Incomplete'):
        resolution_projection(images[:-1], replay, counts)
    images[0] = ('0', 'CIFAKE', 0, png(65))
    with pytest.raises(ValueError, match='mixed resolutions'):
        resolution_projection(images, replay, counts)


@pytest.mark.parametrize("side,value,expected", [(64,.5,True),(64,.49,False),(65,.94,False),(65,.95,True)])
def test_hybrid_routing(monkeypatch, side, value, expected):
    from evaluation import image_v5_hybrid as module
    buf = BytesIO()
    Image.new("RGB",(90,side)).save(buf,format="PNG")
    net = module.Hybrid()
    net.tiny = lambda raw: value
    net.large = object()
    monkeypatch.setattr(module,"score",lambda *args:value)
    result = net.predict(buf.getvalue())
    assert result["branch"] == ("v3" if side<=64 else "detectra")
    assert result["generated"] is expected
    net.tiny = lambda raw: np.nan
    monkeypatch.setattr(module,"score",lambda *args:np.nan)
    with pytest.raises(ValueError):
        net.predict(buf.getvalue())


def test_stress_variants():
    from evaluation.image_v5_stress import variants
    from evaluation.image_v5_validate import summarize
    buf = BytesIO()
    Image.new("RGB",(180,100)).save(buf,format="PNG")
    sizes = {k:min(Image.open(BytesIO(v)).size) for k,v in variants(buf.getvalue())}
    assert sizes == dict(native=100,jpeg75=100,small32=32,large384=384,simulated_screen=640)
    result = summarize([dict(label=y,generated=g) for y,g in [(0,0),(0,1),(1,1)]])
    assert result["recall"] == 1 and result["fpr"] == .5
