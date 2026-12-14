import numpy as np
import pytest

pytest.importorskip('pyarrow')
pytest.importorskip('cv2')
from training.image_router import small, vector, metrics, predict
from evaluation.image_resolution_trial import jpeg
from PIL import Image
from io import BytesIO


def sample(size):
    buf = BytesIO()
    Image.new('RGB',size,color='gray').save(buf,format='PNG')
    return buf.getvalue()


def test_small_route():
    assert small((32,32)) and small((64,128))
    assert not small((65,100))


def test_mixed_score_columns():
    scores = metrics([0,0,1,1],[.4,.5,.8,.3])
    assert scores['false_positives']==scores['missed']==1
    assert scores['accuracy']==.5


def test_reject_invalid_score():
    with pytest.raises(ValueError):
        metrics([0,1],[.1,np.nan])


def test_large_requires_encoder():
    with pytest.raises(ValueError,match='encoder'):
        predict(sample((128,128)),{})


def test_feature_shapes():
    raw = jpeg(sample((100,120)),32)
    values = np.arange(385)
    assert vector(values,raw,'logit').shape==(1,)
    assert vector(values,raw,'embedding').shape==(385,)
    assert vector(values,raw,'joint').shape==(561,)
    with Image.open(BytesIO(raw)) as im:
        assert im.size==(32,32)
