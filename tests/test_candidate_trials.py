import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pyarrow")
from training.threshold_audit import measure, select_threshold
from training.paired_stack import combine
from training.image_frequency import features


def test_threshold_retains_recall_with_ties():
    labels = [0,0,1,1,1,1]
    scores = [.2,.9,.3,.6,.6,.8]
    assert select_threshold(labels,scores,.75) == .6
    assert select_threshold(labels,scores,1) == .3


@pytest.mark.parametrize("y,p", [([0,0],[.1,.2]), ([0,1],[np.nan,.2]), ([0,1],[.2]), ([0,1],[.1,1.2])])
def test_refuse_invalid_calibration(y,p):
    with pytest.raises(ValueError):
        select_threshold(y,p)


def test_missing_scores_do_not_inflate_coverage():
    with pytest.raises(ValueError):
        measure([dict(label=0,score=None),dict(label=1,score=.9)],.5)


def test_pair_features_keep_order_and_disagreement():
    x = combine(np.array([.2,.8]),np.array([.8,.2]))
    np.testing.assert_allclose(x,[[.2,.8,.16,.6],[.8,.2,.16,.6]])


def test_frequency_descriptor():
    import cv2
    raw = cv2.imencode('.png',np.zeros((64,64,3),np.uint8))[1].tobytes()
    x = features(raw)
    assert len(x)==176 and np.isfinite(x).all()
    with pytest.raises(ValueError):
        features(b'invalid')
