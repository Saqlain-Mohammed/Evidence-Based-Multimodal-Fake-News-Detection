import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import hybrid_index as h


def test_unverified_discovery_snippets_stay_out_of_assistant():
    from report_assistant import context_for
    report = dict(evidence=dict(items=[
        dict(title='Lead',passage='uncorroborated',url='https://example.org/unverified'),
        dict(title='Publisher',passage='cited text',quote_verified=True,url='https://example.org/confirmed')]))
    facts = ' '.join(context_for(report))
    assert 'uncorroborated' not in facts
    assert 'cited text' in facts and '/confirmed' in facts


def test_fever_never_uses_training_sentences_as_proof(monkeypatch):
    import evidence_models
    import review_index
    monkeypatch.setattr(review_index,'search',lambda *_:[dict(title='An altered sentence',
        passage='Training text',url='https://en.wikipedia.org/wiki/Moon_landing')])
    monkeypatch.setattr(evidence_models,'rerank',lambda *_:[4.0])
    row = review_index.fever('Moon landing')[0]
    assert row['title']=='Moon landing'
    assert 'passage' not in row and 'verified_rating' not in row
    monkeypatch.setattr(evidence_models,'rerank',lambda *_:[-1.0])
    assert review_index.fever('unrelated')==[]


def test_retrieval_is_discovery_only(tmp_path,monkeypatch):
    path = tmp_path/'test.db'
    monkeypatch.setattr(h,'encode_texts',lambda texts:np.array([[1,0] if 'council' in text else [0,1] for text in texts]))
    monkeypatch.setattr(h,'rerank',lambda query,texts:np.array([1 if 'bridge' in t else -1 for t in texts]))
    h.build(path,[('The council repaired the bridge','https://example.org/bridge'),
                  ('The council raised taxes','https://example.org/taxes')])
    result = h.search('council bridge',path)
    assert len(result)==1 and result[0]['url'].endswith('/bridge')
    assert 'passage' not in result[0] and 'verified_rating' not in result[0]
    assert h.search('Unrelated subject',path)==[]


def test_each_head_can_learn_and_reload(tmp_path):
    torch = pytest.importorskip('torch')
    from training.cloud_train import Detector
    for task,first,second in [('text',(3,768),(3,15)),('video',(3,8,768),(3,8,769)),
                              ('audio',(3,1024),(3,1)),('image',(3,1),(3,3,96,96))]:
        net = Detector(task,first[-1],second[-1])
        inputs = torch.randn(first),torch.randn(second)
        output = net(*inputs)
        output.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        torch.save(net.state_dict(),tmp_path/'head.pt')
        restored = Detector(task,first[-1],second[-1])
        restored.load_state_dict(torch.load(tmp_path/'head.pt',weights_only=True))
        assert torch.allclose(net.eval()(*inputs),restored.eval()(*inputs))


def test_comparison_rejects_bad_or_smoke_weights(tmp_path):
    pytest.importorskip('torch')
    import research_worker as worker
    from training.cloud_features import REPOS
    path = tmp_path/'text'
    path.mkdir()
    assert worker.compare(tmp_path,'text',b'input')['probability'] is None
    (path/'head.pt').write_bytes(b'broken')
    for scope in ('smoke test','development regression'):
        (path/'report.json').write_text(json.dumps(dict(scope=scope,task='text',backbone=REPOS['text'],head_sha256='invalid')))
        assert worker.compare(tmp_path,'text',b'input')['status']=='unavailable'
