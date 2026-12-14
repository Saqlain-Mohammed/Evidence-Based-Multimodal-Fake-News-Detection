import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))
import video_generation
import workbench
from app import app
from report_assistant import context_for


@pytest.mark.parametrize(('logits','verdict'), [
    ((-4, 3, 5), 'Likely AI-generated'),
    ((-4, 1, 5), 'Likely recorded'),
])
def test_generation_api(monkeypatch, tmp_path, logits, verdict):
    monkeypatch.setenv('CLAIMVEN_VIDEO_PRIMARY', 'generation')
    monkeypatch.setattr(workbench.cloud_accounts, 'settings', lambda: None)
    monkeypatch.setattr(workbench, 'DB', tmp_path/'video.sqlite3')
    values = iter(logits)

    class Session:
        def run(self, outputs, inputs):
            assert inputs['pixel_values'].shape == (1, 3, 448, 448)
            return [np.array([next(values)])]

    monkeypatch.setattr(video_generation, 'session', Session)
    client = TestClient(app)
    response = client.post('/api/v2/analyze', data={'mode':'video'},
                           files={'file':('clip.avi', (ROOT/'tests/samples/video.avi').read_bytes())})
    assert response.status_code == 200
    report = response.json()
    assert report['verdict'] == report['evidence_envelopes'][0]['verdict'] == verdict
    assert report['evidence_envelopes'][0]['task'] == 'video_generation'
    assert len(report['signals']) == 1
    signal = report['signals'][0]
    assert len(signal['frame_scores']) == len(set(signal['sampled_seconds'])) == 3
    assert any('timestamps' in fact for fact in context_for(report))
    assert client.get('/api/v2/reports/'+report['id']).json()['signals'] == report['signals']


def test_generation_does_not_fall_back(monkeypatch):
    monkeypatch.setenv('CLAIMVEN_VIDEO_PRIMARY', 'legacy')
    response = TestClient(app).post('/api/v2/analyze', data={'mode':'video','video_check':'generation'},
                                    files={'file':('clip.avi', (ROOT/'tests/samples/video.avi').read_bytes())})
    assert response.status_code == 503


def test_video_source_lookup_avoids_loading_reranker_for_short_reports(monkeypatch):
    import evidence_models
    from report_assistant import follow_up
    monkeypatch.delenv('VERITAS_ASSISTANT_MODEL', raising=False)
    monkeypatch.setattr(evidence_models, 'rerank', lambda *_: pytest.fail('Redundant reranking'))
    facts = ['Summary: Likely AI-generated', 'Limitations: Partial coverage',
             'Video frame scores and timestamps: 1.5 s = 90%',
             'Evidence: Published demonstration https://example.org/source']
    answer = follow_up('Which source matches the video?', facts)
    assert 'https://example.org/source' in answer['answer']
