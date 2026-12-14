from io import BytesIO
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
import image_v6
import workbench
from app import app
from report_assistant import context_for


def png(size=(80, 80)):
    buf = BytesIO()
    Image.new('RGB', size).save(buf, 'PNG')
    return buf.getvalue()


@pytest.mark.parametrize(('score','expected'),[(.95,'Likely AI-generated'),(.949,'Likely non-AI')])
def test_v6_upload_and_retrieval(monkeypatch, score, expected):
    monkeypatch.setenv('CLAIMVEN_IMAGE_PRIMARY','6')
    monkeypatch.setattr(image_v6,'_session',lambda:object())
    monkeypatch.setattr(image_v6,'score',lambda session,data:score)
    monkeypatch.setattr(workbench,'image_signal',lambda *a:pytest.fail('Extra image classifier ran'))
    monkeypatch.setattr(workbench,'media_reference',lambda *a: dict(title='Publisher sample',
        match_method='sha256',kind='image',url='https://example.org/sample',passage='An exact file match.'))
    response = TestClient(app).post('/api/v2/analyze',data=dict(mode='image',save='false'),
                                    files={'file':('sample.png',png(),'image/png')})
    assert response.status_code == 200
    report=response.json()
    assert len(report['signals']) == 1 and report['signals'][0]['version']=='6'
    assert report['verdict']==report['findings']['classification']==expected
    envelope=report['evidence_envelopes'][0]
    assert envelope['verdict']==expected and envelope['decision_threshold']==.95
    assert not any('https://example.org/sample' in f for f in context_for(report))


def test_v6_unsupported_input():
    with pytest.raises(image_v6.UnsupportedImage):
        image_v6.classify(png((10,10)))
