"""Voice analysis through the same HTTP entry point used by the detector."""
import io
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))
import voice_generation as voice
import content_credentials as credentials
import workbench
from app import app


@pytest.fixture
def analyze(tmp_path, monkeypatch):
    monkeypatch.setenv('CLAIMVEN_AUDIO_PRIMARY', 'voice')
    monkeypatch.setattr(workbench, 'DB', tmp_path/'reports.sqlite3')
    monkeypatch.setattr(workbench.cloud_accounts, 'settings', lambda: None)
    client = TestClient(app)

    def upload(seconds, amplitude=.2):
        stream = io.BytesIO()
        sf.write(stream, amplitude*np.sin(np.arange(int(16000*seconds))*.1), 16000, format='WAV')
        return client.post('/api/v2/analyze', data={'mode':'audio', 'save':'false'},
                           files={'file':('clip.wav', stream.getvalue())})
    return upload


@pytest.mark.parametrize('scores,label', [
    ([.99, .2, .1], 'Likely recorded speech'),
    ([.51, .95, .1], 'Likely synthetic speech'),
])
def test_median_and_sample_positions(analyze, monkeypatch, scores, label):
    values = iter(scores)
    monkeypatch.setattr(voice, 'score', lambda wave: next(values))
    response = analyze(10)
    assert response.status_code == 200, response.text
    report = response.json()
    assert report['verdict'] == label
    signal, = report['signals']
    assert signal['probability'] == np.median(scores)
    assert signal['windows'][-1]['end_seconds'] == pytest.approx(10)
    assert len(signal['waveform']) == 96


@pytest.mark.parametrize('seconds,amplitude', [(3, 0), (.5, .2)])
def test_no_score_for_unusable_samples(analyze, monkeypatch, seconds, amplitude):
    monkeypatch.setattr(voice, 'score', lambda wave: pytest.fail('Unexpected model call'))
    report = analyze(seconds, amplitude).json()
    assert report['verdict'] == 'More speech needed'
    assert report['signals'][0]['probability'] is None


def test_model_error(analyze, monkeypatch):
    def fail(wave):
        raise RuntimeError('private model path')
    monkeypatch.setattr(voice, 'score', fail)
    response = analyze(2)
    assert response.status_code == 503
    assert 'private model path' not in response.text


@pytest.fixture
def signed_audio():
    active = {'success':[{'code':'claimSignature.validated'}, {'code':'assertion.dataHash.match'}],
              'failure':[{'code':'signingCredential.untrusted'}]}
    store = {'validation_state':'Valid', 'validation_results':{'activeManifest':active}}
    action = {'action':'c2pa.created',
              'digitalSourceType':'http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia'}
    manifest = {'claim_generator_info':[{'name':'ElevenLabs'}],
                'assertions':[{'label':'c2pa.actions.v2','data':{'actions':[action]}}]}
    return store, manifest


def test_signed_audio_report_preserves_model_disagreement(analyze, monkeypatch, signed_audio):
    assert credentials.MIMES['.mp3'] == 'audio/mpeg'
    declaration = credentials.audio_declaration(*signed_audio)
    assert declaration['signer_trusted'] is False
    monkeypatch.setattr(credentials, 'inspect', lambda *_: {'audio_generation':declaration})
    monkeypatch.setattr(voice, 'score', lambda _: .075)
    report = analyze(2).json()
    assert report['verdict'] == 'AI generation declared'
    assert 'ElevenLabs' in report['summary'] and 'unverified' in report['summary']
    assert report['signals'][0]['probability'] == .075
    assert report['signals'][0]['verdict'] == 'Likely recorded speech'


@pytest.mark.parametrize('case', ['invalid','tampered','unsigned','unbound','edited','unknown_source'])
def test_do_not_infer_generation_from_weak_metadata(signed_audio, case):
    store, manifest = signed_audio
    active = store['validation_results']['activeManifest']
    action = manifest['assertions'][0]['data']['actions'][0]
    if case == 'invalid':
        store['validation_state'] = 'Invalid'
    elif case == 'tampered':
        active['failure'].append({'code':'assertion.dataHash.mismatch'})
    elif case == 'unsigned':
        active['success'].pop(0)
    elif case == 'unbound':
        active['success'].pop()
    elif case == 'edited':
        action['action'] = 'c2pa.edited'
    else:
        action['digitalSourceType'] = 'unverified/trainedAlgorithmicMedia'
    assert credentials.audio_declaration(store, manifest) is None
