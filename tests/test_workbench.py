import io
import json
from pathlib import Path
import sys
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'));sys.path.insert(0,str(ROOT))
import workbench as w
from app import app

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'DB',tmp_path/'history.sqlite3')
    return TestClient(app)

def test_workspace_entry_points_open_current_interface(client):
    for path in ('/', '/index.html', '/frontend/index.html', '/static/index.html'):
        response = client.get(path)
        assert response.status_code == 200
        assert response.url.path == '/'
        assert response.headers['cache-control'] == 'no-cache'
        assert 'data-veritas-workspace="current"' in response.text
        assert 'News Detector' in response.text


def test_registry_excludes_legacy_synthetic_models(client):
    r=client.get('/api/v2/models').json()
    assert r['legacy_synthetic_models_used'] is False
    assert {m['id'] for m in r['models']}==set(w.TASKS)
    for m in r['models']:
        if m['status']=='ready':
            if ((m['id']=='image_ai' and m.get('version') in ('5.3','6')) or
                    (m['id']=='video' and m.get('version')=='gpttrace-v8-3') or
                    (m['id']=='audio' and m.get('version')=='w2v2-aasist-itw-1')):
                assert m['report']['trained_from_scratch'] is False
                assert m['qualification']=='experimental'
            else:
                assert m['report']['trained_from_scratch'] is True
            assert m['report']['synthetic'] is False

def test_empty_submission_and_wrong_mode(client):
    assert client.post('/api/v2/analyze',data={'mode':'all','live_evidence':'false'}).status_code==400
    assert client.post('/api/v2/analyze',data={'mode':'unknown'}).status_code==400


def test_jobs_are_private_and_use_existing_history(tmp_path, monkeypatch, client):
    import time
    from accounts import provision
    path = tmp_path/'accounts.db'
    monkeypatch.setenv('VERITAS_ACCOUNTS_FILE', str(path))
    monkeypatch.setenv('CLAIMVEN_DISABLED_TASKS','ai_text')
    monkeypatch.setattr(w.cloud_accounts,'settings',lambda: None)
    owner, other = [{'Authorization':'Bearer '+provision(path,name)} for name in ('alice','bob')]
    with client:
        payload = dict(mode='text',text='Example submission')
        assert client.post('/api/v2/jobs',headers=owner,data=dict(payload,save='false')).status_code == 400
        response = client.post('/api/v2/jobs',headers=owner,data=payload)
        assert response.status_code == 202
        url = '/api/v2/jobs/'+response.json()['id']
        for _ in range(100):
            status = client.get(url,headers=owner).json()
            if status['status'] == 'completed':
                break
            time.sleep(.02)
        assert status['status'] == 'completed'
        assert client.get(url,headers=other).status_code == 404
        assert 'owner' not in status and 'text' not in status
        report_url = '/api/v2/reports/'+status['report_id']
        assert client.get(report_url,headers=other).status_code == 404
        assert client.get(report_url,headers=owner).json()['signals'][0]['status'] == 'disabled'

def test_history_round_trip_does_not_invent_fusion(client,monkeypatch):
    monkeypatch.setattr(w,'text_signal',lambda task,text:w.signal(task,.85,'Fixture score for API contract test.'))
    text='A passage for verifying that model results and history are stored consistently. '*10
    r=client.post('/api/v2/analyze',data={'mode':'all','text':text,'live_evidence':'false'})
    assert r.status_code==200,r.text
    data=r.json();assert data['fusion']['probability'] is None
    assert data['verdict']=='Insufficient evidence'
    assert data['evidence']['items']==[]
    assert client.get('/api/v2/history').json()['items'][0]['id']==data['id']
    assert client.get('/api/v2/reports/'+data['id']).json()==data
    assert client.delete('/api/v2/reports/'+data['id']).status_code==200
    assert client.get('/api/v2/reports/'+data['id']).status_code==404

def test_missing_audio_has_no_fabricated_score(client,monkeypatch):
    monkeypatch.setenv('CLAIMVEN_AUDIO_PRIMARY','legacy')
    import soundfile as sf
    monkeypatch.setattr(w,'artifact',lambda task:None)
    fixture = io.BytesIO()
    sf.write(fixture,np.zeros(16000,dtype=np.float32),16000,format='WAV')
    r=client.post('/api/v2/analyze',data={'mode':'audio','live_evidence':'false'},
                  files={'file':('test.wav',fixture.getvalue(),'audio/wav')})
    assert r.status_code==200
    s=r.json()['signals'][0];assert s['status']=='unavailable';assert s['probability'] is None

def test_plagiarism_declares_corpus_and_matches():
    text='This is a specific original passage with enough words to identify overlap.'
    assert w.plagiarism(text,[])['overlap_pct'] is None
    result=w.plagiarism(text,[{'text':text,'title':'Original'}])
    assert result['overlap_pct']==100
    assert result['references_checked']==1 and result['matches']
    assert w.plagiarism(text,[{'text':'Entirely different words with no resemblance at all'}])['overlap_pct']==0

@pytest.mark.parametrize('url',['file:///etc/passwd','http://127.0.0.1:8000','http://localhost/','http://169.254.169.254/','http://[::1]/','https://user:secret@example.com'])
def test_private_and_non_http_urls_rejected(url):
    with pytest.raises(ValueError): w.safe_url(url)

def test_bad_image_rejected_even_without_checkpoint(client):
    r=client.post('/api/v2/analyze',data={'mode':'image'},files={'file':('broken.png',b'not an image','image/png')})
    assert r.status_code==400

def test_invalid_file_mode_rejected(client):
    b=io.BytesIO();Image.new('RGB',(20,20)).save(b,format='PNG')
    r=client.post('/api/v2/analyze',data={'mode':'audio'},files={'file':('image.png',b.getvalue(),'image/png')})
    assert r.status_code==400

def test_each_scratch_network_has_independent_gradients():
    import torch
    from training.scratch_models import ImageCNN,AudioCNN,VideoCNN,TextTransformer
    torch.set_num_threads(2)
    for model,x in [(ImageCNN(),torch.rand(2,3,32,32)),(AudioCNN(),torch.rand(2,1,257,60)),
                    (VideoCNN(),torch.rand(2,4,3,32,32)),(TextTransformer(vocab_size=100),torch.randint(1,100,(2,16)))]:
        out=model(x);assert out.shape==(2,)
        out.sum().backward();assert model.head.weight.grad is not None if hasattr(model.head,'weight') else model.head[-1].weight.grad is not None

def test_checkpoint_prediction_and_gradcam():
    if w.artifact('image_ai') is None: pytest.skip('No real CIFAKE checkpoint')
    buf=io.BytesIO();Image.new('RGB',(64,64),(100,140,180)).save(buf,format='PNG')
    result=w.image_signal('image_ai',buf.getvalue())
    assert 0<=result['probability']<=1
    assert result['heatmap'].startswith('data:image/png;base64,')
    assert 'attention' in result['heatmap_label']

def test_official_media_group_leakage_is_rejected(tmp_path):
    from training.prepare_media import prepare
    files=[]
    for i in range(6):
        p=tmp_path/f'{i}.wav';p.write_bytes(bytes([i])*20);files.append(p)
    protocol=tmp_path/'labels.csv'
    protocol.write_text('path,label,group,split\n'+''.join(f'{p.name},{i%2},same,\"{["train","val","test"][i//2]}\"\n' for i,p in enumerate(files)))
    with pytest.raises(ValueError,match='Group leakage'):prepare(protocol,tmp_path/'out')

def test_real_text_scores_and_short_input_guard():
    if w.artifact('ai_text') is None:pytest.skip('No HC3 checkpoint')
    assert w.text_signal('ai_text','too short')['probability'] is None
    r=w.text_signal('ai_text','The council held a meeting to discuss the new transport budget and invited residents to respond to the proposal before the deadline.')
    assert 0<=r['probability']<=1
    assert w.text_signal('fake_news','A short factual claim cannot be verified by an article classifier.')['probability'] is None

def test_reference_comparison_exposes_both_sentences(client):
    text = 'The city council approved the bridge repairs.'
    reference = 'The city council approved the bridge repairs. Rain is expected tonight.'
    result = client.post('/api/v2/analyze', data={'mode':'news', 'text':text,
                         'reference_text':reference, 'live_evidence':'false'}).json()
    comparison = result['reference_comparison']
    assert comparison['claim'] == comparison['passage'] == text
    assert comparison['assessment'] in {'entailment','neutral','contradiction','Inconclusive'}
    assert result['fusion']['probability'] is None


def test_unrelated_reference_abstains():
    comparison = w.compare_claim('The bridge needs repairs.', ['Lemons grow on citrus trees.'])
    assert comparison['assessment'] == 'Insufficient overlap'


def test_welfake_probability_direction():
    import joblib
    payload = joblib.load(ROOT/'models/public/fake_news/model.joblib')
    assert payload['csv_label_mapping'] == '0=real, 1=fake'
    sample = ('WASHINGTON (Reuters) - The U.S. Senate voted on Tuesday to approve the measure, '
              'according to a statement released by the committee. ')
    assert payload['model'].predict_proba([sample * 6])[0,1] < .5

def test_account_histories_and_legacy_rows_are_isolated(client,tmp_path,monkeypatch):
    from accounts import provision
    db=tmp_path/'accounts.sqlite3'
    users=[{'Authorization':'Bearer '+provision(db,name)} for name in ('one','two')]
    legacy=client.post('/api/v2/analyze',data={'mode':'news','text':'test','live_evidence':'false'}).json()['id']
    monkeypatch.setenv('VERITAS_ACCOUNTS_FILE',str(db))
    assert client.get('/api/v2/history').status_code==401
    created=client.post('/api/v2/analyze',headers=users[0],data={'mode':'news','text':'short claim','live_evidence':'false'})
    assert created.status_code==200, created.text
    item=created.json()['id']
    assert client.get('/api/v2/history',headers=users[1]).json()['items']==[]
    assert client.get('/api/v2/reports/'+legacy,headers=users[0]).status_code==404
    assert client.delete('/api/v2/reports/'+item,headers=users[1]).status_code==404
    assert client.get('/api/v2/reports/'+item,headers=users[0]).status_code==200

def test_paired_analysis_keeps_localization_and_joint_score_distinct(client,monkeypatch):
    monkeypatch.setenv('CLAIMVEN_IMAGE_PRIMARY','legacy')
    image=io.BytesIO()
    Image.new('RGB',(40,40),(63,70,80)).save(image,format='PNG')
    result=client.post('/api/v2/analyze',data={'mode':'all','text':'An image of the public meeting.',
                       'live_evidence':'false'},files={'file':('image.png',image.getvalue())})
    assert result.status_code==200,result.text[:200]
    signals={s['id']:s for s in result.json()['signals']}
    assert signals['image_manipulation']['mask_overlay'].startswith('data:image/jpeg;base64,')
    assert signals['image_ai']['heatmap'].startswith('data:image/png;base64,')
    assert signals['paired_news']['compared_title']=='An image of the public meeting.'


def test_publisher_context_is_scoped_to_matched_domain():
    domain=next(iter(w.source_directory()))
    assert w.source_info('https://www.'+domain)['source_score']==w.source_directory()[domain]['s']
    assert 'source_score' not in w.source_info('https://unlisted.example')


def test_primary_evidence_survives_news_feed_failure(monkeypatch):
    for key in ('CLAIMVEN_BING_NEWS', 'CLAIMVEN_FACTLY_SEARCH', 'BRAVE_SEARCH_API_KEY', 'FACT_CHECK_TOOLS_KEY'):
        monkeypatch.setenv(key, '')
    def primary(query):
        return [{'title':'City council approves repairs', 'passage':'The city council approved the bridge repairs.',
                 'url':'https://example.org/article','source':'Test publication','published':'','kind':'Excerpt'}]
    def fail(query):raise OSError('Offline')
    monkeypatch.setattr(w,'published_fact_checks',primary)
    monkeypatch.setattr(w,'google_headlines',fail)
    monkeypatch.setattr(w,'encyclopedia_search',fail)
    result=w.evidence('The city council approved the bridge repairs.')
    assert result['status']=='retrieved'
    assert result['items'][0]['comparison']['passage']==result['items'][0]['passage']


def test_splice_intervals_use_half_open_clip_bounded_times():
    from training.splice_features import intervals
    assert intervals(np.array([.2,.9,.9,.1,.8]),.7,.75)==[[.16,.48],[.64,.75]]
    assert intervals(np.array([.2]),.7,.03)==[]


def test_video_boundaries_merge_adjacent_candidates():
    from training.deletion_features import candidates
    assert candidates(np.array([.02,.83,.95,.79,.1,.2,.87]),.8,25)==[.12,.28]

def test_audio_edit_checkpoint_upload_returns_bounded_intervals(client):
    import soundfile as sf
    audio=io.BytesIO()
    sf.write(audio,np.zeros(8000,dtype=np.float32),16000,format='WAV')
    response=client.post('/api/v2/analyze',data={'mode':'audio','audio_check':'edits','live_evidence':'false'},
                         files={'file':('test.wav',audio.getvalue(),'audio/wav')})
    assert response.status_code==200,response.text[:200]
    signals={s['id']:s for s in response.json()['signals']}
    assert signals['audio_edits']['status']=='analyzed'
    assert all(0<=start<end<=.5 for start,end in signals['audio_edits']['candidate_intervals'])


def test_video_edits_are_reported_independently(client,tmp_path):
    import cv2
    path=tmp_path/'fixture.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),12,(64,64))
    assert writer.isOpened()
    for idx in range(24):writer.write(np.full((64,64,3),idx*10,dtype=np.uint8))
    writer.release()
    response=client.post('/api/v2/analyze',data={'mode':'video','video_check':'edits','live_evidence':'false'},
                         files={'file':('fixture.avi',path.read_bytes(),'video/x-msvideo')})
    assert response.status_code==200,response.text[:200]
    signals={s['id']:s for s in response.json()['signals']}
    assert signals['video']['status']==signals['video_edits']['status']=='analyzed'
    assert all(0<=t<2 for t in signals['video_edits']['candidate_seconds'])

def test_private_analysis_is_not_saved_and_supports_follow_up(client):
    passage = 'A library has announced an updated schedule. Residents can read the timetable and check the published report before sharing the story.'
    response = client.post('/api/v2/analyze', data={
        'mode':'text', 'text':passage, 'live_evidence':'false', 'save':'false',
    })
    assert response.status_code == 200
    data = response.json()
    assert data['saved'] is False
    assert client.get('/api/v2/reports/' + data['id']).status_code == 404
    answer = client.post('/api/v2/assistant',json={
        'question':'What does the confidence score measure?',
        'context':['AI text: Model probability 40%. The score measures writing patterns.'],
    }).json()
    assert 'writing patterns' in answer['answer']


def test_media_upload_rejects_masquerading_playlist(client):
    response = client.post('/api/v2/analyze', data={'mode':'video','live_evidence':'false'},
                           files={'file':('bad.mp4',b'#EXTM3U\n#EXTINF:1\nlocal.mp4','video/mp4')})
    assert response.status_code == 400
    assert 'match the selected media' in response.json()['detail']


def test_supabase_history_and_analysis_use_the_callers_verified_session(client,monkeypatch):
    import cloud_accounts
    monkeypatch.setenv('SUPABASE_URL','https://workspace.example.com')
    monkeypatch.setenv('SUPABASE_PUBLISHABLE_KEY','sb_publishable_test')
    caller = '3f522f20-121c-4a34-8c56-9b9c2ed1e482'
    seen = []

    def fake_request(method,path,token,**kwargs):
        seen.append((method,path,token,kwargs))
        if path == '/auth/v1/user':
            return {'id':caller}
        if method == 'GET':
            return []
        assert cloud_accounts.SESSION.get() == (caller,'example-user-token')
        assert kwargs['payload']['result']['saved'] is True
        return None

    monkeypatch.setattr(cloud_accounts,'request',fake_request)
    assert client.get('/api/v2/history').status_code == 401
    headers = {'Authorization':'Bearer example-user-token'}
    response = client.get('/api/v2/history',headers=headers)
    assert response.json() == {'items':[]}
    assert response.headers['cache-control'] == 'no-store'
    result = client.post('/api/v2/analyze',headers=headers,data={
        'mode':'news','text':'This is a short claim.','live_evidence':'false',
    })
    assert result.status_code == 200 and result.json()['saved']
    assert [(method,path,token) for method,path,token,_ in seen] == [
        ('GET','/auth/v1/user','example-user-token'),
        ('GET','/rest/v1/veritas_reports','example-user-token'),
        ('GET','/auth/v1/user','example-user-token'),
        ('POST','/rest/v1/veritas_reports','example-user-token'),
    ]


def test_production_cloud_storage_fails_closed_when_unconfigured(client,monkeypatch):
    monkeypatch.setenv('VERITAS_REQUIRE_SUPABASE','1')
    monkeypatch.delenv('SUPABASE_URL',raising=False)
    monkeypatch.delenv('SUPABASE_PUBLISHABLE_KEY',raising=False)
    assert client.get('/api/config').status_code == 503
    assert client.get('/api/v2/history').status_code == 503


@pytest.mark.parametrize(("mode", "text_file", "media", "expected"), [
    ("news", "news.txt", None, {"fake_news"}),
    ("text", "text.txt", None, {"ai_text"}),
    ("image", None, "image.png", {"image_ai", "image_manipulation"}),
    ("video", None, "video.avi", {"video", "video_edits"}),
    ("audio", None, "audio.wav", {"audio", "audio_edits", "voice_conversion"}),
    ("all", "news.txt", "image.png", {
        "fake_news", "ai_text", "image_ai", "image_manipulation", "paired_news",
    }),
])
def test_public_samples(client, monkeypatch, mode, text_file, media, expected):
    # Exercise the bundled public checkpoints independent of local research weights.
    monkeypatch.setenv('CLAIMVEN_IMAGE_PRIMARY','legacy')
    monkeypatch.setenv('CLAIMVEN_VIDEO_PRIMARY','legacy')
    monkeypatch.setenv('CLAIMVEN_AUDIO_PRIMARY','legacy')
    samples = ROOT / "tests" / "samples"
    data = {"mode": mode}
    if text_file:
        data["text"] = (samples / text_file).read_text(encoding="utf-8")
    files = {"file": (media, (samples / media).read_bytes())} if media else None

    def unsolicited_evidence(text):
        pytest.fail("Evidence search should require opt-in")

    monkeypatch.setattr(w, "evidence", unsolicited_evidence)
    response = client.post("/api/v2/analyze", data=data, files=files)
    assert response.status_code == 200, response.text[:200]
    report = response.json()
    assert report["evidence"]["status"] == "not_requested"
    signals = {item["id"]: item for item in report["signals"]}
    assert set(signals) == expected
    for item in signals.values():
        assert item["status"] == "analyzed"
        assert 0 <= item["probability"] <= 1


def test_vercel_guest_mode_does_not_save_reports(client, monkeypatch):
    monkeypatch.setenv('VERCEL', '1')
    monkeypatch.delenv('SUPABASE_URL', raising=False)
    monkeypatch.delenv('SUPABASE_PUBLISHABLE_KEY', raising=False)
    monkeypatch.delenv('VERITAS_REQUIRE_SUPABASE', raising=False)
    config = client.get('/api/config').json()
    assert config['history_available'] is False
    assert config['upload_limit_bytes'] == 4_000_000
    report_response = client.post('/api/v2/analyze', data={
        'mode': 'news', 'text': 'This is a short claim.', 'save': 'true',
    })
    assert report_response.status_code == 200
    report = report_response.json()
    assert report['saved'] is False
    assert client.get('/api/v2/history').json() == {'items': []}
    assert client.get('/api/v2/reports/' + report['id']).status_code == 404
    assert not w.DB.exists()


def test_news_rating_requires_agreeing_published_claim_reviews(client,monkeypatch):
    monkeypatch.setattr(w, 'text_signal', lambda *args: w.signal('fake_news', .99, 'Pattern score'))
    claims = []
    reviews = []
    monkeypatch.setattr(w,'evidence',lambda _: {'status':'retrieved','items':reviews, 'claims':claims})
    def classify():
        return client.post('/api/v2/analyze',data={'mode':'news','text':'A specific claim.',
            'live_evidence':'true','save':'false'}).json()['findings']['classification']
    assert classify() == 'Insufficient evidence'
    claims.append({'claim':'A specific claim.', 'verdict':'Fake'})
    assert classify() == 'Insufficient evidence'
    reviews.append(dict(claim_index=0, url='https://example.org/a', verified_rating='Fake'))
    assert classify() == 'Fake'
    reviews.append(dict(claim_index=0, url='https://example.net/b', verified_rating='Genuine'))
    assert classify() == 'Conflicting evidence'


def test_report_search_mode_and_paging(client):
    for title in ('First test headline','Second test headline'):
        assert client.post('/api/v2/analyze',data={'mode':'news','text':title}).status_code == 200
    assert client.get('/api/v2/history?q=FIRST&mode=news').json()['items'][0]['title'] == 'First test headline'
    assert client.get('/api/v2/history?q=first&mode=text').json()['items'] == []
    assert len(client.get('/api/v2/history?offset=1&limit=1').json()['items']) == 1


def test_storage_owner_and_limit(client,monkeypatch):
    import cloud_accounts as cloud
    from fastapi import HTTPException
    handle = cloud.SESSION.set(('first-user','token'))
    try:
        with pytest.raises(HTTPException) as error:
            cloud.read_upload('second-user/invalid.txt',20_000_000)
        assert error.value.status_code == 400
    finally:
        cloud.SESSION.reset(handle)
    response = client.post('/api/v2/analyze',data={'mode':'text'},files={'file':('large.txt',b'a'*20_000_001)})
    assert response.status_code == 413


def test_reference_originality_and_short_text_abstention(client):
    text = 'one two three four five'
    data = client.post('/api/v2/analyze',data={'mode':'text','text':text,'reference_text':text,'save':'false'}).json()
    assert data['findings']['originality_pct'] == 0
    assert data['findings']['model_probability'] is None
    assert data['findings']['classification'] == 'Inconclusive'

def test_invalid_docx_returns_readable_error(client):
    import io
    import zipfile
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, 'w') as archive:
        archive.writestr('other.xml', '<doc/>')
    response = client.post('/api/v2/analyze', data={'mode':'text','save':'false'},
                           files={'file':('broken.docx',payload.getvalue())})
    assert response.status_code == 400
    assert 'Cannot read this document' in response.json()['detail']


def test_history_failure_preserves_analysis(client, monkeypatch):
    import sqlite3
    def offline():
        raise sqlite3.OperationalError('unavailable')
    monkeypatch.setattr(w, 'connection', offline)
    report = client.post('/api/v2/analyze', data={'mode':'text','text':'short text'}).json()
    assert report['saved'] is False and report['save_warning']
    assert report['request_id'] and 'text_inference' in report['stage_ms']
    assert report['evidence_schema_version'] == 1
    assert report['evidence_envelopes'][0]['verdict'] == 'inconclusive'
    assert report['evidence_envelopes'][0]['calibrated_probability'] is None

def test_media_source_matches_bytes_and_modality(monkeypatch):
    import hashlib
    raw = b'media fixture'
    record = dict(kind='audio', publisher='Fixture publisher', page='https://example.org/research',
                  title='Published speech example', url='https://example.org/sample.wav')
    monkeypatch.setattr(w, 'media_sources', lambda: {hashlib.sha256(raw).hexdigest():record})
    assert w.media_reference(raw, 'audio')['url'] == record['page']
    assert w.media_reference(raw+b'1', 'audio') is None
    assert w.media_reference(raw, 'video') is None


def test_silent_audio_abstains_and_later_signal_is_sampled(tmp_path):
    import numpy as np
    import soundfile as sf
    path = tmp_path/'sample.wav'
    samples = np.zeros(16*16000, dtype=np.float32)
    sf.write(path, samples, 16000)
    signal, conversion = w.audio_signals(path)
    assert signal['probability'] is None and conversion is None
    samples[-6*16000:] = np.sin(np.arange(6*16000)*.05)*.1
    sf.write(path, samples, 16000)
    signal, _ = w.audio_signals(path)
    assert signal['start_seconds'] > 0 and signal['windows'][0]['probability'] is None
    assert signal['windows'][-1]['probability'] is not None
