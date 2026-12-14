import base64
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from fastapi.testclient import TestClient
from PIL import Image
import pytest
import requests
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
import image_review as ir
import workbench as w
from app import app
from training.image_v53 import policy


def sample():
    buf=io.BytesIO()
    exif=Image.Exif()
    exif[271]='private camera'
    exif[305]='private software'
    Image.new('RGB',(128,80),'orange').save(buf,'JPEG',exif=exif)
    return buf.getvalue()


def with_xmp(label='1', namespace='Gallery_ai_logo_tag'):
    import json
    from xml.sax.saxutils import quoteattr
    data = json.dumps(dict(Label=label, ContentProducer='ONEPLUS', ProduceID='private identifier'))
    xml = ('<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           f'<rdf:Description xmlns:TC260="{namespace}" TC260:AIGC={quoteattr(data)}/></rdf:RDF>')
    block = b'http://ns.adobe.com/xap/1.0/\x00' + xml.encode()
    raw = sample()
    return raw[:2] + b'\xff\xe1' + (len(block)+2).to_bytes(2,'big') + block + raw[2:]


def test_xmp_disclosure_scope():
    for raw in (sample(), with_xmp('2'), with_xmp('3'), with_xmp(namespace='other'),
                with_xmp().replace(b'"Label"', b'"broken'), with_xmp().replace(b'rdf:RDF>', b'rdf:xyz>')):
        assert 'ai_disclosure' not in ir.metadata(raw)
    assert ir._ai_disclosure(b'<!DOCTYPE root><root/>') is None
    assert ir._ai_disclosure(b'x' * 300000) is None


def test_unverified_ai_disclosure_is_separate_from_visual_verdict(monkeypatch):
    monkeypatch.setenv('CLAIMVEN_IMAGE_PRIMARY','5.3')
    monkeypatch.setattr(w.cloud_accounts,'settings',lambda:None)
    monkeypatch.setattr(ir,'policy',lambda:dict(low=.38,high=.82,model_sha256='pinned'))
    monkeypatch.setattr(ir,'candidate',lambda:SimpleNamespace(inspect=lambda raw:dict(model_score=.4936)))
    response = TestClient(app).post('/api/v2/analyze',data=dict(mode='image',save='false'),
        files={'file':('photo.jpg',with_xmp(),'image/jpeg')})
    assert response.status_code == 200
    report = response.json()
    assert report['image_metadata']['ai_disclosure'] == dict(source='XMP AIGC',verified=False,producer='OnePlus')
    assert report['verdict'] == 'Inconclusive' and report['findings']['model_probability'] == .4936
    assert 'OnePlus' in report['summary'] and 'unverified' in report['summary']
    assert 'private identifier' not in response.text


def test_thresholds():
    y=np.repeat([0,1],400)
    p=np.linspace(0,1,800)
    lo,hi=policy(y,p)
    assert lo<=hi
    assert (p[:400]>hi).mean()<=.035
    with pytest.raises(ValueError):
        policy(y[:10],p[:10])


def test_metadata_and_opt_in(monkeypatch):
    raw=sample()
    assert ir.metadata(raw)['camera_tag']
    assert 'private' not in str(ir.metadata(raw))
    monkeypatch.setenv('CLAIMVEN_VISION_KEY','test-key')
    def send(url,**kwargs):
        body=kwargs['json']['requests'][0]
        with Image.open(io.BytesIO(base64.b64decode(body['image']['content']))) as im:
            assert not im.getexif()
        pages=[{'url':'javascript:bad'},{'url':'https://example.org/page'}]
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'responses':[{'webDetection':{'pagesWithMatchingImages':pages}}]})
    monkeypatch.setattr(requests,'post',send)
    status,matches=ir.web_matches(raw)
    assert status=='matches' and len(matches)==1
    monkeypatch.setattr(requests,'post',lambda *a,**k: (_ for _ in ()).throw(requests.Timeout()))
    assert ir.web_matches(raw)==('unavailable',[])


def test_caption_and_history(monkeypatch,tmp_path):
    monkeypatch.setenv('CLAIMVEN_IMAGE_PRIMARY','legacy')
    monkeypatch.setattr(w,'DB',tmp_path/'reports.db')
    monkeypatch.setattr(w.cloud_accounts,'settings',lambda:None)
    monkeypatch.setenv('CLAIMVEN_IMAGE_RESEARCH','1')
    monkeypatch.setattr(ir,'candidate',lambda:SimpleNamespace(inspect=lambda raw:dict(model_score=.63,verdict='inconclusive')))
    calls=[]
    def lookup(text):
        calls.append(text)
        return dict(items=[],claims=[],status='completed')
    monkeypatch.setattr(w,'evidence',lookup)
    monkeypatch.setattr(ir,'web_matches',lambda raw:pytest.fail('Unapproved image transfer'))
    client=TestClient(app)
    files={'file':('input.jpg',sample(),'image/jpeg')}
    data={'mode':'image','text':'Test caption','live_evidence':'true'}
    res=client.post('/api/v2/analyze',data=data,files=files)
    assert res.status_code==200,res.text[:160]
    result=res.json()
    assert calls==['Test caption'] and result['image_metadata']['software_tag']
    assert result['image_research']['status']=='experimental'
    assert result['verdict']=='Inconclusive'
    assert result['saved']
    saved=client.get('/api/v2/reports/'+result['id']).json()
    assert saved['image_metadata']==result['image_metadata']
    assert client.post('/api/v2/analyze',data=dict(data,image_web_search='true'),files=files).status_code==403


def test_limits_and_invalid():
    client=TestClient(app)
    for data,expected in [(b'bad',400),(bytes(20_000_001),413)]:
        response=client.post('/api/v2/analyze',data={'mode':'image','save':'false'},
                             files={'file':('a.jpg',data,'image/jpeg')})
        assert response.status_code==expected


def test_stored_image_and_provider(monkeypatch):
    # A web lead must not turn an uncertain generation signal into a verdict.
    monkeypatch.setenv('CLAIMVEN_IMAGE_PRIMARY','5.3')
    monkeypatch.setattr(ir,'policy',lambda:dict(low=.38,high=.82,model_sha256='pinned'))
    monkeypatch.setattr(ir,'candidate',lambda:SimpleNamespace(inspect=lambda raw:dict(model_score=.6)))
    monkeypatch.setattr(w.cloud_accounts,'settings',lambda:('https://example.invalid','public'))
    monkeypatch.setattr(w.cloud_accounts,'authenticate',lambda auth:('user-id','token'))
    monkeypatch.setattr(w.cloud_accounts,'read_upload',lambda path,limit:sample())
    monkeypatch.setattr(ir,'web_matches',lambda raw:('matches',[dict(title='Example',source='example.org',
        match_method='web_detection',url='https://example.org/',passage='Origin unverified.')]))
    writes=[]
    monkeypatch.setattr(w.cloud_accounts,'reports',lambda *a,**kwargs:writes.append(kwargs))
    data=dict(mode='image',storage_path='user-id/a.jpg',original_name='input.jpg',image_web_search='true')
    response=TestClient(app).post('/api/v2/analyze',data=data,headers={'Authorization':'Bearer test'})
    assert response.status_code==200
    report=response.json()
    assert report['web_lookup']=='matches' and report['verdict']=='Inconclusive'
    assert writes[0]['payload']['user_id']=='user-id'
    assert writes[0]['payload']['result']['image_metadata']==report['image_metadata']


def test_exact_limit_without_history(monkeypatch):
    monkeypatch.setattr(w.cloud_accounts,'settings',lambda:None)
    raw=sample()
    response=TestClient(app).post('/api/v2/analyze',data=dict(mode='image',save='false'),
        files={'file':('photo.jpg',raw.ljust(20_000_000,b'\0'),'image/jpeg')})
    assert response.status_code==200
    assert response.json()['saved'] is False


@pytest.mark.parametrize('score,label',[(.01,'Likely photographic'),(.38,'Inconclusive'),(.82,'Inconclusive'),(.99,'Likely AI-generated')])
def test_primary_image_report(monkeypatch,tmp_path,score,label):
    monkeypatch.setenv('CLAIMVEN_IMAGE_PRIMARY','5.3')
    monkeypatch.setattr(w,'DB',tmp_path/'reports.db')
    monkeypatch.setattr(w.cloud_accounts,'settings',lambda:None)
    monkeypatch.setattr(ir,'policy',lambda:dict(low=.38,high=.82,model_sha256='pinned'))
    monkeypatch.setattr(ir,'candidate',lambda:SimpleNamespace(inspect=lambda raw:dict(model_score=score)))
    monkeypatch.setattr(ir,'research',lambda raw:pytest.fail('Double inference'))
    client=TestClient(app)
    result=client.post('/api/v2/analyze',data={'mode':'image'},files={'file':('x.jpg',sample())}).json()
    assert result['verdict']==result['findings']['classification']==label
    assert result['findings']['model_probability']==score
    assert not result['findings']['class_comparison']
    assert 'V5.3' in result['summary'] and 'CIFAKE' not in result['summary']
    assert result['signals'][0]['revision']=='pinned'
    assert result['evidence_envelopes'][0]['verdict']==label
    assert 'image_research' not in result
    saved=client.get('/api/v2/reports/'+result['id']).json()
    assert saved['signals'][0]['version']=='5.3' and saved['verdict']==label


def test_primary_failure_never_substitutes_old_model(monkeypatch):
    monkeypatch.setenv('CLAIMVEN_IMAGE_PRIMARY','5.3')
    monkeypatch.setattr(ir,'candidate',lambda: (_ for _ in ()).throw(RuntimeError()))
    response=TestClient(app).post('/api/v2/analyze',data={'mode':'image'},files={'file':('x.jpg',sample())})
    assert response.status_code==503 and 'V5.3' in response.json()['detail']
