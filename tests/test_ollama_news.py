"""Test local evidence review without using a GPU or any account."""
import json
from pathlib import Path
import sys

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
import news_ai as ai
import report_assistant


@pytest.fixture
def local(monkeypatch):
    for k in ('VERCEL','CLAIMVEN_NEWS_AI_PROVIDER','VERITAS_ASSISTANT_MODEL','CLAIMVEN_OLLAMA_MODEL'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('OPENAI_API_KEY','unused')
    monkeypatch.setenv('CLAIMVEN_NEWS_AI_MODEL','unused')
    monkeypatch.setattr(ai,'openai_review',lambda _:pytest.fail('unexpected cloud call'))
    row = dict(quote_verified=True,link_status='retrieved',claim_index=0,passage='The vote passed.',
               comparison=dict(assessment='entailment'))
    return dict(claims=[dict(claim='The council approved the plan.')], live_requested=True,
                items=[row,dict(row,submitted_source=True),dict(row,publication_status='future'),
                       dict(row,quote_verified=False),dict(row,verified_rating='Fake'),
                       dict(row,archived_review=dict(label='True'))])


def test_only_fetched_passage_and_no_rating(local,monkeypatch):
    calls = []
    def post(client,url,**kw):
        assert url == 'http://127.0.0.1:11434/api/chat'
        assert not client.trust_env and not kw['allow_redirects']
        payload = kw['json']
        assert payload['model']=='llama3.2:3b'
        assert payload['format']['required']==['0']
        calls.append(payload)
        r = requests.Response()
        r.status_code = 200
        r._content = json.dumps(dict(done=True,message=dict(content='{"0":"contradicts"}'))).encode()
        return r
    monkeypatch.setattr(requests.Session,'post',post)
    ai.review(dict(local,live_requested=False))
    assert not calls
    ai.review(local)
    assert len(calls)==1 and local['ai_provider']=='ollama' and local['ai_review']=='completed'
    row = local['items'][0]
    assert row['comparison']['assessment']=='Inconclusive'
    assert row['passage']=='The vote passed.' and 'verified_rating' not in row


@pytest.mark.parametrize('reply',['{}','{"1":"supports"}','{"0":"Fake"}','malformed',None])
def test_invalid_or_unavailable_preserves_evidence(local,reply,monkeypatch):
    def post(*args,**kwargs):
        if reply is None:
            raise requests.Timeout()
        r = requests.Response()
        r.status_code = 200
        r._content = json.dumps(dict(done=True,message=dict(content=reply))).encode()
        return r
    monkeypatch.setattr(requests.Session,'post',post)
    ai.review(local)
    assert local['ai_review']=='unavailable'
    assert local['items'][0]['comparison']=={'assessment':'entailment'}


def test_no_cloud_fallback(local,monkeypatch):
    monkeypatch.setenv('VERCEL','1')
    assert not ai.enabled()
    monkeypatch.delenv('VERCEL')
    monkeypatch.setenv('CLAIMVEN_NEWS_AI_PROVIDER','off')
    assert not ai.enabled()


def test_news_assistant_uses_local_model(local,monkeypatch):
    def post(client,url,**kw):
        assert kw['json']['model']=='llama3.2:3b'
        r = requests.Response()
        r.status_code = 200
        r._content = b'{"message":{"content":"Evidence is insufficient."}}'
        return r
    monkeypatch.setattr(requests.Session,'post',post)
    assert report_assistant.follow_up('What happened?', ['Claim assessment: unclear'])['engine']=='local-model'
