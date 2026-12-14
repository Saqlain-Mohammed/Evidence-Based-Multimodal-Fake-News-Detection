"""Regression cases for direct geographic references and optional AI passage review."""
import json
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
import basic_facts as facts
import claim_evidence as ce
import news_ai
import news_analysis as news
import workbench as w
from report_assistant import context_for

BAD = 'hyderabad is the capital of the india'
GOOD = 'New Delhi is the capital of India.'


@pytest.mark.parametrize('claim, expected', [
    (BAD, 'Fake'), ('### ' + BAD, 'Fake'), (GOOD, 'Genuine'),
    ('India’s capital is Mumbai.', 'Fake'),
    ('Hyderabad is the capital of Telangana.', 'Genuine'),
    ('New Delhi is not the capital of India.', 'Fake'),
    ('Hyderabad is not the capital of India.', 'Genuine'),
    ('The capital of France is Paris.', 'Genuine'),
    ('The capital of Australia is Sydney.', 'Fake'),
    ('Washington D.C. is the capital of the USA.', 'Genuine'),
    ('The capital of England is London.', 'Genuine'),
    ('Belfast is the capital of Northern Ireland.', 'Genuine'),
    ('Cardiff is the capital of Wales.', 'Genuine'),
    ('London is the capital of Scotland.', 'Fake'),
    ('India is in Asia.', 'Genuine'), ('India is located in Europe.', 'Fake')])
def test_basic_claims(claim, expected):
    assert facts.check(claim)['fact_verdict'] == expected


@pytest.mark.parametrize('claim', [
    'Is Hyderabad the capital of India?', 'Kolkata was the capital of India.',
    'I think Paris is the capital of France.', 'Paris is the capital of France in 1900.',
    'New Delhii is the capital of India.', 'Cape Town is the capital of South Africa.',
    'England is the capital of a made-up place.', 'Russia is in Europe.',
    'Delhi is the capital of India.', 'Hyderabad is the capital of India and home to a museum.'])
def test_unsupported_scope(claim):
    assert facts.check(claim) is None


@pytest.mark.parametrize('live', [True, False])
def test_local_and_live_fallback(monkeypatch, live):
    calls = []
    def failed_fetch(url, **kwargs):
        calls.append(url)
        raise requests.Timeout()
    monkeypatch.setattr(w, 'public_get', failed_fetch)
    monkeypatch.setattr(w, 'evidence', lambda _: pytest.fail('No generic search for a known fact'))
    report = w.execute('news', BAD, '', None, '', '', live, False)
    assert report['verdict'] == 'Fake' and report['summary'] == GOOD
    ev = report['evidence']
    assert ev['cited_count'] == 1 and 'Local reference' in ev['items'][0]['title']
    assert ev['claims'][0]['citations'][0]['relation'] == 'Contradicts'
    assert any('https://www.geonames.org/countries/IN/india.html' in f for f in context_for(report))
    assert bool(calls) == live


def test_live_data_mismatch_is_unresolved():
    def changed(url, **kwargs):
        return b'IN\tIND\t356\tIN\tIndia\tChanged\t1\t1\tAS', url
    assert facts.check(BAD, changed) is None


def test_mix_preserves_indices_and_does_not_cite_self(monkeypatch):
    monkeypatch.setattr(ce, 'comparison', lambda *args: None)
    def generic(body):
        assert body == 'A council voted.'
        return dict(items=[dict(claim_index=0, url='https://example.org/a', verified_rating='Fake')],
                    providers=[dict(claim_index=0)], claims=[dict(claim=body, verdict='Fake')])
    result = facts.retrieve(BAD+'\nA council voted.\nParis is the capital of France.',
                            live=False, search=generic, fetch=None, split=ce.claims)
    news.brief(result, {}, 'https://www.geonames.org/countries/IN/india.html?tracking=1', '')
    assert [c['verdict'] for c in result['claims']] == ['Insufficient evidence','Fake','Genuine']
    assert result['providers'][0]['claim_index'] == 1
    for i, c in enumerate(result['claims']):
        assert all(result['items'][r['index']]['claim_index']==i for r in c['citations'])


def test_ai_only_reviews_verified_passages_and_rejects_invented_quotes(monkeypatch):
    calls = []
    answer = dict(id=0, relation='contradiction', quote='An invented quote')
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return dict(status='completed', output=[dict(type='message', content=[
                dict(type='output_text', text=json.dumps(dict(results=[answer])))])])
    def post(url, **kwargs):
        calls.append(kwargs)
        assert url == 'https://api.openai.com/v1/responses'
        assert kwargs['json']['store'] is False
        assert 'secret-value' not in str(kwargs['json'])
        assert 'unavailable page' not in kwargs['json']['input']
        return Response()
    monkeypatch.setattr(news_ai.requests, 'post', post)
    monkeypatch.setenv('CLAIMVEN_NEWS_AI_PROVIDER','openai')
    monkeypatch.setenv('OPENAI_API_KEY','secret-value')
    monkeypatch.setenv('CLAIMVEN_NEWS_AI_MODEL','test')
    row = dict(link_status='retrieved', claim_index=0, passage='The council rejected the proposal.',
               quote_verified=True, comparison=dict(assessment='Inconclusive', method='semantic model unavailable'))
    ev = dict(claims=[dict(claim='The council approved the proposal.')],
              items=[row,dict(claim_index=0,passage='unavailable page')])
    news_ai.review(ev)
    assert not calls
    ev['live_requested'] = True
    news_ai.review(ev)
    assert ev['ai_review']=='unavailable' and 'ai_relation' not in row
    answer['quote'] = 'rejected the proposal'
    news_ai.review(ev)
    assert row['comparison']['assessment']=='contradiction'
    assert 'verified_rating' not in row and 'secret-value' not in str(ev)
    monkeypatch.delenv('OPENAI_API_KEY')
    news_ai.review(ev)
    assert len(calls) == 2



@pytest.mark.parametrize('live', [False, True])
def test_usa_offline_and_online(monkeypatch, live):
    def unexpected(*args, **kwargs):
        pytest.fail('A known country should resolve without an API call')
    monkeypatch.setattr(w, 'public_get', unexpected)
    monkeypatch.setattr(w, 'evidence', unexpected)
    report = w.execute('news', 'usa is not a country', '', None, '', '', live, False)
    assert report['verdict'] == 'Fake'
    assert 'United States of America is a country' in report['summary']
    ev = report['evidence']
    assert ev['cited_count'] == 1
    assert ev['claims'][0]['citations'] == [dict(index=0, relation='Contradicts')]
    assert ev['items'][0]['url'] == facts.UN_DIRECTORY


@pytest.mark.parametrize('claim, expected', [
    ('The U.S.A. is a country.', 'Genuine'),
    ('the US isn’t a country!', 'Fake'),
    ('United States of America is not a country.', 'Fake'),
    ('India is a country', 'Genuine'),
    ('The UK is not an independent country.', 'Fake'),
    ('The Netherlands is a country.', 'Genuine'),
    ('France is not a sovereign country.', 'Fake'),
])
def test_country_status(claim, expected):
    assert facts.check(claim)['fact_verdict'] == expected


@pytest.mark.parametrize('claim', [
    'Is the USA a country?', 'USAA is not a country', 'USA is not a country in Asia',
    'USA was not a country', 'USA is not not a country', 'I think the USA is a country',
    'Puerto Rico is a country', 'Taiwan is not a country', 'Vatican is a country',
    'Hyderabad is not a country', 'England is a country', 'Congo is a country',
])
def test_unresolved_country_status(claim):
    assert facts.check(claim) is None


def test_member_list_has_matching_profiles():
    assert len(facts.UN_MEMBERS) == 193
    assert facts.UN_MEMBERS <= facts.index()[0]['countries'].keys()
