"""Offline regression checks. No provider credentials or remote calls required."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
import claim_evidence as ce
import review_match as rm
import news_search as search
import workbench as wb
import news_analysis as news


def test_feeds_only_return_safe_leads(monkeypatch):
    xml = b"""<rss><channel>
    <item><title>Report</title><link>http://www.bing.com/news/apiclick.aspx?url=https%3A%2F%2Fpublisher.test%2Fstory</link></item>
    <item><link>https://publisher.test/duplicate</link></item>
    <item><link>https://user:pass@private.test/</link></item>
    <item><link>file:///private</link></item></channel></rss>"""
    monkeypatch.setattr(search, 'crawl', lambda url, fetch: (xml, url, 'text/xml'))
    hit, = search.bing_news('one', None)
    assert hit['url'] == 'https://publisher.test/story' and 'passage' not in hit
    data = [dict(title='A &amp; B', url='https://factly.in/check/', subtype='post'),
            dict(title='Ad', url='https://factly.in.bad/', subtype='post')]
    monkeypatch.setattr(search, 'crawl', lambda url, fetch: (json.dumps(data), url, 'application/json'))
    row, = search.factly('Claim about public infrastructure', None)
    assert row['title'] == 'A & B' and 'verified_rating' not in row


@pytest.fixture
def strong(monkeypatch):
    monkeypatch.setattr(rm, 'encode_texts', lambda _: np.eye(1).repeat(2, axis=0))
    monkeypatch.setattr(rm, 'stance_scores', lambda _: np.array([[.98,.01,.01]]*2))


@pytest.mark.parametrize('changed', [
    'Ravi did not pay Sam 3 million dollars in 2024.',
    'Sam paid Ravi 3 million dollars in 2024.',
    'Ravi paid John 3 million dollars in 2024.',
    'Ravi paid Sam 4 million dollars in 2024.',
    'Ravi paid Sam 3 million dollars in 2025.',
    'Ravi paid Sam 3 million rupees in 2024.',
    'Ravi may pay Sam 3 million dollars in 2024.',
    'Ravi paid Sam over 3 million dollars in 2024.',
])
def test_changed_meaning_blocks_even_strong_model(strong, changed):
    assert not rm.equivalent('Ravi paid Sam 3 million dollars in 2024.', changed)


def test_one_way_nli_and_missing_models_abstain(strong, monkeypatch):
    a, b = 'The city approved the plan.', 'The city accepted the plan.'
    assert rm.equivalent(a,b)
    monkeypatch.setattr(rm, 'stance_scores', lambda _: np.array([[.99,0,.01],[.02,.98,0]]))
    assert not rm.equivalent(a,b)
    monkeypatch.setattr(rm, 'encode_texts', lambda _: None)
    assert not rm.equivalent(a,b)


def test_api_paraphrase_needs_publisher_and_preserves_quote(strong, monkeypatch):
    original = 'The council approved the bridge repairs.'
    claim = 'The council authorized the bridge repairs.'
    url = 'https://factly.in/test'
    class Response:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return dict(claims=[dict(text=original, claimReview=[dict(url=url, textualRating='False')])],
                        web=dict(results=[dict(url=url, title='Council news')]))
    def provider(endpoint, **kwargs):
        assert kwargs['allow_redirects'] is False and 'private-test' not in str(kwargs['params'])
        assert 'private-test' in kwargs['headers'].values()
        return Response()
    for name in ('BRAVE_SEARCH_API_KEY', 'FACT_CHECK_TOOLS_KEY'):
        monkeypatch.setenv(name, 'private-test')
    monkeypatch.setattr(ce.requests, 'get', provider)
    monkeypatch.setattr(ce, 'encode_texts', lambda _: None)
    def run():
        return ce.lookup(claim, [('ClaimReview', wb.fact_check_ratings), ('Brave Search', ce.brave_search)], None)
    monkeypatch.setattr(ce, 'article', lambda *args: None)
    failed = run()
    assert failed['claims'][0]['verdict'] == 'Insufficient evidence'
    assert 'indexed_rating' not in failed['items'][0]
    def page(target, pairs=()):
        return dict(url=target, published='', link_status='retrieved', passages=[], reviews=pairs)
    monkeypatch.setattr(ce, 'article', lambda *args: page('https://unrelated.test/article'))
    assert run()['claims'][0]['verdict'] == 'Insufficient evidence'
    monkeypatch.setattr(ce, 'article', lambda *args: page(url))
    ev = run()
    assert ev['claims'][0]['verdict'] == 'Fake'
    assert ev['items'][0]['reviewed_claim'] == original
    assert ev['items'][0]['review_match'] == 'bidirectional entailment'
    assert 'private-test' not in str(ev)
    monkeypatch.setattr(ce, 'article', lambda *args: page(url, [(original,'True')]))
    assert run()['claims'][0]['verdict'] == 'Insufficient evidence'


def test_rerank_cannot_add_an_unrelated_passage(monkeypatch):
    text = 'The city council approved the bridge repairs.'
    lines = ['The city council discussed bridge repairs.',
             'The council approved the bridge repairs in session.', 'Unrelated report.']
    monkeypatch.setattr(ce, 'rerank', lambda q, candidates: np.array([float('session' in c) for c in candidates]))
    assert ce.ranked_passages(text, lines) == [lines[1]]
    monkeypatch.setattr(ce, 'rerank', lambda *args: None)
    assert ce.ranked_passages(text, lines) == lines[:2]


def test_unrelated_number_or_person_cannot_be_a_contradiction(monkeypatch):
    assert not ce.relevant_passages('The city reported 943 injuries.', ['The city reported 5 injuries.'])
    assert not ce.relevant_passages('The city of Ottawa paid John.',
                                    ['The city of Ottawa paid Sara.'])
    monkeypatch.setattr(ce, 'rerank', lambda *args: np.array([-6.]))
    assert not ce.ranked_passages('The council approved the repairs.',
                                  ['The council approved funding for repairs.'])


def test_archive_keeps_dates_without_turning_old_review_into_a_verdict(tmp_path, monkeypatch):
    import sqlite3
    import claim_archive as archive
    from training.build_claim_archive import entry
    body = 'The council approved the bridge repairs.'
    url = 'https://www.snopes.com/fact-check/sample/'
    row = dict(url=url, claimReviewed=body, datePublished='2022-04-15',
               reviewRating=dict(alternateName='False'))
    row['@type'] = 'ClaimReview'
    assert entry(dict(row, url='https://snopes.com.example.org/check/')) is None
    path = tmp_path/'test.sqlite3'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE source(normal,claim,url,rating,published)')
        db.execute('INSERT INTO source VALUES(?,?,?,?,?)', entry(row))
    result, = archive.search(body, path, exact_only=True)
    assert archive.search(body.replace('approved', 'rejected'), path, exact_only=True) == []
    assert result['archived_review'] == dict(label='False', date='2022-04-15')
    monkeypatch.setattr(ce, 'article', lambda *args: None)
    monkeypatch.setattr(ce, 'encode_texts', lambda *args: None)
    ev = ce.lookup(body, [('Review archive',lambda query:[result])],None)
    news.brief(ev, {}, '', '')
    assert ev['cited_count'] == 1 and ev['claims'][0]['verdict'] == 'Insufficient evidence'
    assert '2022-04-15' in ev['claims'][0]['answer']
    news.brief(ev, {}, url, '')
    assert ev['cited_count'] == 0


def test_ellipsis_does_not_detach_quantities_from_the_claim():
    body = '943 residents ... were invited to the event.'
    assert ce.sentences(body) == [body]
    assert not ce.relevant_passages(body, ['Residents were invited to the event.'])
    assert ce.sentences('The mayor spoke. The council met.') == ['The mayor spoke.', 'The council met.']


def test_bad_provider_schema_preserves_other_results(monkeypatch):
    monkeypatch.setenv('FACT_CHECK_TOOLS_KEY','test')
    monkeypatch.setenv('BRAVE_SEARCH_API_KEY','test')
    class Invalid:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return []
    monkeypatch.setattr(ce.requests,'get',lambda *args,**kwargs: Invalid())
    data = ce.lookup('The council approved the repairs.',
                     [('ClaimReview',wb.fact_check_ratings), ('Brave Search',ce.brave_search),
                      ('Available',lambda _:[])],None)
    assert data['retrieval_status']=='partial'
    assert data['items']==[]
