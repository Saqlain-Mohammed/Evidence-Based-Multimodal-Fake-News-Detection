from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"backend"))
import claim_evidence as ce
import workbench as w
from report_findings import findings


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(ce,"encode_texts",lambda inputs:None)
    monkeypatch.setattr(ce,"stance_scores",lambda pairs:None)


def test_headline_and_opinion_cannot_establish_claim():
    def provider(query):
        return [dict(title="Apollo 11 landed on the Moon.",url="https://example.org/news",source="Daily",kind="Headline")]
    result=ce.lookup("Apollo 11 landed on the Moon. In my opinion, exploration is worthwhile.",
                     [("news",provider)],lambda *a,**k:pytest.fail("Unexpected fetch"))
    assert [r["verdict"] for r in result["claims"]]==["Insufficient evidence","Unverifiable"]
    assert result["items"][0]["stance"]=="Unverified"
    assert "comparison" not in result["items"][0]


def test_origin_policy_and_redirects_are_checked():
    calls=[]
    def fetch(url, **kwargs):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return b"User-agent: *\nDisallow: /restricted",url
        kwargs["guard"](url)
        kwargs["guard"]("https://second.example/restricted")
    with pytest.raises(ValueError,match="restrictions"):
        ce.crawl("https://first.example/article",fetch)
    assert "https://second.example/robots.txt" in calls


def test_verified_rating_belongs_to_exact_claim_and_publisher(monkeypatch):
    text="The council approved bridge repairs."
    row=dict(title=text,source="FactCheck.org",url="https://www.factcheck.org/post",kind="Published fact-check excerpt")
    def page(source,fetch):
        return dict(source,link_status="retrieved",published="",passages=[text],reviews=[(text,"True")])
    monkeypatch.setattr(ce,"article",page)
    provider=lambda q:[row]
    assess=lambda claim:ce.lookup(claim,[("facts",provider)],None)["claims"][0]["verdict"]
    assert assess(text)=="Genuine"
    assert assess("The council never approved bridge repairs.")=="Insufficient evidence"
    row["url"]="https://other.example/article"
    assert assess(text)=="Insufficient evidence"


def test_coverage_prevents_whole_document_verdict():
    report=dict(mode="all",input_kind="text",signals=[w.signal("fake_news",.99,"article pattern")],
                evidence={"items":[],"claims":[{"verdict":"Fake"}],"coverage_limited":True})
    assert findings(report,"More than one claim.")["classification"]=="Insufficient evidence"


def test_provider_failure_and_missing_stance_have_explicit_states():
    def fail(query):
        raise OSError("unavailable")
    r=ce.lookup("The council approved bridge repairs.",[("news",fail)],None)
    assert r["providers"][0]["status"]=="unavailable"
    assert r["claims"][0]["retrieval_status"] == "retrieval_failed"
    c=ce.comparison("The council approved bridge repairs.",["The council voted against bridge repairs."])
    assert c["assessment"]=="Inconclusive" and c["method"]=="semantic model unavailable"


def test_empty_successful_search_differs_from_provider_outage():
    result = ce.lookup("The council approved bridge repairs.", [("news", lambda _: [])], None)
    assert result["claims"][0]["retrieval_status"] == "completed"
    assert result["claims"][0]["verdict"] == "Insufficient evidence"


def test_future_publication_cannot_supply_rating():
    claim = 'The meeting took place in London.'
    row = dict(url='https://example.org/fact', published='2999-02-05')
    assert ce.published_rating(claim,row,row,'Genuine',claim) is None
    assert ce.publication_status('Thu, 01 Jan 2015 12:00:00 GMT') == 'available'
    assert ce.publication_status('unavailable') == 'unknown'


@pytest.mark.parametrize('passage',['The council approved 50 bridge repairs.',
                                    'The council did not approve 10 bridge repairs.'])
def test_entailment_requires_compatible_numbers_and_negation(monkeypatch,passage):
    monkeypatch.setattr(ce,'stance_scores',lambda _:ce.np.array([[.99,.005,.005]]))
    result = ce.comparison('The council approved 10 bridge repairs.',[passage])
    assert result['assessment'] == 'Inconclusive'


def test_failed_publisher_fetch_is_not_successful_verification(monkeypatch):
    claim = 'The council approved bridge repairs.'
    def fail(*args):
        raise OSError('Publisher unavailable')
    monkeypatch.setattr(ce, 'article', fail)
    provider = lambda _: [dict(title=claim, url='https://example.org/story', kind='Related article')]
    result = ce.lookup(claim, [('search', provider)], None)
    assert result['providers'][0]['status'] == 'ok'
    assert result['claims'][0]['retrieval_status'] == 'retrieval_failed'
    assert result['claims'][0]['verdict'] == 'Insufficient evidence'


def test_provider_outage_is_visible_in_report_explanation():
    report = dict(mode='news', input_kind='text', signals=[], evidence=dict(items=[], claims=[
        dict(verdict='Insufficient evidence', retrieval_status='retrieval_failed')]))
    result = findings(report, 'The council approved bridge repairs.')
    assert result['classification'] == 'Insufficient evidence'
    assert 'retrieval failed' in result['reason']


def test_identical_articles_are_one_content_family():
    rows = [dict(claim_index=0, url=url, link_status='retrieved', passage_fingerprint='same',
                 comparison=dict(passage='The council approved bridge repairs.', assessment='entailment'))
            for url in ('https://first.example/story', 'https://second.example/copy')]
    summary = ce.summarize_sources(rows, 0)
    assert len(summary['exact_content_families']) == 1
    assert len(summary['exact_content_families'][0]) == 2


def test_unverifiable_quote_is_discarded(monkeypatch):
    text = "The council approved bridge repairs."
    row = dict(title=text, source="Publisher", url="https://example.org/article", kind="Related article")
    monkeypatch.setattr(ce, "article", lambda source, fetch: dict(
        source, published="", link_status="retrieved", passages=[text]))
    monkeypatch.setattr(ce, "comparison", lambda *args: dict(
        passage="Invented evidence absent from the fetched page.", assessment="entailment"))
    result = ce.lookup(text, [("news", lambda _: [row])], None)
    assert "comparison" not in result["items"][0]
    assert "quote_verified" not in result["items"][0]


def test_relative_date_cannot_reuse_exact_publisher_rating(monkeypatch):
    text = "The city approved the repairs last month."
    row = dict(title=text, source="FactCheck.org", url="https://www.factcheck.org/old",
               kind="Published fact-check excerpt")
    monkeypatch.setattr(ce,"article",lambda source,fetch:dict(
        source,link_status="retrieved",published="2021-04-01",passages=[text],reviews=[(text,"True")]))
    result = ce.lookup(text,[("facts",lambda _: [row])],None)
    claim = result["claims"][0]
    assert claim["verdict"] == "Insufficient evidence"
    assert "specific date" in claim["verification_note"]
    assert "verified_rating" not in result["items"][0]


def test_combined_submission_searches_text_and_transcript_without_whole_clip_verdict(monkeypatch):
    spoken = "The mayor announced repairs."
    caption = "The council discussed the bridge."
    data = (Path(__file__).parent/"samples/audio.wav").read_bytes()
    monkeypatch.setattr(w,"audio_signals",lambda _: (
        w.signal("audio",.5,"Scope",transcript={"text":spoken}),None))
    monkeypatch.setattr(w,"edit_signal",lambda *_: w.signal("audio_edits",.5,"Scope"))
    def evidence(text):
        assert text == caption+"\n"+spoken
        return dict(status="retrieved",items=[],claims=[{"verdict":"Genuine"},{"verdict":"Genuine"}])
    monkeypatch.setattr(w,"evidence",evidence)
    report = w.execute("news",caption,"",data,"audio.wav","",True,False)
    assert report["evidence"]["transcript_used"]
    assert report["evidence"]["coverage_limited"]
    assert report["verdict"] == "Insufficient evidence"


def test_six_claims_share_page_budget(monkeypatch):
    seen = []
    def read(row, _):
        seen.append(row['url'])
        return dict(row, passages=[], link_status='retrieved')
    monkeypatch.setattr(ce, 'article', read)
    groups = [[dict(kind='Article', url=f'https://example.org/{i}/{j}') for j in range(4)]
              for i in range(6)]
    cached = ce.fetch_ranked_pages(groups, None)
    assert len(cached) == len(seen) == 8
    assert all(group[0]['url'] in cached for group in groups)
    assert len(ce.fetch_ranked_pages([groups[0]]*6, None)) == 4


def test_review_typography_keeps_meaningful_differences():
    page = dict(url='https://fullfact.org/test', reviews=[('The mayor’s plan costs £3 million.', 'True')])
    check = lambda claim: ce.published_rating(claim, page, page, None, None)
    assert check("The mayor's plan costs £3 million") == 'Genuine'
    assert check("The mayor's plan costs £4 million") is None
    assert check("The mayor's plan does not cost £3 million") is None


def test_url_leads_never_supply_ratings(tmp_path):
    import sqlite3
    import publisher_index
    from contextlib import closing
    path = tmp_path/'test.sqlite3'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE VIRTUAL TABLE articles USING fts5(title, url UNINDEXED)')
        db.executemany('INSERT INTO articles VALUES (?, ?)', [
            ('council bridge approved', 'https://fullfact.org/bridge'),
            ('council bridge', 'https://other.example/bridge')])
    hits = publisher_index.search('council bridge', path)
    assert len(hits) == 1 and 'verified_rating' not in hits[0] and 'passage' not in hits[0]
    assert not publisher_index.search('council schools', path)


def test_unrelated_reporting_is_not_a_contradiction(monkeypatch):
    claim = 'The state of Massachusetts deleted ballot images during the 2020 election.'
    unrelated = ['The 2021 election had no reports of voter fraud.',
                 'Washington deleted all ballot images during the 2020 election.',
                 'Massachusetts deleted ballot images during the 2016 election.',
                 'Claim: ' + claim, claim]
    good = 'Massachusetts did not delete the ballot images during the 2020 election.'
    assert ce.relevant_passages(claim, unrelated + [good]) == [good]
    row = dict(title=claim, kind='Publisher URL lead', url='https://fullfact.org/example')
    monkeypatch.setattr(ce, 'article', lambda original, fetch: dict(
        original, link_status='retrieved', passages=unrelated))
    monkeypatch.setattr(ce, 'stance_scores', lambda _: pytest.fail('Unrelated passage reached NLI'))
    result = ce.lookup(claim, [('Archive', lambda _: [row])], None)
    assert not result['items'][0].get('quote_verified')
    assert result['claims'][0]['verdict'] == 'Insufficient evidence'


def test_factly_review_requires_explicit_paired_publisher_labels(monkeypatch):
    article = ('<article><div class="entry-content"><blockquote class="wp-block-quote">'
               '<p class="wp-block-paragraph"><strong>Claim:</strong> A bridge was closed.</p>'
               '<p class="wp-block-paragraph"><strong>Fact:</strong> The bridge is open. '
               'Hence, the claim made in the post is FALSE.</p></blockquote></div></article>')
    def extract(body, host='factly.in'):
        url = 'https://' + host + '/story'
        monkeypatch.setattr(ce, 'crawl', lambda *_: (body.encode(), url, 'text/html'))
        return ce.article(dict(url=url), None).get('reviews')
    assert extract(article) == [('A bridge was closed.', 'FALSE')]
    assert not extract(article, 'another.example')
    assert not extract(article.replace('FALSE', 'not FALSE'))
    assert not extract('<blockquote>' + article + '</blockquote>')
    assert not extract(article*2)
