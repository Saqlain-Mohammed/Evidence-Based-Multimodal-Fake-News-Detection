"""Multimodal claims, retrieval safeguards and the AI-only boundary."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import claim_evidence as ce
import news_analysis as news
import transcription
import workbench as w
from report_assistant import context_for

CLAIM = 'The council approved bridge repairs.'
OTHER = 'The council rejected bridge repairs.'
VIDEO = (Path(__file__).parent / 'samples/video.avi').read_bytes()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(ce, 'encode_texts', lambda _: None)
    monkeypatch.setattr(ce, 'stance_scores', lambda pairs: np.array([[.01, .01, .98]]))
    monkeypatch.setattr(w, 'media_reference', lambda *_: None)
    monkeypatch.setattr(w, 'video_generation_enabled', lambda: False)
    monkeypatch.setattr(w, 'video_signal', lambda _: w.signal('video', .99, 'Example'))
    monkeypatch.setattr(w, 'edit_signal', lambda *_: w.signal('video_edits', .01, 'Example'))


def test_interleaves_and_merges_matching_channels():
    article = '\n'.join(f'Article sentence {n}.' for n in range(12))
    text, origins, limited = news.prepare([('Submitted text', CLAIM), ('Linked article', article),
                                          ('Speech', OTHER), ('Screen at 0s', CLAIM)])
    assert limited and len(ce.claims(text)) == 6
    assert ce.claims(text)[:3] == [CLAIM, 'Article sentence 0.', OTHER]
    assert origins[CLAIM.casefold()] == ['Submitted text', 'Screen at 0s']
    assert ce.claims(' ' * 23980 + CLAIM) == []


@pytest.mark.parametrize('spoken', ['', 'The bridge was built in June.'])
def test_combined_news_video(monkeypatch, spoken):
    url = 'https://example.org/news'
    monkeypatch.setattr(w, 'remote_submission', lambda _: ('The council held a vote.', url, None, ''))
    monkeypatch.setattr(transcription, 'transcript_video', lambda _: dict(text=spoken))
    monkeypatch.setattr(news, 'screen_text', lambda *a, **kw: dict(samples=[dict(seconds=2, text=OTHER)]))
    monkeypatch.setattr(w, 'evidence', lambda text: ce.lookup(text, [], None))
    report = w.execute('news', CLAIM, url, VIDEO, 'clip.avi', '', True, False)
    evidence = report['evidence']
    assert report['verdict'] == 'Insufficient evidence'
    assert evidence['transcript_used'] == bool(spoken)
    assert evidence['coverage_limited']
    rows = evidence['claims']
    assert rows[0]['channel_comparisons'][-1]['assessment'] == 'contradiction'
    assert rows[-1]['origins'] == ['Screen at 2s']
    assert [r['claim'] for r in rows] == [CLAIM, 'The council held a vote.', *([spoken] if spoken else []), OTHER]
    assert evidence['cited_count'] == 0


def test_silent_video_without_claim(monkeypatch):
    monkeypatch.setattr(transcription, 'transcript_video', lambda _: dict(text=''))
    monkeypatch.setattr(news, 'screen_text', lambda *a, **kw: dict(samples=[]))
    monkeypatch.setattr(w, 'evidence', lambda _: pytest.fail('No search without claims'))
    report = w.execute('news', '', '', VIDEO, 'clip.avi', '', True, False)
    assert report['verdict'] == 'Insufficient evidence'
    assert 'caption' in report['summary']


@pytest.mark.parametrize('rating,expected', [('True', 'Genuine'), ('False', 'Fake')])
def test_matched_review_and_citation_indexes(monkeypatch, rating, expected):
    row = dict(title=CLAIM, source='FactCheck.org', url='https://www.factcheck.org/review', kind='Review')
    monkeypatch.setattr(ce, 'article', lambda source, _: dict(source, link_status='retrieved',
                        passages=[OTHER], reviews=[(CLAIM, rating)]))
    monkeypatch.setattr(w, 'evidence', lambda text: ce.lookup(text, [('facts', lambda _: [row])], None))
    monkeypatch.setattr(transcription, 'transcript_video', lambda _: dict(text=''))
    monkeypatch.setattr(news, 'screen_text', lambda *a, **kw: dict(samples=[]))
    monkeypatch.setattr(w, 'media_reference', lambda *_: dict(title='Video', match_method='sha256',
                        url='https://example.org/clip', passage='Exact file'))
    report = w.execute('news', CLAIM, '', VIDEO, 'clip.avi', '', True, False)
    assert report['verdict'] == expected
    ev = report['evidence']
    cite = ev['claims'][0]['citations'][0]
    assert ev['items'][cite['index']]['url'] == row['url']
    assert any('factcheck.org/review' in fact for fact in context_for(report))


def test_no_self_or_future_corroboration():
    ev = dict(claims=[dict(claim=CLAIM, verdict='Fake')], items=[
        dict(claim_index=0, verified_rating='Fake', url='https://www.example.org/story?tracking=1'),
        dict(claim_index=0, verified_rating='Fake', publication_status='future', url='https://example.org/later')])
    news.brief(ev, {}, 'https://example.org/story', OTHER)
    row = ev['claims'][0]
    assert row['verdict'] == 'Insufficient evidence' and not row['citations']
    assert row['reference']['assessment'] == 'contradiction'


def test_conflict_between_retrieved_passages():
    ev = dict(claims=[dict(claim=CLAIM, verdict='Insufficient evidence')], items=[
        dict(claim_index=0, quote_verified=True, comparison=dict(assessment=relation))
        for relation in ('entailment', 'contradiction')])
    news.brief(ev, {}, '', '')
    row = ev['claims'][0]
    assert 'disagree' in row['answer']
    assert [c['relation'] for c in row['citations']] == ['Supports', 'Contradicts']
    assert row['verdict'] == 'Insufficient evidence'


def test_ai_does_not_search(monkeypatch):
    monkeypatch.setattr(w, 'evidence', lambda _: pytest.fail('No external lookup for AI checks'))
    monkeypatch.setattr(w, 'media_reference', lambda *_: pytest.fail('No publisher lookup for AI'))
    report = w.execute('video', '', '', VIDEO, 'clip.avi', '', True, False, video_check='edits')
    assert not report['evidence']['items'] and 'media_reference' not in report
    assert 'news_inputs' not in report



def test_only_typed_claim_gets_rating_when_attached_media_adds_claims(monkeypatch):
    monkeypatch.setattr(transcription, 'transcript_video', lambda _: dict(text=OTHER))
    monkeypatch.setattr(news, 'screen_text', lambda *a, **kw: dict(samples=[]))
    monkeypatch.setattr(w, 'evidence', lambda _: dict(status='retrieved', claims=[
        dict(claim=CLAIM, verdict='Fake'), dict(claim=OTHER, verdict='Insufficient evidence')],
        items=[dict(claim_index=0, url='https://example.org/story', verified_rating='Fake')]))
    report = w.execute('news', CLAIM, '', VIDEO, 'clip.avi', '', True, False)
    assert report['verdict'] == 'Submitted claim · Fake'
    assert report['evidence']['claims'][1]['verdict'] == 'Insufficient evidence'


def test_optional_media_model_failure_preserves_claims(monkeypatch):
    import video_generation
    monkeypatch.setattr(w, 'video_generation_enabled', lambda: True)
    monkeypatch.setattr(w, 'disabled', lambda _: False)
    monkeypatch.setattr(video_generation, 'classify', lambda _: 1/0)
    monkeypatch.setattr(transcription, 'transcript_video', lambda _: dict(text=''))
    monkeypatch.setattr(news, 'screen_text', lambda *a, **kw: dict(samples=[]))
    monkeypatch.setattr(w, 'evidence', lambda _: pytest.fail('Offline mode must not search online'))
    report = w.execute('news', CLAIM, '', VIDEO, 'clip.avi', '', False, False)
    assert report['evidence']['claims'][0]['claim'] == CLAIM
    assert any(s['id']=='video_generation' and s['status']=='unavailable' for s in report['signals'])


def test_unreadable_article_does_not_erase_typed_claim(monkeypatch):
    def unavailable(_):
        raise w.PublicHTTPError(404)
    monkeypatch.setattr(w, 'remote_submission', unavailable)
    report = w.execute('news', CLAIM, 'https://example.org/missing', None, '', '', False, False)
    assert report['news_inputs']['link_error']
    assert report['evidence']['claims'][0]['claim'] == CLAIM
    assert report['evidence']['coverage_limited']


def test_repeated_claim_merges_across_extraction_formats():
    body, origins, limited = news.prepare([('Speech', 'france is in europe'),
                                          ('Screen at 0s', 'France is in Europe.'),
                                          ('Screen at 2s', 'France is NOT in Europe.')])
    assert not limited and len(ce.claims(body)) == 2
    assert origins['france is in europe'] == ['Speech', 'Screen at 0s']


@pytest.mark.parametrize('spoken, caption, expected', [
    ('France is in Europe', '', 'Spoken claim · Genuine'),
    ('', 'Canada is in Asia.', 'On-screen claim · Fake'),
    ('france is in europe', 'France is in Europe.', 'Extracted claim · Genuine'),
    ('France is in Asia', 'France is in Europe.', 'Insufficient evidence'),
    ('France is in Europe', 'Germany is in Europe.', 'Insufficient evidence'),
])
def test_video_claim_scope(monkeypatch, spoken, caption, expected):
    monkeypatch.setattr(transcription, 'transcript_video', lambda _: dict(text=spoken))
    samples = [dict(seconds=0, text=caption)] if caption else []
    monkeypatch.setattr(news, 'screen_text', lambda *a, **kw: dict(samples=samples))
    result = w.execute('news', '', '', VIDEO, 'clip.avi', '', False, False)
    assert result['verdict'] == expected
    assert result['evidence']['coverage_limited'] and result['evidence']['cited_count']


def test_optional_image_failure_does_not_erase_claim(monkeypatch):
    import image_v6
    import vision_context
    def fail(_):
        raise image_v6.UnsupportedImage('Small still')
    monkeypatch.setattr(w, 'v6_primary', lambda: True)
    monkeypatch.setattr(image_v6, 'classify', fail)
    monkeypatch.setattr(vision_context, 'describe_image', lambda _: {})
    monkeypatch.setattr(news, 'screen_text', lambda _: dict(samples=[]))
    monkeypatch.setattr(w, 'image_signal', lambda task, raw: w.unavailable(task))
    monkeypatch.setattr(w, 'paired_news_signal', lambda *args: w.unavailable('paired_news'))
    raw = (Path(__file__).parent / 'samples/image.png').read_bytes()
    result = w.execute('news', 'India is in Asia.', '', raw, 'test.png', '', False, False)
    assert result['verdict'] == 'Genuine'
    assert any(s['id'] == 'image_ai' and s['status'] == 'unavailable' for s in result['signals'])
    with pytest.raises(image_v6.UnsupportedImage):
        w.execute('image', '', '', raw, 'test.png', '', False, False)


def test_news_speech_refinement_is_optional_and_bounded(monkeypatch, tmp_path):
    import news_speech
    monkeypatch.setattr(news_speech, 'MODEL', tmp_path)
    monkeypatch.setenv('CLAIMVEN_NEWS_WHISPER', '1')
    (tmp_path/'verified.txt').touch()
    primary = dict(text='the capital of france is pairs', seconds=9)
    monkeypatch.setattr(news_speech, 'decode', lambda _: 'The capital of France is Paris.')
    fixed = news_speech.refine(None, primary)
    assert fixed['text'] == fixed['segments_text'] == 'The capital of France is Paris.'
    assert news_speech.refine(None, dict(primary, seconds=40))['text'] == primary['text']
    assert not news_speech.refine(None, dict(text='', seconds=3))['text']
    monkeypatch.setattr(news_speech, 'decode', lambda _: 'Please subscribe to my channel')
    assert news_speech.refine(None, primary) is primary
    def fail(_):
        raise RuntimeError()
    monkeypatch.setattr(news_speech, 'decode', fail)
    assert news_speech.refine(None, primary) is primary


def test_publisher_claim_is_not_a_rebuttal(monkeypatch):
    url = 'https://fullfact.org/test'
    source = dict(url=url, title=CLAIM, kind='Publisher URL lead')
    html = b'''<article><p class="claim-review__claim-text">The council approved bridge repairs.</p>
    <script type="application/ld+json">{"@type":["ClaimReview"],
    "claimReviewed":"The council approved bridge repairs.",
    "reviewRating":{"alternateName":"The meeting was postponed until the next week."}}</script></article>'''
    monkeypatch.setattr(ce, 'crawl', lambda *_: (html, url, 'text/html'))
    assert not ce.article(source, None)['passages']
    result = ce.lookup(CLAIM, [('Archive', lambda _: [source])], None)
    news.brief(result, {}, '', '')
    claim = result['claims'][0]
    assert claim['verdict'] == 'Insufficient evidence'
    assert 'postponed' in claim['answer']
    assert claim['citations'][0]['relation'] == 'Publisher explanation'
    assert not ce.review_explanation(OTHER, source, ce.article(source, None))
