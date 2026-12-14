from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from evidence_envelope import build_envelopes


def test_high_score_is_not_a_qualified_verdict_or_probability():
    report = {'input_kind': 'image', 'signals': [
        {'id': 'image_ai', 'status': 'analyzed', 'probability': .99}]}
    before = deepcopy(report)
    result = build_envelopes(report)[0]
    assert result['task'] == 'image_generation'
    assert result['verdict'] == 'inconclusive'
    assert result['calibrated_probability'] is None
    assert result['decision_threshold'] is None
    assert result['signals'][0]['score'] == .99
    assert result['ood']['supported'] is None
    assert result['coverage']['fraction'] is None
    assert report == before


def test_unsupported_input_suppresses_any_stale_score():
    row = build_envelopes({'signals': [
        {'id': 'ai_text', 'status': 'unsupported_input', 'probability': .99}]})[0]
    assert row['signals'] == []
    assert row['confidence'] is None
    assert row['reason'] == 'unsupported_distribution'
    assert row['ood']['supported'] is False


def test_sampling_is_not_misreported_as_full_coverage():
    row = build_envelopes({'input_kind': 'video', 'signals': [
        {'id': 'video', 'status': 'analyzed', 'probability': .4,
         'sampled_seconds': [0, 10, 20]}]})[0]
    assert row['coverage']['sampled_seconds'] == [0, 10, 20]
    assert row['coverage']['fraction'] is None


def test_missing_and_nonfinite_scores_remain_unavailable():
    for score in (None, float('nan'), float('inf'), -1, 2, True):
        row = build_envelopes({'signals': [
            {'id': 'audio', 'status': 'analyzed', 'probability': score}]})[0]
        assert row['signals'] == []
    assert build_envelopes({}) == []


def test_window_coverage_merges_overlap_and_excludes_silence():
    windows = [dict(start_seconds=a,end_seconds=b,probability=p)
               for a,b,p in [(0,6,.3),(4,10,.6),(14,20,None)]]
    signal = dict(id='audio', status='analyzed', recording_seconds=20, windows=windows)
    coverage = build_envelopes(dict(signals=[signal]))[0]['coverage']
    assert coverage['fraction'] == .5


def test_claim_citations_exclude_discovery_links():
    evidence = dict(candidate_count=2, claims=[dict(verdict='Insufficient evidence')],
                    items=[dict(claim_index=0), dict(claim_index=0,quote_verified=True)])
    row = build_envelopes(dict(evidence=evidence))[0]
    assert row['coverage']['fraction'] == .5
    assert row['claims'][0]['citations'] == [1]
