"""Additive report schema for experimental lanes; never invent calibration."""
import math


TASKS = {
    'fake_news': 'article_pattern', 'ai_text': 'text_authorship',
    'image_ai': 'image_generation', 'image_manipulation': 'image_editing',
    'audio': 'speech_synthesis', 'video': 'video_manipulation',
    'audio_edits': 'audio_editing', 'video_edits': 'video_editing',
}


def build_envelopes(report):
    """Preserve legacy fields while explicitly separating scores from verdicts.

    No current lane has passed independent qualification. A raw score is retained
    for research inspection, but is not promoted to calibrated probability.
    Missing coverage and OOD measurements remain null rather than inferred.
    """
    envelopes = []
    for row in report.get('signals', []):
        completed = row.get('status') == 'analyzed'
        unsupported = row.get('status') in ('unsupported_input', 'insufficient_input')
        score = row.get('probability')
        valid_score = (completed and isinstance(score, (int, float))
                       and not isinstance(score, bool) and math.isfinite(score)
                       and 0 <= score <= 1)
        coverage = {'fraction': None, 'unit': report.get('input_kind', 'unknown')}
        # Sampling locations describe inspected regions, not full-clip coverage.
        for key in ('sampled_seconds', 'windows', 'analyzed_seconds', 'start_seconds'):
            if key in row:
                coverage[key] = row[key]
        if completed and row.get('recording_seconds', 0) > 0 and row.get('windows'):
            end = seconds = 0
            for w in sorted(row['windows'], key=lambda item:item['start_seconds']):
                if w.get('probability') is None:
                    continue
                seconds += max(0, w['end_seconds'] - max(end, w['start_seconds']))
                end = max(end, w['end_seconds'])
            total = row['recording_seconds']
            coverage.update(unit='seconds', inspected=min(seconds,total), total=total, fraction=min(1,seconds/total))
        if completed and row.get('frame_coverage'):
            frames = row['frame_coverage']
            coverage.update(**frames, unit='frames', fraction=frames['inspected']/frames['total'])
        if completed and row.get('scored_words'):
            coverage.update(unit='extracted words', inspected=row['scored_words'], total=row['scored_words'], fraction=1)
        generated_video = row['id'] in ('video', 'video_generation') and row.get('scope') == 'Fully generated video'
        image_decision = row['id']=='image_ai' and row.get('version') in ('5.3','6')
        voice = row['id']=='audio' and row.get('version')=='w2v2-aasist-itw-1'
        model_decision = (image_decision or generated_video or voice) and valid_score
        envelopes.append({
            'task': 'video_generation' if generated_video else TASKS.get(row['id'], row['id']),
            'status': 'completed' if completed else row.get('status', 'unavailable'),
            'verdict': row['verdict'] if model_decision else 'inconclusive',
            'reason': 'experimental_model_decision' if model_decision else 'unsupported_distribution' if unsupported else
                      'qualification_pending' if completed else 'analysis_unavailable',
            'calibrated_probability': None, 'confidence': None,
            'decision_threshold': row.get('decision_threshold') if model_decision else None,
            'operating_point': row.get('thresholds') if model_decision else None,
            'coverage': coverage,
            'signals': [{'model': row['id'], 'revision': row.get('revision'),
                         'score': float(score), 'score_type': 'uncalibrated_model_output'}]
                       if valid_score else [],
            'provenance': report.get('provenance'),
            'ood': {'score': None, 'supported': False if unsupported else None},
            'qualification': 'experimental',
            'limitations': list(filter(None, [row.get('explanation'),
                'No independently qualified operating point is available for this lane.'])),
        })
    evidence = report.get('evidence') or {}
    claims = evidence.get('claims', [])
    if claims:
        total = evidence.get('candidate_count')
        envelopes.append(dict(task='claim_verification', status=evidence.get('retrieval_status','unknown'),
            verdict=report.get('verdict','Insufficient evidence'), reason=report.get('summary'),
            calibrated_probability=None, confidence=None, decision_threshold=None, operating_point=None,
            coverage=dict(unit='candidate sentences', inspected=len(claims), total=total,
                          fraction=len(claims)/total if total else None),
            signals=[], provenance=None, ood=dict(score=None, supported=None), qualification='experimental',
            limitations=[evidence.get('note','Only reviewed claims are covered.')],
            claims=[dict(index=i, verdict=c['verdict'], retrieval=c.get('retrieval_status'),
                         citations=[j for j,item in enumerate(evidence.get('items',[]))
                                    if item.get('claim_index') == i and (item.get('verified_rating') or item.get('quote_verified'))])
                    for i,c in enumerate(claims)]))
    return envelopes
