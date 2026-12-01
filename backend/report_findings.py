"""Report only measured properties with an explicit comparison target."""
from collections import Counter
import re


def findings(report, text):
    signals = {row['id']: row for row in report['signals']}
    news = report['mode'] in ('all', 'news')
    kind = report['input_kind']
    task = 'fake_news' if news else {'text':'ai_text', 'image':'image_ai',
                                      'audio':'audio', 'video':'video'}.get(kind)
    primary = signals.get(task, {})
    score = primary.get('probability')
    target = {'fake_news':'Fake-news article pattern', 'ai_text':'AI-written text',
              'image_ai':'AI-generated image', 'audio':'Synthetic speech', 'video':'Deepfake video'}.get(task)
    label = 'Inconclusive'
    reason = 'The submitted content and available evidence do not establish a definitive classification.'
    if news and (kind == 'text' or text.strip()):
        label = 'Insufficient evidence'
        reason = 'No agreeing published rating establishes this claim.'
    elif kind == 'text':
        reason = primary.get('explanation') or reason
    elif not news and primary.get('verdict') == 'Higher risk' and score >= .90:
        label = 'Likely AI-generated'
        reason = f"The {primary['name']} detector assigned a higher score to its synthetic class."
    elif not news and kind in ('image', 'audio') and primary.get('verdict') == 'Lower risk' and score <= .10:
        label = {'text':'Likely human-written', 'image':'Likely photographic', 'audio':'Likely recorded speech'}[kind]
        reason = f"The {primary['name']} detector favored the original class on this input. Provenance remains unverified."
    if kind in ('image','audio','video') and label.startswith('Likely') and any(
            row.get('verdict') == 'Experimental score' and (row.get('candidate_seconds') or row.get('candidate_intervals'))
            for row in signals.values()):
        reason += ' Separate edit candidates are listed for review.'
    reviews = [row['verified_rating'] for row in report['evidence']['items'] if row.get('verified_rating')]
    if news and reviews and len(set(reviews)) == 1:
        label = reviews[0]
        reason = 'A published fact-check rates the same quoted claim. This finding applies to that claim.'
    comparisons = [row['comparison'] for row in report['evidence']['items'] if row.get('comparison')]
    if report.get('reference_comparison'):
        comparisons.append(report['reference_comparison'])
    overlap = (report.get('plagiarism') or {}).get('overlap_pct')
    originality = round(100-overlap, 1) if overlap is not None else None
    indicators = []
    if text:
        words = re.findall(r"\b\w+\b", text.casefold())
        phrases = Counter(tuple(words[i:i+5]) for i in range(len(words)-4))
        for phrase, count in phrases.most_common(2):
            if count > 1:
                indicators.append(f'Repeated {count} times: “{" ".join(phrase)}”')
    for row in signals.values():
        if row.get('candidate_intervals'):
            indicators.append(f"{len(row['candidate_intervals'])} candidate audio edit intervals")
        if row.get('candidate_seconds'):
            indicators.append(f"{len(row['candidate_seconds'])} candidate frame-deletion boundaries")
        if row.get('heatmap'):
            indicators.append('Visual features influencing the generation model are highlighted in Image inspection.')
    return {'classification':label, 'reason':reason, 'target':target, 'model_probability':score,
            'class_comparison': task in ('ai_text','image_ai','audio') and score is not None,
            'originality_pct':originality, 'indicators':indicators, 'comparisons':comparisons}
