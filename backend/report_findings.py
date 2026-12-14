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
    image_decision = task=='image_ai' and primary.get('version') in ('5.3','6')
    generated_video = task == 'video' and primary.get('scope') == 'Fully generated video'
    voice = task == 'audio' and primary.get('version') == 'w2v2-aasist-itw-1'
    score = primary.get('probability')
    target = {'fake_news':'Fake-news article pattern', 'ai_text':'AI-written text',
              'image_ai':'AI-generated image', 'audio':'Synthetic speech', 'video':'Deepfake video'}.get(task)
    label = 'Inconclusive'
    if generated_video:
        target = 'Fully generated video'
    reason = 'The submitted content and available evidence do not establish a definitive classification.'
    if news:
        label = 'Insufficient evidence'
        reason = 'No agreeing published rating establishes this claim.'
    elif kind == 'text':
        reason = primary.get('explanation') or reason
    elif not news:
        reference = report.get('media_reference')
        if voice or ((generated_video or primary.get('version') == '6') and primary.get('status') == 'analyzed'):
            label, reason = primary['verdict'], primary['explanation']
        elif reference:
            label = 'Published AI-generated sample'
            reason = reference['passage']
        elif primary.get('status') != 'analyzed':
            reason = primary.get('explanation') or reason
        elif image_decision:
            label,reason=primary['verdict'],primary['explanation']
        else:
            reason = {'image':'The visual score measures patterns learned from small CIFAKE images. A score alone cannot establish how this image was made.',
                      'audio':'The voice score compares a sampled window with speech from the ASVspoof benchmark. The origin of this recording remains unverified.',
                      'video':'The video model checks sampled frames for face-manipulation signals. Its limited validation leaves the origin of this clip uncertain.'}[kind]
    if news:
        evidence = report['evidence']
        claims = evidence.get('claims', [])
        if not claims and kind in ('image','audio','video'):
            reason = 'No checkable claim was extracted. Add a caption, article link or transcript describing what happened, where and when.'
        if claims:
            verdicts = {c['verdict'] for c in claims}
            focus = claims[0]
            if (evidence.get('single_submitted_claim') and 'Submitted text' in focus.get('origins', [])
                    and focus.get('citations') and focus['verdict'] in ('Genuine', 'Fake')
                    and (evidence.get('coverage_limited') or len(claims) > 1)):
                label = 'Submitted claim · ' + focus['verdict']
                reason = (focus.get('reference_fact', '') + ' This verdict applies only to the typed claim.').strip()
            elif (len(claims) == 1 and evidence.get('coverage_limited') and
                  focus.get('citations') and focus['verdict'] in ('Genuine', 'Fake') and
                  focus.get('origins') and all(o in ('Speech', 'Image text') or o.startswith('Screen at ')
                                               for o in focus['origins'])):
                speech = 'Speech' in focus['origins']
                screen = any(o != 'Speech' for o in focus['origins'])
                scope = 'Extracted' if speech and screen else 'Spoken' if speech else 'On-screen'
                label = scope + ' claim · ' + focus['verdict']
                reason = (focus.get('reference_fact', '') +
                          ' Check the extracted wording. This verdict covers only that statement.').strip()
            elif 'Conflicting evidence' in verdicts:
                label, reason = 'Conflicting evidence', 'Published reviews disagree about the same claim.'
            elif len(verdicts) == 1 and not evidence.get('coverage_limited'):
                label = verdicts.pop()
                reason = {'Genuine':'A published review supports each examined claim.',
                          'Fake':'A published review contradicts each examined claim.',
                          'Unverifiable':'The submitted wording asks a question or expresses an opinion or prediction.',
                          'Insufficient evidence':reason}.get(label, 'A matching publisher review assigns this qualified rating.')
            else:
                label = 'Insufficient evidence'
                reason = 'The claim-level findings do not establish a single verdict for the whole submission.'
            if label in ('Genuine', 'Fake') and any(c.get('reference_fact') for c in claims):
                reason = (focus['reference_fact'] if len(claims) == 1 else
                          'See the referenced facts and comparisons for each statement below.')
            if label == 'Insufficient evidence' and any(c.get('archived_ratings') for c in claims):
                reason = 'An archived review matches the wording. Its relevance to the current submission is unconfirmed.'
            elif label == 'Insufficient evidence' and evidence.get('retrieval_status') == 'offline':
                reason = 'Live search is off. Enable it to verify the claims against publisher pages.'
            elif label == 'Insufficient evidence' and any(c.get('verification_note') for c in claims):
                reason = 'Use a specific date or date range for claims with relative dates, then run the lookup again.'
            elif label == 'Insufficient evidence' and any(c.get('publisher_notes') for c in claims):
                reason = 'A publisher provided context without a clear true or false rating. See the review below.'
            elif label == 'Insufficient evidence' and evidence.get('cited_count'):
                reason = 'See the passages below. Their wording alone cannot establish a factual verdict.'
            elif label == 'Insufficient evidence' and any(c.get('retrieval_status') == 'retrieval_failed' for c in claims):
                reason = 'Evidence retrieval failed for one or more claims. Retry the search when the providers are available.'
    comparisons = [row['comparison'] for row in report['evidence']['items'] if row.get('comparison')
                   and not row.get('submitted_source') and row.get('publication_status') != 'future']
    if report.get('reference_comparison'):
        comparisons.append(report['reference_comparison'])
    overlap = (report.get('plagiarism') or {}).get('overlap_pct')
    originality = round(100-overlap, 1) if overlap is not None else None
    indicators = []
    audio_claim = (report.get('provenance') or {}).get('audio_generation')
    if task == 'audio' and audio_claim:
        named = ' naming ElevenLabs' if audio_claim.get('generator') == 'ElevenLabs' else ''
        trust = 'The signer is trusted.' if audio_claim['signer_trusted'] else 'The signer’s identity is unverified.'
        notice = f'A signed Content Credential{named} declares AI generation. {trust}'
        indicators.append(notice)
        if voice:
            label = 'AI generation declared'
            reason = notice
            if score is not None and score < primary['decision_threshold']:
                reason += ' The voice model missed this signal.'
    if generated_video:
        for t, value in zip(primary['sampled_seconds'], primary['frame_scores']):
            if value >= primary['decision_threshold']:
                indicators.append(f'Frame at {t:.2f} s reached the generation threshold.')
    image=signals.get('image_ai',{})
    disclosure = (report.get('image_metadata') or {}).get('ai_disclosure')
    if disclosure:
        source = ' naming OnePlus' if disclosure.get('producer') == 'OnePlus' else ''
        notice = (f'File metadata{source} declares AI-generated or synthesized content. '
                  'This editable label is unverified and does not specify how much was generated.')
        indicators.append(notice)
        if task == 'image_ai' and not report.get('media_reference'):
            reason = f'{notice} Visual model: {label}. {reason}'
    if text:
        words = re.findall(r"\b\w+\b", text.casefold())
        phrases = Counter(tuple(words[i:i+5]) for i in range(len(words)-4))
        for phrase, count in phrases.most_common(2):
            if count > 1:
                indicators.append(f'Repeated {count} times: “{" ".join(phrase)}”')
    for row in signals.values():
        if row.get('reencoding_check',{}).get('crossed_model_midpoint'):
            indicators.append('The image score moved across the model midpoint after JPEG re-encoding.')
        if row.get('window_score_range') and row['window_score_range'][0] < .5 <= row['window_score_range'][1]:
            indicators.append('Sampled speech windows fall on different sides of the model midpoint.')
        if row.get('candidate_intervals'):
            indicators.append(f"{len(row['candidate_intervals'])} candidate audio edit intervals")
        if row.get('candidate_seconds'):
            indicators.append(f"{len(row['candidate_seconds'])} candidate frame-deletion boundaries")
        if row.get('heatmap'):
            indicators.append('Visual features influencing the generation model are highlighted in Image inspection.')
    return {'classification':label, 'reason':reason, 'target':target, 'model_probability':score,
            'class_comparison': not (voice or image_decision) and task in ('ai_text','image_ai','audio') and score is not None,
            'originality_pct':originality, 'indicators':indicators, 'comparisons':comparisons}
