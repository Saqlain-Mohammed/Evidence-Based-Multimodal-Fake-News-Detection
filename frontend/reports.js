import { findingsBoard } from './findings.js?v=9';
import { $, esc, icon, safeLink, toast } from './dom.js';

const percent = value => Number.isFinite(value) ? new Intl.NumberFormat(undefined,{style:'percent',maximumFractionDigits:1}).format(value) : '—';
const second = value => Number(value).toFixed(2) + ' s';
const section = (title, content, extra = '') => '<section class="report-section ' + extra + '"><h3>' + title + '</h3>' + content + '</section>';
const button = (label, action, symbol) => '<button type="button" class="button secondary" data-report-action="' + action + '">' + icon(symbol) + esc(label) + '</button>';

function meter(signal, envelope) {
  const p = signal.probability;
  const coverage = envelope?.coverage;
  const revision = envelope?.signals?.[0]?.revision;
  const scope = Number.isFinite(coverage?.fraction)
    ? '<p>Examined ' + esc(Number(coverage.inspected.toFixed(2))) + ' of ' +
      esc(Number(coverage.total.toFixed(2))) + ' ' + esc(coverage.unit) + ' · ' + percent(coverage.fraction) + '</p>' : '';
  return '<article class="metric"><div class="metric-head"><strong>' + esc(signal.name) + '</strong><span>' +
    percent(p) + '</span></div>' + (Number.isFinite(p) ? '<meter min="0" max="1" optimum="1" value="' +
    p + '" aria-label="' + esc(signal.name) + ' model score"></meter>' : '') + '<p><strong>' +
    esc(Number.isFinite(p) ? 'Experimental score' : signal.verdict) + '.</strong> ' + esc(signal.explanation) + '</p>' + scope +
    (revision ? '<small>Model revision · ' + esc(revision.slice(0,12)) + '</small>' : '') +
    (signal.influential_terms?.length ? '<details><summary>Words influencing this score</summary><p>' +
      signal.influential_terms.map(term => '<mark>' + esc(term) + '</mark>').join(' ') +
      '</p><small>Largest positive word-feature contributions in this passage.</small></details>' : '') + '</article>';
}

function snippet(text, highlighted) {
  return highlighted ? '<mark>' + esc(text) + '</mark>' : esc(text);
}
function textDetails(report) {
  const passages = report.signals.find(signal => signal.id === 'ai_text')?.passages || [];
  const overlaps = report.plagiarism;
  let result = '';
  if (passages.length) {
    result += section('Passage model signals', '<p>Passages are scored independently. A highlight indicates a higher model score for that passage.</p>' +
      passages.map(item => '<article class="evidence-card"><strong>' + percent(item.probability) +
        '</strong><p>' + snippet(item.text, item.probability >= .65) + '</p></article>').join(''));
  }
  if (overlaps) {
    result += section('Reference overlap',
      overlaps.overlap_pct === null ? '<p>Add a reference to compare matching five-word sequences.</p>' :
        '<p><strong>' + esc(overlaps.overlap_pct) + '% matched.</strong> ' + esc(overlaps.note) + '</p>' +
        overlaps.matches.map(item => '<article class="evidence-card"><strong>' + esc(item.title) +
          ' · ' + esc(item.matching_shingles) + ' matching sequences</strong><p>' + snippet(item.excerpt,true) + '</p></article>').join(''));
  }
  return result;
}

function previewMarkup(type, preview) {
  if (!preview) return '';
  if (type === 'video' || type === 'audio')
    return '<' + type + ' class="media-player" controls preload="metadata" aria-label="Submitted ' + type + '" src="' + esc(preview) + '"></' + type + '>';
  return '<img alt="Submitted image" src="' + esc(preview) + '">';
}

export function imageChecks(report) {
  const m = report.image_metadata;
  if (!m) return '';
  const provenance = report.provenance || {};
  const fields = [];
  const add = (title, text) => fields.push('<article class="evidence-card"><strong>' + esc(title) +
    '</strong><p>' + esc(text) + '</p></article>');
  add('File details', m.format + ' · ' + m.width + ' × ' + m.height + ' px · EXIF ' + m.exif +
    (m.camera_tag ? ' · Camera tag present' : '') + (m.software_tag ? ' · Software tag present' : ''));
  if (m.ai_disclosure) add('AI disclosure', 'XMP AIGC label 1' + (m.ai_disclosure.producer==='OnePlus'?' · OnePlus':'') +
    ' · Declares generated or synthesized content. This metadata is unverified.');
  const status = {no_embedded_manifest:'No embedded credentials found.',remote_manifest_unchecked:'Remote credentials were not retrieved.',
    validation_failed:'Credential validation failed.',embedded_manifest:'Embedded manifest · ' + (provenance.validation_state || 'Unknown') + '.'};
  add('Content credentials', (status[provenance.status] || 'Verification unavailable.') +
    (provenance.validation_codes?.includes('signingCredential.untrusted') ? ' Signer trust is unverified.' : '') +
    (provenance.declared_actions?.length ? ' Declared actions · ' + provenance.declared_actions.join(', ') : ''));
  const local = {exact:'Exact file match in the local index.', similar:'Possible visual match. Check the linked source.',
    no_match:'No match in the limited local index.'};
  const web = {matches:'Web matches available below.',no_match:'No matching pages returned.',unavailable:'Web search unavailable.'};
  add('Source search', (local[report.visual_lookup] || 'Local index unavailable.') +
    (report.web_lookup ? ' ' + web[report.web_lookup] : ''));
  const r = report.image_research;
  if (r) {
    const outcome = {generated:'Leans AI-generated', real:'Leans photographic', inconclusive:'Inconclusive'};
    add('Research model V' + r.version, r.status === 'experimental' ?
      (outcome[r.verdict] || 'Inconclusive') + ' · Model score ' + (Number.isFinite(r.model_score) ? r.model_score.toFixed(3) : '—') +
      '. Experimental comparison only. This score does not establish authenticity.' : 'Comparison unavailable.');
  }
  if (report.caption_check) add('Caption check', report.caption_check.requested ?
    report.caption_check.scope : 'Live lookup was off. The caption was not verified.');
  return section('Image evidence', '<div class="image-facts">' + fields.join('') +
    '</div><small>Missing metadata or credentials cannot prove that an image is fake.</small>');
}

function imageDetails(report, preview) {
  const overlays = report.signals.flatMap(signal => [
    ['Model attention',signal.heatmap,signal.heatmap_label],
    ['Candidate manipulation regions',signal.mask_overlay,signal.mask_note],
  ]).filter(([,image]) => /^data:image\/(?:png|jpeg);base64,[A-Za-z0-9+/=]+$/.test(image || ''));
  const original = previewMarkup('image', preview);
  if (!original && !overlays.length) return imageChecks(report);
  const context = report.vision?.note || report.vision?.subject ? '<p><strong>' + esc(report.vision.subject ? 'Possible subject · ' + report.vision.subject : 'Subject uncertain') +
    '</strong> ' + esc(report.vision.note) + '</p>' : '';
  return imageChecks(report) + section('Image inspection', context + (original ? '<figure>' + original + '<figcaption>Original submission</figcaption></figure>' : '') +
    overlays.map(([label, image, note]) => '<details><summary>' + label + '</summary><figure><img loading="lazy" src="' + image + '" alt="' + label +
      '"><figcaption>' + esc(note) + '</figcaption></figure></details>').join(''), 'media-result');
}

function timestampButtons(items, media) {
  if (!items.length) return '<p>No candidates above the model threshold.</p>';
  return '<div class="timeline">' + items.slice(0, 28).map(item => {
    const [start,end] = Array.isArray(item) ? item : [item];
    const label = second(start) + (Number.isFinite(end) ? '–' + second(end) : '');
    return media ? '<button type="button" data-seek="' + Number(start) + '" aria-label="Seek to ' + esc(label) + '">' + esc(label) + '</button>' :
      '<span class="timestamp">' + esc(label) + '</span>';
  }).join('') + '</div>';
}
function videoDetails(report, preview) {
  const deepfake = report.signals.find(item => item.id === 'video');
  const edits = report.signals.find(item => item.id === 'video_edits');
  if (deepfake?.frame_scores?.length) {
    const samples = deepfake.frame_scores.map((value,index) => {
      const t = deepfake.sampled_seconds[index];
      const time = preview ? '<button class="button secondary" type="button" data-seek="'+Number(t)+
        '" aria-label="Seek to '+second(t)+'">'+icon('video')+second(t)+'</button>' : '<span>'+second(t)+'</span>';
      return '<div class="video-sample">' + time + '<meter min="0" max="1" value="'+Number(value)+
        '" aria-label="Generation score at '+second(t)+'"></meter><strong>'+percent(value)+'</strong></div>';
    }).join('');
    return section('Video review', previewMarkup('video',preview) +
      '<p>'+(preview?'Select a timestamp to inspect the frame. ':'')+
      'Each bar shows the generation score for the center of one frame.</p>' + samples +
      '<p>Model · <a href="https://huggingface.co/nakas/gpttrace-video-v8" target="_blank" rel="noopener noreferrer">GPTTrace v8 by nakas</a> · CC BY-SA 4.0</p>', 'media-result');
  }
  return section('Video review', previewMarkup('video',preview) +
    (edits?.candidate_seconds ? '<p>Candidate frame deletions</p>' + timestampButtons(edits.candidate_seconds,preview) : '') +
    (deepfake?.sampled_seconds?.length ? '<details><summary>Sampled frames and scene changes</summary>' +
      timestampButtons(deepfake.sampled_seconds,preview) +
      (deepfake.visual_changes?.length ? '<p>Largest visual changes</p>' +
        timestampButtons(deepfake.visual_changes.map(v => [v.from_seconds,v.to_seconds]),preview) : '') + '</details>' : '') +
    (deepfake?.transcript?.text ? '<details><summary>English transcript</summary><p>' +
      esc(deepfake.transcript.text) + '</p></details>' : ''), 'media-result');
}

function audioDetails(report, preview) {
  const audio = report.signals.find(item => item.id === 'audio');
  const edits = report.signals.find(item => item.id === 'audio_edits');
  const wave = audio?.waveform || [];
  return section('Audio review', previewMarkup('audio',preview) +
    (wave.length ? '<div class="wave" aria-hidden="true">' + wave.map(value => '<i style="--peak:' +
      Math.max(5,Math.min(100, Number(value)*100)) + '%"></i>').join('') +
      '</div><label class="wave-inspector">Inspect waveform<input type="range" min="0" max="' + (wave.length-1) +
      '" value="0" step="1" aria-label="Inspect waveform sample"></label><output class="wave-readout"></output><p>Waveform from ' + second(audio.start_seconds || 0) + ' for ' + second(audio.analyzed_seconds) + '.</p>' : '') +
    (audio?.windows?.length ? '<h4>Speech samples</h4>' + audio.windows.map(w =>
      '<div class="video-sample">' + timestampButtons([[w.start_seconds,w.end_seconds]],preview) +
      (Number.isFinite(w.probability) ? '<meter min="0" max="1" value="'+Number(w.probability)+
      '" aria-label="Synthetic speech score at '+second(w.start_seconds)+'"></meter><strong>'+percent(w.probability)+'</strong>' :
      '<span></span><span>Unscored</span>')+'</div>').join('') : '') +
    (edits?.candidate_intervals ? '<p>Candidate speech edit intervals</p>' +
      timestampButtons(edits.candidate_intervals,preview) : '') +
    (audio?.transcript?.text ? '<details><summary>English transcript</summary><p>' + esc(audio.transcript.text) +
      '</p></details>' : ''), 'media-result');
}

function evidenceDetails(report) {
  const evidence = report.evidence || {};
  const rows = evidence.items || [];
  const source = report.source || {};
  const comparison = report.reference_comparison;
  const claims = (evidence.claims || []).map(c =>
    '<article class="evidence-card"><strong>' + esc(c.verdict) + '</strong><p>' + esc(c.claim) + '</p>' +
    '<small>' + esc(({retrieval_failed:'Lookup failed. Retry later.', partial:'Some sources were unavailable.',
      completed:'Lookup completed', not_checkable:'No factual lookup'})[c.retrieval_status] || '') +
    '</small></article>').join('');
  const cards = rows.map(item => {
    const url = safeLink(item.url);
    const asset = item.match_method === 'sha256' ? safeLink(item.asset_url) : '';
    const assetLink = asset ? '<p><a href="' + asset +
      '" target="_blank" rel="noopener noreferrer">Open the matching media file</a></p>' : '';
    return '<article class="evidence-card">' + (url ? '<a href="' + url +
      '" target="_blank" rel="noopener noreferrer">' + esc(item.title) + '</a>' : '<strong>' + esc(item.title) + '</strong>') +
      (item.verified_rating ? '<strong>Published rating · ' + esc(item.verified_rating) + '</strong>' : '') + '<p>' + esc(item.source) + (item.published ? ' · ' + esc(item.published) : '') + '</p><p>' + esc(item.passage) + '</p>' + assetLink +
      (item.quote_verified ? '<small>Quotation matched the retrieved page · ' + esc(item.retrieved_at || '') + '</small>' : '') +
      (item.comparison ? '<details><summary>' + esc(item.stance) + '</summary><blockquote>' + esc(item.comparison.claim) + '</blockquote><p>' + esc(item.comparison.passage) + '</p></details>' : '') + '</article>';
  }).join('');
  return section('Evidence & sources',
    (evidence.candidate_count ? '<p>Reviewed ' + evidence.claims.length + ' of ' + esc(evidence.candidate_count) + ' candidate sentences.</p>' : '') +
    (evidence.coverage_limited ? '<p>Only part of the submission was checked.</p>' : '') + claims +
    (source.domain ? '<p><strong>' + esc(source.domain) + '</strong> · ' + esc(source.note) + '</p>' : '') +
    (comparison ? '<article class="evidence-card"><strong>Reference comparison · ' +
      esc(comparison.assessment) + '</strong><p>' + esc(comparison.passage) + '</p></article>' : '') +
    (cards || '<p>' + (evidence.status === 'not_requested' ? 'Live evidence lookup was turned off for this analysis.' :
      'No relevant source excerpts were found.') + '</p>'));
}

function chatDetails(generative) {
  return section('Ask about this report', '<p>' + (generative ?
    'Ask the local AI assistant about signals, sources, or uncertainties.' :
    'Ask about a score, a source, or the limitations. Answers quote relevant details from this report.') +
    '</p><div class="chat-log" role="log" aria-label="Assistant messages"></div>' +
    '<form class="chat-form"><label><span class="visually-hidden">Follow-up question</span>' +
    '<input name="question" required minlength="2" maxlength="700" placeholder="What do the scores mean?"></label>' +
    '<button class="button primary" type="submit">Ask ' + icon('arrow') + '</button></form>');
}

function compactContext(report) {
  const entries = ['Summary: ' + report.summary, 'Limitations: ' + (report.limitations || []).join(' ')];
  if (report.image_metadata) {
    entries.push('Image metadata: EXIF ' + report.image_metadata.exif + '. Credentials: ' + report.provenance?.status);
    for (const item of report.evidence?.items || [])
      if (['perceptual_hash','web_detection'].includes(item.match_method))
        entries.push('Possible source, origin unverified: ' + item.url);
  }
  for (const item of report.signals) {
    entries.push(item.name + ': ' + item.explanation + ' Model score: ' + percent(item.probability));
    if (item.windows?.length && item.id==='audio') entries.push('Voice sample timestamps and scores: '+
      item.windows.map(w=>second(w.start_seconds)+'–'+second(w.end_seconds)+' '+(percent(w.probability)||'unscored')).join(', '));
    if (item.frame_scores?.length) entries.push('Video frame scores and timestamps: ' +
      item.frame_scores.map((score,i)=> second(item.sampled_seconds[i])+' = '+percent(score)).join(', '));
    if (item.frame_scores?.length && !report.media_reference)
      entries.push('Video source: No exact match in the local publisher catalog. The source remains unknown.');
  }
  for (const claim of report.evidence?.claims || [])
    entries.push('Claim assessment: ' + claim.claim + ' — ' + claim.verdict);
  for (const item of (report.evidence?.items || []).filter(i=>i.quote_verified || i.verified_rating || i.match_method==='sha256').slice(0,6))
    entries.push('Evidence: ' + item.title + ' — ' + (item.verified_rating || item.passage || '') + ' ' + item.url);
  if (report.plagiarism?.overlap_pct != null) entries.push('Reference overlap: ' + report.plagiarism.overlap_pct + '%.');
  return entries.slice(0,18).map(item => item.slice(0,600));
}
function bindChat(container, report, api) {
  const chat = container.querySelector('.chat-form');
  const log = container.querySelector('.chat-log');
  function message(text, mine = false) {
    const entry = document.createElement('p');
    entry.className = 'chat-line' + (mine ? ' mine' : '');
    entry.textContent = text;
    log.append(entry);
    log.scrollTop = log.scrollHeight;
    return entry;
  }
  chat.addEventListener('submit',async event => {
    event.preventDefault();
    const input = chat.elements.question;
    const question = input.value.trim();
    if (question.length < 2 || event.submitter.disabled) return;
    event.submitter.disabled = true;
    input.value = '';
    message(question,true);
    const answer = message('Reviewing the report…');
    try {
      const result = await api('/assistant',{method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({question, ...(report.saved === false ? {context:compactContext(report)} : {report_id:report.id})})});
      answer.textContent = result.answer;
    } catch (error) { answer.textContent = error.message; }
    finally { event.submitter.disabled = false; log.scrollTop = log.scrollHeight; }
  });
}

function download(report) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'claimven-' + report.id + '.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
}

export function renderReport(container, report, options) {
  const type = report.input_kind || (['image','video','audio'].includes(report.mode) ? report.mode : 'text');
  const visual = {image:imageDetails, video:videoDetails, audio:audioDetails, text:textDetails}[type] || textDetails;
  const includeEvidence = ['news','all'].includes(report.mode) || report.evidence?.items?.length || report.caption_check?.requested;
  container.innerHTML = '<article class="surface report dashboard-report">'+findingsBoard(report,options.preview)+
    (report.save_warning ? '<p role="status" class="status">'+esc(report.save_warning)+'</p>' : '')+
    '<div class="report-actions"><p class="report-meta">'+esc(report.title)+'</p><div class="report-tools">'+button('Download JSON','download','download')+
    (report.saved === false ? '' : button('Copy private link','copy','link'))+'</div></div>'+
    section('Detector scores','<p>Experimental scores show patterns learned from training examples. They cannot establish authenticity.</p><div class="metric-list">' +
      report.signals.map((s,i)=>meter(s, report.evidence_envelopes?.[i])).join('') + '</div>') +
    visual(report,options.preview) + (includeEvidence ? evidenceDetails(report) : '') +
    chatDetails(options.generative) + section('Interpretation','<p>' + esc(report.fusion?.note) + '</p>' +
      '<ul>' + (report.limitations || []).map(text => '<li>' + esc(text) + '</li>').join('') + '</ul>') + '</article>';
  container.querySelector('[data-report-action=download]').onclick = () => download(report);
  const expand = container.querySelector('.expand-image');
  if (expand) expand.onclick = () => {
    const viewer = document.createElement('dialog');
    viewer.className = 'report-image-viewer';
    viewer.setAttribute('aria-label','Submitted image');
    const original = container.querySelector('.inspected-image').cloneNode();
    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'button secondary';
    close.textContent = 'Close image';
    close.onclick = () => viewer.close();
    viewer.append(original,close);
    container.append(viewer);
    viewer.addEventListener('close',() => { viewer.remove(); expand.focus(); },{once:true});
    viewer.showModal();
  };
  const supporting = container.querySelector('.metric-list').closest('section');
  supporting.tabIndex = -1;
  container.querySelector('.inspect-signals').onclick = () => {
    supporting.focus({preventScroll:true});
    supporting.scrollIntoView({block:'start'});
  };
  const classButtons = container.querySelectorAll('[data-class-name]');
  for (const item of classButtons) item.onclick = () => {
    for (const other of classButtons) other.setAttribute('aria-pressed',String(item === other));
    container.querySelector('.class-readout').textContent = item.dataset.className + ' received ' +
      item.dataset.classScore + ' of the binary model probability. The two classes sum to 100%.';
  };
  const copy = container.querySelector('[data-report-action=copy]');
  if (copy) copy.onclick = async () => {
    try { await navigator.clipboard.writeText(location.origin + '/#report/' + report.id); toast('Private report link copied.'); }
    catch { toast('Clipboard unavailable. Download the JSON report to share it.'); }
  };
  const player = container.querySelector('.media-player');
  const waveControl = container.querySelector('.wave-inspector input');
  if (waveControl) {
    const audio = report.signals.find(row => row.id === 'audio');
    const bars = container.querySelectorAll('.wave i');
    function inspectWave(seek) {
      const index = Number(waveControl.value);
      const time = (audio.start_seconds || 0) + index/audio.waveform.length * audio.analyzed_seconds;
      for (let i = 0; i < bars.length; i++) bars[i].classList.toggle('selected',i === index);
      const label = second(time) + ' · ' + percent(audio.waveform[index]) + ' of peak amplitude';
      container.querySelector('.wave-readout').textContent = label;
      waveControl.setAttribute('aria-valuetext',label);
      if (seek && player && player.readyState > 0) player.currentTime = time;
    }
    waveControl.oninput = () => inspectWave(true);
    inspectWave(false);
  }
  container.querySelectorAll('[data-seek]').forEach(button => {
    button.onclick = () => {
      if (player.error) { toast('Your browser cannot play this format.'); return; }
      try {
        player.currentTime = Number(button.dataset.seek);
        if (player.tagName === 'AUDIO' && button.closest('.video-sample')) {
          player.play().catch(()=>toast('Use the audio player to start playback.'));
        } else if (button.closest('.video-sample')) {
          player.pause();
          player.scrollIntoView({block:'nearest'});
        }
      }
      catch { toast('Wait for the browser to load the media before seeking.'); }
    };
  });
  bindChat(container,report,options.api);
}
