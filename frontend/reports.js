import { findingsBoard } from './findings.js';
import { $, esc, icon, safeLink, toast } from './dom.js';

const percent = value => Number.isFinite(value) ? new Intl.NumberFormat(undefined,{style:'percent',maximumFractionDigits:1}).format(value) : '—';
const second = value => Number(value).toFixed(2) + ' s';
const section = (title, content, extra = '') => '<section class="report-section ' + extra + '"><h3>' + title + '</h3>' + content + '</section>';
const button = (label, action, symbol) => '<button type="button" class="button secondary" data-report-action="' + action + '">' + icon(symbol) + esc(label) + '</button>';

function meter(signal) {
  const p = signal.probability;
  return '<article class="metric"><div class="metric-head"><strong>' + esc(signal.name) + '</strong><span>' +
    percent(p) + '</span></div>' + (Number.isFinite(p) ? '<meter min="0" max="1" optimum="1" value="' +
    p + '" aria-label="' + esc(signal.name) + ' probability"></meter>' : '') + '<p><strong>' +
    esc(signal.verdict) + '.</strong> ' + esc(signal.explanation) + '</p>' +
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

function imageDetails(report, preview) {
  const overlays = report.signals.flatMap(signal => [
    ['Model attention',signal.heatmap,signal.heatmap_label],
    ['Candidate manipulation regions',signal.mask_overlay,signal.mask_note],
  ]).filter(([,image]) => /^data:image\/(?:png|jpeg);base64,[A-Za-z0-9+/=]+$/.test(image || ''));
  const original = previewMarkup('image', preview);
  if (!original && !overlays.length) return '';
  const context = report.vision ? '<p><strong>' + esc(report.vision.subject ? 'Possible subject · ' + report.vision.subject : 'Subject uncertain') +
    '</strong> ' + esc(report.vision.note) + '</p>' : '';
  return section('Image inspection', context + (original ? '<figure>' + original + '<figcaption>Original submission</figcaption></figure>' : '') +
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
    (audio?.windows?.length ? '<h4>Sampled speech windows</h4><ul>' + audio.windows.map(w =>
      '<li>' + second(w.start_seconds) + ' – ' + second(w.end_seconds) + ' · ' +
      (Number.isFinite(w.probability) ? percent(w.probability) + ' model score' : 'Unscored') + '</li>').join('') + '</ul>' : '') +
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
  const cards = rows.map(item => {
    const url = safeLink(item.url);
    const asset = item.match_method === 'sha256' ? safeLink(item.asset_url) : '';
    const assetLink = asset ? '<p><a href="' + asset +
      '" target="_blank" rel="noopener noreferrer">Open the matching media file</a></p>' : '';
    return '<article class="evidence-card">' + (url ? '<a href="' + url +
      '" target="_blank" rel="noopener noreferrer">' + esc(item.title) + '</a>' : '<strong>' + esc(item.title) + '</strong>') +
      (item.verified_rating ? '<strong>Published rating · ' + esc(item.verified_rating) + '</strong>' : '') + '<p>' + esc(item.source) + (item.published ? ' · ' + esc(item.published) : '') + '</p><p>' + esc(item.passage) + '</p>' + assetLink +
      (item.comparison ? '<details><summary>' + esc(item.stance) + '</summary><blockquote>' + esc(item.comparison.claim) + '</blockquote><p>' + esc(item.comparison.passage) + '</p></details>' : '') + '</article>';
  }).join('');
  return section('Evidence & sources',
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
  for (const item of report.signals) {
    entries.push(item.name + ': ' + item.explanation + ' Model probability: ' + percent(item.probability));
  }
  for (const item of (report.evidence?.items || []).slice(0,6))
    entries.push('Evidence: ' + item.title + ' — ' + item.passage + ' ' + item.url);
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
  const includeEvidence = ['news','all'].includes(report.mode) || report.evidence?.items?.length;
  container.innerHTML = '<article class="surface report dashboard-report">'+findingsBoard(report,options.preview)+
    (report.save_warning ? '<p role="status" class="status">'+esc(report.save_warning)+'</p>' : '')+
    '<div class="report-actions"><p class="report-meta">'+esc(report.title)+'</p><div class="report-tools">'+button('Download JSON','download','download')+
    (report.saved === false ? '' : button('Copy private link','copy','link'))+'</div></div>'+
    section('Detector scores','<div class="metric-list">' + report.signals.map(meter).join('') + '</div>') +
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
      try { player.currentTime = Number(button.dataset.seek); }
      catch { toast('Wait for the browser to load the media before seeking.'); }
    };
  });
  bindChat(container,report,options.api);
}
