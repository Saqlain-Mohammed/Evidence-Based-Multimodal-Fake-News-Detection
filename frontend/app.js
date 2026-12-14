import './optics.js';
import { reportPreview } from './findings.js?v=13';
import { $, esc, icon, icons, renderStatus, safeLink, toast } from './dom.js';
import { auth, initAccount, renderAuthPage } from './account.js';
import { renderReport } from './reports.js?v=13';

import { submitFile } from './uploads.js';

const docs = '.txt,.md,.pdf,.docx';
const images = '.png,.jpg,.jpeg,.webp';
const videos = '.mp4,.webm,.avi,.mov';
const audio = '.wav,.flac,.ogg,.m4a,.mp3';
const uploadLimit = () => active === 'news' ? Math.max(auth.config.upload_limit_bytes || 4_000_000, auth.config.supabase ? 20_000_000 : 0) :
  auth.config.ai_upload_limit_bytes || 20_000_000;
const uploadLabel = () => uploadLimit() === 30 * 1024 * 1024 ? '30 MB' : (uploadLimit()/1_000_000) + ' MB';
const detectors = {
  news: { name:'News Detector', icon:'news', description:'Combine a claim, article and media in one fact check.',
    tabs:['Upload file','Dropbox'], accept:[docs,images,videos,audio].join(','), formats:'Text, image, video, or audio · Up to 30 MB' },
  text: { name:'Text Detector', icon:'text', description:'Check writing for patterns associated with AI generation.',
    tabs:['Paste text','Upload file'], accept:docs, formats:'TXT, Markdown, PDF, or DOCX · Up to 30 MB' },
  image: { name:'Image Detector', icon:'image', description:'Check an image for signs of AI generation.',
    tabs:['Upload file'], accept:images, formats:'PNG, JPG, or WEBP · Up to 30 MB' },
  video: { name:'Video Detector', icon:'video', description:'Inspect video frames and review the sampled moments.',
    tabs:['Upload file'], accept:videos, formats:'MP4, WEBM, AVI, or MOV · Up to 30 MB' },
  audio: { name:'Audio Detector', icon:'audio', description:'Check for synthetic speech, voice conversion, and edits.',
    tabs:['Upload file'], accept:audio, formats:'MP3, WAV, FLAC, OGG or M4A · Up to 30 MB' },
};
const states = new Map();
let screen = '';
let active = 'news';
let routeVersion = 0;
let initiated = false;

function stateFor(key) {
  if (!states.has(key)) states.set(key, {
    tab:detectors[key].tabs[0], text:'', url:'', inputs:{text:true,url:false,attachment:false}, live:auth.settings.live_evidence,
    files:[], dropbox:null, report:null, preview:null, results:[], request:null, error:'',
  });
  return states.get(key);
}
function resetPrivateState() {
  for (const state of states.values()) {
    state.request?.abort();
    state.results.forEach(item => { if (item.preview) URL.revokeObjectURL(item.preview); });
  }
  states.clear();
  for (const id of ['result','resource-view','recent-reports','input-fields']) $(id).replaceChildren();
}
async function api(path, init = {}) {
  const headers = new Headers(init.headers || {});
  if (auth.token) headers.set('Authorization','Bearer ' + auth.token);
  const response = await fetch('/api/v2' + path,{...init,headers,cache:'no-store'});
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = result?.detail;
    if ([408, 504].includes(response.status)) throw new Error('Analysis timed out. Your input is ready to retry.');
    if (response.status === 413 && !detail) throw new Error('The upload exceeds the request size limit. Choose a smaller file.');
    throw new Error(typeof detail === 'string' ? detail : 'The server could not complete the request. Check the input and try again.');
  }
  return result;
}
const empty = (title, message, symbol = 'scan') => '<section class="surface empty"><span class="tile-icon">' + icon(symbol) +
  '</span><h2>' + esc(title) + '</h2><p>' + esc(message) + '</p></section>';
const resourceHeading = (title, blurb) => '<div class="page-heading"><h1>' + esc(title) + '</h1><p>' + esc(blurb) + '</p></div>';

function displayResult(state) {
  const result = $('result');
  result.setAttribute('aria-busy', String(!!state.request));
  if (state.request) {
    result.innerHTML = '<section class="surface empty"><span class="spinner" aria-hidden="true"></span><h2>Running analysis</h2><p>' + (active==='news'?'Extracting claims and comparing available evidence.':'Checking the submitted content for AI patterns.') + '</p><button type="button" class="button secondary" id="stop-analysis">Cancel</button></section>';
    $('stop-analysis').onclick = () => {
      state.request.abort();
      state.request = null;
      state.error = 'Analysis request canceled.';
      displayResult(state);
      updateAnalyze(state);
    };
  } else if (state.report) {
    renderReport(result,state.report,{api,preview:state.preview,generative:auth.config.generative_assistant});
    if (state.results.length > 1) {
      const chooser = document.createElement('label');
      chooser.className = 'field batch-report';
      chooser.textContent = 'Reports from this submission';
      const select = document.createElement('select');
      for (const item of state.results) {
        const option = new Option(item.report.title, item.report.id, false, item.report.id === state.report.id);
        select.add(option);
      }
      select.onchange = () => {
        const selected = state.results.find(item => item.report.id === select.value);
        state.report = selected.report;
        state.preview = selected.preview;
        displayResult(state);
        result.querySelector('select').focus();
      };
      chooser.append(select);
      result.prepend(chooser);
    }
  } else {
    result.innerHTML = reportPreview(active);
  }
}
function updateAnalyze(state) {
  $('run').disabled = !!state.request || !initiated;
  $('run').innerHTML = icon('scan') + (state.request ? ' Analyzing… ' : active === 'news' ? (state.live ? ' Verify with sources ' : ' Analyze locally ') : ' Analyze content ') + icon('arrow');
  renderStatus($('analysis-error'), state.error);
}
function pickFiles(selection, state, info) {
  const files = [...selection];
  if (!files.length) return;
  if (active === 'news' && files.length > 1) {
    state.error = 'Choose one file to combine with your claim and link.';
    updateAnalyze(state);
    return;
  }
  if (files.length > 8) {
    state.error = 'Choose up to eight files per submission.';
    updateAnalyze(state);
    return;
  }
  if (files.some(file => !info.accept.split(',').includes('.' + file.name.split('.').pop().toLowerCase()))) {
    state.error = 'That file format is unsupported for this detector.';
    updateAnalyze(state);
    return;
  }
  if (files.some(file => !file.size)) {
    state.error = 'The selected file is empty.';
    updateAnalyze(state);
    return;
  }
  if (files.some(file => file.size > uploadLimit())) {
    state.error = 'Choose a file of ' + uploadLabel() + ' or less.';
    updateAnalyze(state);
    return;
  }
  state.files = files;
  state.error = '';
  renderInputs();
  updateAnalyze(state);
}
function pickDropbox(state, info) {
  if (!window.Dropbox) {
    toast('Dropbox could not load. Retry or upload a local copy.');
    return;
  }
  window.Dropbox.choose({
    linkType:'direct', multiselect:false, extensions:info.accept.split(','),
    success: files => {
      const selected = files[0];
      if (!selected || states.get('news') !== state) return;
      if (selected.bytes > 30 * 1024 * 1024) {
        state.error = 'Choose a Dropbox file of 30 MB or less.';
      } else {
        state.dropbox = {name:selected.name,link:selected.link};
        state.error = '';
      }
      if (screen === 'detector' && active === 'news') { renderInputs(); updateAnalyze(state); }
    },
  });
}
let previews = [];
function clearPreviews() {
  for (const url of previews) URL.revokeObjectURL(url);
  previews = [];
}
function renderInputs() {
  clearPreviews();
  const info = detectors[active];
  const state = stateFor(active);
  const host = $('input-fields');
  $('news-options').hidden = active !== 'news';
  for (const box of $('news-options').elements) box.checked = state.inputs[box.value];
  $('input-tabs').hidden = info.tabs.length < 2 || (active === 'news' && (!state.inputs.attachment || !auth.config.dropbox_key));
  $('input-tabs').innerHTML = info.tabs.map(tab => '<button type="button" data-input-tab="' +
    esc(tab) + '" aria-pressed="' + (state.tab === tab) + '">' + icon(({'Paste text':'text','Article URL':'link','Upload file':'upload','Dropbox':'box'})[tab] || 'text') + tab + '</button>').join('');
  const importUnavailable = state.tab === 'Dropbox' && !auth.config.dropbox_key;
  let html = '';
  if (state.tab === 'Paste text') {
    html = '<label class="field">Paste your text<textarea name="text" maxlength="50000" rows="7" required placeholder="Enter the text you want to examine">' +
      esc(state.text) + '</textarea></label><p class="small">The AI text model needs at least 20 words.</p>';
  } else if (state.tab === 'Upload file') {
    html = '<label class="drop-zone"><span class="upload-icon">' + icon('upload') + '</span>' +
      '<span class="upload-copy"><strong>' + (active === 'news' ? (state.files.length ? 'Replace attachment' : 'Attach a video, recording, image or document') : state.files.length ? 'Choose other files' : 'Choose or drop files') +
      '</strong><small id="upload-rules">' + esc(info.formats.replace('30 MB',uploadLabel())) +
      (active === 'news' ? '' : ' each') + '</small></span><input type="file" '+(active === 'news'?'':'multiple ')+'name="file" accept="' +
      esc(info.accept) + '" aria-label="Choose files" aria-describedby="upload-rules"></label>';
  } else if (auth.config.dropbox_key) {
    html = '<button type="button" id="choose-dropbox" class="button secondary">' + icon('download') + ' Choose from Dropbox</button>' +
      '<p>' + (state.dropbox ? esc(state.dropbox.name) : 'Select one supported document, image, video, or audio file.') + '</p>';
  } else {
    html = '<div class="import-notice"><span>' + icon('box') + '</span><div><strong>Dropbox is unavailable</strong>' +
      '<p>Upload a local copy of your file to continue.</p></div>' +
      '<button type="button" class="button secondary" id="local-upload">Upload file</button></div>';
  }
  if (active === 'news') {
    if (!state.inputs.attachment) html = '';
    const fields = [];
    if (state.inputs.text) fields.push('<label class="field">Claim or article<textarea name="text" rows="5" maxlength="50000" placeholder="Paste a claim or describe what the media shows">'+esc(state.text)+'</textarea></label>');
    if (state.inputs.url) fields.push('<label class="field">'+(state.inputs.attachment?'Article URL':'Article or media URL')+'<input type="url" maxlength="4096" name="url" placeholder="https://example.com/article" value="'+esc(state.url)+'"></label>');
    html = fields.join('') + html;
    if (state.inputs.attachment && auth.config.image_web_search && auth.token && images.split(',').some(ext=>state.files[0]?.name.toLowerCase().endsWith(ext)) && state.tab==='Upload file')
      html += '<label class="check-row"><input type="checkbox" id="image-web-search"><span>Check visual matches<small>Send a resized copy without metadata to Google Cloud Vision.</small></span></label>';
  }
  if (active === 'video' && auth.config.video_generation) {
    html = '<label class="field">What should we check?<select id="video-check">' +
      '<option value="generation">AI-generated video</option>' +
      '<option value="edits">Face manipulation and missing frames</option></select>' +
      '<small id="video-scope"></small></label>' + html;
  }
  if (active === 'audio' && auth.config.voice_generation) {
    html = '<label class="field">What should we check?<select id="audio-check">' +
      '<option value="voice">AI-generated speech</option>' +
      '<option value="edits">Voice conversion and edits</option></select>' +
      '<small>Use clear speech. Music and background noise can affect detection.</small></label>' + html;
  }
  host.innerHTML = html;
  const speech = host.querySelector('#audio-check');
  if (speech) {
    speech.value = state.audioCheck || 'voice';
    speech.onchange = () => { state.audioCheck = speech.value; };
  }
  const check = host.querySelector('#video-check');
  if (check) {
    check.value = state.videoCheck || 'generation';
    const setScope = () => {
      state.videoCheck = check.value;
      $('video-scope').textContent = check.value === 'generation'
        ? 'Samples three moments from the clip. Audio is excluded.'
        : 'Checks facial deepfakes and possible frame deletions. Ordinary cuts can trigger this check.';
    };
    check.onchange = setScope;
    setScope();
  }
  $('run').hidden = importUnavailable;
  $('local-upload')?.addEventListener('click', () => {
    $('input-tabs').querySelector('[data-input-tab="Upload file"]').click();
  });
  $('live-row').hidden = active !== 'news' || importUnavailable;
  $('live').checked = state.live;
  $('review-notice').hidden = !auth.config.news_ai_review;
  $('review-notice').textContent = auth.config.news_ai_provider === 'ollama'
    ? 'Ollama reviews eligible passages on the local server.'
    : 'Live search also sends claims and retrieved passages to OpenAI for review.';
  host.querySelectorAll('input[type=url],textarea').forEach(input => {
    input.addEventListener('input', () => {
      state[input.name] = input.value;
      if (state.error) { state.error = ''; updateAnalyze(state); }
    });
  });
  const fileInput = host.querySelector('input[type=file]');
  if (fileInput) {
    const dropzone = fileInput.closest('label');
    const updateSelection = files => {
      state.files = files;
      state.error = '';
      renderInputs();
      updateAnalyze(state);
      host.querySelector('input[type=file]').focus();
    };
    if (state.files.length > 1) {
      const clear = document.createElement('button');
      clear.type = 'button';
      clear.className = 'button secondary';
      clear.textContent = 'Clear all files';
      clear.onclick = () => updateSelection([]);
      dropzone.after(clear);
    }
    let previewAnchor = dropzone;
    for (const file of state.files) {
      const item = document.createElement('figure');
      item.className = 'file-preview';
      const caption = document.createElement('figcaption');
      caption.textContent = file.name + ' · ' + new Intl.NumberFormat().format(file.size) + ' bytes';
      const remove = document.createElement('button');
      remove.className = 'text-link';
      remove.type = 'button';
      remove.textContent = 'Remove';
      remove.setAttribute('aria-label','Remove ' + file.name);
      remove.onclick = () => updateSelection(state.files.filter(selected => selected !== file));
      item.append(caption,remove);
      const type = file.type.split('/')[0];
      if (['video','audio','image'].includes(type)) {
        const media = document.createElement(type === 'image' ? 'img' : type);
        const url = URL.createObjectURL(file);
        previews.push(url);
        media.src = url;
        if (type === 'image') media.alt = 'Selected image preview';
        else { media.controls = true; media.preload = 'metadata'; }
        item.append(media);
      } else if (/\.(txt|md)$/i.test(file.name)) {
        const excerpt = document.createElement('p');
        item.append(excerpt);
        file.slice(0,500).text().then(value => { excerpt.textContent = value; });
      }
      previewAnchor.after(item);
      previewAnchor = item;
    }
    fileInput.addEventListener('change', () => pickFiles(fileInput.files,state,info));
    dropzone.addEventListener('dragover', event => { event.preventDefault(); dropzone.classList.add('drag'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
    dropzone.addEventListener('drop', event => { event.preventDefault(); dropzone.classList.remove('drag'); pickFiles(event.dataTransfer.files,state,info); });
  }
  const dropbox = $('choose-dropbox');
  if (dropbox) dropbox.onclick = () => pickDropbox(state,info);
}

async function refreshRecent(key) {
  const host = $('recent-reports');
  const version = routeVersion;
  host.innerHTML = '<div><h2>Recent reports</h2><a href="#history">History ' + icon('arrow') + '</a></div><p></p>';
  const output = host.querySelector('p');
  if (!initiated || !auth.ready || !auth.allowed || auth.config.history_available === false) {
    output.textContent = auth.config.history_available === false ? 'Saved history is unavailable in guest mode.' : 'Sign in to see your saved reports.';
    return;
  }
  output.textContent = 'Loading reports…';
  try {
    const {items} = await api('/history?mode=' + key + '&limit=3');
    if (version !== routeVersion) return;
    output.innerHTML = items.length ? items.map(row => '<a href="#report/' + esc(row.id) + '">' + esc(row.title) + '</a>').join('') : 'No reports yet.';
  } catch (error) { output.textContent = error.message; }
}
const historyMenu = $('history-menu');
document.addEventListener('click', event => {
  if (!historyMenu.contains(event.target) || event.target.closest('a')) historyMenu.open = false;
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && historyMenu.open) {
    historyMenu.open = false;
    historyMenu.querySelector('summary').focus();
  }
});
$('news-options').addEventListener('change', ({target}) => {
  const state = stateFor('news');
  state.inputs[target.value] = target.checked;
  state.error = '';
  renderInputs();
  updateAnalyze(state);
});
function renderDetector(key) {
  historyMenu.open = false;
  refreshRecent(key);
  active = key;
  const info = detectors[key];
  const state = stateFor(key);
  $('detector-title').textContent = info.name;
  $('detector-description').textContent = info.description;
  $('intake-icon').innerHTML = icon(info.icon);
  $('detector-view').dataset.kind = key;
  $('detector-tabs').hidden = key === 'news';
  $('detector-tabs').innerHTML = Object.entries(detectors).slice(1).map(([name, definition]) =>
    '<a href="#ai/' + name + '" ' + (key === name ? 'aria-current="page"' : '') + '>' + icon(definition.icon) +
      esc(name[0].toUpperCase() + name.slice(1)) + '</a>').join('');
  renderInputs();
  displayResult(state);
  updateAnalyze(state);
}

$('input-tabs').addEventListener('click', event => {
  const button = event.target.closest('[data-input-tab]');
  if (!button) return;
  const state = stateFor(active);
  state.tab = button.dataset.inputTab;
  state.error = '';
  renderInputs();
  updateAnalyze(state);
  $('input-tabs').querySelector('[aria-pressed=true]')?.focus();
});
$('live').addEventListener('change', () => { stateFor(active).live = $('live').checked; updateAnalyze(stateFor(active)); });
$('analysis-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (!auth.ready || (!auth.allowed && !auth.config.guest_analysis)) { auth.open(); return; }
  const key = active;
  const state = stateFor(key);
  if (state.request) return;
  const attach = key !== 'news' || state.inputs.attachment;
  const selectedFiles = attach && state.tab === 'Upload file' ? state.files : [];
  if (!auth.allowed && selectedFiles.some(file => file.size > auth.config.upload_limit_bytes)) {
    state.error = 'Sign in to upload files larger than 4 MB.';
    updateAnalyze(state);
    auth.open();
    return;
  }
  const dropbox = attach && state.tab === 'Dropbox' ? state.dropbox : null;
  const text = key !== 'news' || state.inputs.text ? state.text.trim() : '';
  const url = key === 'news' && state.inputs.url ? state.url.trim() : '';
  if (key === 'news') {
    const errors = [];
    if (!Object.values(state.inputs).some(Boolean)) errors.push('Select Text, URL or Attachment.');
    if (state.inputs.text && !text) errors.push('Enter a claim or article.');
    if (state.inputs.url && !/^https?:\/\/\S+$/i.test(url)) errors.push('Enter an HTTP or HTTPS link.');
    if (attach && !selectedFiles.length && !dropbox) errors.push('Choose an attachment.');
    if (errors.length) {
      state.error = errors.join(' ');
      updateAnalyze(state);
      return;
    }
  }
  if ((key !== 'news' && state.tab === 'Upload file' && !selectedFiles.length) ||
      (!selectedFiles.length && !dropbox && !text && !url)) {
    state.error = 'Add content with the selected input method before starting.';
    updateAnalyze(state);
    return;
  }
  const form = new FormData();
  form.set('mode', key);
  if (key === 'audio' && auth.config.voice_generation) form.set('audio_check',state.audioCheck || 'voice');
  if (key === 'video' && auth.config.video_generation) form.set('video_check',state.videoCheck || 'generation');
  if ((key === 'news' && state.inputs.text) || (key === 'text' && state.tab === 'Paste text')) form.set('text',text);
  if (url) form.set('url',url);
  form.set('live_evidence', String(key==='news' && state.live));
  if (key === 'news' && $('image-web-search')?.checked) {
    form.set('image_web_search','true');
    $('image-web-search').checked = false;
  }
  form.set('save', String(auth.allowed && auth.config.history_available !== false && auth.settings.save_history));
  if (dropbox) {
    form.set('dropbox_url',dropbox.link);
    form.set('dropbox_name',dropbox.name);
  }
  const controller = new AbortController();
  state.request = controller;
  state.error = '';
  updateAnalyze(state);
  displayResult(state);
  const previous = state.results;
  const results = [];
  try {
    const failures = [];
    for (const file of (selectedFiles.length ? selectedFiles : [null])) {
      const deadline = setTimeout(() => controller.abort('deadline'),key==='news' && state.live ? 300000 : 180000);
      try {
        const progress = value => {
          if (active !== key || screen !== 'detector' || state.request !== controller) return;
          const host = $('result').querySelector('.empty');
          if (!host) return;
          let bar = host.querySelector('progress');
          if (!bar) { bar = document.createElement('progress'); bar.max = 1; bar.setAttribute('aria-label','File upload'); host.append(bar); }
          if (value !== null) bar.value = value;
          host.querySelector('h2').textContent = value === 1 ? 'Analyzing ' + file.name : 'Uploading ' + file.name;
        };
        const report = file ? await submitFile(file,form,api,controller.signal,progress) : await api('/analyze',{method:'POST',body:form,signal:controller.signal});
        if (state.request !== controller) return;
        results.push({report, preview:file && report.input_kind !== 'text' ? URL.createObjectURL(file) : null});
      } catch (error) {
        if (controller.signal.aborted || selectedFiles.length < 2) throw error;
        failures.push(file.name + ': ' + error.message);
      } finally { clearTimeout(deadline); }
    }
    if (state.request !== controller) return;
    state.error = failures.join(' ');
    if (results.length && auth.settings.complete_notice) toast('Your analysis reports are ready.');
  } catch (error) {
    if (state.request === controller) state.error = controller.signal.aborted ? 'The request timed out. Try a smaller file or turn off live lookup.' : error.message;
  } finally {
    if (state.request === controller) {
      state.request = null;
      if (results.length) {
        previous.forEach(item => { if (item.preview) URL.revokeObjectURL(item.preview); });
        state.results = results;
        state.report = results[0].report;
        state.preview = results[0].preview;
      }
      if (screen === 'detector' && active === key) {
        displayResult(state);
        updateAnalyze(state);
        refreshRecent(key);
        if (state.report && !state.error) {
          const heading = $('result').querySelector('.report h2');
          heading.tabIndex = -1;
          heading.focus({preventScroll:true});
          if (matchMedia('(max-width: 840px)').matches || heading.getBoundingClientRect().top < 90) $('result').scrollIntoView({block:'start'});
        }
      }
    } else results.forEach(item => { if (item.preview) URL.revokeObjectURL(item.preview); });
  }
});

const percent = p => Number.isFinite(p) ? (p*100).toFixed(1) + '%' : '—';
const modeName = key => detectors[key]?.name || 'Combined';
const resource = $('resource-view');
let modelData;
async function models() {
  if (modelData) return modelData;
  modelData = await api('/models');
  const ready = modelData.models.filter(row => row.status === 'ready').length;
  if (ready) $('ready-models').textContent = ready + ' trained detectors';
  return modelData;
}
function renderCatalog(rows) {
  return rows.map(row => {
    const url = safeLink(row.url);
    return '<article class="resource-row surface"><div><h2>' + esc(row.name) + '</h2><p>' +
      esc(row.task) + ' · ' + esc(row.size) + '</p><p>' + esc(row.notes) + '</p></div>' +
      (url ? '<a class="button secondary" target="_blank" rel="noopener noreferrer" href="' + url + '">Dataset source ' +
        icon('arrow-up') + '</a>' : '') + '</article>';
  }).join('');
}
function renderBenchmarks(data) {
  const rows = [...data.models,...data.auxiliary.map(item => ({...item,name:item.id === 'tamper_mask' ? 'Tamper localization' : 'Evidence comparison',dataset:item.report.dataset}))];
  return rows.map(row => {
    const report = row.report;
    const transfer = report?.transfer?.results;
    const transferDetails = transfer ? '<details><summary>Independent news-writing benchmark</summary>' +
      Object.entries(transfer).map(([name, slices]) => '<h3>' + esc(name) + '</h3>' +
        ['article','short_excerpt'].map(key => {
          const m = slices[key];
          return '<p>' + (key === 'article' ? 'Full articles' : '50-word excerpts') + ' · ' +
            m.human + ' human and ' + m.generated + ' generated · ' + percent(m.false_positive_rate) +
            ' human falsely flagged · ' + percent(m.recall) + ' generated detected · ' +
            percent(m.decisive_coverage) + ' outside the uncertainty band.</p>';
        }).join('')).join('') + '</details>' : '';
    const comparison = report?.candidate_evaluation;
    const mediaDetails = comparison ? '<details><summary>Held-out model comparison</summary><p>' +
      comparison.baseline.n + ' labeled examples. Candidate ' + (comparison.passes_gate ? 'adopted.' : 'retained for evaluation only.') +
      '</p><p>False positive rate: ' + percent(comparison.baseline.false_positive_rate) + ' → ' +
      percent(comparison.candidate.false_positive_rate) + '. Detection recall: ' + percent(comparison.baseline.recall) +
      ' → ' + percent(comparison.candidate.recall) + '.</p></details>' : '';
    const test = report?.test || report?.mismatched || {};
    return '<article class="resource-row surface"><div><h2>' + esc(row.name) + '</h2><p>' +
      esc(row.dataset) + '</p><p>' + esc(report?.limitations || 'Evaluation details are supplied with the trained checkpoint.') +
      '</p>' + (row.cross_domain ? '<p>Cross-domain test: ' + esc(row.cross_domain.dataset) + ' · ' +
        percent(row.cross_domain.test?.accuracy) + ' accuracy</p>' : '') + transferDetails + mediaDetails + '</div><div class="benchmark-score">' +
      (row.status === 'disabled' ? '<p>Temporarily disabled</p>' : Number.isFinite(test.accuracy) ? '<strong>' + percent(test.accuracy) + '</strong><p>Experimental benchmark accuracy</p>' :
        row.status === 'training_required' ? '<p>Training required</p>' : '') + '</div></article>';
  }).join('');
}
function renderHistory(rows) {
  if (auth.config.history_available === false) {
    return empty('Guest analyses are temporary','Hosted history becomes available when account storage is configured.','history');
  }
  if (!rows.length) return empty('No saved analyses','Run a detector with history enabled to save a report.','history');
  return rows.map(row => '<article class="resource-row surface"><div><h2>' + esc(row.title) + '</h2><p>' +
    esc(modeName(row.mode)) + ' · ' + esc(new Date(row.created_at).toLocaleString()) + '</p></div><div class="report-tools">' +
    '<a class="button secondary" href="#report/' + esc(row.id) + '">Open</a><button class="button secondary" type="button" data-delete="' +
    esc(row.id) + '">Delete</button></div></article>').join('');
}
async function historyWorkspace(content) {
  content.innerHTML = '<div class="history-filters"><label>Search reports<input type="search" maxlength="200" placeholder="Title or filename"></label>' +
    '<label>Detector<select><option value="">All detectors</option>' +
    Object.keys(detectors).concat('all').map(key => '<option value="' + key + '">' + esc(modeName(key)) + '</option>').join('') +
    '</select></label></div><div class="resource-list" aria-live="polite"></div><div class="button-row"><button class="button secondary" data-prev>Previous</button><button class="button secondary" data-next>Next</button></div>';
  const query = content.querySelector('input'), filter = content.querySelector('select');
  const list = content.querySelector('.resource-list'), prev = content.querySelector('[data-prev]'), next = content.querySelector('[data-next]');
  let offset = 0, version = 0, timer;
  async function load() {
    const id = ++version;
    list.textContent = 'Loading reports…';
    prev.disabled = next.disabled = true;
    try {
      const params = new URLSearchParams({mode:filter.value,q:query.value.trim(),offset,limit:31});
      const {items} = await api('/history?' + params);
      if (id !== version || !content.isConnected) return;
      list.innerHTML = items.length ? renderHistory(items.slice(0,30)) : query.value || filter.value ?
        empty('No matching reports','Try another title or detector.','history') : renderHistory([]);
      prev.disabled = offset === 0;
      next.disabled = items.length < 31;
    } catch (error) {
      if (id !== version) return;
      list.innerHTML = empty('Could not load history',error.message);
      const retry = document.createElement('button');
      retry.className = 'button secondary';
      retry.textContent = 'Try again';
      retry.onclick = load;
      list.append(retry);
    }
  }
  query.oninput = () => { ++version; offset = 0; clearTimeout(timer); timer = setTimeout(load,180); };
  filter.onchange = () => { offset = 0; clearTimeout(timer); load(); };
  prev.onclick = () => { offset = Math.max(0,offset-30); load(); };
  next.onclick = () => { offset += 30; load(); };
  await load();
}
resource.addEventListener('click', async event => {
  const button = event.target.closest('[data-delete]');
  if (!button || !confirm('Delete this analysis from your history?')) return;
  button.disabled = true;
  try { await api('/reports/' + encodeURIComponent(button.dataset.delete),{method:'DELETE'}); toast('Report deleted.'); route(); }
  catch (error) { toast(error.message); button.disabled = false; }
});
const resources = {
  history:['Analysis history','Open or remove analyses saved in this workspace.'],
  models:['Model benchmarks','Review held-out evaluation results and the limits of each detector.'],
  datasets:['Dataset library','Explore training and evaluation sources.'],
  report:['Saved analysis','Review the findings for this submission.'],
};
async function renderResource(type,detail,version) {
  const [title, blurb] = resources[type];
  resource.innerHTML = resourceHeading(title,blurb) + '<div id="resource-content" class="resource-list"></div>';
  const content = $('resource-content');
  content.innerHTML = empty('Loading…','Retrieving workspace information.');
  if (['history','report'].includes(type) && (!auth.allowed || !auth.ready)) {
    content.innerHTML = empty('Sign in to continue','Your saved analyses belong to your account.','lock');
    const button = document.createElement('button');
    button.className = 'button primary';
    button.type = 'button';
    button.textContent = 'Sign in';
    button.onclick = () => auth.open();
    content.querySelector('.empty').append(button);
    return;
  }
  try {
    const result = {
      models:async () => renderBenchmarks(await models()),
      datasets:async () => renderCatalog((await api('/datasets')).datasets),
      report:async () => api('/reports/' + encodeURIComponent(detail)),
    };
    if (type === 'history') {
      if (auth.config.history_available === false) content.innerHTML = renderHistory([]);
      else await historyWorkspace(content);
      return;
    }
    const output = await result[type]();
    if (version !== routeVersion) return;
    if (type === 'report') renderReport(content,output,{api,generative:auth.config.generative_assistant});
    else content.innerHTML = output;
  } catch (error) {
    if (version !== routeVersion) return;
    content.innerHTML = empty('Could not open this view',error.message);
    const retry = document.createElement('button');
    retry.className = 'button secondary';
    retry.type = 'button';
    retry.textContent = 'Try again';
    retry.onclick = () => route();
    content.querySelector('.empty').append(retry);
  }
}
function route(moveFocus = false) {
  clearPreviews();
  const version = ++routeVersion;
  const [raw,detail] = location.hash.slice(1).split('/');
  const page = ({workspace:'news',method:'home',capabilities:'home',workflow:'home'})[raw] || raw;
  screen = ['login','signup'].includes(page) ? 'auth' : ['news','ai'].includes(page) ? 'detector' : Object.hasOwn(resources,page) ? 'resource' : 'home';
  $('home-view').hidden = screen !== 'home';
  $('detector-view').hidden = screen !== 'detector';
  resource.hidden = screen !== 'resource';
  $('auth-view').hidden = screen !== 'auth';
  if (screen === 'auth') renderAuthPage(page, initiated);
  else $('auth-page-body').replaceChildren();
  document.querySelectorAll('[data-nav]').forEach(link => {
    if (link.dataset.nav === (screen === 'home' ? 'home' : page)) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  });
  if (screen === 'detector') {
    const key = page === 'news' ? 'news' : ['text','image','video','audio'].includes(detail) ? detail : 'text';
    renderDetector(key);
  } else if (screen === 'resource') {
    renderResource(page,detail || '',version);
  }
  if (moveFocus) {
    window.scrollTo(0,0);
    $('main').focus({preventScroll:true});
  }
  if (screen === 'home' && (detail === 'workflow' || raw === 'method' || raw === 'workflow'))
    $('workflow').scrollIntoView();
}

function accountChanged(changed) {
  if (!initiated) return;
  if (changed) resetPrivateState();
  if (changed || screen === 'resource') route();
  else if (screen === 'detector') {
    const state = stateFor(active);
    if (!state.report && !state.request) { state.live = auth.settings.live_evidence; $('live').checked = state.live; updateAnalyze(state); }
  }
  if (changed) models().catch(() => {});
}
window.addEventListener('hashchange',() => route(true));
icons();
route();
await initAccount(accountChanged);
initiated = true;
route();
models().catch(() => {});
