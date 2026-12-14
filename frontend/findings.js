import { esc, icon, safeLink } from './dom.js';

const labels = [
  ['Detection result','scan'], ['Fake probability','probability'], ['Confidence breakdown','confidence'],
  ['Text & image analysis','media'], ['Source credibility','link'], ['Evidence matching','evidence'],
  ['Contradiction detection','conflict'], ['Key AI indicators','indicators'], ['Originality & authenticity','originality'],
  ['Human vs AI likelihood','user'], ['Reason for detection','reason'], ['Evidence & features','sources'],
];
const pct = n => Number.isFinite(n) ? (100*n).toLocaleString(undefined,{maximumFractionDigits:1})+'%' : '';
const bar = (label,n) => '<div class="finding-bar"><span>'+esc(label)+'</span><strong>'+pct(n)+'</strong><meter min="0" max="1" value="'+n+'" aria-label="'+esc(label)+'"></meter></div>';
const words = terms => terms.map(term=>'<mark>'+esc(term)+'</mark>').join(' ');
function mediaSnapshot(signals, passages) {
  const image = signals.find(row => /^data:image\/(png|jpeg);base64,[A-Za-z0-9+/=]+$/.test(row.heatmap || ''));
  if (image) return '<figure class="feature-crop"><img loading="lazy" alt="Model attention overlay on the submitted image" src="'+image.heatmap+'"><figcaption>Image model attention</figcaption></figure>';
  const audio = signals.find(row => row.waveform?.length);
  if (audio) return '<div class="feature-wave" aria-hidden="true">'+audio.waveform.map(n=>'<i style="height:'+Math.max(2,Math.min(100,n*100))+'%"></i>').join('')+'</div>'+note('Peak amplitude across '+Number(audio.analyzed_seconds).toFixed(1)+' seconds.');
  const video = signals.find(row=>row.sampled_seconds?.length);
  if (video) return '<div class="film-frames">'+video.sampled_seconds.slice(0,4).map(n=>'<span>'+icon('video')+Number(n).toFixed(1)+' s</span>').join('')+'</div>'+note(video.sampled_seconds.length+' frame samples inspected.');
  const top = passages.filter(row=>Number.isFinite(row.probability)).sort((a,b)=>b.probability-a.probability)[0];
  if (top) return '<blockquote>'+esc(top.text.slice(0,160))+(top.text.length>160?'…':'')+'</blockquote>'+note('Highest passage score · '+pct(top.probability));
  return '';
}
const note = text => '<p>'+esc(text)+'</p>';

export function reportPreview() {
  return '<section class="report-preview"><h2>Your analysis report</h2><p>After you analyze content, these 12 findings show what was checked and what evidence is missing.</p><ol>'+
    labels.map(([label,symbol])=>'<li>'+icon(symbol)+esc(label)+'</li>').join('')+'</ol></section>';
}

export function findingsBoard(r, preview) {
  const signals=r.signals || [], f=r.findings || {};
  const kind=r.input_kind || (['image','video','audio'].includes(r.mode)?r.mode:'text');
  const news=['news','all'].includes(r.mode);
  const reference=r.media_reference;
  const signal=id=>signals.find(row=>row.id===id);
  const measured=signals.filter(row=>Number.isFinite(row.probability));
  const article=signal('fake_news'), text=signal('ai_text');
  const primary=news?article:signal(({text:'ai_text',image:'image_ai',audio:'audio',video:'video'})[kind]);
  const binary=({text:text,image:signal('image_ai'),audio:signal('audio')})[kind];
  const source=r.source || {}, evidence=r.evidence?.items || [];
  const comparisons=f.comparisons || [r.reference_comparison,...evidence.map(x=>x.comparison)].filter(Boolean);
  const conflicts=comparisons.filter(x=>x.assessment==='contradiction');
  const terms=[...new Set(signals.flatMap(row=>row.influential_terms || []))];
  const indicators=f.indicators || [];
  const originality=f.originality_pct ?? (Number.isFinite(r.plagiarism?.overlap_pct)?100-r.plagiarism.overlap_pct:null);
  const passages=text?.passages || [];
  const visual=r.vision?.subject;
  const classification=f.classification || r.verdict || 'Inconclusive';
  const reason=f.reason || r.summary || 'The report did not record a reason.';
  const sources=evidence.slice(0,3).map(row=>safeLink(row.url)?'<a class="finding-source" href="'+safeLink(row.url)+'" target="_blank" rel="noopener noreferrer">'+esc(row.title || row.source)+icon('arrow-up')+'</a>':'').join('');
  const escapeValue = value => '<strong class="finding-value">'+esc(value)+'</strong>';
  const card = (area,title,symbol,content,badge='') => '<section class="finding-tile board-card '+area+'"><header><h4>'+icon(symbol)+esc(title)+'</h4>'+
    (badge?'<span class="board-badge">'+esc(badge)+'</span>':'')+'</header><div class="board-body">'+content+'</div></section>';
  const quick = measured.slice(0,3).map(row=>bar(row.name,row.probability)).join('') || note(primary?.explanation || 'No signal could be scored.');
  const score = primary?.probability;
  const v53 = kind==='image' && primary?.version==='5.3' && !news;
  const v6 = kind==='image' && primary?.version==='6' && !news;
  const generatedVideo = !news && kind==='video' && primary?.frame_scores?.length;
  const voice = !news && kind==='audio' && primary?.version==='w2v2-aasist-itw-1';
  const signedAudio = voice && r.provenance?.audio_generation;
  const mismatch = signedAudio && Number.isFinite(score) && score < primary.decision_threshold;
  const credentialNote = signedAudio && ('Signature and file integrity checks passed. ' +
    (signedAudio.signer_trusted ? 'Trusted signer.' : 'Signer identity unverified.'));
  const disclosure = r.image_metadata?.ai_disclosure;
  const uncertain = v53 && classification==='Inconclusive';
  const scoreLabel = news?'Article pattern':v53?'V5.3 model score':({image:'AI generation',text:'AI writing',audio:'Synthetic speech',video:'Deepfake signal'})[kind];
  const context = uncertain ? (disclosure ? 'The visual model could not determine how the image was made.' :
    'The visual model could not distinguish a photograph from generated content.') : reason;
  const details = v53 ? '<h3>'+icon('evidence')+(disclosure?'AI use disclosed in file':'How to read this result')+'</h3>'+
    note(disclosure ? (disclosure.producer==='OnePlus'?'The OnePlus label':'The metadata label')+' declares AI-generated or synthesized content. This label is editable and unverified.' :
    'The generation score measures visual patterns. The separate editing check cannot establish AI use.')+
    '<details><summary>Experimental scores</summary>'+quick+'</details>' :
    '<h3>'+icon('confidence')+'Experimental scores</h3>'+quick;
  const predictionTitle = signedAudio ? 'Audio origin' : voice ? 'Speech prediction' : generatedVideo ? 'Video generation prediction' : 'V6 image prediction';
  const predictionNote = signedAudio ? reason : v6 ? 'One visual classifier examined the submitted pixels.' : primary?.explanation;
  const banner = v6 || generatedVideo || voice ? '<div class="verdict-banner" style="grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr))">'+
    '<section class="finding-tile verdict"><h4>'+icon(kind)+predictionTitle+'</h4><h2 class="finding-value">'+esc(classification)+'</h2>'+
    note(predictionNote)+'</section><section class="quick-take"><h3>'+icon('evidence')+'Source evidence</h3>'+
    note(signedAudio?credentialNote:disclosure?'File metadata declares AI use. The label is unverified.':reference?'An exact match was found in the publisher catalog.':
    evidence.length?'See the retrieved sources below.':'No corroborating source was retrieved.')+'</section></div>' :
    '<div class="verdict-banner"><section class="finding-tile verdict"><h4>'+icon('lock')+'Detection Result</h4><h2 class="finding-value">'+esc(classification)+'</h2>'+
    (v53?'':note(news?'Assessment for the submitted claim.':'Assessment for the submitted '+kind+'.'))+'<p class="verdict-note">'+icon('evidence')+esc(context)+'</p></section>'+
    '<section class="finding-tile score"><div class="probability-ring" style="--arc:'+ (!uncertain && Number.isFinite(score)?360*score:0)+'deg"><div>'+
    (uncertain ? escapeValue('?')+'<h4>V5.3 undecided</h4>' : escapeValue(pct(score)||'Unscored')+'<h4>'+esc(scoreLabel || 'Model score')+'</h4>')+'</div></div></section>'+
    '<section class="quick-take">'+details+'</section></div>';
  const snapshot = mediaSnapshot(signals,passages);
  const imagePreview = kind==='image' && preview ? '<img class="inspected-image" alt="Submitted image" src="'+esc(preview)+'">' : '';
  const mediaPreview = preview && ['audio','video'].includes(kind) ? '<'+kind+' class="inspected-player" controls preload="metadata" src="'+esc(preview)+'"></'+kind+'>' : '';
  const content = imagePreview || mediaPreview || snapshot || '<blockquote>'+esc(r.title || 'No excerpt retained.')+'</blockquote>';
  const inspection = card('inspected','Inspected Content',kind,(imagePreview?'<button class="expand-image" type="button" aria-label="Expand submitted image">'+icon('arrow-up')+'</button>':'')+content+
    note(kind==='image' ? (visual?'Possible subject · '+visual:r.vision?.note || 'Image features were inspected.') :
      kind==='text' ? (news?'Submitted claim or article excerpt.':'Submitted writing.') : 'Review the detailed media timeline below.'));
  const model = binary || primary;
  const positive = model===article?'Fake-news article pattern':model?.name || 'Model class';
  const negative = model===article?'Genuine-news article pattern':({image:'Photographic',text:'Human-written',audio:'Recorded speech',video:'Original video class'})[kind];
  const classes = voice && Number.isFinite(score) ? bar('Median speech score',score) +
    note(primary.windows.filter(w=>Number.isFinite(w.probability)).length+' of '+primary.windows.length+' samples scored · 50% threshold') +
    (signedAudio ? note('This score measures sound patterns only. The headline follows the signed declaration.') : '') :
    generatedVideo ? bar('Median frame score', primary.model_score) +
    note('Generation threshold · '+pct(primary.decision_threshold))+
    note('Inspected '+primary.frame_coverage.inspected+' of '+primary.frame_coverage.total+' frames.') :
    model?.version==='6' ? bar('V6 visual score',model.model_score)+note(model.explanation) :
    model?.version==='5.3' && model.thresholds ?
    bar('V5.3 generation score',model.model_score) + note('Below '+pct(model.thresholds.low)+' · Likely photographic') +
    note('Above '+pct(model.thresholds.high)+' · Likely AI-generated') + note('Between these thresholds · Inconclusive') :
    Number.isFinite(model?.probability) ? [[positive,model.probability],[negative,1-model.probability]].map(([label,n])=>
    '<button type="button" class="class-track" data-class-name="'+esc(label)+'" data-class-score="'+pct(n)+'" aria-pressed="false">'+bar(label,n)+'</button>').join('')+
    '<output class="class-readout" aria-live="polite"></output>' : note(model?.explanation || 'No model class comparison is available.');
  const analysis = card('analysis','AI Model Analysis','indicators',classes);
  const observations = indicators.length ? indicators.map(x=>'<li>'+esc(x)+'</li>').join('') :
    terms.length ? '<li>'+words(terms.slice(0,4))+'</li>' : '';
  const ai = card('indicators','Key AI Indicators','layers',observations?'<ul>'+observations+'</ul>':note('No specific indicator was recorded.'),indicators.length?indicators.length+' observed':'');
  const sourceCard = signedAudio ? card('source','Content Credential','link',escapeValue(signedAudio.generator || 'AI generation')+note('Declared in the signed C2PA manifest.')) :
    card('source','Source Credibility','link',escapeValue(Number.isFinite(source.source_score)?source.source_score.toFixed(2)+' / 1':source.domain?'Unrated source':'No source URL')+
    note(source.domain ? source.domain+' · '+(source.note || source.status) : 'Publisher credibility applies to a sourced claim.'));
  const contradiction = signedAudio ? card('contradiction','Signal comparison','conflict',escapeValue(mismatch?'Signals disagree':Number.isFinite(score)?'Signals agree':'Voice unscored')+
    note(mismatch?'The acoustic score fell below the synthetic speech threshold.':primary.explanation)) :
    card('contradiction','Contradiction Check','conflict',escapeValue(comparisons.length?conflicts.length+' candidate conflicts':'No comparison')+
    note(conflicts[0]?.passage || (comparisons.length?comparisons.length+' passage comparisons inspected.':'No related passage or reference for comparison.')));
  const origin = signedAudio ? card('origin','Origin & Authenticity','lock',escapeValue('File integrity checked')+note(credentialNote)) :
    card('origin','Origin & Authenticity','lock',escapeValue(reference?'Publisher match':disclosure?'AI use disclosed':Number.isFinite(originality)?originality.toFixed(1)+'% relative originality':'Provenance unverified')+
    note(reference?reference.passage:disclosure?'Unverified XMP label. The extent of AI use is unknown.':Number.isFinite(originality)?'Words outside five-word matches against your reference.':'A model score alone cannot establish origin or ownership.'));
  const coverage = signals.length ? measured.length/signals.length : 0;
  const confidence = card('confidence','Confidence Breakdown','confidence','<div class="confidence-content"><div class="coverage-ring" style="--arc:'+360*coverage+'deg"><div><strong>'+
    measured.length+'</strong><small>Scored signals</small></div></div><ul>'+signals.map(row=>'<li><span>'+esc(row.name)+'</span><b>'+ (pct(row.probability)||'Unscored')+
    '</b></li>').join('')+'</ul></div>');
  const explanation = card('reason','Reason for This Result','reason','<ul><li>'+esc(reason)+'</li>'+
    (news && Number.isFinite(score)?'<li>The article-pattern score measures writing patterns. Verifying a claim requires source evidence.</li>':'')+'</ul>');
  const evidenceCard = card('outputs','Evidence & Outputs','sources','<section class="finding-tile evidence-match"><h4>Evidence matching</h4>'+
    note(evidence.length?evidence.length+' linked source results.':Object.hasOwn(r,'media_reference')?'No exact match in the publisher sample catalog.':r.evidence?.status==='not_requested'?'Live source lookup was off.':'No matching sources retrieved.')+sources+'</section>'+
    '<button type="button" class="inspect-signals">Inspect Supporting Data '+icon('arrow')+'</button>',measured.length+(measured.length===1?' output':' outputs'));
  return '<section class="findings-board dashboard">'+banner+'<div class="findings-grid report-mosaic">'+inspection+'<div class="model-stack"><div class="model-row">'+analysis+ai+
    '</div><div class="context-row">'+sourceCard+contradiction+origin+'</div></div></div><div class="bottom-row">'+confidence+explanation+evidenceCard+'</div></section>';
}
