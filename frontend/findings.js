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

export function findingsBoard(r) {
  const signals=r.signals || [], f=r.findings || {};
  const kind=r.input_kind || (['image','video','audio'].includes(r.mode)?r.mode:'text');
  const news=['news','all'].includes(r.mode);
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
  const details=[];
  function add(value,body='',style='') { details.push({value,body,style}); }
  add(classification,note(news?'Verdict for the submitted claim.':'Assessment for the submitted '+kind+'.'),'verdict');
  add(pct(primary?.probability) || 'Unscored',note(primary ? primary.name+' · '+(news?'Likelihood of a learned article pattern. Factual verification needs source evidence.':primary.explanation) :
    (news?'An article score needs enough readable text.':'This input has no applicable model estimate.')), 'score');
  if(Number.isFinite(primary?.probability)) details[1].graphic = '<span class="score-dial" style="--arc:'+360*primary.probability+'deg" aria-hidden="true"></span>';
  add(measured.length+' scored '+(measured.length===1?'signal':'signals'), measured.map(s=>bar(s.name,s.probability)).join('') || note(signals[0]?.explanation || 'No usable signal was recorded.'));
  add(kind==='image'?(visual || 'Image inspected'):kind==='text'?(passages.length?passages.length+' scored '+(passages.length===1?'passage':'passages'):'Submitted text'):kind==='video'?'Video frames':'Audio recording',
    note(kind==='image'?(r.vision?.note || 'Image generation and editing are scored separately.'):
      kind==='text'?(passages.length?'An excerpt from the highest-scoring passage appears below.':article?.explanation || text?.explanation || 'No passage-level results were recorded.'):
      kind==='video'?'Inspect sampled frames and candidate edit times in Video review.':'Inspect the waveform and candidate speech edits in Audio review.')+
    mediaSnapshot(signals,passages));
  add(Number.isFinite(source.source_score)?source.source_score.toFixed(2)+' / 1':source.domain?'Unrated source':'No source URL',
    (Number.isFinite(source.source_score)?bar('Publisher rating',source.source_score):'')+note(source.domain?source.domain+' · '+(source.note || source.status):news?'Submit the article URL to check its publisher.':'Publisher credibility applies to a sourced news claim.'));
  add(evidence.length?evidence.length+' retrieved':r.evidence?.status==='not_requested'?'Lookup off':'No matches',
    sources || note(news?(r.evidence?.status==='not_requested'?'Enable “Look up related reporting” when submitting a claim.':'The lookup returned no relevant reporting. Try a more specific claim.'):'Use the News Detector to compare a factual claim with reporting.'));
  add(comparisons.length?conflicts.length+' candidate conflicts':'No comparison',
    note(conflicts[0]?.passage || (comparisons.length?'Compared '+comparisons.length+' passage(s). A model comparison still needs review.':'A related passage or comparison reference is needed to check for conflicting statements.')));
  add(indicators.length?indicators.length+' observed':text && terms.length?'Writing patterns':'No specific indicator',
    indicators.length?'<ul>'+indicators.slice(0,3).map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':text && terms.length?words(terms.slice(0,4)):note('No separate AI indicator was recorded for this input.'));
  add(Number.isFinite(originality)?originality.toFixed(1)+'% original to reference':kind==='text'?'No reference score':'Provenance unverified',
    note(Number.isFinite(originality)?'Share of words outside matching five-word sequences in the supplied reference.':kind==='text'?'Use the Text Detector with a comparison reference to measure overlap.':'Generation and editing scores alone cannot establish origin or ownership.'));
  const p=binary?.probability;
  const negative={text:'Human-written',image:'Photographic',audio:'Recorded speech'}[kind];
  if(Number.isFinite(p)) {
    const positive={text:'AI-written',image:'AI-generated',audio:'Synthetic speech'}[kind];
    add('Model class comparison','<div class="balance" aria-hidden="true"><i style="width:'+100*p+'%"></i></div><div class="balance-labels">'+
      [[positive,p],[negative,1-p]].map(([name,v])=>'<button type="button" aria-pressed="false" data-class-name="'+name+'" data-class-score="'+pct(v)+'">'+name+' <strong>'+pct(v)+'</strong></button>').join('')+'</div><output class="class-readout" aria-live="polite"></output>');
  } else add('Unscored',note(news?'The news model evaluates article patterns. Use the AI Detector to assess authorship.':'This detector has no supported human-versus-AI estimate for the submission.'));
  add('Why this result?',note(reason));
  add(measured.length+' model '+(measured.length===1?'output':'outputs'), note(evidence.length+' linked source results. Inspect the measurements, excerpts and media below.')+
    '<button type="button" class="inspect-signals">Inspect supporting data '+icon('arrow')+'</button>');
  return '<section class="findings-board"><header><span class="eyebrow">ANALYSIS</span><h3>12 findings</h3></header><div class="findings-grid">'+details.map(({value,body,style,graphic},i)=>
    '<section class="finding-tile '+(style || '')+'"><h4>'+icon(labels[i][1])+esc(labels[i][0])+'</h4>'+(i===1 && primary?'<span class="target-label">'+esc(f.target || primary.name)+'</span>':'')+(graphic || '')+'<strong class="finding-value">'+esc(value)+'</strong>'+body+'</section>').join('')+'</div></section>';
}
