import { esc, icon } from './dom.js';

const pct = n => Number.isFinite(n) ? (100*n).toLocaleString(undefined,{maximumFractionDigits:1})+'%' : 'Unscored';
const bar = (label,n) => '<div class="finding-bar"><span>'+esc(label)+'</span><strong>'+pct(n)+'</strong>'+
  (Number.isFinite(n)?'<meter min="0" max="1" value="'+n+'" aria-label="'+esc(label)+'"></meter>':'')+'</div>';

export function reportPreview(active) {
  const news = active === 'news';
  const rows = news ? [['text','Claims'],['evidence','Sources'],['conflict','Contradictions']] :
    [['layers','AI indicators'],['confidence','Confidence'],['reason','Reasoning']];
  const description = news ? 'Choose one or more inputs to check claims against available sources.' :
    'Analyze '+({text:'a passage',image:'an image',video:'a video',audio:'a recording'})[active]+' to see the prediction and the signals behind it.';
  return '<section class="report-standby"><div class="scan-art" aria-hidden="true"><span>'+icon(active)+'</span></div>'+
    '<h2>'+(news?'Verification report':'Analysis report')+'</h2><p>'+description+'</p><ul>'+
    rows.map(([symbol,label])=>'<li>'+icon(symbol)+label+'</li>').join('')+'</ul></section>';
}

export function findingsBoard(r) {
  const signals = r.signals || [], f = r.findings || {};
  const kind = r.input_kind || r.mode;
  const primary = signals.find(row=>row.id===({text:'ai_text',image:'image_ai',audio:'audio',video:'video'})[kind]);
  const score = primary?.model_score ?? primary?.probability;
  const reason = f.reason || r.summary || primary?.explanation || 'No explanation was returned.';
  const card = (area,title,symbol,content) => '<section class="board-card '+area+'"><header><h4>'+icon(symbol)+esc(title)+'</h4></header><div class="board-body">'+content+'</div></section>';
  const summary = '<header class="analysis-summary"><div><small>'+esc(r.title)+'</small><h2>'+esc(f.classification || r.verdict || 'Inconclusive')+'</h2></div>'+
    (Number.isFinite(score)?'<div class="prediction-dial" style="--angle:'+360*score+'deg"><span>'+pct(score)+'<small>Model score</small></span></div>':'')+'</header>';
  const explanation = card('reason','Analysis & reasoning','reason','<p>'+esc(reason)+'</p>'+
    (primary?.explanation && primary.explanation!==reason?'<p>'+esc(primary.explanation)+'</p>':'')+
    (primary?.thresholds?'<small>Photographic below '+pct(primary.thresholds.low)+' · AI above '+pct(primary.thresholds.high)+'</small>':'')+
    (Number.isFinite(primary?.decision_threshold) && !reason.includes(pct(primary.decision_threshold))?'<small>Decision threshold · '+pct(primary.decision_threshold)+'</small>':'')+
    (primary?.windows?.length?'<small>'+primary.windows.filter(w=>Number.isFinite(w.probability)).length+' of '+primary.windows.length+' samples scored</small>':'')+
    (primary?.frame_coverage?'<small>'+primary.frame_coverage.inspected+' of '+primary.frame_coverage.total+' frames inspected</small>':''));
  const indicators = [...new Set(f.indicators || [])];
  const terms = [...new Set(signals.flatMap(row=>row.influential_terms || []))];
  const ai = card('indicators','Key AI indicators','layers',
    (indicators.length?'<ul>'+indicators.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':'')+
    (terms.length?'<p>Influential words</p>'+terms.slice(0,6).map(term=>'<mark>'+esc(term)+'</mark>').join(' '):'')+
    (!indicators.length && !terms.length?'<p>No individual indicator was reported.</p>':''));
  const confidence = card('confidence','Confidence breakdown','confidence',
    (signals.map(row=>bar(row.name,row.model_score ?? row.probability)).join('') || '<p>No scored signals.</p>')+
    '<small>Model scores describe patterns. They cannot prove origin.</small>');
  return '<div class="dashboard report-grid">'+summary+explanation+ai+confidence+'</div>';
}
