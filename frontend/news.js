import {esc, icon, safeLink} from './dom.js';

function link(url, text) {
  const href = safeLink(url);
  return href ? '<a target="_blank" rel="noopener noreferrer" href="'+href+'">'+esc(text)+' ↗</a>' : esc(text);
}
function sourceRow(row,index,relation,provider) {
  const relationLabel = {entailment:'Supports',contradiction:'Contradicts',unclear:'Unclear'}[row.ai_relation];
  const review = relationLabel && provider==='ollama' ? '<small>Ollama assessment · '+esc(relationLabel)+
    (row.comparison?.local_assessment && row.comparison.assessment==='Inconclusive'?' · Models disagree':'')+'</small>' : '';
  const reviewed = (row.verified_rating || row.archived_review) && row.reviewed_claim ?
    '<small>'+ (row.review_match==='bidirectional entailment'?'AI matched this reviewed wording':'Reviewed claim')+
    '</small><blockquote>'+esc(row.reviewed_claim)+'</blockquote>' : '';
  const quote = !reviewed && row.quote_verified ? '<blockquote>'+esc(row.comparison?.passage || row.passage)+'</blockquote>' : '';
  return '<div class="brief-source"><strong>'+esc(relation)+'</strong> '+
    link(row.url,'['+(index+1)+'] '+(row.source || row.title))+
    '<small>'+esc(row.archived_review?.date || row.published || '')+'</small>'+reviewed+quote+review+
    (!reviewed && row.ai_quote?'<small>AI-selected excerpt · '+esc(row.ai_quote)+'</small>':'')+
    '<small>'+(row.archived_review?'Archived publisher record':esc(row.title))+(row.attribution?' · '+esc(row.attribution):'')+'</small></div>';
}

export function newsBoard(r) {
  const ev=r.evidence || {}, claims=ev.claims || [], rows=ev.items || [], inputs=r.news_inputs || {};
  const source=r.source || {}, used=new Set();
  const cards=claims.map((c,i)=>{
    const refs=(c.citations || []).map(({index,relation})=>{
      used.add(index);
      return rows[index]?sourceRow(rows[index],index,relation,ev.ai_provider):'';
    }).join('');
    const comp=c.reference;
    const within=(c.channel_comparisons || []).map(m=>'<div class="brief-source"><strong>Within submission · '+esc(m.channel)+' · '+
      esc(({contradiction:'Possible contradiction',entailment:'Consistent wording',neutral:'Context'})[m.assessment] || m.assessment)+
      '</strong><blockquote>'+esc(m.passage)+'</blockquote></div>').join('');
    return '<article class="claim-block"><header><small>CLAIM '+String(i+1).padStart(2,'0')+' · '+esc(c.origins?.join(' / ') || 'Submission')+'</small>'+
      '<strong>'+esc(c.verdict)+'</strong></header><h3>'+esc(c.claim)+'</h3><p>'+esc(c.answer || c.verification_note || '')+'</p>'+
      (c.verification_note?'<small>'+esc(c.verification_note)+'</small>':'')+refs+within+
      (comp?'<div class="brief-source"><strong>Your comparison · '+esc(comp.assessment)+'</strong><blockquote>'+esc(comp.passage)+'</blockquote></div>':'')+
      '</article>';
  }).join('');
  const leads=rows.map((row,i)=>used.has(i)?'':sourceRow(row,i,row.publication_status==='future'?'Future publication date':row.submitted_source?'Submitted source':row.match_method==='sha256'?'Exact media match':
    row.link_status==='retrieval_failed'?'Page unavailable':row.quote_verified?'Context only':row.kind || 'Related link',ev.ai_provider)).join('');
  const screen=inputs.screen, speech=inputs.speech;
  const extractions=(speech?.status?'<div><b>Speech</b><p>'+esc(speech.status)+'</p>'+
    (speech.text?'<details><summary>Read transcript</summary><p>'+esc(speech.text)+'</p></details>':'')+'</div>':'')+
    (screen?.status?'<div><b>Screen text</b><p>'+esc(screen.status)+' · '+esc(screen.frames)+' frames inspected</p>'+
      screen.samples.map(x=>'<p>'+(x.seconds==null?'':esc(x.seconds)+' s · ')+esc(x.text)+'</p>').join('')+'</div>':'');
  const reviewer = ev.ai_provider === 'ollama' ? 'Local Ollama' : 'AI';
  const found=claims.reduce((n,c)=>n+(c.citations?.length || 0),0);
  const structured=claims.filter(c=>c.reference_fact).length;
  const onlyFacts=structured>0 && structured===claims.length;
  const failed=(ev.providers || []).filter(p=>p.status==='unavailable').length;
  const origin=inputs.url?'<div><b>Submitted link</b><p>'+link(inputs.url,source.domain || inputs.url)+'</p><small>'+esc(inputs.link_error || source.note || '')+'</small></div>':'';
  return '<section class="news-brief"><div class="news-verdict"><div><small>NEWS VERIFICATION</small><h2>'+esc(r.verdict)+'</h2>'+
    '<p>'+esc(r.summary)+'</p></div><div class="brief-counts"><span><b>'+claims.length+'</b>'+(claims.length===1?'Claim':'Claims')+' checked</span><span><b>'+found+'</b>'+(found===1?'Citation':'Citations')+'</span>'+
    '</div></div>'+
    '<div class="brief-grid"><div><h3>Claim by claim</h3>'+
    (ev.coverage_limited?'<p>Partial coverage. Check extracted wording before relying on a claim rating.</p>':'')+
    (cards || '<p>Add a complete statement with the event, date or place to check.</p>')+'</div><aside><h3>Verification details</h3>'+
    '<div><b>'+(onlyFacts?'Geographic reference':!ev.live_requested?'Local comparison':ev.retrieval_status==='retrieval_failed'?'Search unavailable':'Publisher search')+'</b><p>'+
    esc(onlyFacts?'The place and stated fact were compared with the cited record.':
      ev.live_requested?(failed?failed+' provider requests failed. ':'')+'Factual verdicts require a matching review or a structured geographic record. Passage comparisons are estimates.':
      'Local facts are available. Enable published sources to search online.')+'</p>'+
    (ev.ai_review?'<small>'+reviewer+(ev.ai_review==='completed'?' review completed · '+esc(ev.ai_passages || 0)+(ev.ai_passages===1?' passage checked.':' passages checked.'):' review unavailable. Showing the original comparisons.')+'</small>':'')+'</div>'+
    (ev.live_requested && ev.providers?.length?'<details><summary>Search providers</summary>'+
      [...new Set(ev.providers.map(p=>p.provider))].map(name=>{
        const runs=ev.providers.filter(p=>p.provider===name);
        return '<p>'+esc(name)+' · '+runs.filter(p=>p.status==='ok').length+' of '+runs.length+' requests succeeded · '+runs.reduce((n,p)=>n+(p.count || 0),0)+' results</p>';
      }).join('')+'</details>':'')+
    origin+extractions+(leads?'<details><summary>Related links · '+(rows.length-used.size)+'</summary><p>These links did not establish the verdict.</p>'+leads+'</details>':'')+
    '</aside></div></section>';
}
