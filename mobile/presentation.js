// Presentation adapter used only by the installed app. Never served to web users.
const mobileCss = `
html { font-size:16px; scroll-padding-top:16px; }
body { padding:0!important; background:var(--bg); -webkit-tap-highlight-color:transparent; }
.site-header,.site-footer,.skip,#home-view { display:none!important; }
main { padding:0!important; }
.shell,.workspace,.workspace:has(.dashboard-report) { width:100%!important; max-width:720px; margin:0 auto!important; padding:16px!important; }
.intake-layout { display:flex!important; flex-direction:column; gap:16px; }
.intake-layout>* { width:100%; min-width:0; }
.intake-intro { padding:0!important; background:none!important; border:0!important; gap:16px; }
.intake-heading { gap:10px; }
#intake-icon { width:40px; height:40px; border-radius:12px; }
.intake-heading h1 { font-size:23px; letter-spacing:-.5px; }
.intake-heading p { font-size:14px; line-height:1.5; }
#detector-tabs { width:100%; background:var(--surface); padding:5px; border-radius:16px; }
#detector-tabs a { min-height:50px; border-radius:12px; flex-direction:column; font-size:13px; gap:4px; }
.composer { border-radius:20px!important; padding:16px!important; box-shadow:none!important; }
.input-tabs:not([hidden]) { display:grid!important; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; background:transparent; padding:0 0 12px; }
.input-tabs button { min-height:48px; border:1px solid var(--edge); border-radius:12px; }
input:not([type=checkbox]):not([type=radio]):not([type=file]),select,textarea { font-size:16px!important; border-radius:12px!important; }
button,.button,summary { touch-action:manipulation; min-height:48px; }
textarea[required] { min-height:170px!important; }
.intake-layout .drop-zone { display:flex; min-height:190px; flex-direction:column; justify-content:center; align-items:center; text-align:center; border-radius:16px; gap:12px; }
.upload-icon { width:56px; height:56px; border-radius:18px; }
.run-button { min-height:54px; border-radius:14px!important; margin-top:16px; }
.recent-reports { border-radius:16px!important; padding:16px!important; }
.report-preview { display:none; }
.dashboard-report .verdict-banner,.dashboard-report .report-mosaic,.dashboard-report .model-row,.dashboard-report .context-row,.dashboard-report .bottom-row { display:grid!important; grid-template-columns:minmax(0,1fr)!important; gap:14px; }
.dashboard-report .verdict-banner { padding:20px; }
.dashboard-report .verdict .finding-value { font-size:30px; }
.quick-take { padding:16px 0 0; border-left:0; border-top:1px solid var(--edge); }
.dashboard-report .board-card { border-radius:18px; }
.dashboard-report .image-facts { grid-template-columns:minmax(0,1fr); gap:10px; }
.dashboard-report .image-facts .evidence-card { padding:14px; }
.history-filters { display:grid; grid-template-columns:1fr; }
.resource-heading h1 { font-size:26px; }
.auth-workspace { display:block; border:0; border-radius:0; }
.auth-workspace[hidden] { display:none!important; }
.auth-intro { padding:8px 4px 16px!important; }
.auth-intro h1 { font-size:28px; }
.auth-illustration,.auth-intro .text-link { display:none; }
.auth-form-panel { padding:16px!important; border:1px solid var(--edge); border-radius:20px; }
#account-dialog { width:calc(100% - 16px); max-height:90dvh; border-radius:24px; padding:20px; }
body[data-native-account=true] main { display:none!important; }
body[data-native-account=true] .site-header { display:block!important; position:static; background:none; border:0; padding:16px; width:100%; margin:0; }
body[data-native-account=true] .header-inner { display:block; padding:0!important; background:none; border:0; box-shadow:none; }
body[data-native-account=true] .header-inner>.brand,body[data-native-account=true] .main-nav,body[data-native-account=true] #theme-toggle,body[data-native-account=true] #profile-toggle { display:none!important; }
body[data-native-account=true] .header-actions,body[data-native-account=true] .account-anchor { display:block; width:100%; justify-self:stretch; }
body[data-native-account=true] #profile-menu { display:grid!important; position:static; width:100%; border-radius:20px; padding:12px; box-shadow:none; animation:none!important; transform:none!important; opacity:1!important; }
body[data-native-account=true] #profile-menu button,body[data-native-account=true] #profile-menu>a { display:flex; align-items:center; gap:12px; padding:16px; min-height:56px; border-radius:12px; }
body[data-native-account=true] .menu-identity { padding:16px; margin-bottom:8px; }
@media(prefers-reduced-motion:reduce) { *,*::before,*::after { animation:none!important; transition:none!important; scroll-behavior:auto!important; } }
`;

function createBridge(origin) {
  return `(() => {
    if (location.origin !== ${JSON.stringify(origin)} || window.claimVenMobileReady) return;
    window.claimVenMobileReady = true;
    const style = document.createElement('style');
    style.id = 'claimven-native-presentation';
    style.textContent = ${JSON.stringify(mobileCss)};
    document.head.appendChild(style);
    const touchCopy = () => {
      const label = document.querySelector('.upload-copy strong');
      if(label?.textContent === 'Choose or drop files') label.textContent = 'Tap to choose a file';
    };
    new MutationObserver(touchCopy).observe(document.getElementById('input-fields'), {childList:true,subtree:true});
    touchCopy();
    const send = (type, data = {}) => window.ReactNativeWebView.postMessage(JSON.stringify({type, ...data}));
    const theme = () => send('theme', {value: document.documentElement.dataset.theme});
    new MutationObserver(theme).observe(document.documentElement, {attributes:true, attributeFilter:['data-theme']});
    theme();
    window.claimVenCommand = ({type, route}) => {
      if(type === 'theme') { document.getElementById('theme-toggle')?.click(); return; }
      document.body.dataset.nativeAccount = type === 'account' ? 'true' : 'false';
      if(type === 'account') { window.scrollTo(0,0); return; }
      if(route && /^#(news|ai\\/(text|image|video|audio)|history|models|datasets|login|signup)$/.test(route) && location.hash !== route) location.hash = route;
    };
    window.addEventListener('hashchange', () => {
      document.body.dataset.nativeAccount = 'false';
      send('route', {value:location.hash});
    });
    window.claimVenBack = () => {
      const dialog = document.querySelector('dialog[open]');
      if(dialog) { dialog.querySelector('[data-close]')?.click(); return; }
      send('back');
    };
    const click = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function() {
      if(!/^claimven-[a-f0-9]{32}\\.json$/.test(this.download) || !this.href.startsWith('blob:')) return click.call(this);
      const name = this.download;
      fetch(this.href).then(r => r.blob()).then(async blob => {
        if(blob.size > 10000000) throw new Error('Report exceeds export size');
        send('report', {name, payload:await blob.text()});
      }).catch(() => send('export-error'));
    };
    send('ready');
  })(); true;`;
}
module.exports = {mobileCss, createBridge};
