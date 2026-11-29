const paths = {
  scan:'M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m8 0h4a1 1 0 0 0 1-1v-4M7 12h10',
  layers:'m12 3 9 5-9 5-9-5 9-5m-9 9 9 5 9-5M3 16l9 5 9-5',
  news:'M5 4h15v15a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8h3m0-4v15a2 2 0 0 0 2 2M9 8h7m-7 4h7m-7 4h7',
  text:'M4 5V3h16v2M12 3v18m-4 0h8M4 10h3M4 14h3',
  image:'M3 3h18v18H3V3m0 14 6-6 5 5 3-3 4 4M16 7h.01',
  video:'M3 5h13v14H3V5m13 5 5-3v10l-5-3',
  audio:'M3 10v4m4-8v12m5-16v20m5-16v12m4-8v4',
  link:'m10 13 4-4m-6 7-1 1a4 4 0 0 1-6-6l5-5a4 4 0 0 1 6 0m0 2 1-1a4 4 0 0 1 6 6l-5 5a4 4 0 0 1-6 0',
  upload:'M12 16V3m-5 5 5-5 5 5M4 16v5h16v-5',
  download:'M12 3v13m-5-5 5 5 5-5M4 17v4h16v-4',
  arrow:'M4 12h15m-6-6 6 6-6 6',
  'arrow-up':'M6 18 18 6M7 6h11v11',
  sun:'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Z',
  moon:'M21 12a9 9 0 1 1-9-9 7 7 0 0 0 9 9Z',
  user:'M16 8a4 4 0 1 0-8 0 4 4 0 0 0 8 0ZM4 21v-2a5 5 0 0 1 5-5h6a5 5 0 0 1 5 5v2',
  close:'m6 6 12 12M6 18 18 6',
  evidence:'M5 3h9l5 5v13H5V3m9 0v6h5M8 14l2 2 4-4',
  media:'M4 4h16v13H4zM8 21h8m-5-13 5 2.5-5 2.5V8',
  lock:'M6 10h12v11H6V10m3 0V6a3 3 0 0 1 6 0v4m-3 4v3',
  history:'M3 11a9 9 0 1 1 2.6 7M3 4v7h7m2-4v5l3 2',
  logout:'M11 4H4v16h7m3-12 4 4-4 4m-5-4h10',
};
export const $ = id => document.getElementById(id);
export const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({
  '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;',
})[char]);
export function safeLink(value) {
  try {
    const url = new URL(value);
    return ['http:', 'https:'].includes(url.protocol) ? esc(url.href) : '';
  } catch { return ''; }
}
export function icon(name) {
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' +
    (paths[name] || paths.scan) + '"/></svg>';
}
export function icons(root = document) {
  root.querySelectorAll('[data-icon]').forEach(el => { el.innerHTML = icon(el.dataset.icon); });
}
export function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch {}
  return null;
}
export function renderStatus(element, message) {
  element.textContent = message;
  element.hidden = !message;
}
let toastTimer;
export function toast(text) {
  clearTimeout(toastTimer);
  renderStatus($('toast'), text);
  toastTimer = setTimeout(() => renderStatus($('toast'), ''), 4600);
}
export function loadScript(src, {attributes = {}, ...options} = {}) {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = src;
    Object.assign(script, options);
    for (const [name, value] of Object.entries(attributes)) script.setAttribute(name,value);
    script.onload = resolve;
    script.onerror = () => { script.remove(); reject(new Error('The integration failed to load. Try again.')); };
    document.head.append(script);
  });
}
