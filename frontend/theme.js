(() => {
  let mode = 'dark';
  try { mode = localStorage.getItem('veritas-theme') || mode; } catch {}
  document.documentElement.dataset.theme =
    mode === 'system' ? (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark') :
      mode === 'light' ? 'light' : 'dark';
})();
