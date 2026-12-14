import { $, esc, icon, icons, loadScript, renderStatus, store, toast } from './dom.js';

const defaults = { display_name:'', theme:'dark', complete_notice:false, save_history:true, live_evidence:false };
const dialog = $('account-dialog');
const body = $('account-body');
const menu = $('profile-menu');
const profileButton = $('profile-toggle');
const scheme = matchMedia('(prefers-color-scheme: light)');
let config = {}, client, session, localToken = store('veritas-local-token') || '';
let settings = { ...defaults };
let pendingPhone = '';
let changeHandler = () => {};
let accountTab = '';
let otpCreate = false;
let loadError = '';
let providers = {};

export const auth = {
  get config() { return config; },
  get settings() { return settings; },
  get identity() { return session?.user?.id || (config.local_token ? localToken : ''); },
  get allowed() { return config.supabase ? !!session : config.local_token ? !!localToken : true; },
  get token() { return session?.access_token || (config.local_token ? localToken : ''); },
  get ready() { return !loadError; },
  open: openAccount,
};

function applyTheme(preference) {
  const effective = preference === 'system' ? (scheme.matches ? 'light' : 'dark') : preference;
  document.documentElement.dataset.theme = effective;
  const toggle = $('theme-toggle');
  toggle.innerHTML = icon(effective === 'dark' ? 'sun' : 'moon');
  toggle.setAttribute('aria-label', 'Switch to ' + (effective === 'dark' ? 'light' : 'dark') + ' theme');
  document.querySelector('meta[name="theme-color"]').content = effective === 'dark' ? '#0B0D12' : '#f6f7f9';
}
function localSettings() {
  const savedTheme = store('veritas-theme');
  const theme = ['dark','light','system'].includes(savedTheme) ? savedTheme : defaults.theme;
  try { return { ...defaults, theme, ...JSON.parse(store('veritas-preferences') || '{}') }; }
  catch { return { ...defaults }; }
}
function setSettings(value) {
  settings = { ...defaults, ...value };
  store('veritas-theme', settings.theme);
  applyTheme(settings.theme);
}

async function saveSettings(value) {
  const next = { ...settings, ...value };
  if (session) {
    const response = await client.from('veritas_profiles').upsert({ ...next, user_id:session.user.id });
    if (response.error) throw response.error;
  } else {
    store('veritas-preferences', JSON.stringify(next));
  }
  setSettings(next);
  paintMenu();
  changeHandler(false);
}

function menuToggle(show) {
  menu.hidden = !show;
  profileButton.setAttribute('aria-expanded', String(show));
}
function profileName() {
  const user = session?.user;
  return settings.display_name || user?.user_metadata?.full_name || user?.email || user?.phone ||
    (config.local_token && localToken ? 'Local account' : 'Guest workspace');
}
function paintMenu() {
  profileButton.innerHTML = session ? esc(profileName().trim().charAt(0).toUpperCase()) : icon('user');
  const links = [
    !auth.allowed && ['signin','Sign in','user'],
    session && ['profile','Profile details','user'],
    session && ['security','Account & security','lock'],
    ['settings','Preferences & privacy','settings'],
    session && ['connected','Connected accounts','link'],
    (session || (config.local_token && localToken)) && ['logout','Sign out','logout'],
  ].filter(Boolean);
  menu.innerHTML = '<div class="menu-identity"><span class="menu-avatar">' + (session ? esc(profileName().slice(0,1).toUpperCase()) : icon('user')) + '</span><div><strong>'+esc(profileName())+'</strong>' +
    (session?.user?.email && profileName() !== session.user.email ? '<small>'+esc(session.user.email)+'</small>' : '')+'</div></div>' +
    (config.supabase && !session ? '<a href="#signup">'+icon('user')+'Create an account</a>' : '') +
    links.map(([tab,label,symbol]) => '<button type="button" data-account="' + tab + '">' + icon(symbol) + esc(label) + '</button>').join('') +
    '<a href="#history">' + icon('history') + 'Analysis history</a>';
}

function checkView(value, label, description, checked) {
  return '<label class="check-row"><input type="checkbox" name="' + value + '" ' + (checked ? 'checked' : '') +
    '><span><strong>' + label + '</strong><small>' + description + '</small></span></label>';
}
function field(label, name, type, auto, extra = '') {
  return '<label class="field">' + label + '<input type="' + type + '" name="' + name + '" autocomplete="' + auto + '" ' + extra + '></label>';
}
const accountStatus = '<p id="account-status" class="status" role="status" hidden></p>';
const action = (label, name, style = 'secondary') => '<button type="button" class="button ' + style + '" data-auth-action="' + name + '">' + label + '</button>';
const submit = label => '<button type="submit" class="button primary">' + label + '</button>';
const form = (kind, inner) => '<form class="form-stack" data-account-form="' + kind + '">' + inner + '</form>';

function accountContent(tab) {
  if (loadError) return '<p>' + esc(loadError) + '</p>';
  if (tab === 'settings') {
    return form('settings', '<label class="field">Theme<select name="theme">' +
      ['dark','light','system'].map(theme => '<option value="' + theme + '" ' + (settings.theme === theme ? 'selected' : '') + '>' + theme + '</option>').join('') +
      '</select></label>' +
      checkView('complete_notice','Completion notifications','Show an in-app notification when a report is ready.', settings.complete_notice) +
      (config.history_available === false ? '<p>Guest analyses are temporary. Download reports from the results page.</p>' :
        checkView('save_history','Save new analyses','Store report details in your history. Raw uploads are processed temporarily.', settings.save_history)) +
      checkView('live_evidence','Search published sources by default in News','Send claim queries from text, speech and screen captions to search providers.', settings.live_evidence) + submit('Save preferences'));
  }
  if (!client && config.local_token) {
    return form('token', field('Workspace access token','token','password','off','required') + submit('Connect'));
  }
  if (!client) return '<p>This is a local workspace. Account sign-in becomes available when Supabase is configured.</p>';
  if (tab === 'sms') {
    return form('verify-sms','<p>Enter the code sent to ' + esc(pendingPhone) + '.</p>' +
      field('SMS code','code','text','one-time-code','required inputmode="numeric" pattern="[0-9]{6,10}"') +
      submit('Verify phone') + action('Send a new code','resend-sms') + action('Use another phone','signin'));
  }
  if (tab === 'reset') {
    return form('reset', field('Email address','email','email','email','required') + submit('Send recovery email'));
  }
  if (tab === 'recover') {
    return form('password', field('New password','password','password','new-password','required minlength="8"') + submit('Save new password'));
  }
  if (tab === 'profile' && session) {
    return form('profile', '<p>' + esc(session.user.email || session.user.phone || '') + '</p>' +
      field('Display name','display_name','text','name','maxlength="80" value="' + esc(settings.display_name || session.user.user_metadata?.full_name) + '"') + submit('Save profile'));
  }
  if (tab === 'security' && session) {
    return '<p>Update your email, change your password, or close other sessions.</p>' +
      form('change-email', field('New email address','email','email','email','required') + submit('Request email change')) +
      action('Change password','recover') + action('Sign out other sessions','other-sessions');
  }
  if (tab === 'connected' && session) {
    const identities = session.user.identities || [];
    return '<ul>' + identities.map(item => '<li>' + esc(item.provider) + '</li>').join('') + '</ul>' +
      (identities.some(item => item.provider === 'google') ?
        (identities.length > 1 ? action('Disconnect Google','unlink-google') : '<p>Google is your only sign-in provider.</p>') :
        (providers.google ? action('Connect Google','link-google') : '')) +
      (config.dropbox_key ? '<p>Dropbox is connected per file through its chooser.</p>' : '');
  }
  const registering = tab === 'register';
  const phone = tab === 'phone' || tab === 'register-phone';
  const creating = registering || tab === 'register-phone';
  return (providers.google ? action('Continue with Google','google') : '') +
    '<div class="segmented"><button type="button" data-auth-action="' + (creating ? 'register' : 'signin') + '" aria-pressed="' + !phone + '">Email</button>' +
    (providers.phone ? '<button type="button" data-auth-action="' + (creating ? 'register-phone' : 'phone') + '" aria-pressed="' + phone + '">Phone</button>' : '') + '</div>' +
    (phone ? form(creating ? 'phone-create' : 'phone-login', field('Phone with country code','phone','tel','tel','required placeholder="+1 555 010 1234"') + submit('Send SMS code')) :
      form(registering ? 'register' : 'signin',
        field('Email address','email','email','email','required') +
        field('Password','password','password',registering ? 'new-password' : 'current-password',registering ? 'required minlength="8"' : 'required') +
        submit(registering ? 'Create account' : 'Sign in'))) +
    action(creating ? 'Already registered? Sign in' : 'Create an account', creating ? 'signin' : 'register') +
    (!creating && !phone ? action('Forgot password?','reset') : '');
}

const titles = { signin:'Welcome to ClaimVen', register:'Create your account', phone:'Sign in with phone', 'register-phone':'Register with phone',
  sms:'Verify your phone', reset:'Reset your password', recover:'Set a new password', settings:'Preferences & privacy',
  profile:'Profile details', security:'Account & security', connected:'Connected accounts' };

function openAccount(tab = 'signin') {
  menuToggle(false);
  if (client && ['register','signin'].includes(tab)) {
    if (dialog.open) dialog.close();
    location.hash = tab === 'register' ? 'signup' : 'login';
    return;
  }
  accountTab = tab;
  $('account-title').textContent = titles[tab] || 'Your account';
  body.innerHTML = accountContent(tab) + accountStatus;
  if (!dialog.open) dialog.showModal();
}
export function renderAuthPage(page, ready) {
  const host = $('auth-page-body');
  const registering = page === 'signup';
  $('auth-heading').textContent = registering ? 'Create your account.' : 'Welcome back.';
  $('auth-blurb').textContent = 'Keep your verification reports, evidence and account preferences in one private workspace.';
  if (!ready || !client || session) {
    host.innerHTML = !ready ? '<p role="status">Loading account services…</p>' : session ?
      '<h2>You are signed in</h2><p>'+esc(profileName())+'</p><a class="button primary" href="#history">Open your history</a>' :
      '<h2>Account service unavailable</h2><p>'+esc(loadError || 'This workspace needs a Supabase connection for sign-in.')+'</p>';
    return;
  }
  const heading = registering ? 'Sign up with email' : 'Sign in with email';
  const contact = field('Phone number (optional)','contact_phone','tel','tel','maxlength="28" placeholder="+91 98765 43210"');
  host.innerHTML = '<h2>'+heading+'</h2>'+form(registering?'register':'signin',
    (registering ? field('Full name','full_name','text','name','required maxlength="80"') : '') +
    field('Email address','email','email','email','required maxlength="254"') +
    (registering ? contact : '') + field('Password','password','password',registering?'new-password':'current-password',registering?'required minlength="8"':'required') +
    (registering ? '<small>Use at least eight characters. Verify your email to activate your account.</small>' : '') + submit(registering?'Create account':'Sign in')) +
    '<p class="status" data-page-status role="status" hidden></p><div class="auth-divider">or</div><button class="button secondary google-option" type="button" disabled>Continue with Google <small>Coming soon</small></button>' +
    (providers.phone ? action('Continue with phone','phone') : '') +
    (!registering ? action('Forgot password?','reset') : '') + '<p class="auth-switch">'+(registering?'Already have an account? <a href="#login">Sign in</a>':'New to ClaimVen? <a href="#signup">Create an account</a>')+'</p>';
}

function dismiss() {
  if (!dialog.open || dialog.classList.contains('closing')) return;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { dialog.close(); return; }
  dialog.classList.add('closing');
  setTimeout(() => { dialog.close(); dialog.classList.remove('closing'); }, 150);
}
function redirect(recovery = false) { return location.origin + '/' + (recovery ? '?recover=1' : ''); }
async function run(operation, trigger) {
  const status = trigger.closest('#auth-page-body')?.querySelector('[data-page-status]') || $('account-status');
  const originalText = trigger.textContent;
  trigger.disabled = true;
  trigger.setAttribute('aria-busy','true');
  if (trigger.type === 'submit') trigger.textContent = 'Please wait…';
  try { await operation(); }
  catch (error) {
    if (status) renderStatus(status, error.message || 'Account operation failed. Try again.');
    else toast(error.message || 'Account operation failed.');
  } finally { trigger.disabled = false; trigger.removeAttribute('aria-busy'); if (trigger.type === 'submit') trigger.textContent = originalText; }
}
function unwrap(response) { if (response.error) throw response.error; return response.data; }

const handlers = {
  settings: async data => {
    await saveSettings({theme:data.theme, complete_notice:!!data.complete_notice, save_history:!!data.save_history, live_evidence:!!data.live_evidence});
    toast('Preferences saved.');
  },
  token: async data => {
    const response = await fetch('/api/v2/history', { headers:{ Authorization:'Bearer ' + data.token.trim() } });
    if (!response.ok) throw new Error('The access token was not accepted.');
    localToken = data.token.trim();
    store('veritas-local-token', localToken);
    paintMenu();
    changeHandler(true);
    dismiss();
  },
  signin: async data => { unwrap(await client.auth.signInWithPassword(data)); dismiss(); if (location.hash === '#login') location.hash='history'; },
  register: async data => {
    const full_name = (data.full_name || '').trim();
    if (!full_name) throw new Error('Enter your full name.');
    const phone = (data.contact_phone || '').replace(/[\s()-]/g,'');
    if (phone && !/^\+?[1-9]\d{6,14}$/.test(phone)) throw new Error('Enter a valid phone number, including the country code.');
    const response = unwrap(await client.auth.signUp({email:data.email.trim(),password:data.password,
      options:{emailRedirectTo:redirect(),data:{full_name,...(phone ? {contact_phone:phone} : {})}}}));
    if (response.session) dismiss();
    else renderStatus($('auth-page-body').querySelector('[data-page-status]') || $('account-status'), 'Check your email for the confirmation link.');
  },
  'verify-sms': async data => {
    unwrap(await client.auth.verifyOtp({phone:pendingPhone, token:data.code, type:'sms'}));
    pendingPhone = '';
    dismiss();
  },
  reset: async data => {
    unwrap(await client.auth.resetPasswordForEmail(data.email,{redirectTo:redirect(true)}));
    renderStatus($('account-status'), 'If the address is registered, a recovery email will arrive shortly.');
  },
  password: async data => {
    unwrap(await client.auth.updateUser({password:data.password}));
    if (new URL(location.href).searchParams.has('recover')) history.replaceState(null,'','/' + location.hash);
    toast('Password updated.');
    dismiss();
  },
  'change-email': async data => {
    unwrap(await client.auth.updateUser({email:data.email}, {emailRedirectTo:redirect()}));
    renderStatus($('account-status'), 'Check your inboxes for confirmation instructions.');
  },
  profile: async data => {
    await saveSettings({display_name:data.display_name.trim()});
    toast('Profile saved.');
  },
};
async function sendSms(phone, create) {
  const normalized = phone.replace(/[\s()-]/g,'');
  if (!/^\+[1-9][0-9]{7,14}$/.test(normalized)) throw new Error('Enter a phone number with its country code.');
  unwrap(await client.auth.signInWithOtp({phone:normalized,options:{shouldCreateUser:create}}));
  pendingPhone = normalized;
  otpCreate = create;
  openAccount('sms');
}
handlers['phone-create'] = data => sendSms(data.phone,true);
handlers['phone-login'] = data => sendSms(data.phone,false);

const actions = {
  google: async () => unwrap(await client.auth.signInWithOAuth({provider:'google',options:{redirectTo:redirect()}})),
  'link-google': async () => unwrap(await client.auth.linkIdentity({provider:'google',options:{redirectTo:redirect()}})),
  'unlink-google': async () => {
    if (!confirm('Disconnect Google from this account?')) return;
    const identity = session.user.identities.find(item => item.provider === 'google');
    unwrap(await client.auth.unlinkIdentity(identity));
    unwrap(await client.auth.refreshSession());
    openAccount('connected');
  },
  'other-sessions': async () => {
    unwrap(await client.auth.signOut({scope:'others'}));
    toast('Other sessions signed out.');
  },
  'resend-sms': async () => { await sendSms(pendingPhone,otpCreate); renderStatus($('account-status'),'A new code was requested.'); },
};

async function removeExpiredUploads(owner) {
  const bucket = client.storage.from('claimven-inputs');
  const {data,error} = await bucket.list(owner,{limit:100,sortBy:{column:'created_at',order:'asc'}});
  if (error || session?.user?.id !== owner) return;
  const expired = data.filter(file => Date.parse(file.created_at) < Date.now()-24*60*60*1000);
  if (expired.length) await bucket.remove(expired.map(file => owner + '/' + file.name));
}

async function setSession(next, event) {
  const changed = session?.user?.id !== next?.user?.id;
  const initial = event === 'INITIAL_SESSION';
  session = next;
  if (changed || initial) {
    setSettings(localSettings());
    paintMenu();
    changeHandler(true);
    const current = next?.user?.id;
    if (current) {
      removeExpiredUploads(current).catch(() => {});
      const result = await client.from('veritas_profiles').select('display_name,theme,complete_notice,save_history,live_evidence').maybeSingle();
      if (session?.user?.id !== current) return;
      if (!result.error && result.data) setSettings(result.data);
      if (result.error) toast('Account preferences could not be loaded.');
    }
  }
  paintMenu();
  changeHandler(false);
  if (event === 'PASSWORD_RECOVERY' || (next && new URL(location.href).searchParams.has('recover'))) openAccount('recover');
  else if (event === 'SIGNED_IN' && ['signin','register','phone','register-phone','sms'].includes(accountTab)) dismiss();
}

export async function initAccount(onChange) {
  changeHandler = onChange;
  settings = localSettings();
  applyTheme(settings.theme);
  icons(document);
  profileButton.onclick = () => menuToggle(menu.hidden);
  document.addEventListener('click', event => {
    if (!event.target.closest('.account-anchor')) menuToggle(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !menu.hidden) { menuToggle(false); profileButton.focus(); }
  });
  scheme.addEventListener('change', () => applyTheme(settings.theme));
  $('theme-toggle').onclick = async () => {
    const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(theme);
    store('veritas-theme',theme);
    try { await saveSettings({theme}); }
    catch { toast('Theme changed on this device. Sync is unavailable.'); }
  };
  menu.onclick = event => {
    const button = event.target.closest('[data-account]');
    if (!button) { menuToggle(false); return; }
    if (button.dataset.account !== 'logout') { openAccount(button.dataset.account); return; }
    run(async () => {
      if (session) unwrap(await client.auth.signOut({scope:'local'}));
      localToken = '';
      store('veritas-local-token','');
      menuToggle(false);
      paintMenu();
      if (!client) changeHandler(true);
      toast('Signed out.');
    }, button);
  };
  dialog.querySelector('[data-close]').onclick = dismiss;
  dialog.addEventListener('cancel', event => { event.preventDefault(); dismiss(); });
  for (const panel of [body,$('auth-page-body')]) {
    panel.addEventListener('submit', event => {
      const kind = event.target.dataset.accountForm;
      if (!kind) return;
      event.preventDefault();
      run(() => handlers[kind](Object.fromEntries(new FormData(event.target))), event.submitter);
    });
    panel.onclick = event => {
      const button = event.target.closest('[data-auth-action]');
      if (!button) return;
      const operation = actions[button.dataset.authAction];
      if (operation) run(operation,button);
      else openAccount(button.dataset.authAction);
    };
  }
  try {
    const response = await fetch('/api/config', {cache:'no-store'});
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Account configuration could not be loaded.');
    config = data;
    if (config.supabase) {
      await loadScript('/static/vendor/supabase-2.119.2.js');
      client = window.supabase.createClient(config.supabase.url,config.supabase.key,{auth:{flowType:'pkce'}});
      fetch(config.supabase.url + '/auth/v1/settings',{headers:{apikey:config.supabase.key}})
        .then(response => response.ok ? response.json() : {}).then(settings => {
          providers = settings.external || {};
          if (dialog.open && ['signin','connected','register'].includes(accountTab) && !body.querySelector('input:focus')) openAccount(accountTab);
        }).catch(() => {});
      client.auth.onAuthStateChange((event,next) => {
        setTimeout(() => setSession(next,event).catch(() => toast('Account state could not be refreshed.')),0);
      });
    }
    if (config.dropbox_key) {
      loadScript('https://www.dropbox.com/static/api/2/dropins.js',{
        id:'dropboxjs', referrerPolicy:'strict-origin-when-cross-origin',
        attributes: {'data-app-key':config.dropbox_key},
      }).catch(() => {});
    }
  } catch (error) { loadError = error.message; }
  paintMenu();
}
