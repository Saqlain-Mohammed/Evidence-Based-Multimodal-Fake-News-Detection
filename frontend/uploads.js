// Both transports report bytes actually sent by the browser.
import { auth } from './account.js';

function transfer(url, body, headers, signal, onProgress) {
  return new Promise((resolve,reject) => {
    const xhr = new XMLHttpRequest();
    const abort = () => xhr.abort();
    if (signal.aborted) { reject(new Error('Upload canceled.')); return; }
    signal.addEventListener('abort', abort, {once:true});
    xhr.open('POST',url);
    for (const [name,value] of Object.entries(headers)) xhr.setRequestHeader(name,value);
    xhr.upload.onprogress = event => onProgress(event.lengthComputable ? event.loaded/event.total : null);
    xhr.upload.onload = () => onProgress(1);
    xhr.onloadend = () => signal.removeEventListener('abort',abort);
    xhr.onerror = () => reject(new Error('Upload connection failed. Try again.'));
    xhr.onabort = () => reject(new Error('Upload canceled.'));
    xhr.onload = () => {
      let data;
      try { data = JSON.parse(xhr.responseText); } catch {}
      if (xhr.status >= 200 && xhr.status < 300 && data) resolve(data);
      else {
        const guidance = {413:'This upload exceeds the request size limit. Choose a smaller file.',
          504:'Analysis timed out. Your selected file is ready to retry.'};
        reject(new Error(data?.detail || data?.message || guidance[xhr.status] || 'Upload failed (' + xhr.status + ').'));
      }
    };
    xhr.send(body);
  });
}

export async function submitFile(file, form, api, signal, progress) {
  const headers = auth.token ? {Authorization:'Bearer ' + auth.token} : {};
  if (!auth.config.supabase || !auth.token || file.size > 20_000_000) {
    form.set('file',file);
    return transfer('/api/v2/analyze',form,headers,signal,progress);
  }
  const {url,key} = auth.config.supabase;
  const name = auth.identity + '/' + crypto.randomUUID() + '.' + file.name.split('.').pop().toLowerCase();
  const bucket = url + '/storage/v1/object/claimven-inputs';
  const credentials = {...headers,apikey:key};
  try {
    await transfer(bucket + '/' + name,file,{...credentials,'Content-Type':'application/octet-stream'},signal,progress);
    form.set('storage_path',name);
    form.set('original_name',file.name);
    return await api('/analyze',{method:'POST',body:form,signal});
  } finally {
    const cleanup = await fetch(bucket,{method:'DELETE',headers:{...credentials,'Content-Type':'application/json'},
      body:JSON.stringify({prefixes:[name]})}).catch(() => null);
    if (!cleanup?.ok) console.warn('Private upload cleanup needs retry.');
  }
}
