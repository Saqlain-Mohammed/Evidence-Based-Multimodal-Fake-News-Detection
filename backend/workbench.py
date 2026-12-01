"""Honest, modality-specific research workbench API. Legacy demo heads are excluded."""
from accounts import OWNER
import cloud_accounts
import asyncio
import base64
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import logging
from contextlib import contextmanager
import io
import ipaddress
import json
from mimetypes import guess_extension
import os
from pathlib import Path
import re
import socket
import sqlite3
import tempfile
import time
from urllib.parse import urlparse, quote, unquote, urljoin
import uuid
import xml.etree.ElementTree as ET
from zipfile import BadZipFile

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import requests
import urllib3
from report_assistant import context_for, follow_up

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
router = APIRouter(prefix="/api/v2")
JOBLIB_TASKS = {'fake_news', 'ai_text', 'paired_news', 'voice_conversion', 'video_edits', 'audio_edits'}
TASKS = {
    'paired_news': ('Title and image context', 'Fakeddit paired subset', 'text + image'),
    'fake_news': ('News credibility', 'WELFake + LIAR cross-domain evaluation', 'text'),
    'ai_text': ('AI text', 'HC3 English', 'text'),
    'image_ai': ('AI image', 'CIFAKE', 'image'),
    'image_manipulation': ('Image manipulation', 'CASIA v2 / IMD2020', 'image'),
    'video': ('Deepfake video', 'FaceForensics++ / Celeb-DF v2', 'video'),
    'voice_conversion': ('Voice conversion', 'ASVspoof 2019 LA voice conversion subset', 'audio'),
    'video_edits': ('Video frame deletion', 'CSVTED', 'video'),
    'audio_edits': ('Partial speech editing', 'PartialSpoof', 'audio'),
    'audio': ('Synthetic audio', 'ASVspoof 2019 LA / 2021 DF', 'audio'),
}
MAX_BYTES = 30 * 1024 * 1024
DOCUMENT_TYPES = {'.txt', '.md', '.docx', '.pdf'}
IMAGE_TYPES = {'.png', '.jpg', '.jpeg', '.webp'}
AUDIO_TYPES = {'.m4a', '.wav', '.flac', '.ogg'}
VIDEO_TYPES = {'.mp4', '.webm', '.avi', '.mov'}
FILE_TYPES = DOCUMENT_TYPES | IMAGE_TYPES | AUDIO_TYPES | VIDEO_TYPES
MEDIA_LOCK = threading.Lock()
ANALYSIS_SLOTS = asyncio.Semaphore(2)
DB = Path(os.environ.get('VERITAS_REPORTS_FILE') or ROOT / 'data' / 'workbench.sqlite3').resolve()


def direct_upload_limit():
    return 4_000_000 if cloud_accounts.on_vercel() else MAX_BYTES


def connection():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.execute('CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, created TEXT, mode TEXT, title TEXT, result TEXT)')
    c.execute("CREATE TABLE IF NOT EXISTS report_owners(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
    return c

def uses_joblib(task):
    if task in {'audio','image_manipulation','video'}:
        path = ROOT/'models/public'/task/'report.json'
        return path.exists() and json.loads(path.read_text(encoding='utf-8')).get('artifact_format') == 'joblib'
    return task in JOBLIB_TASKS


def registry():
    rows = []
    for key, (name, data, modality) in TASKS.items():
        folder = ROOT / 'models/public' / key
        artifact = folder / ('model.joblib' if uses_joblib(key) else 'model.pt')
        report = None
        if (folder / 'report.json').exists():
            report = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
        active = artifact.exists() and report is not None
        if key == 'ai_text' and report and (folder / 'transfer_eval.json').exists():
            report['transfer'] = json.loads((folder / 'transfer_eval.json').read_text(encoding='utf-8'))
        comparison = folder / 'candidate_evaluation.json'
        if report and comparison.exists():
            report['candidate_evaluation'] = json.loads(comparison.read_text(encoding='utf8'))
        cross = folder / 'cross_domain.json'
        rows.append({'id': key, 'name': name, 'modality': modality, 'dataset': report.get('dataset',data) if active else data,
            'status': 'ready' if active else 'training_required', 'report': report if active else None,
            'cross_domain': json.loads(cross.read_text(encoding='utf-8')) if active and cross.exists() else None})
    return rows

@lru_cache(maxsize=16)
def load_artifact(task, modified):
    folder = ROOT / 'models/public' / task
    if uses_joblib(task):
        import joblib
        return joblib.load(folder / 'model.joblib')
    import torch
    from training.scratch_models import ImageCNN, AudioCNN, VideoCNN
    torch.set_num_threads(4)
    blob = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    cls = AudioCNN if task == 'audio' else VideoCNN if task == 'video' else ImageCNN
    model = cls(); model.load_state_dict(blob['state_dict']); model.eval()
    return model, blob

def artifact(task):
    folder = ROOT / 'models/public' / task
    p = folder / ('model.joblib' if uses_joblib(task) else 'model.pt')
    if not p.exists() or not (folder / 'report.json').exists():
        return None
    return load_artifact(task, p.stat().st_mtime_ns)

def warm_models():
    for task in TASKS:
        artifact(task)


def unavailable(task, reason=None):
    return {'id':task, 'name':TASKS[task][0], 'status':'unavailable', 'probability':None,
        'verdict':'Training required', 'explanation':reason or f'No real-data checkpoint for {TASKS[task][0]}. Run the separate training pipeline with the documented dataset.'}

def signal(task, probability, explanation, **extra):
    p = float(probability)
    verdict = 'Higher risk' if p >= .65 else 'Lower risk' if p <= .35 else 'Inconclusive'
    return {'id':task, 'name':TASKS[task][0], 'status':'analyzed', 'probability':round(p,4),
        'verdict':verdict, 'explanation':explanation, **extra}

def text_signal(task, text):
    blob = artifact(task)
    if blob is None: return unavailable(task)
    minimum = 80 if task == 'fake_news' else 20
    if len(text.split()) < minimum:
        return {'id':task,'name':TASKS[task][0],'status':'insufficient_input','probability':None,
            'verdict':'More text needed','explanation':f'Provide at least {minimum} words. This model was trained on {"articles, not short factual claims" if task == "fake_news" else "passages"}.'}
    if task == 'ai_text':
        letters = [c for c in text if c.isalpha()]
        if not letters or sum(c.isascii() for c in letters) < len(letters) / 2:
            return {'id':task, 'name':TASKS[task][0], 'status':'unsupported_input',
                    'probability':None, 'verdict':'English prose required',
                    'explanation':'This model was evaluated on English prose. Submit an English passage.'}
    model = blob['model']
    p = model.predict_proba([text])[0][list(model.classes_).index(1)]
    note = ('A learned article-pattern score. It does not prove that a claim is false.' if task=='fake_news' else
        'A learned writing-pattern score from HC3. AI authorship is uncertain; this is not evidence of misconduct.')
    passages = []
    if task == 'ai_text':
        blocks = re.findall(r'(?:\S+\s+){19}\S+(?:\s+\S+){0,39}', text)[:8]
        if blocks:
            scores = model.predict_proba(blocks)[:, list(model.classes_).index(1)]
            passages = [{'text': block.strip(), 'probability': round(float(score), 4)}
                        for block, score in zip(blocks, scores)]
    # Word features are the first block of the fitted word/character union.
    pipeline = model.estimator.estimator
    vectorizer = dict(pipeline['features'].transformer_list)['word']
    words = vectorizer.transform([text]).tocoo()
    contributions = words.data * pipeline['classifier'].coef_[0, words.col]
    names = vectorizer.get_feature_names_out()
    terms = [str(names[words.col[i]]) for i in np.argsort(-contributions)[:4] if contributions[i] > 0]
    return signal(task, p, note, influential_terms=terms, **({'passages': passages} if task == 'ai_text' else {}))

def image_tensor(raw, size):
    import torch
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        a = np.asarray(im.convert('RGB').resize((size,size))).copy()
    return torch.from_numpy(a).permute(2,0,1).unsqueeze(0).float()/255

def image_signal(task, raw):
    # Grad-CAM installs hooks on the shared model. Serialize to keep requests isolated.
    with MEDIA_LOCK:
        return _image_signal(task, raw)

def _image_signal(task, raw):
    loaded=artifact(task)
    if loaded is None: return unavailable(task)
    import torch
    if isinstance(loaded,dict):
        from training.forensic_features import features
        decision=loaded['classifier'].decision_function(features(raw).reshape(1,-1)).reshape(-1,1)
        p=loaded['calibration'].predict_proba(decision)[0,1]
        return signal(task,p,'Experimental CASIA compression and residual score. Historical file processing can influence this result.',verdict='Experimental score',**mask_overlay(task,raw))
    model, blob = loaded
    x = image_tensor(raw,blob.get('size',32))
    with torch.inference_mode():
        logits = model(x)
        if task == 'image_ai':
            logits = (logits + model(x.flip(-1))) / 2
        p = (logits/blob.get('temperature',1.)).sigmoid().item()
    # Grad-CAM of the positive-class logit, never labelled a tamper mask.
    capture={}
    def hook(module, inputs, output):
        capture['features']=output
        output.register_hook(lambda grad: capture.update(grad=grad))
    handle=model.features.register_forward_hook(hook)
    try:
        model.zero_grad(); model(x.requires_grad_(True)).sum().backward()
        f,g=capture['features'],capture['grad']
        cam=(f*g.mean((2,3),keepdim=True)).sum(1).relu()[0].detach().numpy()
        cam=cam/(cam.max()+1e-8)
        original=Image.open(io.BytesIO(raw)).convert('RGB'); original.thumbnail((640,640))
        heat=np.asarray(Image.fromarray(np.uint8(cam*255)).resize(original.size))/255
        pixels=np.asarray(original).astype(float)
        overlay=np.stack([np.full_like(heat,245),170*(1-heat),30*(1-heat)],axis=-1)
        alpha=heat[...,None]*.5
        output=Image.fromarray(np.uint8(pixels*(1-alpha)+overlay*alpha)); buf=io.BytesIO(); output.save(buf,format='PNG')
        encoded='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
    finally:
        handle.remove(); model.zero_grad()
    localization = mask_overlay(task, raw)
    return signal(task,p,'Attention for the original view is shown below. It is not a localized proof of manipulation. CIFAKE AI detection is limited to its historical 32×32 benchmark.' if task=='image_ai' else 'Binary manipulation risk; attention is not a forensic tamper mask.',
        heatmap=encoded, heatmap_label='Positive-class Grad-CAM attention',**({'verdict':'Experimental score'} if task=='image_manipulation' else {}),**localization)

def mask_overlay(task, raw):
    localization = {}
    mask_path = ROOT/'models/public/tamper_mask/model.joblib'
    if task == 'image_manipulation' and mask_path.exists():
        from training.mask_features import pixels as mask_pixels
        mask_model = load_pixel_model(mask_path.stat().st_mtime_ns)
        scores = mask_model['model'].predict_proba(mask_pixels(raw))[:,1]
        region = scores.reshape(64,64) >= mask_model['threshold']
        with Image.open(io.BytesIO(raw)) as im:
            display=im.convert('RGB')
        display.thumbnail((640,640))
        alpha = Image.fromarray(np.uint8(region)*130).resize(display.size,Image.Resampling.NEAREST)
        display.paste((210,60,65),(0,0,display.width,display.height),alpha)
        image_bytes=io.BytesIO();display.save(image_bytes,format='JPEG',quality=82)
        localization={'mask_overlay':'data:image/jpeg;base64,'+base64.b64encode(image_bytes.getvalue()).decode(),
                      'highlighted_fraction':float(region.mean()),
                      'mask_note':'Experimental mask trained on CASIA pixel annotations. Mean overlap with true regions was 4.66% on CASIA test images. Use only as an exploratory visualization.'}
    return localization


@lru_cache(maxsize=1)
def load_pixel_model(modified):
    import joblib
    return joblib.load(ROOT/'models/public/tamper_mask/model.joblib')


def paired_news_signal(text, raw):
    from training.paired_features import image_features, paired_features
    model = artifact('paired_news')
    if model is None:
        return unavailable('paired_news')
    title = re.split(r'(?<=[.!?])\s+|\n+', text.strip(), maxsplit=1)[0][:1000]
    features = paired_features(model, [title], [image_features(raw)])
    decision = model['classifier'].decision_function(features).reshape(-1, 1)
    score = model['calibration'].predict_proba(decision)[0, 1]
    return signal('paired_news', score, 'Joint title/image model trained on historical Reddit categories including satire. This estimates a dataset label, not factual truth.', compared_title=title)


def edit_signal(path, task):
    model=artifact(task)
    if model is None:
        return unavailable(task)
    if task=='video_edits':
        from training.deletion_features import transitions,candidates
        x,fps=transitions(path)
        scores=model['classifier'].predict_proba(x)[:,1]
        value=scores.max()
        locations={'candidate_seconds':candidates(scores,model['threshold'],fps)}
        note='Candidate frame deletion boundaries for manual inspection. The default clip threshold flagged all five original test clips. Ordinary cuts can also produce abrupt changes.'
    else:
        from training.splice_features import windows,clip_score,intervals
        x,duration=windows(path)
        scores=model['classifier'].predict_proba(x)[:,1]
        value=clip_score(scores)
        locations={'candidate_intervals':intervals(scores,model['threshold'],duration)}
        note='Candidate synthetic speech intervals at 160 ms resolution. The model examines up to two minutes.'
    probability=model['calibration'].predict_proba([[value]])[0,1]
    return signal(task,probability,note,verdict='Experimental score',**locations)


def video_signal(path):
    loaded=artifact('video')
    if loaded is None: return unavailable('video')
    import torch
    from training.temporal_features import describe, temporal_changes
    if hasattr(loaded,'predict_proba'):
        frames,times=decode_video(path)
        p=loaded.predict_proba(describe(frames).reshape(1,-1))[0,1]
    else:
        model,blob=loaded
        frames,times=decode_video(path,blob.get('frames',16),blob.get('size',64))
        with torch.inference_mode():
            batch = frames.unsqueeze(0)
            logits = (model(batch) + model(batch.flip(-1))) / 2
            p = (logits/blob.get('temperature',1)).sigmoid().item()
    return signal('video',p,'Experimental video model. The two-view UADFV detector classified 6 of 10 held-out clips correctly. Sampled times describe coverage, not proven tampering timestamps.',sampled_seconds=times,visual_changes=temporal_changes(frames,times),verdict='Experimental score')

def decode_video(path, count=16, size=64):
    import cv2, torch
    cap=cv2.VideoCapture(str(path))
    try:
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS)
        if n<2 or fps<=0: raise ValueError('Video has no decodable frame sequence.')
        positions=np.linspace(0,n-1,count,dtype=int); frames={}; times=[]
        for index in positions:
            if index not in frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError('Unable to decode the selected video frames.')
                frames[index] = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (size, size))
            times.append(round(float(index / fps), 2))
        samples = np.stack([frames[index] for index in positions])
        return torch.from_numpy(samples).permute(0, 3, 1, 2).contiguous().float().div_(255), times
    finally: cap.release()

def decode_audio(path, seconds=6, start=0):
    import soundfile as sf, torch
    from scipy.signal import resample_poly
    from math import gcd
    info=sf.info(str(path))
    a,sr=sf.read(str(path),start=int(start*info.samplerate),frames=info.samplerate*seconds,dtype='float32',always_2d=True)
    a=a.mean(1)
    if not len(a): raise ValueError('Audio is empty.')
    if sr!=16000:
        factor=gcd(sr,16000); a=resample_poly(a,16000//factor,sr//factor)
    length=16000*seconds; a=np.pad(a[:length],(0,max(0,length-len(a))))
    t=torch.from_numpy(a.copy()); spec=torch.stft(t,n_fft=512,hop_length=160,window=torch.hann_window(512),return_complex=True).abs().log1p()
    spec=((spec-spec.mean())/(spec.std()+1e-6)).unsqueeze(0).unsqueeze(0)
    spec=torch.nn.functional.interpolate(spec,size=(128,192),mode='bilinear',align_corners=False)[0]
    return spec, min(info.duration-start,seconds)

def audio_signals(path):
    from transcription import transcript
    loaded=artifact('audio')
    conversion=artifact('voice_conversion')
    if loaded is None and conversion is None:
        return unavailable('audio'), None
    import torch
    import soundfile as sf
    from training.audio_features import spectral_features
    total = sf.info(str(path)).duration
    end_start = max(0, total - 6)
    starts = sorted({0, end_start / 2, end_start}) if total >= 12 else [0]
    windows = []
    first = None
    for start in starts:
        a, duration = decode_audio(path, start=start)
        usable = duration >= .5 and torch.isfinite(a).all() and torch.count_nonzero(a) > 0
        p = None
        if usable and loaded is not None:
            if isinstance(loaded, dict):
                features = spectral_features(a.unsqueeze(0).numpy())
                z = loaded['classifier'].decision_function(features).reshape(-1,1)
                p = float(loaded['calibration'].predict_proba(z)[0,1])
            else:
                model, blob = loaded
                with torch.inference_mode():
                    p = (model(a.unsqueeze(0))/blob.get('temperature',1)).sigmoid().item()
        windows.append(dict(start_seconds=round(start,3), end_seconds=round(start+duration,3), probability=p))
        if usable and first is None:
            first = (start, duration, a, p)
    if first is None:
        return dict(id='audio', name=TASKS['audio'][0], status='insufficient_input', probability=None,
                    verdict='More speech needed', windows=windows,
                    explanation='The sampled audio is silent, invalid, or shorter than half a second. Upload a clear speech excerpt.'), None
    start, duration, a, p = first
    conversion_result = None
    if conversion is not None:
        features = spectral_features(a.unsqueeze(0).numpy())
        z = conversion['classifier'].decision_function(features).reshape(-1,1)
        score = conversion['calibration'].predict_proba(z)[0,1]
        conversion_result = signal('voice_conversion',score,
            'Experimental human-source voice conversion score. This cannot identify an impersonated speaker.',
            verdict='Experimental score')
    if loaded is None:
        return unavailable('audio'), conversion_result
    report=json.loads((ROOT/'models/public/audio/report.json').read_text(encoding='utf-8'))
    scope=report.get('evaluation_scope','unknown')
    with sf.SoundFile(str(path)) as recording:
        recording.seek(int(start * recording.samplerate))
        samples = recording.read(min(recording.frames, 6 * recording.samplerate),
                                 dtype='float32', always_2d=True).mean(axis=1)
    peaks = np.array([np.max(np.abs(chunk)) for chunk in np.array_split(samples, min(len(samples), 96))])
    waveform = np.round(peaks / max(.001, float(peaks.max())), 3).tolist()
    scope_note=' Development model: only an internal speaker split of the original training partition has been evaluated; official unseen-attack evaluation is pending.' if scope=='internal-training-partition-only' else ''
    return signal('audio',p,'Speech spoofing score for the first usable sampled window. Binary training cannot identify a speaker, distinguish cloning from synthesis, or prove a splice.'+scope_note,analyzed_seconds=duration,start_seconds=start,windows=windows,evaluation_scope=scope,
        transcript=transcript(path),waveform=waveform), conversion_result

def public_destination(url):
    p=urlparse(url)
    if p.scheme not in ('http','https') or not p.hostname or p.username or p.password:
        raise ValueError('Use a public http or https URL without credentials.')
    port = p.port or (443 if p.scheme == 'https' else 80)
    addresses = [entry[4][0] for entry in socket.getaddrinfo(p.hostname, port, type=socket.SOCK_STREAM)]
    if not addresses or any(not ipaddress.ip_address(ip).is_global for ip in addresses):
        raise ValueError('Only public internet URLs are supported.')
    return p, port, sorted(set(addresses), key=lambda ip: ':' in ip)


def safe_url(url):
    public_destination(url)
    return url


def public_get(url, limit=2*1024*1024, *, dropbox=False, include_type=False, timeout=(4, 7)):
    deadline = time.monotonic() + 35
    for _ in range(4):
        parsed, port, addresses = public_destination(url)
        host = parsed.hostname
        if dropbox and (parsed.scheme != 'https' or port != 443 or not any(
            host == domain or host.endswith('.' + domain) for domain in ('dropbox.com', 'dropboxusercontent.com')
        )):
            raise ValueError('Select a file directly from Dropbox.')
        request_path = quote(parsed.path or '/', safe="/%:@!$&'()*+,;=-._~")
        if parsed.query:
            request_path += '?' + quote(parsed.query, safe="/?%:@!$&'()*+,;=-._~")
        connection_timeout = urllib3.Timeout(connect=timeout[0], read=timeout[1])
        response = None
        for address in addresses[:3]:
            # Pin the validated address while preserving TLS SNI and certificate validation.
            if parsed.scheme == 'https':
                pool = urllib3.HTTPSConnectionPool(address, port, server_hostname=host,
                                                    assert_hostname=host, cert_reqs='CERT_REQUIRED')
            else:
                pool = urllib3.HTTPConnectionPool(address, port)
            try:
                response = pool.urlopen('GET', request_path, timeout=connection_timeout, preload_content=False,
                                        redirect=False, retries=False,
                                        headers={'Host': parsed.netloc, 'User-Agent': 'VeritasResearch/3.0'})
                break
            except (urllib3.exceptions.HTTPError, OSError):
                pool.close()
        if response is None:
            raise ValueError('Could not connect to the public source.')
        try:
            if response.status in (301, 302, 303, 307, 308) and response.headers.get('Location'):
                url = urljoin(url, response.headers['Location'])
                continue
            if not 200 <= response.status < 300:
                raise ValueError('The public source refused the download.')
            content_type = response.headers.get('Content-Type', '').split(';', 1)[0].strip().lower()
            if include_type and content_type in {'text/html', 'application/xhtml+xml'}:
                limit = min(limit, 2 * 1024 * 1024)
            parts = bytearray()
            for chunk in response.stream(65536, decode_content=True):
                parts.extend(chunk)
                if len(parts) > limit or time.monotonic() > deadline:
                    raise ValueError('Remote download exceeded the time or size limit.')
            return (bytes(parts), url, content_type) if include_type else (bytes(parts), url)
        except urllib3.exceptions.HTTPError as exc:
            raise ValueError('The public download was interrupted.') from exc
        finally:
            response.close()
            pool.close()
    raise ValueError('Too many URL redirects.')

def article_text(data):
    from bs4 import BeautifulSoup
    soup=BeautifulSoup(data,'html.parser')
    for t in soup(['script','style','nav','header','footer']): t.decompose()
    return (' '.join(p.get_text(' ',strip=True) for p in soup.select('article p, main p') or soup.find_all('p')))[:50000]


def remote_submission(url):
    data, final, content_type = public_get(url, MAX_BYTES, include_type=True)
    filename = Path(unquote(urlparse(final).path)).name
    extension = Path(filename).suffix.lower()
    if content_type in {'text/html', 'application/xhtml+xml'}:
        return article_text(data), final, None, ''
    guessed = {'audio/mp4': '.m4a', 'audio/x-wav': '.wav', 'image/jpeg': '.jpg',
               'audio/ogg': '.ogg', 'video/webm': '.webm',
               'application/vnd.openxmlformats-officedocument.wordprocessingml.document': '.docx'}
    mime_extension = guessed.get(content_type) or guess_extension(content_type)
    if extension in FILE_TYPES:
        return '', final, data, filename
    if mime_extension in FILE_TYPES:
        return '', final, data, 'download' + mime_extension
    return article_text(data[:2 * 1024 * 1024]), final, None, ''

@lru_cache(maxsize=1)
def load_stance_model(modified):
    import joblib
    return joblib.load(ROOT / 'models/public/evidence_stance/model.joblib')


def compare_claim(text, passages):
    """Compare the opening claim with one relevant sentence and return both."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from training.stance_features import LABELS, encode
    claim = re.split(r'(?<=[.!?])\s+|\n+', text.strip(), maxsplit=1)[0][:1000]
    sentences = [s.strip()[:1000] for s in passages if s.strip()][:160]
    path = ROOT / 'models/public/evidence_stance/model.joblib'
    if not sentences or not claim or not path.exists():
        return None
    try:
        vectors = TfidfVectorizer(stop_words='english').fit_transform([claim, *sentences])
    except ValueError:
        return None
    similarity = (vectors[1:] @ vectors[0].T).toarray().ravel()
    index = int(similarity.argmax())
    result = {'claim': claim, 'passage': sentences[index], 'assessment': 'Insufficient overlap'}
    if similarity[index] >= 0.12:
        model = load_stance_model(path.stat().st_mtime_ns)
        scores = model.predict_proba(encode([(sentences[index], claim)]))[0]
        result['assessment'] = LABELS[int(model.classes_[scores.argmax()])] if scores.max() >= .65 else 'Inconclusive'
    return result


def google_headlines(query):
    raw,_=public_get('https://news.google.com/rss/search?q='+quote(query)+'&hl=en&gl=US&ceid=US:en', timeout=(2, 3))
    return [{'title':row.findtext('title',''), 'url':row.findtext('link',''),'source':row.findtext('source',''),
             'published':row.findtext('pubDate',''),'kind':'Headline'}
            for row in ET.fromstring(raw).findall('./channel/item')[:6]]


def published_fact_checks(query):
    from bs4 import BeautifulSoup
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    terms=[word for word in re.findall(r"[a-zA-Z]{4,}",query.lower()) if word not in ENGLISH_STOP_WORDS]
    if not terms:return []
    url='https://www.factcheck.org/wp-json/wp/v2/posts?per_page=3&_fields=title,excerpt,link,date&search='+quote(max(terms[:8],key=len))
    raw,_=public_get(url, timeout=(2, 3))
    rows=[]
    for post in json.loads(raw):
        title=BeautifulSoup(post['title']['rendered'],'html.parser').get_text(' ',strip=True)
        excerpt=BeautifulSoup(post['excerpt']['rendered'],'html.parser').get_text(' ',strip=True)
        rows.append({'title':title,'passage':excerpt[:1200],'url':post['link'],'source':'FactCheck.org',
                     'published':post['date'],'kind':'Published fact-check excerpt'})
    return rows


def publisher_ratings(text, rows):
    """Read machine-readable ClaimReview from relevant publisher articles."""
    from bs4 import BeautifulSoup
    claim = re.split(r'(?<=[.!?])\s+|\n+', text.strip(), maxsplit=1)[0]
    normalize = lambda phrase: ' '.join(phrase.casefold().split()).rstrip('.')
    for row in [r for r in rows if r.get('source') == 'FactCheck.org'][:2]:
        link = row.get('url','')
        if urlparse(link).hostname not in ('www.factcheck.org','factcheck.org'):
            continue
        try:
            raw,_ = public_get(link, timeout=(2,3))
            parsed = BeautifulSoup(raw, 'html.parser')
            for script in parsed.find_all('script',type='application/ld+json'):
                try:
                    data = json.loads(script.get_text())
                except ValueError:
                    continue
                nodes = data if isinstance(data,list) else [data]
                for node in nodes:
                    if isinstance(node,dict) and isinstance(node.get('@graph'),list):
                        nodes.extend(node['@graph'])
                    if not isinstance(node,dict) or node.get('@type') != 'ClaimReview':
                        continue
                    rating = node.get('reviewRating') or {}
                    if not isinstance(rating,dict):
                        continue
                    value = str(rating.get('alternateName','')).strip().lower()
                    quoted = str(node.get('claimReviewed',''))
                    if value in ('true','false') and normalize(quoted) == normalize(claim):
                        row.update(verified_rating='Genuine' if value == 'true' else 'Fake', passage=quoted)
        except (ValueError,requests.RequestException,OSError):
            continue


def fact_check_ratings(text):
    # Google indexes publishers' ClaimReview statements. Only carry a rating across
    # when the full claim matches, preserving negation, numbers and punctuation.
    key = os.getenv('FACT_CHECK_TOOLS_KEY')
    if not key:
        return []
    claim = re.split(r'(?<=[.!?])\s+|\n+', text.strip(), maxsplit=1)[0][:1000]
    response = requests.get('https://factchecktools.googleapis.com/v1alpha1/claims:search',
                            params={'query':claim, 'languageCode':'en', 'pageSize':5},
                            headers={'X-Goog-Api-Key':key}, timeout=(3,5))
    response.raise_for_status()
    normalize = lambda value: ' '.join(value.casefold().split()).rstrip('.')
    rows = []
    for item in response.json().get('claims', []):
        if normalize(claim) != normalize(item.get('text', '')):
            continue
        for review in item.get('claimReview', []):
            rating = review.get('textualRating', '').strip().lower()
            if rating in ('true','false') and review.get('url','').startswith('https://'):
                rows.append({'title':review.get('title') or claim, 'passage':item['text'],
                             'verified_rating':'Genuine' if rating == 'true' else 'Fake',
                             'source':review.get('publisher',{}).get('name','Fact checker'),
                             'url':review['url'],'kind':'Published claim rating','published':review.get('reviewDate','')})
    return rows


def evidence(text):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    query=' '.join(re.findall(r"[\w'-]+",text)[:18])
    rows=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        searches=[pool.submit(provider,query) for provider in (google_headlines,published_fact_checks)]
        if os.getenv('FACT_CHECK_TOOLS_KEY'):
            searches.append(pool.submit(fact_check_ratings,text))
        for search in searches:
            try: rows.extend(search.result())
            except (requests.RequestException,ValueError,KeyError,TypeError,ET.ParseError,OSError): continue
    if rows:
        documents=[r.get('passage') or r['title'].removesuffix(' - '+r['source']) for r in rows]
        try:
            vectors=TfidfVectorizer(stop_words='english').fit_transform([text[:3000],*documents])
            relevance=cosine_similarity(vectors[:1],vectors[1:])[0]
        except ValueError:
            relevance=np.zeros(len(rows))
        for row,passage,score in zip(rows,documents,relevance):
            row['relevance']=round(float(score),3)
            row['stance']='Unverified'
            if score<.08:continue
            comparison=compare_claim(text,re.split(r'(?<=[.!?])\s+',passage))
            if comparison:
                row['comparison']=comparison
                row['stance']='Experimental comparison: '+comparison['assessment']
        rows=sorted((row for row in rows if row['relevance']>=.08),key=lambda row:row['relevance'],reverse=True)
    publisher_ratings(text, rows)
    return {'status':'retrieved' if rows else 'insufficient','items':rows,'query':query,
            'note':'Searches Google News headlines and FactCheck.org publication excerpts. Sentence relations are experimental. Read the linked source to establish what it reviewed.'}


def plagiarism(text, references):
    # Passage shingles allow an interpretable overlap score with a declared corpus.
    def tokens(t): return re.findall(r'\w+',t.lower())
    def shingles(ts): return {tuple(ts[i:i+5]) for i in range(max(0,len(ts)-4))}
    ts=tokens(text); covered=set(); matches=[]
    for ref in references[:20]:
        reftext=ref.get('text','')[:100000]; grams=shingles(tokens(reftext))
        positions=[i for i in range(max(0,len(ts)-4)) if tuple(ts[i:i+5]) in grams]
        if positions:
            for i in positions: covered.update(range(i,i+5))
            matches.append({'title':ref.get('title','Reference'), 'url':ref.get('url',''),
                'matching_shingles':len(positions),'excerpt':' '.join(ts[positions[0]:positions[0]+5])})
    return {'status':'compared' if references else 'no_corpus','overlap_pct':round(100*len(covered)/max(1,len(ts)),1) if references else None,
        'references_checked':len(references),'matches':matches,'note':'Five-word overlap against the supplied references only. Not an internet-wide plagiarism percentage or a judgment about attribution.'}

@lru_cache(maxsize=1)
def source_directory():
    return json.loads((ROOT/'backend/resources/cred1/domains.json').read_text(encoding='utf-8'))


def source_info(url):
    host=(urlparse(url).hostname or '').lower().rstrip('.')
    record=source_directory().get(host.removeprefix('www.')) if host else None
    info={'domain':host or None,'status':'Matched directory' if record else 'Unlisted' if host else 'Not supplied',
          'note':'No matching domain rating in the CRED-1 snapshot.' if host else 'No source rating available.'}
    if record:
        info.update(directory='CRED-1',source_score=record['s'],
                    attribution_url='https://github.com/aloth/cred-1/tree/f1594c04dfb805373932def7f8746089f7371322',
                    note=f"CRED-1 snapshot domain score {record['s']:.2f} on a 0–1 scale. Publisher-level context only. An individual claim still needs evidence.")
    return info


def verify_media_container(extension, data):
    # Media decoders probe their inputs. Keep playlists and other indirect formats out.
    if extension in {'.mp4', '.mov', '.m4a'}:
        valid = len(data) >= 12 and data[4:8] in {b'ftyp', b'moov', b'mdat', b'free', b'wide'}
    elif extension == '.webm':
        valid = data.startswith(b'\x1a\x45\xdf\xa3')
    elif extension == '.avi':
        valid = data.startswith(b'RIFF') and data[8:12] == b'AVI '
    elif extension == '.wav':
        valid = data.startswith((b'RIFF', b'RF64', b'RIFX')) and data[8:12] == b'WAVE'
    elif extension == '.flac':
        valid = data.startswith(b'fLaC')
    else:
        valid = data.startswith(b'OggS')
    if not valid:
        raise ValueError('The file does not match the selected media format.')


@lru_cache(maxsize=1)
def media_sources():
    return json.loads((ROOT/'backend/resources/media_sources.json').read_text(encoding='utf8'))


def media_reference(raw, kind):
    record = media_sources().get(hashlib.sha256(raw).hexdigest())
    if not record or record['kind'] != kind:
        return None
    return dict(title=record['title'], source=record['publisher'], url=record['page'],
                asset_url=record['url'], kind='Exact media match', match_method='sha256',
                passage=f"The uploaded bytes match {record['publisher']}'s published generation example.")


@contextmanager
def analysis_stage(request_id, stage, timings):
    start = time.monotonic()
    outcome = 'failed'
    try:
        yield
        outcome = 'ok'
    finally:
        timings[stage] = round((time.monotonic() - start) * 1000)
        logging.getLogger('uvicorn.error').info(
            'analysis request_id=%s stage=%s status=%s duration_ms=%d',
            request_id, stage, outcome, timings[stage])


def execute(mode,text,url,raw,filename,reference_text,live_evidence,save=True,dropbox_url='',request_id=None):
    request_id = request_id or uuid.uuid4().hex
    timings = {}
    started=time.monotonic(); signals=[]; ev={'status':'not_requested','items':[]}; refs=[]
    if dropbox_url:
        raw,_ = public_get(dropbox_url, MAX_BYTES, dropbox=True)
    input_kind = 'text'
    if url and not text and not raw:
        text,url,raw,filename = remote_submission(url)
        if not text.strip() and raw is None:
            raise ValueError('No article text could be extracted. Paste the article text instead.')
    allowed = {'image': IMAGE_TYPES, 'audio': AUDIO_TYPES, 'video': VIDEO_TYPES, 'text': DOCUMENT_TYPES}
    if raw is not None and mode in allowed:
        if len(raw) > 20_000_000:
            raise ValueError('AI detector files must be 20 MB or smaller.')
        if Path(filename).suffix.lower() not in allowed[mode]:
            raise ValueError(f'Select a supported {mode} file.')
    if filename.lower().endswith(('.txt','.md','.docx','.pdf')) and raw:
        with analysis_stage(request_id, 'extraction', timings):
            try:
                extracted = extract_document(raw, filename)
            except (ValueError, OSError, RuntimeError, KeyError, BadZipFile, ET.ParseError) as exc:
                raise ValueError('Cannot read this document. Export an unlocked, text-based copy or paste the text.') from exc
            if not extracted.strip():
                raise ValueError('No readable text found. Paste the text or upload a document with selectable text.')
            text = (text + '\n' + extracted).strip()
            raw = None
    if reference_text.strip(): refs.append({'title':'Your comparison reference','text':reference_text})
    if mode in ('news','text','all') and text:
        if mode in ('news','all'): signals.append(text_signal('fake_news',text))
        if mode in ('text','all'):
            with analysis_stage(request_id, 'text_inference', timings):
                try:
                    signals.append(text_signal('ai_text', text))
                except Exception as exc:
                    raise HTTPException(503, f'Text inference failed. Retry with the same input. Request {request_id}.') from exc
        if live_evidence:
            ev=evidence(text)
            # Headlines are not a full-document plagiarism corpus.
        if mode in ('text','all'): overlap=plagiarism(text,refs)
        else: overlap=None
    else: overlap=None
    if raw:
        suffix=Path(filename).suffix.lower()
        if suffix in IMAGE_TYPES:
            input_kind = 'image'
            with Image.open(io.BytesIO(raw)) as im:
                if im.format != {'.jpg':'JPEG','.jpeg':'JPEG','.png':'PNG','.webp':'WEBP'}[suffix]:
                    raise ValueError('Image contents do not match the filename.')
                if im.width*im.height>25_000_000: raise ValueError('Image exceeds 25 megapixels.')
                im.verify()
            if mode not in ('image','all','news'): raise ValueError('Select image or combined analysis for an image file.')
            from vision_context import describe_image
            vision = describe_image(raw)
            signals.extend([image_signal('image_ai',raw),image_signal('image_manipulation',raw)])
            if text and mode in ('all','news'):
                signals.append(paired_news_signal(text,raw))
        elif suffix in AUDIO_TYPES | VIDEO_TYPES:
            verify_media_container(suffix, raw)
            task='audio' if suffix in AUDIO_TYPES else 'video'
            input_kind = task
            if mode not in (task,'all','news'): raise ValueError(f'Select {task} or combined analysis for this file.')
            with tempfile.TemporaryDirectory(prefix='veritas-') as temp:
                path=Path(temp)/('input'+suffix); path.write_bytes(raw)
                if suffix == '.m4a':
                    from transcription import decode_phone_recording
                    path = decode_phone_recording(path)
                if task == 'audio':
                    media_result, conversion_result = audio_signals(path)
                else:
                    media_result, conversion_result = video_signal(path), None
                if task == 'video' and mode == 'news':
                    from transcription import transcript_video
                    media_result['transcript'] = transcript_video(path)
                signals.append(media_result)
                signals.append(edit_signal(path,'audio_edits' if task=='audio' else 'video_edits'))
                if conversion_result is not None:
                    signals.append(conversion_result)
                spoken = media_result.get('transcript', {}).get('text')
                if spoken:
                    news = text_signal('fake_news', spoken)
                    news['name'] = 'Transcript news credibility'
                    signals.append(news)
                    if live_evidence and not text:
                        ev = evidence(spoken)
        else: raise ValueError('Unsupported file. Use TXT, DOCX, PDF, JPG, PNG, WEBP, M4A, WAV, FLAC, OGG, MP4, WEBM or MOV.')
    if not signals and overlap is None: raise ValueError('Add text, a supported file or a public article URL.')
    active=[s for s in signals if s['status']=='analyzed']
    risky=[s['name'] for s in active if s['probability']>=.65 and s['verdict']!='Experimental score']
    # These are different targets; averaging authorship and truth probabilities is invalid.
    verdict='Review recommended' if risky else 'Inconclusive' if active else 'Analysis unavailable'
    result={'id':uuid.uuid4().hex,'created_at':datetime.now(timezone.utc).isoformat(),'mode':mode,
        'title':(text[:110] or filename or url),'verdict':verdict,'signals':signals,'evidence':ev,'plagiarism':overlap,
        'reference_comparison':compare_claim(text, re.split(r'(?<=[.!?])\s+|\n+',reference_text)) if reference_text and mode in ('news','all','text') else None,
        'source':source_info(url),'summary':('Higher-risk signals: '+', '.join(risky)+'.' if risky else 'No conclusion about authenticity can be established from the available signals.'),
        'fusion':{'method':'explainable decision policy','probability':None,
            'note':'Scores measure different tasks and are kept separate. A title and image supplied together receive a separate learned Fakeddit score. Other detector outputs retain their individual meanings.'},
        'limitations':['Automated scores are research signals and can be wrong.','AI-generated content may be factual; human-written content may be false.',
            'Evidence headlines are not proof of support or contradiction.'],
        'elapsed_seconds':round(time.monotonic()-started,2), 'input_kind': input_kind, 'saved': save}
    from report_findings import findings
    if raw and input_kind in ('image','video','audio'):
        match = media_reference(raw, input_kind)
        result['media_reference'] = match
        if match:
            ev['items'].insert(0, match)
    result['findings'] = findings(result, text)
    if input_kind == 'image':
        result['vision'] = vision
    result.update(request_id=request_id, stage_ms=dict(timings))
    if mode != 'all':
        result['summary'] = result['findings']['reason']
        result['verdict'] = result['findings']['classification']
    if save:
        try:
            with analysis_stage(request_id, 'history_save', timings):
                if cloud_accounts.SESSION.get():
                    cloud_accounts.reports('POST', payload={**{key: result[key] for key in ('id','created_at','mode','title')},
                                                            'user_id': cloud_accounts.SESSION.get()[0], 'result':result},
                                           prefer='return=minimal')
                else:
                    with connection() as c:
                        c.execute('INSERT INTO reports VALUES (?,?,?,?,?)',(result['id'],result['created_at'],mode,result['title'],json.dumps(result)))
                        c.execute('INSERT INTO report_owners VALUES (?,?)',(result['id'],OWNER.get()))
        except (HTTPException, sqlite3.Error, OSError, requests.RequestException):
            result['saved'] = False
            result['save_warning'] = 'Analysis completed. History could not be updated. Download this report to keep a copy.'
    return result

def extract_document(raw,filename):
    if filename.lower().endswith(('.txt','.md')):
        if b'\x00' in raw:
            raise ValueError('This file contains binary data. Upload UTF-8 text.')
        return raw.decode('utf-8-sig')[:50000]
    if filename.lower().endswith('.pdf'):
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
        try:
            reader=PdfReader(io.BytesIO(raw))
            if reader.is_encrypted:
                raise ValueError('Document is encrypted.')
            if len(reader.pages)>100:
                raise ValueError('PDF limit is 100 pages.')
            return '\n'.join(p.extract_text() or '' for p in reader.pages)[:50000]
        except PyPdfError as exc:
            raise ValueError('Cannot read this PDF.') from exc
    import zipfile
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        info=z.getinfo('word/document.xml')
        if info.file_size>5*1024*1024: raise ValueError('Document text is too large.')
        tree=ET.fromstring(z.read(info))
        return '\n'.join(''.join(p.itertext()) for p in tree.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'))[:50000]

@router.get('/models')
def models():
    auxiliary = []
    for key in ('evidence_stance', 'tamper_mask'):
        folder = ROOT / 'models/public' / key
        if (folder/'report.json').exists() and (folder/'model.joblib').exists():
            auxiliary.append({'id':key, 'report':json.loads((folder/'report.json').read_text(encoding='utf-8'))})
    return {'models':registry(),'auxiliary':auxiliary,'device':'CPU','legacy_synthetic_models_used':False}

@router.get('/datasets')
def datasets():
    p=ROOT/'data/catalog.json'
    return json.loads(p.read_text(encoding='utf-8'))

@router.post('/analyze')
async def analyze(request:Request,mode:str=Form('all'),text:str=Form(''),url:str=Form(''),reference_text:str=Form(''),
                  live_evidence:bool=Form(False),file:UploadFile|None=File(None),
                  save:bool=Form(True),dropbox_url:str=Form(''),dropbox_name:str=Form(''),
                  storage_path:str=Form(''), original_name:str=Form('')):
    request_id = getattr(request.state, 'analysis_id', None) or uuid.uuid4().hex
    if mode not in ('news','text','image','video','audio','all'): raise HTTPException(400,'Unknown detector mode.')
    if len(text)>50000 or len(reference_text)>100000: raise HTTPException(413,'Text exceeds the supported length.')
    if max(len(url), len(dropbox_url)) > 4096:
        raise HTTPException(413,'The URL is too long.')
    if dropbox_url and (file or url or not Path(dropbox_name).suffix.lower() in FILE_TYPES):
        raise HTTPException(400,'Select one supported Dropbox file at a time.')
    ai_mode = mode in ('text','image','video','audio')
    limit = min(direct_upload_limit(), 20_000_000) if ai_mode else direct_upload_limit()
    if storage_path and (file or dropbox_url or url or not original_name or
                         Path(storage_path).suffix.lower() != Path(original_name).suffix.lower() or
                         Path(original_name).suffix.lower() not in FILE_TYPES):
        raise HTTPException(400, 'Invalid stored submission.')
    raw = await file.read(limit + 1) if file else None
    if raw and len(raw) > limit:
        raise HTTPException(413, f'File exceeds the direct upload limit of {limit:,} bytes.')
    if cloud_accounts.on_vercel() and not cloud_accounts.SESSION.get():
        save = False
    try:
        async with ANALYSIS_SLOTS:
            filename = Path(file.filename or '').name if file else Path(dropbox_name).name
            if storage_path:
                filename = Path(original_name).name
                raw = await run_in_threadpool(cloud_accounts.read_upload, storage_path, 20_000_000)
            if (file or storage_path) and not raw:
                raise ValueError('The selected file is empty.')
            return await run_in_threadpool(execute,mode,text.strip(),url.strip(),raw,filename[:300],reference_text,
                                           live_evidence,save,dropbox_url.strip(),request_id)
    except (ValueError,UnidentifiedImageError,OSError,ET.ParseError,BadZipFile) as e:
        raise HTTPException(400,f'{e} Request {request_id}.') from e

@router.get('/history')
def history(mode:str='', offset:int=0, limit:int=100, q:str=''):
    if mode and mode not in ('text','news','video','audio','image','all'):
        raise HTTPException(400,'Unknown history filter.')
    if len(q) > 200:
        raise HTTPException(400,'Search is limited to 200 characters.')
    if offset < 0 or not 1 <= limit <= 100:
        raise HTTPException(400,'Invalid history page.')
    escaped = q.replace(chr(92),chr(92)*2).replace('%',chr(92)+'%').replace('_',chr(92)+'_')
    if cloud_accounts.SESSION.get():
        return {'items': cloud_accounts.reports('GET', params={
            'select':'id,created_at,mode,title','order':'created_at.desc,id.desc','limit':limit,'offset':offset, **({'mode':'eq.'+mode} if mode else {}),
            **({'title':'ilike.%'+escaped+'%'} if q else {})})}
    if cloud_accounts.on_vercel():
        return {'items': []}
    with connection() as c:
        rows=c.execute("SELECT r.id,created,mode,title FROM reports r LEFT JOIN report_owners o ON r.id=o.id WHERE coalesce(o.owner,'')=? AND (?='' OR mode=?) AND instr(lower(title),lower(?))>0 ORDER BY created DESC,r.id DESC LIMIT ? OFFSET ?",(OWNER.get(),mode,mode,q,limit,offset)).fetchall()
    return {'items':[dict(zip(['id','created_at','mode','title'],r)) for r in rows]}

@router.get('/reports/{report_id}')
def report(report_id:str):
    if not re.fullmatch('[0-9a-f]{32}',report_id): raise HTTPException(404,'Report not found.')
    if cloud_accounts.SESSION.get():
        rows = cloud_accounts.reports('GET', params={'id':'eq.'+report_id,'select':'result','limit':1})
        if not rows: raise HTTPException(404,'Report not found.')
        return rows[0]['result']
    if cloud_accounts.on_vercel():
        raise HTTPException(404,'Report not found.')
    with connection() as c: row=c.execute("SELECT result FROM reports r LEFT JOIN report_owners o ON r.id=o.id WHERE r.id=? AND coalesce(o.owner,'')=?",(report_id,OWNER.get())).fetchone()
    if row is None: raise HTTPException(404,'Report not found.')
    return json.loads(row[0])

@router.delete('/reports/{report_id}')
def delete_report(report_id:str):
    if not re.fullmatch('[0-9a-f]{32}',report_id): raise HTTPException(404,'Report not found.')
    if cloud_accounts.SESSION.get():
        rows = cloud_accounts.reports('DELETE', params={'id':'eq.'+report_id,'select':'id'},prefer='return=representation')
        if not rows: raise HTTPException(404,'Report not found.')
        return {'deleted':True}
    with connection() as c:
        removed = c.execute("DELETE FROM reports WHERE id=? AND coalesce((SELECT owner FROM report_owners WHERE id=reports.id),'')=?",(report_id,OWNER.get()))
        if removed.rowcount == 0: raise HTTPException(404,'Report not found.')
        c.execute('DELETE FROM report_owners WHERE id=?',(report_id,))
    return {'deleted':True}


class ReportQuestion(BaseModel):
    question: str = Field(min_length=2, max_length=700)
    report_id: str | None = Field(default=None, max_length=32)
    context: list[str] = Field(default_factory=list, max_length=24)


@router.post('/assistant')
def ask_report(data: ReportQuestion):
    question = data.question.strip()
    if len(question) < 2:
        raise HTTPException(400, 'Enter a question about the analysis.')
    if len(''.join(data.context)) > 12000:
        raise HTTPException(413, 'The report excerpt is too long.')
    facts = context_for(report(data.report_id)) if data.report_id else data.context
    return follow_up(question, facts)
