"""Honest, modality-specific research workbench API. Legacy demo heads are excluded."""
from accounts import OWNER
import cloud_accounts
import image_review
import asyncio
import base64
import threading
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import logging
from contextlib import closing, contextmanager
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
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import requests
import urllib3
import claim_evidence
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
AUDIO_TYPES = {'.m4a', '.wav', '.flac', '.ogg', '.mp3'}
VIDEO_TYPES = {'.mp4', '.webm', '.avi', '.mov'}
FILE_TYPES = DOCUMENT_TYPES | IMAGE_TYPES | AUDIO_TYPES | VIDEO_TYPES
MEDIA_LOCK = threading.Lock()
ANALYSIS_SLOTS = asyncio.Semaphore(2)
DB = Path(os.environ.get('VERITAS_REPORTS_FILE') or ROOT / 'data' / 'workbench.sqlite3').resolve()


def direct_upload_limit():
    return 4_000_000 if cloud_accounts.on_vercel() else MAX_BYTES


@contextmanager
def connection():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as c, c:
        c.execute('CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, created TEXT, mode TEXT, title TEXT, result TEXT)')
        c.execute("CREATE TABLE IF NOT EXISTS report_owners(id TEXT PRIMARY KEY, owner TEXT NOT NULL)")
        yield c

def uses_joblib(task):
    if task in {'audio','image_manipulation','video'}:
        path = ROOT/'models/public'/task/'report.json'
        return path.exists() and json.loads(path.read_text(encoding='utf-8')).get('artifact_format') == 'joblib'
    return task in JOBLIB_TASKS


def v53_primary():
    return not cloud_accounts.on_vercel() and image_review.primary_enabled()

def v6_primary():
    if cloud_accounts.on_vercel():
        return (ROOT/'models/public/image_ai/detectra.onnx').is_file()
    choice = os.getenv('CLAIMVEN_IMAGE_PRIMARY', 'auto')
    if choice != 'auto':
        return choice == '6'
    return (ROOT/'data/public/image-v5/detectra.onnx').is_file()


def video_generation_enabled():
    if cloud_accounts.on_vercel():
        return False
    from training.provision_video import MODEL
    choice = os.getenv('CLAIMVEN_VIDEO_PRIMARY', 'auto')
    return choice == 'generation' or (choice == 'auto' and MODEL.is_file())


def voice_enabled():
    if cloud_accounts.on_vercel():
        return False
    from voice_generation import MODEL
    choice = os.getenv('CLAIMVEN_AUDIO_PRIMARY', 'auto')
    return choice == 'voice' or (choice == 'auto' and MODEL.is_file())


def registry():
    rows = []
    for key, (name, data, modality) in TASKS.items():
        if key == 'audio' and voice_enabled():
            from voice_generation import MODEL, VERSION
            rows.append(dict(id=key, name='Synthetic speech', modality='audio', version=VERSION,
                             dataset='W2V2-AASIST / In-the-Wild calibration', qualification='experimental',
                             cross_domain=None, status='disabled' if disabled(key) else 'ready' if MODEL.is_file() else 'unavailable',
                             report=dict(trained_from_scratch=False, synthetic=False,
                                         limitations='Speech only. Performance varies across languages and microphones.')))
            continue
        if key == 'video' and video_generation_enabled():
            from training.provision_video import MODEL
            from video_generation import VERSION
            rows.append(dict(id=key, name='AI video generation', modality='video', version=VERSION,
                             dataset='GPTTrace video v8', qualification='experimental', cross_domain=None,
                             status='disabled' if disabled(key) else 'ready' if MODEL.is_file() else 'unavailable',
                             report=dict(trained_from_scratch=False, synthetic=False,
                                         limitations='Three visual samples per clip. Select the face and edit check for partial manipulation.')))
            continue
        if key == 'image_ai' and v6_primary():
            from image_v6 import MODEL
            rows.append(dict(id=key, name='V6 image classifier', modality=modality, version='6',
                             dataset='Detectra / OpenFake', qualification='experimental', cross_domain=None,
                             status='disabled' if disabled(key) else 'ready' if MODEL.is_file() else 'unavailable',
                             report=dict(trained_from_scratch=False, synthetic=False,
                                         limitations='One pretrained classifier with a binary decision. Tiny images are unreliable.')))
            continue
        if key=='image_ai' and v53_primary():
            active=image_review.MODEL.is_file() and image_review.POLICY.is_file()
            rows.append(dict(id=key,name=image_review.NAME,modality=modality,version='5.3',
                dataset='GenImage · V5.3 fusion and selective thresholds',
                status='disabled' if disabled(key) else 'ready' if active else 'unavailable',
                qualification='experimental',cross_domain=None,
                report=dict(trained_from_scratch=False, synthetic=False,
                    limitations='Experimental classifier using pretrained visual encoders. On 1,000 additional files it answered 690, with 664 correct. Source and training overlap remain uncertain.')))
            continue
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
            'status': 'disabled' if disabled(key) else 'ready' if active else 'training_required',
            'qualification': 'experimental', 'report': report if active else None,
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

def disabled(task):
    return task in {key.strip() for key in os.getenv('CLAIMVEN_DISABLED_TASKS', '').split(',')}


@lru_cache(maxsize=32)
def checkpoint_digest(path, modified):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def artifact(task):
    if disabled(task):
        return None
    folder = ROOT / 'models/public' / task
    p = folder / ('model.joblib' if uses_joblib(task) else 'model.pt')
    if not p.exists() or not (folder / 'report.json').exists():
        return None
    return load_artifact(task, p.stat().st_mtime_ns)

def warm_models():
    for task in TASKS:
        if task=='image_ai' and (v53_primary() or v6_primary()):
            continue
        artifact(task)


def unavailable(task, reason=None):
    if disabled(task):
        return dict(id=task, name=TASKS[task][0], status='disabled', probability=None,
                    verdict='Unavailable', explanation='This detector is temporarily disabled.')
    return {'id':task, 'name':TASKS[task][0], 'status':'unavailable', 'probability':None,
        'verdict':'Training required', 'explanation':reason or f'No real-data checkpoint for {TASKS[task][0]}. Run the separate training pipeline with the documented dataset.'}

def signal(task, probability, explanation, **extra):
    p = float(probability)
    verdict = 'Experimental score'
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
    return signal(task, p, note, influential_terms=terms, verdict='Experimental score', scored_words=len(text.split()),
                  score_scope='historical dataset patterns', **({'passages': passages} if task == 'ai_text' else {}))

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
    robustness = {}
    with torch.inference_mode():
        logits = model(x)
        if task == 'image_ai':
            logits = (logits + model(x.flip(-1))) / 2
        p = (logits/blob.get('temperature',1.)).sigmoid().item()
        if task == 'image_ai':
            with Image.open(io.BytesIO(raw)) as image:
                reduced = image.convert('RGB')
                reduced.thumbnail((1024,1024))
                jpeg = io.BytesIO()
                reduced.save(jpeg,format='JPEG',quality=80)
            test_view = image_tensor(jpeg.getvalue(),blob.get('size',32))
            test_logit = (model(test_view) + model(test_view.flip(-1)))/2
            rescored = float((test_logit/blob.get('temperature',1.)).sigmoid().item())
            robustness = {'reencoding_check':{'operation':'1024 px maximum edge and JPEG quality 80',
                          'original_score':round(p,4),'transformed_score':round(rescored,4),
                          'crossed_model_midpoint':(p >= .5) != (rescored >= .5)}}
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
        heatmap=encoded, heatmap_label='Positive-class Grad-CAM attention',verdict='Experimental score',**localization,**robustness)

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
    from training.paired_features import image_features, served_title, paired_scores
    model = artifact('paired_news')
    if model is None:
        return unavailable('paired_news')
    title = served_title(text)
    score = paired_scores(model, [title], [image_features(raw)])[0]
    return signal('paired_news', score, 'Experimental Reddit category signal. It falsely flagged 1,976 of 2,078 original captions in a DGM4 test. Excluded from news verdicts.', compared_title=title)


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
        frames,times,coverage=decode_video(path,with_coverage=True)
        p=loaded.predict_proba(describe(frames).reshape(1,-1))[0,1]
    else:
        model,blob=loaded
        frames,times,coverage=decode_video(path,blob.get('frames',16),blob.get('size',64),with_coverage=True)
        with torch.inference_mode():
            batch = frames.unsqueeze(0)
            logits = (model(batch) + model(batch.flip(-1))) / 2
            p = (logits/blob.get('temperature',1)).sigmoid().item()
    return signal('video',p,'Experimental video model. The two-view UADFV detector classified 6 of 10 held-out clips correctly. Sampled times describe coverage, not proven tampering timestamps.',sampled_seconds=times,visual_changes=temporal_changes(frames,times),verdict='Experimental score', scope='facial deepfake benchmark',
                  fully_generated_video='Unverified', audio_visual_sync='Not evaluated', frame_coverage=coverage)

def decode_video(path, count=16, size=64, with_coverage=False):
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
        result = torch.from_numpy(samples).permute(0, 3, 1, 2).contiguous().float().div_(255), times
        return (*result, dict(inspected=len(frames), total=n)) if with_coverage else result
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
    starts = sorted({0, end_start / 2, end_start}) if total > 6 else [0]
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
    from speech_probe import inspect_window
    return signal('audio',p,'Speech spoofing score for the first usable sampled window. Binary training cannot identify a speaker, distinguish cloning from synthesis, or prove a splice.'+scope_note,analyzed_seconds=duration,start_seconds=start,windows=windows,
        verdict='Experimental score', independent_speech_score=inspect_window(path,start),
        recording_seconds=total, score_scope='first usable sampled window',
        window_score_range=[min(w['probability'] for w in windows if w['probability'] is not None),
                            max(w['probability'] for w in windows if w['probability'] is not None)],evaluation_scope=scope,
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


class PublicHTTPError(ValueError):
    def __init__(self, status):
        self.status = status
        super().__init__(f"The public source returned HTTP {status}.")


def public_get(url, limit=2*1024*1024, *, dropbox=False, include_type=False, timeout=(4, 7), guard=None, max_redirects=3):
    deadline = time.monotonic() + 35
    for _ in range(max_redirects + 1):
        if guard is not None:
            guard(url)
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
                                        headers={'Host': parsed.netloc, 'User-Agent': claim_evidence.USER_AGENT})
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
                raise PublicHTTPError(response.status)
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

def compare_claim(text, passages):
    selected = claim_evidence.claims(text)
    return claim_evidence.comparison(selected[0], passages) if selected else None


def google_headlines(query):
    raw,_=public_get('https://news.google.com/rss/search?q='+quote(query)+'&hl=en&gl=US&ceid=US:en', timeout=(2, 3))
    return [{'title':row.findtext('title',''), 'url':row.findtext('link',''),'source':row.findtext('source',''),
             'published':row.findtext('pubDate',''),'kind':'Headline'}
            for row in ET.fromstring(raw).findall('./channel/item')[:6]]


def published_fact_checks(query):
    from bs4 import BeautifulSoup
    # Use the public search feed. Its robots policy excludes the WordPress REST API.
    url = 'https://www.factcheck.org/feed/'
    raw, _, _ = claim_evidence.crawl(url, public_get)
    items = ET.fromstring(raw).findall('./channel/item')[:20]
    terms = set(claim_evidence.keywords(query).lower().split())
    items = sorted(items, key=lambda item:len(terms & set(re.findall(r"\w+",item.findtext('title','').lower()))), reverse=True)
    return [dict(title=item.findtext('title', ''), url=item.findtext('link', ''),
                 passage=BeautifulSoup(item.findtext('description', ''), 'html.parser').get_text(' ', strip=True)[:500],
                 source='FactCheck.org', published=item.findtext('pubDate', ''), kind='Published fact-check excerpt')
            for item in items[:5] if terms & set(re.findall(r"\w+",item.findtext('title','').lower()))]


def encyclopedia_search(query):
    params = {'q':query, 'limit':3}
    from urllib.parse import urlencode
    raw,_ = public_get('https://en.wikipedia.org/w/rest.php/v1/search/page?' + urlencode(params), timeout=(2,3))
    return [dict(title=item['title'], url='https://en.wikipedia.org/wiki/' + quote(item['title'].replace(' ','_')),
                 source='Wikipedia', published='', kind='Encyclopedia article')
            for item in json.loads(raw).get('pages',[])]


def fact_check_ratings(text):
    # Keep close matches for retrieval. Only a fetched publisher match can become evidence.
    key = os.getenv('FACT_CHECK_TOOLS_KEY')
    if not key:
        return []
    claim = text.strip()[:1000]
    response = requests.get('https://factchecktools.googleapis.com/v1alpha1/claims:search',
                            params={'query':claim, 'languageCode':'en', 'pageSize':5},
                            headers={'X-Goog-Api-Key':key}, timeout=(3,5), allow_redirects=False)
    if response.status_code != 200:
        raise ValueError('ClaimReview request failed')
    response.raise_for_status()
    rows = []
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get('claims', []), list):
        raise ValueError('Invalid ClaimReview response')
    for item in data.get('claims', []):
        if (not isinstance(item, dict) or not isinstance(item.get('text'), str)
                or not item['text'].strip() or not isinstance(item.get('claimReview'), list)):
            continue
        if len(item['text']) > 1000:
            continue
        for review in item.get('claimReview', []):
            if not isinstance(review, dict) or not isinstance(review.get('url'), str):
                continue
            rating = str(review.get('textualRating') or '').strip().lower()
            publisher = review.get('publisher') or {}
            if not isinstance(publisher, dict):
                continue
            if rating in claim_evidence.RATINGS and review.get('url','').startswith('https://'):
                rows.append({'title':review.get('title') or item['text'], 'reviewed_claim':item['text'],
                             'indexed_rating':claim_evidence.RATINGS[rating],
                             'source':publisher.get('name','Fact checker'),
                             'url':review['url'],'kind':'Published claim rating','published':review.get('reviewDate','')})
    rows.sort(key=lambda r:claim_evidence.review_key(r['reviewed_claim']) != claim_evidence.review_key(claim))
    return rows


def evidence(text):
    import review_index
    providers = [('Google News', google_headlines), ('FactCheck.org', published_fact_checks),
                 ('Wikipedia', encyclopedia_search)]
    import news_search
    enabled = news_search.configured()
    if enabled['Review archive']:
        import claim_archive
        providers.append(('Review archive', claim_archive.search))
    if enabled['Factly']:
        providers.append(('Factly', lambda query: news_search.factly(query, public_get)))
    if enabled['Bing News']:
        providers.append(('Bing News', lambda query: news_search.bing_news(query, public_get)))
    import publisher_index
    if publisher_index.INDEX.is_file() and os.getenv('CLAIMVEN_PUBLISHER_INDEX','1') == '1':
        providers.append(('Publisher archives', publisher_index.search))
    if review_index.enabled():
        providers.append(('Historical reviews', review_index.search))
    if review_index.FEVER.is_file() and os.getenv('CLAIMVEN_FEVER','1') == '1':
        providers.append(('FEVER',review_index.fever))
    import hybrid_index
    if hybrid_index.INDEX.is_file() and os.getenv('CLAIMVEN_HYBRID_INDEX','1') == '1':
        providers.append(('Indexed sources', hybrid_index.search))
    if enabled['ClaimReview']:
        providers.append(('ClaimReview', fact_check_ratings))
    if enabled['Brave Search']:
        providers.append(('Brave Search', claim_evidence.brave_search))
    return claim_evidence.lookup(text, providers, public_get)


def plagiarism(text, references):
    # Passage shingles allow an interpretable overlap score with a declared corpus.
    def tokens(t): return re.findall(r'\w+',t.lower())
    def shingles(ts): return {tuple(ts[i:i+5]) for i in range(max(0,len(ts)-4))}
    ts=tokens(text); covered=set(); matches=[]; semantic=[]
    for ref in references[:20]:
        reftext=ref.get('text','')[:100000]; grams=shingles(tokens(reftext))
        positions=[i for i in range(max(0,len(ts)-4)) if tuple(ts[i:i+5]) in grams]
        if positions:
            for i in positions: covered.update(range(i,i+5))
            matches.append({'title':ref.get('title','Reference'), 'url':ref.get('url',''),
                'matching_shingles':len(positions),'excerpt':' '.join(ts[positions[0]:positions[0]+5])})
        submitted = [s[:1200] for s in claim_evidence.sentences(text) if len(s.split()) >= 6][:24]
        cited = [s[:1200] for s in claim_evidence.sentences(reftext) if len(s.split()) >= 6][:32]
        if submitted and cited:
            vectors = claim_evidence.encode_texts(submitted+cited)
            if vectors is not None:
                similarity = vectors[:len(submitted)] @ vectors[len(submitted):].T
                i,j = np.unravel_index(np.argmax(similarity), similarity.shape)
                if similarity[i,j] >= .75:
                    semantic.append(dict(title=ref.get('title','Reference'), url=ref.get('url',''),
                                         submitted=submitted[i], reference=cited[j], cosine=round(float(similarity[i,j]),4)))
    return {'status':'compared' if references else 'no_corpus','overlap_pct':round(100*len(covered)/max(1,len(ts)),1) if references else None,
        'references_checked':min(20,len(references)),'matches':matches,'semantic_matches':semantic,
        'note':'Overlap counts exact five-word matches in the compared references. Semantic matches are passages to review for attribution.'}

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
    elif extension == '.mp3':
        valid = data.startswith(b'ID3') or (len(data) >= 4 and data[0] == 255 and data[1] & 224 == 224)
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


def news_video_checks(path, speech, signals, request_id, timings):
    """Optional diagnostics, isolated from claim extraction and factual decisions."""
    audio = path.with_suffix('.wav')
    checks = []
    if video_generation_enabled() and not disabled('video'):
        checks.append(('video_generation', 'AI video generation', path))
    if speech.get('text') and audio.is_file() and voice_enabled() and not disabled('audio'):
        checks.append(('audio', 'Synthetic speech in video', audio))
    for task, name, media in checks:
        try:
            with analysis_stage(request_id, task, timings):
                if task == 'audio':
                    from voice_generation import classify
                else:
                    from video_generation import classify
                row = classify(media)
                signals.append(dict(row, id=task, name=name))
        except Exception:
            signals.append(dict(id=task, name=name, status='unavailable', probability=None,
                                verdict='Unavailable', explanation='This optional media check could not run.'))


def execute(mode,text,url,raw,filename,reference_text,live_evidence,save=True,dropbox_url='',request_id=None,image_web_search=False,video_check='auto',audio_check='auto'):
    request_id = request_id or uuid.uuid4().hex
    timings = {}
    started=time.monotonic(); signals=[]; ev={'status':'not_requested','items':[]}; refs=[]
    import news_analysis
    is_news = mode in ('news','all')
    parts = [('Submitted text', text)] if text and is_news else []
    screen, speech = {}, {}
    spoken = ''
    generation = mode == 'video' and video_check != 'edits' and video_generation_enabled()
    voice = mode == 'audio' and audio_check != 'edits' and voice_enabled()
    if audio_check == 'voice' and not voice:
        raise HTTPException(503, 'Speech generation analysis is unavailable on this server.')
    if video_check == 'generation' and not generation:
        raise HTTPException(503, 'Video generation analysis is unavailable on this server.')
    if dropbox_url:
        raw,_ = public_get(dropbox_url, MAX_BYTES, dropbox=True)
    input_kind = 'text'
    link_error = ''
    if url and (is_news or (not text and not raw)):
        if not claim_evidence.verified_url(url):
            raise ValueError('Enter a public HTTP or HTTPS link without login details.')
        try:
            article,url,linked,name = remote_submission(url)
        except (ValueError, OSError, requests.RequestException):
            if not is_news or not (raw or text):
                raise
            article, linked = '', None
            link_error = 'The submitted link could not be read. Only the other inputs were checked.'
        if linked is not None:
            if raw is not None:
                raise ValueError('With an upload, use an article URL. Check a second media file separately.')
            raw,filename = linked,name
        elif article.strip():
            parts.append(('Linked article', article))
            text = '\n'.join(filter(None,[text,article]))[:50000]
        elif is_news and (raw or text):
            link_error = link_error or 'No readable article found at the link. Only the other inputs were checked.'
        else:
            raise ValueError('No readable article found. Paste the text or use a direct media link.')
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
            if is_news:
                parts.append(('Document', extracted))
            text = (text + '\n' + extracted).strip()[:50000]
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
            if is_news:
                screen = news_analysis.screen_text(raw)
            single_image = mode == 'image' and v6_primary()
            vision = {} if single_image else describe_image(raw)
            if v6_primary():
                from image_v6 import classify, UnsupportedImage
                if disabled('image_ai'):
                    if not is_news:
                        raise HTTPException(503, 'The V6 image detector is disabled.')
                    signals.append(unavailable('image_ai'))
                else:
                    with analysis_stage(request_id, 'image_v6', timings):
                        try:
                            signals.append(classify(raw))
                        except UnsupportedImage as exc:
                            if not is_news:
                                raise
                            signals.append(dict(unavailable('image_ai', str(exc)), verdict='Unsupported image'))
                        except Exception as exc:
                            if not is_news:
                                raise HTTPException(503, f'V6 inference failed. Request {request_id}.') from exc
                            logging.warning('Optional image inference failed for news request %s', request_id)
                            signals.append(dict(unavailable('image_ai', 'Image inference failed.'),
                                                verdict='Unavailable'))
            elif v53_primary() and not disabled('image_ai'):
                with analysis_stage(request_id,'image_v53',timings):
                    try:
                        signals.append(image_review.primary_signal(raw))
                    except Exception as exc:
                        raise HTTPException(503,f'Image detector V5.3 could not run. Retry or check local model files. Request {request_id}.') from exc
            else:
                signals.append(image_signal('image_ai',raw))
            if not single_image:
                signals.append(image_signal('image_manipulation',raw))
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
                if voice:
                    if disabled('audio'):
                        raise HTTPException(503, 'Speech detection is disabled.')
                    from voice_generation import classify
                    import soundfile as sf
                    conversion_result = None
                    with analysis_stage(request_id, 'voice_generation', timings):
                        try:
                            media_result = classify(path)
                        except (sf.LibsndfileError, ValueError) as exc:
                            raise HTTPException(400,'Cannot read the speech samples. Try exporting a clear WAV recording.') from exc
                        except Exception as exc:
                            raise HTTPException(503,f'Voice model unavailable. Request {request_id}.') from exc
                elif task == 'audio':
                    media_result, conversion_result = audio_signals(path)
                elif generation:
                    if disabled('video'):
                        raise HTTPException(503, 'Video analysis is disabled.')
                    from video_generation import classify, VideoInputError
                    conversion_result = None
                    with analysis_stage(request_id, 'video_generation', timings):
                        try:
                            media_result = classify(path)
                        except VideoInputError as exc:
                            raise HTTPException(400, str(exc)) from exc
                        except Exception as exc:
                            raise HTTPException(503, f'Video model unavailable. Retry or check the installed weights. Request {request_id}.') from exc
                else:
                    media_result, conversion_result = video_signal(path), None
                if task == 'video' and mode in ('news','all'):
                    from transcription import transcript_video
                    media_result['transcript'] = transcript_video(path)
                    screen = news_analysis.screen_text(path, video=True)
                if is_news and task == 'audio' and not media_result.get('transcript'):
                    from transcription import transcript
                    media_result['transcript'] = transcript(path)
                if is_news and media_result.get('transcript', {}).get('text'):
                    from news_speech import refine
                    with analysis_stage(request_id, 'news_speech', timings):
                        track = path.with_suffix('.wav') if task == 'video' else path
                        media_result['transcript'] = refine(track, media_result['transcript'])
                signals.append(media_result)
                if not generation and not voice:
                    signals.append(edit_signal(path,'audio_edits' if task=='audio' else 'video_edits'))
                if conversion_result is not None:
                    signals.append(conversion_result)
                if is_news and task == 'video':
                    news_video_checks(path, media_result['transcript'], signals, request_id, timings)
                spoken = media_result.get('transcript', {}).get('text') or ''
                if is_news:
                    speech = media_result.get('transcript', {})
                if spoken and is_news and not text:
                    news = text_signal('fake_news', spoken)
                    news['name'] = 'Transcript news credibility'
                    signals.append(news)
        else: raise ValueError('Unsupported file. Use TXT, DOCX, PDF, JPG, PNG, WEBP, M4A, MP3, WAV, FLAC, OGG, MP4, WEBM or MOV.')
    evidence_text = ''
    if is_news:
        if spoken:
            parts.append(('Speech', speech.get('segments_text') or spoken))
        for sample in screen.get('samples',[]):
            where = 'Image text' if sample['seconds'] is None else f"Screen at {sample['seconds']:g}s"
            parts.append((where,sample['text']))
        evidence_text, origins, limited = news_analysis.prepare(parts)
        with analysis_stage(request_id,'evidence_retrieval',timings):
            import basic_facts
            ev = basic_facts.retrieve(evidence_text, live=live_evidence,
                                      search=evidence if live_evidence else news_analysis.local_claims,
                                      fetch=public_get, split=claim_evidence.claims)
        ev['coverage_limited'] = bool(limited or link_error or ev.get('coverage_limited') or spoken or screen.get('samples'))
        ev['transcript_used'] = bool(spoken)
        ev['single_submitted_claim'] = bool(parts and parts[0][0] == 'Submitted text' and
                                            len(claim_evidence.sentences(parts[0][1])) == 1)
        ev['live_requested'] = bool(live_evidence)
        news_analysis.brief(ev,origins,url,reference_text)
        refs.extend(dict(title=r['title'],url=r['url'],text=r['passage']) for r in ev['items']
                    if r.get('passage') and r.get('link_status') == 'retrieved' and r.get('comparison'))
    overlap = plagiarism(text,refs) if text and mode in ('text','all') else None
    if not signals and overlap is None: raise ValueError('Add text, a supported file or a public article URL.')
    research_dir = os.getenv('CLAIMVEN_RESEARCH_HEADS')
    if research_dir and not (generation or voice) and not cloud_accounts.on_vercel() and not (input_kind=='image' and v6_primary()):
        from research_worker import compare
        primary = {'image':'image_ai','audio':'audio','video':'video','text':'ai_text'}[input_kind]
        if any(s['id']==primary and s['status']=='analyzed' for s in signals) and not disabled('research_'+input_kind):
            with analysis_stage(request_id,'research_comparison',timings):
                signals.append(compare(research_dir,input_kind,text.encode() if input_kind=='text' else raw))
    result={'id':uuid.uuid4().hex,'created_at':datetime.now(timezone.utc).isoformat(),'mode':mode,
        'title':(text[:110] or filename or url),'signals':signals,'evidence':ev,'plagiarism':overlap,
        'reference_comparison':next((c['reference'] for c in ev.get('claims',[]) if c.get('reference')), None),
        'source':source_info('' if link_error else url),
        'fusion':{'method':'explainable decision policy','probability':None,
            'note':'Scores measure different tasks and are kept separate. A title and image supplied together receive a separate learned Fakeddit score. Other detector outputs retain their individual meanings.'},
        'limitations':['Automated scores are research signals and can be wrong.','AI-generated content may be factual; human-written content may be false.',
            'Evidence headlines are not proof of support or contradiction.'],
        'elapsed_seconds':round(time.monotonic()-started,2), 'input_kind': input_kind, 'saved': save}
    from report_findings import findings
    if is_news:
        result['news_inputs'] = dict(speech=speech, screen=screen, url=url, link_error=link_error,
                                     channels=list(dict.fromkeys(name for name,body in parts if body)))
        result['fusion'] = dict(method='claim_retrieval', probability=None,
            note='Factual verdicts use matching reviews or structured geographic records. Media signals alone cannot establish a claim.')
        result['limitations'] = ['Up to six distinct claims are checked. English speech covers up to two minutes. Screen text comes from up to eight frames. Extraction may miss or misread details.']
    if voice:
        result['fusion'] = dict(method='median_speech_score',probability=None,
                                note='W2V2-AASIST checks up to five short samples. Each usable sample has equal weight.')
        result['limitations'] = ['Intended for spoken voice. Short edits may fall between samples. Speaker identity is unverified.']
        if suffix == '.m4a':
            result['limitations'].append('M4A decoding covers up to the first two minutes.')
    if generation:
        result['fusion'] = dict(method='median_frame_logit', probability=None,
                                note='One video classifier scores each sampled frame. The middle score determines the clip prediction.')
        result['limitations'] = ['Only the center square of each sampled frame was examined.',
                                 'This check estimates visual generation. It cannot establish the truth of a caption or the origin of the audio.']
    if raw and input_kind in ('image','video','audio'):
        from content_credentials import inspect
        result['provenance'] = inspect(raw,Path(filename).suffix.lower())
        match = media_reference(raw, input_kind) if is_news else None
        result['media_reference'] = match
        if match:
            ev['items'].append(match)  # Citation positions must stay stable.
    if input_kind == 'image':
        result['image_metadata'] = image_review.metadata(raw)
    if not is_news:
        result.pop('media_reference', None)
        result['source'] = {}
        result['limitations'] = ['AI detection is experimental. A model score cannot establish how a file was created.']
        result['fusion'] = dict(method='separate_checks',probability=None,note='Each detector measures a separate pattern in your submission.')
    result['findings'] = findings(result, text)
    if input_kind == 'image':
        result['vision'] = vision
        result['limitations'].append('JPEG recompression can hide edit traces. The manipulation check cannot reliably identify face swaps.')
        if is_news and not result.get('media_reference'):
            try:
                lead=image_review.lookup(raw,media_sources())
            except (ImportError,OSError,ValueError):
                result['visual_lookup']='unavailable'
            else:
                result['visual_lookup']='similar' if lead else 'no_match'
                if lead:
                    ev['items'].append(lead)
        elif is_news:
            result['visual_lookup']='exact'
        if image_web_search and is_news and cloud_accounts.SESSION.get():
            with analysis_stage(request_id,'reverse_image_search',timings):
                status,leads=image_review.web_matches(raw)
            result['web_lookup']=status
            ev['items'].extend(leads)
        if not (v53_primary() or v6_primary()) and not cloud_accounts.on_vercel() and not disabled('research_image'):
            with analysis_stage(request_id,'image_research',timings):
                research=image_review.research(raw)
                if research:
                    result['image_research']=research
    result.update(request_id=request_id, stage_ms=dict(timings))
    result['summary'] = result['findings']['reason']
    result['verdict'] = result['findings']['classification']
    from evidence_envelope import build_envelopes
    for row in signals:
        task = row['id']
        if task in TASKS and row.get('status') == 'analyzed' and not row.get('revision'):
            path = ROOT/'models/public'/task/('model.joblib' if uses_joblib(task) else 'model.pt')
            if path.is_file():
                row['revision'] = checkpoint_digest(path, path.stat().st_mtime_ns)
    result['evidence_envelopes'] = build_envelopes(result)
    result['evidence_schema_version'] = 1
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
    for key in ('tamper_mask',):
        folder = ROOT / 'models/public' / key
        if (folder/'report.json').exists() and (folder/'model.joblib').exists():
            auxiliary.append({'id':key, 'report':json.loads((folder/'report.json').read_text(encoding='utf-8'))})
    from evidence_models import MODELS
    auxiliary.append({'id':'evidence_stance','report':{'dataset':'MultiNLI',
                      'architecture':'BART Large MNLI', 'scope':'Experimental passage relations'}})
    providers = {key:{'repository':repo,'revision':rev,'loading':'optional local checkpoint'}
                 for key,(repo,rev) in MODELS.items()}
    return {'models':registry(),'auxiliary':auxiliary,'evidence_models':providers,
            'device':'CPU','legacy_synthetic_models_used':False}

@router.get('/datasets')
def datasets():
    p=ROOT/'data/catalog.json'
    return json.loads(p.read_text(encoding='utf-8'))

_jobs = {}


def job_owner():
    session = cloud_accounts.SESSION.get()
    return ('cloud', session[0]) if session else ('local', OWNER.get())


async def run_job(job, args):
    try:
        async with ANALYSIS_SLOTS:
            job['status'] = 'running'
            report = await run_in_threadpool(execute, *args)
            if report.get('saved'):
                job.update(status='completed', report_id=report['id'])
            else:
                job.update(status='save_failed', detail='History unavailable. Retry with synchronous analysis.')
    except (ValueError, UnidentifiedImageError, OSError, ET.ParseError, BadZipFile):
        job.update(status='failed', detail='Check the submitted file or text and try again.')
    except Exception:
        job.update(status='failed', detail='Analysis failed. Retry with the request ID.')
    finally:
        job.pop('task', None)
        asyncio.get_running_loop().call_later(900, _jobs.pop, job['id'], None)


@router.get('/jobs/{job_id}')
async def job_status(job_id: str):
    job = _jobs.get(job_id)
    if not job or job['owner'] != job_owner():
        raise HTTPException(404, 'Job not found.')
    return {key:value for key,value in job.items() if key not in ('task','owner')}


@router.post('/jobs')
@router.post('/analyze')
async def analyze(request:Request,mode:str=Form('all'),text:str=Form(''),url:str=Form(''),reference_text:str=Form(''),
                  live_evidence:bool=Form(False),file:UploadFile|None=File(None),
                  save:bool=Form(True),dropbox_url:str=Form(''),dropbox_name:str=Form(''),
                  storage_path:str=Form(''), original_name:str=Form(''),image_web_search:bool=Form(False),
                  video_check:str=Form('auto'),audio_check:str=Form('auto')):
    request_id = getattr(request.state, 'analysis_id', None) or uuid.uuid4().hex
    if mode not in ('news','text','image','video','audio','all'): raise HTTPException(400,'Unknown detector mode.')
    if audio_check not in ('auto','voice','edits') or (audio_check != 'auto' and mode != 'audio'):
        raise HTTPException(400,'Choose a valid audio check.')
    if video_check not in ('auto','generation','edits') or (video_check != 'auto' and mode != 'video'):
        raise HTTPException(400, 'Choose a valid video check.')
    if len(text)>50000 or len(reference_text)>100000: raise HTTPException(413,'Text exceeds the supported length.')
    if max(len(url), len(dropbox_url)) > 4096:
        raise HTTPException(413,'The URL is too long.')
    if dropbox_url and (file or (url and mode not in ('news','all')) or not Path(dropbox_name).suffix.lower() in FILE_TYPES):
        raise HTTPException(400,'Select one supported Dropbox file at a time.')
    ai_mode = mode in ('text','image','video','audio')
    if image_web_search and (mode not in ('news','all') or not cloud_accounts.SESSION.get()):
        raise HTTPException(403,'Sign in and select News to use web image search.')
    limit = min(direct_upload_limit(), 20_000_000) if ai_mode else direct_upload_limit()
    if storage_path and (file or dropbox_url or (url and mode not in ('news','all')) or not original_name or
                         Path(storage_path).suffix.lower() != Path(original_name).suffix.lower() or
                         Path(original_name).suffix.lower() not in FILE_TYPES):
        raise HTTPException(400, 'Invalid stored submission.')
    raw = await file.read(limit + 1) if file else None
    if raw and len(raw) > limit:
        raise HTTPException(413, f'File exceeds the direct upload limit of {limit:,} bytes.')
    if cloud_accounts.on_vercel() and not cloud_accounts.SESSION.get():
        save = False
    if request.url.path.endswith('/jobs'):
        if cloud_accounts.on_vercel():
            raise HTTPException(503, 'Background jobs require a persistent worker.')
        if not save or not job_owner()[1]:
            raise HTTPException(400, 'Jobs require an authenticated account and history enabled.')
        if len(_jobs) >= 256 or sum('task' in j for j in _jobs.values()) >= 4:
            raise HTTPException(429, 'Analysis queue full. Try again shortly.')
        if storage_path:
            raise HTTPException(400, 'Use direct analysis for stored uploads.')
        filename = Path(file.filename or '').name if file else Path(dropbox_name).name
        if file and not raw:
            raise HTTPException(400, 'The selected file is empty.')
        job = _jobs[request_id] = dict(id=request_id, status='queued', owner=job_owner())
        args = (mode,text.strip(),url.strip(),raw,filename[:300],reference_text,
                live_evidence,save,dropbox_url.strip(),request_id,image_web_search,video_check,audio_check)
        job['task'] = asyncio.create_task(run_job(job, args))
        return JSONResponse({'id': request_id, 'status': 'queued'}, status_code=202)
    try:
        async with ANALYSIS_SLOTS:
            filename = Path(file.filename or '').name if file else Path(dropbox_name).name
            if storage_path:
                filename = Path(original_name).name
                raw = await run_in_threadpool(cloud_accounts.read_upload, storage_path, 20_000_000)
            if (file or storage_path) and not raw:
                raise ValueError('The selected file is empty.')
            return await run_in_threadpool(execute,mode,text.strip(),url.strip(),raw,filename[:300],reference_text,
                                          live_evidence,save,dropbox_url.strip(),request_id,image_web_search,video_check,audio_check)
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
