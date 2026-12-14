"""Optional second pass on short English speech in news submissions only."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import logging
import os
import re

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd

MODEL = Path(__file__).resolve().parents[1]/'data/public/asr/whisper-small.en'
_lock = Lock()


@lru_cache(maxsize=1)
def load():
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    processor = WhisperProcessor.from_pretrained(str(MODEL), local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        str(MODEL), use_safetensors=True, local_files_only=True).eval()
    return processor, model


def decode(path):
    import torch
    with sf.SoundFile(str(path)) as stream:
        rate = stream.samplerate
        if len(stream) > 30 * rate or rate > 192000 or stream.channels > 8:
            return ''
        samples = stream.read(dtype='float32', always_2d=True).mean(axis=1)
    if rate != 16000:
        divisor = gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, rate // divisor)
    if not np.isfinite(samples).all() or not samples.size or abs(samples).max() < .002:
        return ''
    with _lock, torch.inference_mode():
        processor, model = load()
        inputs = processor(samples, sampling_rate=16000, return_tensors='pt', return_attention_mask=True)
        ids = model.generate(input_features=inputs.input_features,
                             attention_mask=inputs.attention_mask, max_new_tokens=180,
                             do_sample=False, num_beams=1)
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def refine(path, first):
    # Preserve the primary decoder for silence, unsupported media and long clips.
    if (os.getenv('CLAIMVEN_NEWS_WHISPER', '1') != '1' or not first.get('text')
            or not 0 < first.get('seconds', 0) <= 30 or not (MODEL/'verified.txt').is_file()):
        return first
    try:
        text = decode(path)
    except Exception as exc:
        logging.warning('Optional news transcription failed (%s)', type(exc).__name__)
        return first
    words = lambda s: re.findall(r'\w+', s.casefold())
    old, new = words(first['text']), words(text)
    if not new or not .5*len(old) <= len(new) <= 2*len(old) or len(set(old) & set(new)) < .5*len(set(old)):
        return first
    return dict(first, text=text, segments_text=text, engine='Whisper small.en (pretrained)',
                status='Transcribed · Check names and numbers against the recording')
