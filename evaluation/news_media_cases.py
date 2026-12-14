"""Controlled uploads for exercising the actual decoders, OCR, ASR and claim pipeline."""
from pathlib import Path
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np


def speech(file, claim):
    # Only fixed test sentences are supplied. Pass them as data, never shell code.
    import os
    subprocess.run(['powershell.exe', '-NoProfile', '-Command', """
        $ErrorActionPreference = 'Stop'
        Add-Type -AssemblyName System.Speech
        $voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $voice.SetOutputToWaveFile($env:TEST_WAV)
        $voice.Speak($env:TEST_WORDS)
        $voice.Dispose()
    """], env=dict(os.environ, TEST_WAV=str(file.resolve()), TEST_WORDS=claim), check=True)


CASES = [
    ('image', 'Paris is the capital of France.', 'Genuine'),
    ('image', 'Sydney is the capital of Australia.', 'Fake'),
    ('silent', 'Tokyo is the capital of Japan.', 'Genuine'),
    ('silent', 'London is the capital of Canada.', 'Fake'),
    ('audio', 'The capital of England is London.', 'Genuine'),
    ('audio', 'Germany is in Africa.', 'Fake'),
    ('spoken-video', 'France is in Europe.', 'Genuine'),
    ('spoken-video', 'Canada is in Asia.', 'Fake'),
    ('caption-and-image', 'New Delhi is the capital of India.', 'Genuine'),
    ('caption-and-image', 'Hyderabad is the capital of India.', 'Fake'),
]


def media_cases():
    with tempfile.TemporaryDirectory() as tmp:
        for i, (kind, body, label) in enumerate(CASES):
            prefix = Path(tmp)/str(i)
            frame = np.zeros((480, 1280, 3), np.uint8)
            if kind != 'spoken-video':
                cv2.putText(frame, body, (45, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.8,
                            (255, 255, 255), 3, cv2.LINE_AA)
            wav = prefix.with_suffix('.wav')
            if kind in ('audio', 'spoken-video'):
                speech(wav, body)
            if 'image' in kind:
                file = prefix.with_suffix('.png')
                assert cv2.imwrite(str(file), frame)
            elif kind == 'audio':
                file = wav
            else:
                file = prefix.with_suffix('.avi')
                out = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*'MJPG'), 12, (1280, 480))
                for _ in range(72):
                    out.write(frame)
                out.release()
                if kind == 'spoken-video':
                    mp4 = prefix.with_suffix('.mp4')
                    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error',
                                    '-i', str(file), '-i', str(wav), '-c:v', 'mpeg4', '-c:a', 'aac',
                                    str(mp4)], check=True)
                    file = mp4
            yield f'{kind}-{i}', label, body if kind.startswith('caption') else '', file
