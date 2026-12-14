"""Install the optional local English transcription model. No remote code or pickle."""
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

REVISION = 'e8727524f962ee844a7319d92be39ac1bd25655a'
DIGEST = '6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066'
MODEL = Path(__file__).resolve().parents[1]/'data/public/asr/whisper-small.en'


def main():
    snapshot_download('openai/whisper-small.en', revision=REVISION, local_dir=MODEL,
                      allow_patterns=['*.json', 'merges.txt', 'model.safetensors'], max_workers=3)
    with (MODEL/'model.safetensors').open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Unexpected Whisper weights')
    (MODEL/'verified.txt').write_text(REVISION, encoding='ascii')
    print('Verified English speech checkpoint')


if __name__ == '__main__':
    main()
