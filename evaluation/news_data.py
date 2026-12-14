"""Pinned evaluation inputs. These files are never used by the serving index."""
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download

DATA = Path(__file__).resolve().parents[1] / 'data/public/news_benchmarks'
FILES = [
    ('vcmt794/mocheg-test', 'a72342a67b6bb5e930f8a2aa5fc3b051690c0f74', 'train.json',
     'a91431c843a38ded8e670328fadd8d135866f335d6a95adbf79d7521bb9154cd'),
    ('rshaojimmy/DGM4', '9efd3f1ca14cb1dac1692cdce0beea6844b968a6', 'metadata/test.json',
     'b58b29c4cf0f40cdf791189181ad57821f9359e358e93683cc702db3a41c0a18'),
    ('rshaojimmy/DGM4', '9efd3f1ca14cb1dac1692cdce0beea6844b968a6', 'origin/washington_post.zip',
     'c7b7cf1dd358c51d1ee76fd4c5e9d691b16ca20a498b9c08718a9378186befcf'),
]


def inputs(count=3):
    for repo, revision, filename, expected in FILES[:count]:
        path = DATA/repo/filename
        if not path.is_file():
            hf_hub_download(repo, filename, repo_type='dataset', revision=revision, local_dir=DATA/repo)
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError('Unexpected checksum for ' + filename)
        yield path


if __name__ == '__main__':
    for path in inputs():
        print('Verified', path.name, flush=True)
