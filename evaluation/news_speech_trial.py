"""Compare word errors on the same publicly labeled news clips, offline."""
import json
from pathlib import Path
import re
import sys
import tempfile

from evaluation.news_media_cases import speech
from training.prepare_review_index import records

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
from news_speech import refine
from transcription import transcript


def words(text):
    return re.findall(r'\w+', text.casefold())


def distance(source, target):
    costs = list(range(len(target)+1))
    for i, left in enumerate(source, 1):
        row = [i]
        for j, right in enumerate(target, 1):
            row.append(min(row[-1]+1, costs[j]+1, costs[j-1]+(left != right)))
        costs = row
    return costs[-1]


if __name__ == '__main__':
    import torch
    torch.set_num_threads(4)
    dev = records('dev')
    folder = Path(__file__).parent
    cases = json.loads((folder/'news_uploads.json').read_text(encoding='utf8'))['results']
    scores = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            if case['input'] != 'audio':
                continue
            file = Path(tmp)/'speech.wav'
            original = dev[int(case['case'].split('-')[1])]['claim']
            speech(file, original)
            first = transcript(file)
            second = refine(file, first)
            target = words(original)
            scores.append(dict(case=case['case'], words=len(target), engine=second['engine'],
                               first=distance(target, words(first['text'])),
                               second=distance(target, words(second['text']))))
    total = sum(s['words'] for s in scores)
    results = {k: sum(s[k] for s in scores)/total for k in ('first', 'second')}
    print(results)
    (folder/'news_speech.json').write_text(json.dumps(dict(
        scope='Word error rate on four Windows TTS clips. No numeral normalization.',
        word_error_rate=results, results=scores), indent=2)+'\n',encoding='utf8')
