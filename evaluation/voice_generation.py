"""Evaluate the installed voice policy on new files from the public In-the-Wild viewer."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))
from voice_generation import classify, VERSION


def metrics(counts, new=None):
    def count(label, decision):
        return sum(n for (fresh, y, pred), n in counts.items()
                   if (new is None or fresh == new) and y == label and pred == decision)
    tn, fp, fn, tp = (count(i, j) for i in (0, 1) for j in (0, 1))
    decided = tp + tn + fp + fn
    total = decided + count(0, None) + count(1, None)
    return dict(total=total, decided=decided, correct=tp + tn, false_alarms=fp, missed=fn,
                coverage=decided / total if total else None,
                accuracy_decided=(tp + tn) / decided if decided else None,
                fpr_decided=fp / (fp + tn) if fp + tn else None,
                recall_decided=tp / (tp + fn) if tp + fn else None)


def main():
    data = ROOT/'data/public/in-the-wild-viewer'
    prior = json.loads((ROOT/'evaluation/w2v2_speech_trial.json').read_text())['predictions']
    speakers = {r['speaker'] for r in prior}
    old_ids = {r['id'] for r in prior}
    seen = {r['sha256'] for file in data.glob('*.json') for r in json.loads(file.read_text()) if r['id'] in old_ids}
    folder = ROOT/'artifacts/experiments/voice-generation'
    folder.mkdir(exist_ok=True, parents=True)
    counts = Counter()
    for offset in range(542,33000,811):
        for row in json.loads((data/f'{offset}.json').read_text()):
            key = row['sha256']
            if key in seen or row['id'] in old_ids:
                continue
            seen.add(key)
            path = data/(key+'.wav')
            if hashlib.sha256(path.read_bytes()).hexdigest() != key:
                raise ValueError('Unexpected audio contents')
            dest = folder/(key+'.json')
            if not dest.exists():
                result = classify(path)
                dest.write_text(json.dumps(dict(score=result['probability'], label=row['label'],
                                                new_speaker=row['speaker'] not in speakers)))
            value = json.loads(dest.read_text())['score']
            counts[row['speaker'] not in speakers,row['label'],None if value is None else int(value >= .5)] += 1
    result = dict(version=VERSION, qualified=False, dataset='In-the-Wild',
                  scope='Distinct files. Speakers can repeat. Pretraining overlap unknown.',
                  overall=metrics(counts), unseen_in_calibration=metrics(counts, True),
                  seen_in_calibration=metrics(counts, False))
    report = json.dumps(result, indent=2)
    (folder.parent/'voice-generation-metrics.json').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
