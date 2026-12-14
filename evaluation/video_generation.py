"""Replay the 48 existing FakeParts development clips with a fixed decision rule."""
from hashlib import sha256
from pathlib import Path
import json
import time

from backend.video_generation import classify, VERSION
from training.provision_video import DIGEST

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/experiments' / VERSION


def main():
    plan = json.loads((ROOT/'evaluation/generated_video_trial.json').read_text())['sample_ids']['test']
    assert len(plan) == len(set(plan)) == 48
    OUT.mkdir(parents=True, exist_ok=True)
    counts = [[0, 0], [0, 0]]
    seen = set()
    for index, name in enumerate(plan, 1):
        key = sha256(name.encode()).hexdigest()
        path = ROOT/'data/public/fakeparts'/f'{key}.mp4'
        digest = sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError('Duplicate video in evaluation set')
        seen.add(digest)
        file = OUT / f'{digest}.json'
        if not file.exists():
            start = time.monotonic()
            result = classify(path)
            result['seconds'] = time.monotonic() - start
            tmp = file.with_suffix('.tmp')
            tmp.write_text(json.dumps(result))
            tmp.replace(file)
        row = json.loads(file.read_text())
        assert row['revision'] == DIGEST and row['version'] == VERSION
        counts[int(name.startswith('fake:'))][int(row['verdict']=='Likely AI-generated')] += 1
        print(index, counts, round(row['seconds'], 2), flush=True)
    (tn, fp), (fn, tp) = counts
    report = dict(n=len(plan), confusion=counts, accuracy=(tn+tp)/len(plan),
                  recall=tp/(tp+fn), false_positive_rate=fp/(fp+tn), qualified=False)
    (OUT/'metrics.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()
