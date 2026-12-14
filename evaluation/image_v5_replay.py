"""End-to-end, native resolution development replay."""
import json
from evaluation.image_v5 import OUT, samples
from evaluation.image_v5_hybrid import Hybrid
from evaluation.image_v5_validate import summarize


def run():
    import torch
    torch.set_num_threads(3)
    model = Hybrid()
    rows = []
    for key,source,label,raw in samples():
        rows.append(dict(key=key,source=source,label=label,**model.predict(raw)))
    report = dict(qualified=False, scope='Reused 384 development images', combined=summarize(rows))
    for source in ('CIFAKE','OpenFake'):
        report[source] = summarize([r for r in rows if r['source']==source])
    print(report)
    (OUT/'native-replay.json').write_text(json.dumps(dict(report,predictions=rows),indent=2))


if __name__=='__main__':
    run()
