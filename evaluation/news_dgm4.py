"""External paired signal test. Never feed these examples into training or retrieval."""
import json
from zipfile import ZipFile
import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from evaluation.news_data import inputs
from training.paired_features import served_title, paired_scores, image_features
from training.paired_stack import combine, ROOT


def main():
    _, meta, archive = inputs()
    prefix = 'DGM4/origin/washington_post/'
    rows = [x for x in json.loads(meta.read_bytes()) if x['image'].startswith(prefix)]
    labels = np.array([x['fake_cls'] for x in rows])
    assert set(labels) == {'orig', 'text_swap', 'text_attribute'}
    with ZipFile(archive) as z:
        images = np.stack([image_features(z.read(x['image'].removeprefix('DGM4/origin/'))) for x in rows])
    titles = [served_title(x['text']) for x in rows]
    altered = labels != 'orig'

    def metrics(pred):
        return dict(accuracy=float(accuracy_score(altered, pred)),
                    balanced_accuracy=float(balanced_accuracy_score(altered, pred)),
                    macro_f1=float(f1_score(altered, pred, average='macro')),
                    confusion=confusion_matrix(altered, pred, labels=[False, True]).tolist(),
                    recall={k:float((pred == altered)[labels == k].mean()) for k in sorted(set(labels))})

    model = joblib.load(ROOT/'models/public/paired_news/model.joblib')
    scores = paired_scores(model, titles, images)
    result = dict(scope='DGM4 test, Washington Post original photos. Caption alteration only.',
                  n=len(rows), images=len({x['image'] for x in rows}),
                  counts={k:int(sum(labels == k)) for k in sorted(set(labels))},
                  majority_baseline=float((~altered).mean()), qualified=False,
                  shipped=metrics(np.array([round(float(s), 4) >= .5 for s in scores])))
    path = ROOT/'artifacts/experiments/news-paired-stack-20261214/paired.joblib'
    if path.exists():
        stack = joblib.load(path)
        text = hstack([stack[k].transform(titles) for k in ('words', 'chars')], format='csr')
        f = combine(*(m.predict_proba(x)[:, 1] for m,x in zip(stack['models'], (text, images))))
        result['experimental'] = metrics(stack['fusion'].predict_proba(f)[:, 1] >= stack['thresholds']['joint'])
    print(result)
    (ROOT/'evaluation/news_dgm4.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
