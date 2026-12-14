"""Replay the shipped paired signal on the de-duplicated Fakeddit test split."""
import json
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from training.train_paired import ROOT, read_splits
from training.paired_features import served_title, paired_scores


def main():
    model = joblib.load(ROOT / 'models/public/paired_news/model.joblib')
    start = perf_counter()
    test = read_splits(ROOT / 'data/public/fakeddit_pairs', test_only=True)['test']
    titles, images, labels = zip(*test)
    scores = paired_scores(model, [served_title(t) for t in titles], images)
    preds = np.array([round(float(s), 4) >= .5 for s in scores])
    result = dict(scope='Fakeddit test titles and images, class zero vs other categories including satire. '
                        'Proxy signal only. Timing includes test data loading and batched inference.',
                  n=len(test), accuracy=float(accuracy_score(labels, preds)),
                  balanced_accuracy=float(balanced_accuracy_score(labels, preds)),
                  majority_baseline=float(max(np.mean(labels), 1-np.mean(labels))),
                  macro_f1=float(f1_score(labels, preds, average='macro')),
                  confusion=confusion_matrix(labels, preds, labels=[False, True]).tolist(),
                  seconds=round(perf_counter()-start, 3))
    print(result)
    (ROOT / 'evaluation/news_paired.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
