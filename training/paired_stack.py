"""Compare paired classifiers on the existing deduplicated Fakeddit split."""
from pathlib import Path
import json
import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits
from training.train_paired import read_splits, ROOT


def model_pair():
    return (LogisticRegression(C=4, max_iter=500, class_weight='balanced'),
            ExtraTreesClassifier(n_estimators=150, random_state=311, n_jobs=2, class_weight='balanced'))


def combine(a, b):
    return np.column_stack((a, b, a*b, abs(a-b)))


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    parts = read_splits(ROOT/'data/public/fakeddit_pairs')
    words = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)
    chars = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=3, sublinear_tf=True)
    titles = [r[0] for r in parts['train']]
    for v in (words, chars):
        v.fit(titles)
    def inputs(split):
        titles, images, y = zip(*parts[split])
        return (hstack([words.transform(titles), chars.transform(titles)], format='csr'),
                np.asarray(images)), np.asarray(y, dtype=int)
    xs,y = inputs('train')
    models = model_pair()
    cv = StratifiedKFold(5, shuffle=True, random_state=311)
    features = []
    for model,x in zip(models,xs):
        features.append(cross_val_predict(model,x,y,cv=cv,method='predict_proba')[:,1])
        model.fit(x,y)
    fusion = LogisticRegression(C=1).fit(combine(*features),y)
    def predict(split):
        xs,y = inputs(split)
        a,b = [m.predict_proba(x)[:,1] for m,x in zip(models,xs)]
        return dict(title=a,image=b,joint=fusion.predict_proba(combine(a,b))[:,1]),y
    val,vy = predict('val')
    thresholds = {k:float(max(np.linspace(.01,.99,99),key=lambda t:f1_score(vy,p>=t,average='macro'))) for k,p in val.items()}
    joblib.dump(dict(words=words,chars=chars,models=models,fusion=fusion,thresholds=thresholds),out/'paired.joblib',compress=3)
    scores,ty = predict('test')
    metrics = {}
    for k,p in scores.items():
        pred = p>=thresholds[k]
        metrics[k] = dict(accuracy=float(accuracy_score(ty,pred)),macro_f1=float(f1_score(ty,pred,average='macro')),
                          balanced_accuracy=float(balanced_accuracy_score(ty,pred)))
    result = dict(dataset='Fakeddit, class 0 vs other categories including satire',qualified=False,
                  counts={k:len(v) for k,v in parts.items()},thresholds=thresholds,metrics=metrics)
    (out/'report.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    with threadpool_limits(limits=2):
        run(parser.parse_args().output)
