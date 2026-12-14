"""CPU reference experiment on the inspected SemEval cohort."""
import hashlib
import json
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from training.transfer_text import ROOT, data, HASHES
from evaluation.ai_text_transfer import load, REVISIONS
from evaluation.qualification import fixed_fpr_threshold
from evaluation.reliability_metrics import measure


def balanced(df, n):
    return df.groupby('label',group_keys=False).sample(n=n,random_state=311)


def main():
    test = balanced(data('test'), 1000)
    digest = hashlib.sha256('\n'.join(test.family).encode()).hexdigest()
    prior = json.loads((ROOT/'evaluation/semeval_trial.json').read_text())
    if digest != prior['holdout_digest']:
        raise ValueError('Unexpected regression cohort')
    dev = data('dev')
    dev = balanced(dev[~dev.family.isin(test.family)],800)
    fit = balanced(dev,400)
    threshold = dev.drop(fit.index)
    seen = set(test.family) | set(dev.family)
    train = data('train')
    frames = [balanced(train[~train.family.isin(seen)],5000)]
    seen.update(frames[0].family)
    for domain in sorted(REVISIONS):
        frame = load(domain).rename(columns={'generated':'label'})
        frame['label'] = frame.label.astype(int)
        frame['family'] = frame.text.map(lambda s:' '.join(re.findall(r'\w+',s.casefold())[:35]))
        frame = frame[~frame.family.isin(seen) & (frame.family.str.len()>30)].drop_duplicates('family')
        frames.append(balanced(frame,min(850,frame.label.value_counts().min())))
        seen.update(frames[-1].family)
    mix = pd.concat([f[['text','label']] for f in frames],ignore_index=True)
    print('Fitting',len(mix),flush=True)
    classifier = make_pipeline(make_union(
        TfidfVectorizer(analyzer='char',ngram_range=(3,4),max_features=45000,sublinear_tf=True,min_df=5),
        TfidfVectorizer(ngram_range=(1,2),max_features=35000,sublinear_tf=True,min_df=5)),
        LinearSVC(C=2,dual=True,random_state=311))
    classifier.fit(mix.text.str.slice(0,2000),mix.label)
    def raw(df):
        return classifier.decision_function(df.text.str.slice(0,2000)).reshape(-1,1)
    calibrator = LogisticRegression().fit(raw(fit),fit.label)
    def scores(df):
        return calibrator.predict_proba(raw(df))[:,1]
    cutoff = fixed_fpr_threshold(scores(threshold[threshold.label==0]),.02)
    out = ROOT/'artifacts/detection-reliability'
    out.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(model=classifier,calibrator=calibrator,cutoff=cutoff,max_chars=2000),
                out/'multi-source-text.joblib',compress=3)
    p = scores(test)
    y = test.label.to_numpy()
    lengths = test.text.str.split().str.len().to_numpy()
    result = dict(scope='Inspected SemEval regression, prefix deduplication only. Author and prompt overlap unknown.',
                  semeval=HASHES, ghostbuster=REVISIONS,holdout_digest=digest,training=len(mix),
                  calibration=len(fit),threshold_selection=len(threshold),threshold=cutoff,
                  baseline=prior['results']['hc3']['document'],candidate=measure(y,p),
                  at_selected_threshold=dict(accuracy=float(np.mean((p>=cutoff)==y)),
                  false_positive_rate=float(np.mean(p[y==0]>=cutoff)),recall=float(np.mean(p[y==1]>=cutoff))),
                  by_length={})
    for name,mask in [('under_150',lengths<150),('150_to_399',(lengths>=150)&(lengths<400)),('400_plus',lengths>=400)]:
        if len(set(y[mask]))==2:
            result['by_length'][name]=measure(y[mask],p[mask])
    print(result['candidate'],result['at_selected_threshold'])
    (ROOT/'evaluation/multisource_text.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
