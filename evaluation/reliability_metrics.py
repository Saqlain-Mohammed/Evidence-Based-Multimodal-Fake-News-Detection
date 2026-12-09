"""Shared binary diagnostics. Positive means synthetic for the media benchmarks."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, roc_auc_score)


def measure(labels, scores):
    y, p = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    if set(y) != {0, 1} or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Both classes and finite probability scores are required")
    predictions = p >= .5
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel().tolist()
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(float(mask.mean() * abs(p[mask].mean() - y[mask].mean()))
              for b in range(10) if (mask := bins == b).any())
    return dict(n=len(y), confusion=[[tn, fp], [fn, tp]], accuracy=accuracy_score(y, predictions),
                precision=precision_score(y, predictions, zero_division=0), recall=tp/(tp+fn),
                specificity=tn/(tn+fp), false_positive_rate=fp/(fp+tn), false_negative_rate=fn/(fn+tp),
                f1=f1_score(y, predictions), roc_auc=roc_auc_score(y, p),
                average_precision=average_precision_score(y, p), brier=brier_score_loss(y, p),
                ece_10=ece, coverage_at_10_90=float(((p <= .1) | (p >= .9)).mean()),
                human_flag_rate_at_90=float((p[y == 0] >= .9).mean()),
                ai_recall_at_90=float((p[y == 1] >= .9).mean()))
