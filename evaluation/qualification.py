"""Binary release diagnostics from report section 7.1.

Positive labels mean generated/manipulated. Missing predictions count as misses.
These numerical checks require a separately audited, untouched grouped holdout.
"""
from math import sqrt

import numpy as np


def fixed_fpr_threshold(genuine_calibration_scores, maximum_fpr):
    """Select only from genuine calibration data, with ties handled conservatively.

    A value above 1 disables positive predictions when even a score of 1 would
    exceed the empirical limit. This is an empirical operating point, not an
    upper confidence bound on deployment false positives.
    """
    scores = np.asarray(genuine_calibration_scores, dtype=float)
    if (scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1)) or not 0 <= maximum_fpr < 1):
        raise ValueError('Finite calibration probabilities and FPR in [0, 1) required')
    allowed = int(np.floor(maximum_fpr * len(scores)))
    descending = np.sort(scores)[::-1]
    return float(np.nextafter(descending[allowed], np.inf))


def wilson_interval(correct, total):
    if total <= 0 or not 0 <= correct <= total:
        raise ValueError('Invalid success counts')
    z = 1.959963984540054
    rate = correct / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    margin = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [max(0., center - margin), min(1., center + margin)]


def assess_binary(labels, predictions, groups, *, human_text=False):
    """Return gates and diagnostics, never a claim of audited qualification.

    Use -1 for abstention, timeout, or inference failure. Groups identify related
    originals and derivatives. Cluster bootstrap supplements the Wilson bound.
    """
    y = np.asarray(labels)
    pred = np.asarray(predictions)
    group = np.asarray(groups, dtype=str)
    if y.ndim != 1 or pred.shape != y.shape or group.shape != y.shape or not len(y):
        raise ValueError('Aligned nonempty one-dimensional inputs are required')
    if set(y.tolist()) != {0, 1} or not set(pred.tolist()) <= {-1, 0, 1}:
        raise ValueError('Both binary classes and predictions in {-1, 0, 1} are required')
    if any(not value.strip() for value in group):
        raise ValueError('Every example needs a group identifier')
    correct = pred == y
    genuine = y == 0
    positive = y == 1
    group_names, inverse = np.unique(group, return_inverse=True)
    counts = np.bincount(inverse)
    successes = np.bincount(inverse, weights=correct)
    interval = wilson_interval(int(correct.sum()), len(y))
    method = 'wilson'
    if len(group_names) < len(y):
        rng = np.random.default_rng(20261212)
        rates = []
        for _ in range(2000):
            sample = rng.integers(0, len(counts), size=len(counts))
            rates.append(float(successes[sample].sum() / counts[sample].sum()))
        cluster = np.quantile(rates, [.025, .975]).tolist()
        interval = [min(interval[0], cluster[0]), max(interval[1], cluster[1])]
        method = 'wilson_and_cluster_bootstrap_conservative_envelope'
    false_alarms = float((pred[genuine] == 1).mean())
    genuine_groups = len(np.unique(group[genuine]))
    gates = {
        'independent_groups_at_least_1000': len(group_names) >= 1000,
        'genuine_groups_at_least_200': genuine_groups >= 200,
        'approximately_balanced': .4 <= float(positive.mean()) <= .6,
        'accuracy_lower_bound_at_least_85pct': interval[0] >= .85,
        'genuine_false_positive_limit': false_alarms <= (.02 if human_text else .05),
    }
    return {
        'n': len(y), 'independent_groups': len(group_names),
        'accuracy': float(correct.mean()), 'accuracy_ci95': interval,
        'interval_method': method, 'decisive_coverage': float((pred != -1).mean()),
        'balanced_accuracy': float((correct[genuine].mean() + correct[positive].mean()) / 2),
        'false_positive_rate': false_alarms,
        'genuine_recall': float(correct[genuine].mean()),
        'generated_recall': float(correct[positive].mean()),
        'gates': gates, 'numerical_gates_passed': all(gates.values()),
        'qualification_status': 'requires_independent_holdout_and_subgroup_audit',
    }
