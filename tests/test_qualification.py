import pytest

from evaluation.qualification import assess_binary, wilson_interval, fixed_fpr_threshold
import numpy as np


def test_fixed_fpr_threshold_handles_ties_and_perfect_scores():
    genuine = np.array([.1] * 95 + [.9] * 5)
    threshold = fixed_fpr_threshold(genuine, .02)
    assert (genuine >= threshold).mean() <= .02
    assert fixed_fpr_threshold([1., 1.], 0) > 1.


def test_fixed_fpr_threshold_preserves_allowed_tail():
    genuine = np.linspace(0, 1, 100)
    assert (genuine >= fixed_fpr_threshold(genuine, .05)).sum() == 5


def test_report_sample_size_examples():
    assert wilson_interval(870, 1000)[0] < .85
    assert wilson_interval(880, 1000)[0] > .85


def test_abstention_counts_as_miss():
    result = assess_binary([0, 1], [-1, -1], ['human', 'generated'])
    assert result['accuracy'] == 0
    assert result['decisive_coverage'] == 0
    assert not result['numerical_gates_passed']


def test_derivatives_cannot_inflate_independent_sample_count():
    result = assess_binary([0, 1] * 500, [0, 1] * 500, ['a', 'b'] * 500)
    assert result['independent_groups'] == 2
    assert not result['numerical_gates_passed']
    assert 'cluster' in result['interval_method']


def test_human_text_has_stricter_false_alarm_gate():
    labels = [0] * 500 + [1] * 500
    predictions = [1] * 15 + [0] * 485 + [1] * 500
    groups = list(map(str, range(1000)))
    assert assess_binary(labels, predictions, groups)['numerical_gates_passed']
    assert not assess_binary(labels, predictions, groups, human_text=True)['numerical_gates_passed']


@pytest.mark.parametrize('labels,predictions,groups', [
    ([0, 1], [0], ['a', 'b']), ([0, 1], [0, 2], ['a', 'b']),
    ([0, 1], [0, 1], ['', 'b']), ([0, 0], [0, 0], ['a', 'b']),
])
def test_invalid_evaluation_inputs_are_rejected(labels, predictions, groups):
    with pytest.raises(ValueError):
        assess_binary(labels, predictions, groups)
