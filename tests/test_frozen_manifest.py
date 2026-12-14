import pytest
from evaluation.freeze_manifest import freeze


def example(identifier, split, group, digest):
    return dict(id=identifier, split=split, group=group, sha256=digest * 64,
                label=0, source='consented test fixture')


def test_canonical_manifest_is_order_independent():
    rows = [example('a', 'train', 'a', 'a'), example('b', 'qualification', 'b', 'b')]
    assert freeze(rows)['sha256'] == freeze(list(reversed(rows)))['sha256']


@pytest.mark.parametrize('group,digest', [('a', 'b'), ('b', 'a')])
def test_derivative_and_byte_leakage_are_rejected(group, digest):
    rows = [example('a', 'train', 'a', 'a'), example('b', 'qualification', group, digest)]
    with pytest.raises(ValueError, match='leakage'):
        freeze(rows)


def test_manifest_requires_qualification_examples():
    with pytest.raises(ValueError, match='Qualification'):
        freeze([example('a', 'train', 'a', 'a')])
