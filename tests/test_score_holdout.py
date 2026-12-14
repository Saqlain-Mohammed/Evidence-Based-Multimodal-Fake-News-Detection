import pytest
from evaluation.freeze_manifest import freeze
from evaluation.score_holdout import score


def test_selective_reporting_cannot_hide_failures():
    manifest = freeze([dict(id=str(i), group=str(i), sha256=f'{i:064x}', source='sample',
                            label=i%2, split='qualification') for i in range(4)])
    run = dict(task='ai_text',model_revision='a',policy_revision='b',manifest_sha256=manifest['sha256'],
               predictions=[dict(id='0',decision=0),dict(id='1',decision=1),dict(id='2',decision=-1)])
    result = score(manifest,run)['metrics']
    assert result['accuracy'] == result['decisive_coverage'] == .5
    assert result['missing_predictions'] == 1
    assert result['subgroups']['source']['sample']['n'] == 4
    run['predictions'].append(dict(id='0',decision=1))
    with pytest.raises(ValueError,match='duplicate'):
        score(manifest,run)
    manifest['examples'][0]['label'] = 1
    with pytest.raises(ValueError,match='Manifest mismatch'):
        score(manifest,run)
