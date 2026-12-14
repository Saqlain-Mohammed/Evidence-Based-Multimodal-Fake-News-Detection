"""Evaluate a locked binary run against an independently frozen manifest."""
import argparse
import json
from pathlib import Path

from evaluation.freeze_manifest import freeze
from evaluation.qualification import assess_binary


def score(manifest, run):
    verified = freeze(manifest['examples'])
    if verified != manifest or run.get('manifest_sha256') != verified['sha256']:
        raise ValueError('Manifest mismatch')
    rows = [r for r in verified['examples'] if r['split']=='qualification']
    if len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('Duplicate qualification content')
    if not run.get('task') or not run.get('model_revision') or not run.get('policy_revision'):
        raise ValueError('Task, model revision and policy revision required')
    ids = {r['id'] for r in rows}
    predictions = {}
    for p in run['predictions']:
        if p['id'] not in ids or p['id'] in predictions:
            raise ValueError('Unexpected or duplicate prediction')
        if type(p['decision']) is not int or p['decision'] not in (-1,0,1):
            raise ValueError('Invalid decision')
        predictions[p['id']] = p['decision']
    y = [r['label'] for r in rows]
    decisions = [predictions.get(r['id'],-1) for r in rows]
    metrics = assess_binary(y, decisions, [r['group'] for r in rows],
                            human_text=run['task'] in ('ai_text','text_authorship'))
    metrics['missing_predictions'] = len(rows)-len(predictions)
    metrics['subgroups'] = {}
    for key in ('source','generator','language','length_band','codec','risk_group'):
        for value in sorted({r[key] for r in rows if r.get(key)}):
            subset = [(label,pred) for r,label,pred in zip(rows,y,decisions) if r.get(key)==value]
            genuine = [pred for label,pred in subset if label==0]
            metrics['subgroups'].setdefault(key,{})[value] = dict(
                n=len(subset),correct=sum(label==pred for label,pred in subset),
                decisive=sum(pred!=-1 for _,pred in subset),
                genuine=len(genuine),false_alarms=genuine.count(1))
    return {**{k:run[k] for k in ('task','model_revision','policy_revision','manifest_sha256')},
            'metrics':metrics}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('run',type=Path)
    args = parser.parse_args()
    print(json.dumps(score(json.loads(args.manifest.read_text(encoding='utf8')),
                           json.loads(args.run.read_text(encoding='utf8'))),indent=2))
