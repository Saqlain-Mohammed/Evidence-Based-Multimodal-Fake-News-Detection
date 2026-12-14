"""Validate split provenance and create an immutable qualification manifest.

Input is JSONL with id, sha256, group, split, label and source. Related records
must use one shared group across all imported datasets. This checks recorded
groups and hashes; it cannot discover mislabeled identities or all near duplicates.
"""
import argparse
import hashlib
import json
from pathlib import Path

SPLITS = {'train', 'development', 'calibration', 'qualification', 'regression'}


def freeze(rows):
    seen_ids, hashes, groups = set(), {}, {}
    counts = {}
    for row in rows:
        for field in ('id', 'sha256', 'group', 'split', 'source'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'Missing {field}')
        if row['split'] not in SPLITS or row.get('label') not in (0, 1):
            raise ValueError('Unknown split or binary label')
        digest = row['sha256']
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Expected lowercase SHA-256')
        if row['id'] in seen_ids:
            raise ValueError('Duplicate example ID')
        seen_ids.add(row['id'])
        for value, mapping in ((digest, hashes), (row['group'], groups)):
            if value in mapping and mapping[value] != row['split']:
                raise ValueError('Cross-split hash or group leakage')
            mapping[value] = row['split']
        counts[row['split']] = counts.get(row['split'], 0) + 1
    if not counts.get('qualification'):
        raise ValueError('Qualification examples required')
    ordered = sorted(rows, key=lambda row: row['id'])
    encoded = json.dumps(ordered, sort_keys=True, separators=(',', ':')).encode()
    return dict(version=1, sha256=hashlib.sha256(encoded).hexdigest(), counts=counts, examples=ordered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding='utf-8').splitlines() if line.strip()]
    result = freeze(rows)
    # An existing frozen suite must get a new name, rather than be overwritten.
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
