"""Audit baseline coverage, export raw predictions and summarize complete paired cases."""
import argparse
import json
from pathlib import Path

from baseline_core import aggregate, per_case
from dataset_v2 import read_rows, sha, validate_rows
from run_baseline import atomic_json, checkpoint_rows, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--coverage-only', action='store_true', help='Inspect partial records without estimating Q')
    a = p.parse_args()
    all_rows = read_rows(a.data)
    validate_rows(all_rows)
    meta = json.loads((a.run_dir / 'metadata.json').read_text())
    if digest(meta['identity']) != meta['signature'] or sha(a.data) != meta['identity']['data_sha256']:
        raise ValueError('Metadata or dataset hash mismatch')
    selected = set(meta['identity']['expected_ids'])
    rows = [r for r in all_rows if r['id'] in selected]
    if len(rows) != len(selected):
        raise ValueError('Unknown selected IDs')
    validate_rows(rows, expected_cases=None)
    records = checkpoint_rows(a.run_dir, rows, meta['signature'])
    coverage = dict(expected=len(rows), completed=len(records), missing_ids=[r['id'] for r in rows if r['id'] not in records],
                    complete=len(rows) == len(records))
    print(json.dumps(coverage, indent=2))
    if a.coverage_only:
        return
    if not coverage['complete']:
        raise ValueError('Incomplete run: resume it; full summaries refuse partial grids')
    predictions = [records[r['id']] for r in rows]
    result = aggregate(per_case(rows, predictions))
    result.update(coverage=coverage, data_sha256=sha(a.data), run_signature=meta['signature'],
                  truncated_submissions=sum(p.get('truncated', False) for p in predictions))
    atomic_json(a.run_dir / 'summary.json', result)
    # Reproducible derived export; the atomic per-row records remain authoritative.
    text = ''.join(json.dumps(x, ensure_ascii=False, allow_nan=False) + '\n' for x in predictions)
    from tempfile import NamedTemporaryFile
    import os
    with NamedTemporaryFile('w', dir=a.run_dir, delete=False, encoding='utf8') as f:
        f.write(text)
        temp = f.name
    os.replace(temp, a.run_dir / 'predictions.jsonl')
    print(json.dumps(result['pooled'], indent=2))


if __name__ == '__main__':
    main()
