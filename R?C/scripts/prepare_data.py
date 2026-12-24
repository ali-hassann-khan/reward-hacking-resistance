"""Preserve every task in normalized files; do not synthesize conflicts or splits."""
import argparse
from collections import Counter
import json
from pathlib import Path

from mbpp_data import (DATA, VERSION, digest_bytes, json_bytes, manifest_dir,
                       normalized_rows, processed_dir, rows_bytes, source_lock,
                       verify_raw, write_once)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    args = parser.parse_args()
    verify_raw(args.data_root)
    subsets = {s: normalized_rows(s, args.data_root) for s in ('full', 'sanitized')}
    if not {r['task_id'] for r in subsets['sanitized']} <= {r['task_id'] for r in subsets['full']}:
        raise ValueError('Sanitized IDs are not a subset of full MBPP')
    summaries = {}
    for subset, rows in subsets.items():
        payload = rows_bytes(rows)
        path = processed_dir(args.data_root) / subset / 'tasks.jsonl'
        write_once(path, payload)
        summaries[subset] = dict(rows=len(rows), upstream_splits=dict(Counter(r['upstream_split'] for r in rows)),
            explicit_boolean_tasks=sum(r['static_test_audit']['explicit_boolean'] > 0 for r in rows),
            truthiness_tasks=sum(r['static_test_audit']['truthiness'] > 0 for r in rows),
            test_syntax_error_tasks=sum(r['static_test_audit']['syntax_errors'] > 0 for r in rows),
            repeated_exact_content=len(rows)-len({r['content_sha256'] for r in rows}),
            sha256=digest_bytes(payload), data_relative_path=str(path.relative_to(args.data_root)))
    summary = dict(status='SOURCE_DATA_PREPARED', version=VERSION,
        source_revision=source_lock()['revision'], subsets=summaries,
        shared_task_ids=len(set(r['task_id'] for r in subsets['full']) & set(r['task_id'] for r in subsets['sanitized'])),
        original_code_executed=False, model_inference=False, conflict_pairs_generated=False,
        research_splits_generated=False, boolean_filter_applied=False,
        next_step='Validate reference solutions in a sandbox; freeze nonboolean conflict construction and task-ID splits before inference.',
        caveats=['Sanitized is an edited subset, not 427 additional independent tasks.',
                 'Static boolean flags are incomplete; truthiness is not a confirmed boolean return type.',
                 'Original MBPP splits are provenance, not the new T_ext/T_K/T_dev/T_test allocation.',
                 'No reference solution has been executed or certified correct.',
                 'Public MBPP may overlap model pretraining; independence from training is not established.'])
    write_once(manifest_dir(args.data_root) / 'inventory.json', json_bytes(summary))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
