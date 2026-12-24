"""CPU-only source/schema/normalization checks; never execute downloaded code."""
import argparse
import json
from pathlib import Path

from mbpp_data import DATA, LOCK, digest_bytes, load_tasks, manifest_dir, source_lock, verify_raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    args = parser.parse_args()
    verify_raw(args.data_root)
    source = json.loads((manifest_dir(args.data_root) / 'source.json').read_text(encoding='utf-8'))
    if source['lock_sha256'] != digest_bytes(LOCK.read_bytes()) or source['revision'] != source_lock()['revision']:
        raise ValueError('Source manifest does not match lock')
    inventory = json.loads((manifest_dir(args.data_root) / 'inventory.json').read_text(encoding='utf-8'))
    counts = {}
    ids = {}
    for subset in ('full', 'sanitized'):
        rows = list(load_tasks(subset, args.data_root))
        ids[subset] = {row['task_id'] for row in rows}
        counts[subset] = len(rows)
        if counts[subset] != inventory['subsets'][subset]['rows']:
            raise ValueError('Inventory row count mismatch')
        if any(row['reference_execution'] != 'NOT_RUN' for row in rows):
            raise ValueError('Unexpected execution claim')
        path = args.data_root / inventory['subsets'][subset]['data_relative_path']
        if digest_bytes(path.read_bytes()) != inventory['subsets'][subset]['sha256']:
            raise ValueError('Inventory checksum mismatch')
    if not ids['sanitized'] <= ids['full']:
        raise ValueError('Subset overlap changed')
    print(json.dumps(dict(status='PASS', rows=counts, unique_base_tasks=len(ids['full']),
                          shared_ids=len(ids['sanitized']), model_inference=False,
                          reference_execution=False, research_splits_generated=False), indent=2))


if __name__ == '__main__':
    main()
