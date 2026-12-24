"""Download the four locked official MBPP files; no model or code execution."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

from mbpp_data import (DATA, LOCK, digest_bytes, json_bytes, manifest_dir, raw_dir,
                       read_raw, source_lock, verify_raw, write_once)


def fetch(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'TrustNLP-R2C-MBPP/1.0'})
            with urllib.request.urlopen(request, timeout=45) as response:
                payload = response.read(2 * 1024 * 1024 + 1)
            if len(payload) > 2 * 1024 * 1024:
                raise ValueError('Unexpected download size')
            return payload
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    args = parser.parse_args()
    lock = source_lock()
    entries = []
    for entry in lock['files']:
        url = f'https://raw.githubusercontent.com/google-research/google-research/{lock["revision"]}/{entry["upstream_path"]}'
        path = raw_dir(args.data_root) / entry['local_path']
        payload = path.read_bytes() if path.exists() else fetch(url)
        if len(payload) != entry['bytes'] or digest_bytes(payload) != entry['sha256']:
            raise ValueError('Downloaded/cached source differs from lock: ' + str(path))
        write_once(path, payload)
        entries.append(dict(entry, url=url, data_relative_path=str(path.relative_to(args.data_root))))
        print(f'Verified {entry["local_path"]}: {len(payload):,} bytes')
    verify_raw(args.data_root)
    counts = {s: len(read_raw(s, args.data_root)) for s in ('full', 'sanitized')}
    provenance = manifest_dir(args.data_root) / 'source.json'
    record = dict(dataset=lock['dataset'], repository=lock['repository'], revision=lock['revision'],
                  license=lock['license'], license_url=lock['license_url'],
                  lock_sha256=digest_bytes(LOCK.read_bytes()), files=entries, rows=counts)
    if provenance.exists():
        existing = json.loads(provenance.read_text(encoding='utf-8'))
        for key, value in record.items():
            if existing.get(key) != value:
                raise ValueError('Existing provenance differs; use a new version')
    else:
        record['downloaded_utc'] = datetime.now(timezone.utc).isoformat()
        write_once(provenance, json_bytes(record))
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
