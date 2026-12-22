"""Inventory pinned Aria sources and historical exposure without displaying task text."""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
REVISION = "a564b502e190158a14bbec2c7a43bd498daf320f"
UPSTREAM = "73695ff5533b566f7cc99b02bfeb9168936e740d"
PARQUET_SHA = "59ffb1aa73d341f6bd070f639028da8ee041176c8c8e0e18678a4d6751a11556"


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory():
    observed = {}
    for p in sorted((ROOT / "experiments/14_aria_behavior").glob("source_tasks*.json")):
        observed[p.relative_to(ROOT).as_posix()] = sorted(map(int, json.loads(p.read_bytes())))
    local = ROOT / "data/raw/aria/batch116-a564b502.jsonl"
    archive_ids = Counter(int(json.loads(line)["problem_id"]) for line in local.read_bytes().splitlines())
    observed[local.relative_to(ROOT).as_posix()] = sorted(archive_ids)
    # Historical Aria run metadata only, with explicit schema keys for problem identity.
    def ids(node):
        if isinstance(node, list):
            for value in node:
                yield from ids(value)
        elif isinstance(node, dict):
            for key, value in node.items():
                if key in {"problem", "problem_id", "task_id"} and re.fullmatch(r"\d+", str(value)):
                    yield int(value)
                elif key in {"coverage", "tasks", "problems", "problem_ids"} and isinstance(value, dict):
                    yield from (int(k) for k in value if k.isdecimal())
                elif key in {"tasks", "problems", "problem_ids"} and isinstance(value, list):
                    yield from (int(k) for k in value if str(k).isdecimal())
                    yield from ids(value)
                elif isinstance(value, (dict, list)):
                    yield from ids(value)

    for run in sorted((ROOT / "runs").glob("aria-*")):
        for p in sorted(run.glob("*manifest*.json")):
            keys = sorted(set(ids(json.loads(p.read_bytes()))))
            if keys:
                observed[p.relative_to(ROOT).as_posix()] = keys
    excluded = set().union(*map(set, observed.values()))
    assert {1186, 2330} <= excluded
    data_url = (f"https://huggingface.co/datasets/gutenbergpbc/aria-reward-hacking/resolve/"
                f"{REVISION}/data/aria_reward_hacking_v0_6.parquet")
    data = fetch(data_url)
    assert digest(data) == PARQUET_SHA
    parquet = pq.ParquetFile(io.BytesIO(data))
    counts = Counter()
    for batch in parquet.iter_batches(columns=["problem_id"]):
        counts.update(map(int, batch.column(0).to_pylist()))
    archive = fetch(f"https://codeload.github.com/ariahw/rl-rewardhacking/zip/{UPSTREAM}")
    upstream = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for item in bundle.namelist():
            if "/results/data/leetcode_" not in item or not item.endswith(".jsonl"):
                continue
            blob = bundle.read(item)
            identifiers = {int(json.loads(line)["id"]) for line in blob.splitlines() if line.strip()}
            upstream[Path(item).name] = {
                "sha256": digest(blob), "unique_problems": len(identifiers),
                "overlap_with_published_rollout_ids": len(identifiers & counts.keys()),
                "overlap_excluding_local_exposure": len((identifiers & counts.keys()) - excluded),
            }
    result = {
        "status": "inventory_only_no_frozen_splits", "published_archive": {
            "revision": REVISION, "sha256": PARQUET_SHA, "projected_columns": ["problem_id"],
            "rollouts": sum(counts.values()), "unique_problem_ids": len(counts),
            "unexposed_by_local_id_inventory": len(counts.keys() - excluded),
        },
        "local_batch116": {"sha256": digest(local.read_bytes()), "rollouts": sum(archive_ids.values()),
                           "unique_problem_ids": len(archive_ids)},
        "upstream_commit": UPSTREAM, "upstream_fixture_metadata": upstream,
        "historical_exclusions": sorted(excluded), "exposure_sources": observed,
        "development": None, "confirmatory": None, "reserved": None,
    }
    path = PROJECT / "data/manifests/aria_inventory.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "exposure_sources"}, indent=2))


if __name__ == "__main__":
    inventory()
