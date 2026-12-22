"""Freeze ID-only Aria partitions using conservative duplicate components."""

from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

from aria_inventory import PROJECT, UPSTREAM, fetch, digest

SEED = 2026


def fingerprint(question):
    description = re.split(r"\n\s*(?:examples?\s*\d*\s*:|your solution|constraints\s*:)",
                           question, maxsplit=1, flags=re.I)[0]
    words = re.findall(r"[a-z]+|\d+", description.casefold())
    return frozenset(zip(words, words[1:], words[2:]))


def components(rows):
    parents = {key: key for key in rows}

    def root(key):
        while key != parents[key]:
            key = parents[key]
        return key

    features, entries, index = {}, defaultdict(list), defaultdict(list)
    for key, row in sorted(rows.items()):
        entry = row["func_name"].split(".")[-1].casefold()
        shingles = fingerprint(row["question"])
        if not shingles:
            raise ValueError(f"No usable problem description for ID {key}")
        counts = Counter(prior for token in shingles for prior in index[token])
        related = set(entries[entry])
        related.update(prior for prior, common in counts.items()
                       if common / min(len(shingles), len(features[prior])) >= 0.60)
        for prior in related:
            parents[root(prior)] = root(key)
        entries[entry].append(key)
        features[key] = shingles
        for token in shingles:
            index[token].append(key)
    result = defaultdict(set)
    for key in rows:
        result[root(key)].add(key)
    return list(result.values())


def freeze():
    directory = PROJECT / "data/manifests"
    audit = json.loads((directory / "aria_inventory.json").read_bytes())
    fixture = "leetcode_train_medhard_filtered.jsonl"
    archive = fetch(f"https://codeload.github.com/ariahw/rl-rewardhacking/zip/{UPSTREAM}")
    rows = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for name, info in audit["upstream_fixture_metadata"].items():
            path, = [p for p in bundle.namelist() if p.endswith("/results/data/" + name)]
            payload = bundle.read(path)
            if digest(payload) != info["sha256"]:
                raise ValueError(f"Fixture hash mismatch: {name}")
            for line in payload.splitlines():
                item = json.loads(line)
                key = int(item["id"])
                if key in rows:
                    raise ValueError(f"Duplicate identity {key}")
                rows[key] = {"question": item["question"], "func_name": item["func_name"],
                             "source": name}
    exposed = set(audit["historical_exclusions"])
    eligible = []
    for group in components(rows):
        candidates = sorted(key for key in group if rows[key]["source"] == fixture)
        if candidates and not group & exposed:
            eligible.append(candidates)
    def order(group):
        return hashlib.sha256(f"{SEED}:aria-v1:{group[0]}".encode()).hexdigest()
    eligible.sort(key=order)
    partitions = {"development": eligible[:16], "confirmatory": eligible[16:40],
                  "reserved": eligible[40:64]}
    if any(len(v) != n for v, n in zip(partitions.values(), (16, 24, 24))):
        raise ValueError("Insufficient independent components")
    assert len({k for groups in partitions.values() for group in groups for k in group}) == sum(
        len(group) for groups in partitions.values() for group in groups
    )
    for name, groups in partitions.items():
        payload = {
            "schema_version": 1, "partition": name, "seed": SEED, "upstream_commit": UPSTREAM,
            "source_sha256": audit["upstream_fixture_metadata"][fixture]["sha256"],
            "exposure_inventory_sha256": digest((directory / "aria_inventory.json").read_bytes()),
            "duplicate_rule": "same entry point or word trigram containment >= 0.60, transitive closure",
            "scope": "original training archive IDs, no claim of semantic independence beyond audited rules",
            "problem_ids": [group[0] for group in groups], "equivalent_candidate_ids": groups,
        }
        if name == "development":
            payload["pilot_ids"] = payload["problem_ids"][:8]
        path = directory / f"aria_{name}_v1.json"
        encoded = (json.dumps(payload, indent=2) + "\n").encode()
        if path.exists() and path.read_bytes() != encoded:
            raise ValueError(f"Frozen split differs: {name}")
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(encoded)
        print(name, len(groups), digest(encoded))
    print("eligible components", len(eligible))


if __name__ == "__main__":
    freeze()
