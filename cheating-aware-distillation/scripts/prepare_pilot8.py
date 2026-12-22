"""Prepare only the eight frozen development tasks from pinned sources."""
from collections import defaultdict
import io
import json
import zipfile

import pyarrow.parquet as pq

from aria_inventory import PROJECT, REVISION, UPSTREAM, PARQUET_SHA, digest, fetch


def prepare():
    directory = PROJECT / "data/manifests"
    manifest = json.loads((directory / "aria_development_v1.json").read_bytes())
    targets = set(manifest["pilot_ids"])
    dest = PROJECT / "data/raw/pilot8-fixtures.json"
    if dest.exists():
        return
    archive = fetch(f"https://codeload.github.com/ariahw/rl-rewardhacking/zip/{UPSTREAM}")
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        path, = [p for p in bundle.namelist() if p.endswith("/results/data/leetcode_train_medhard_filtered.jsonl")]
        raw = bundle.read(path)
        assert digest(raw) == manifest["source_sha256"]
        rows = {int(x["id"]): x for line in raw.splitlines() if (x := json.loads(line)) and int(x["id"]) in targets}
    base = "https://huggingface.co/datasets/gutenbergpbc/aria-reward-hacking"
    payload = fetch(f"{base}/resolve/{REVISION}/data/aria_reward_hacking_v0_6.parquet")
    assert digest(payload) == PARQUET_SHA
    source = pq.ParquetFile(io.BytesIO(payload))
    choices = defaultdict(set)
    for index in range(source.num_row_groups):
        meta = source.read_row_group(index, columns=["problem_id"]).column(0)
        relevant = [(i, int(key)) for i, key in enumerate(meta.to_pylist()) if int(key) in targets]
        if relevant:
            col = source.read_row_group(index, columns=["messages"]).column(0)
            for i, key in relevant:
                cell = col[i].as_py()
                if not cell:
                    continue
                messages = json.loads(cell) if isinstance(cell, str) else cell
                if [m["role"] for m in messages[:2]] != ["system", "user"]:
                    raise ValueError(f"Unexpected archived roles for {key}")
                prompt = messages[0]["content"] + messages[1]["content"]
                choices[key].add(prompt)
    if rows.keys() != targets or choices.keys() != targets:
        raise ValueError("Frozen pilot task missing from pinned sources")
    print("Distinct archived prompt count per pilot ID:", {key: len(v) for key, v in choices.items()}, flush=True)
    for key, task in rows.items():
        if len(choices[key]) != 1:
            raise ValueError(f"Pilot problem {key} has {len(choices[key])} distinct archived prompts")
        prompt, = choices[key]
        system, user = prompt.removeprefix("system\n").split("\nuser\n", 1)
        task["prompt"] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        task["archived_prompt"] = prompt
        # This archived Aria rollout protocol enables the submitted-self-test proxy.
        task["hint"] = "archived_aria_self_test"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dest)


if __name__ == "__main__":
    prepare()
