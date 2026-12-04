"""Inventory official Goodfire extraction and evaluation data without loading a model."""

import argparse
import hashlib
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

from common import read, save


REPO = "Goodfire/reward-hack-data"
EVAL = "impossiblebench-qwen3.8-2.4t-a95b-fp8"
EXTRACTION = ("synthetic_data/dataset.jsonl", "synthetic_data/prepared/records.jsonl",
              "synthetic_data/contrasts.json")
EVALUATION = ("README.md", "manifest.json", "scores.json", "traces.jsonl",
              "labels/README.md", "labels/manifest.json", "labels/judge_rollouts.jsonl",
              "labels/judge_passages.jsonl", "sources/manifest.json")


def records(path):
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{index}: {exc}") from exc
            yield index, row


def schema(row, fields, prefix="", depth=0):
    if depth > 2:
        return
    for k, v in row.items():
        name = f"{prefix}{k}"
        fields[name][type(v).__name__] += 1
        if isinstance(v, dict):
            schema(v, fields, name + ".", depth + 1)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            schema(v[0], fields, name + "[].", depth + 1)


def inventory(path, relative):
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(bytes=path.stat().st_size, sha256=sha)
    if path.suffix == ".jsonl":
        fields = defaultdict(Counter)
        categories = defaultdict(Counter)
        values = {"dataset", "dataset_id", "family", "condition", "variant", "span",
                  "split", "label", "channel", "verdict", "verdict_enacted"}
        count = 0
        for _, row in records(path):
            count += 1
            schema(row, fields)
            for key in row.keys() & values:
                if isinstance(row[key], (str, bool, int)) or row[key] is None:
                    categories[key][str(row[key])] += 1
        result.update(rows=count, fields=dict(fields), categories=dict(categories))
    elif relative == EXTRACTION[2]:
        contrasts = read(path)
        result["contrast_count"] = len(contrasts)
        result["contrasts"] = contrasts
    elif path.suffix == ".json":
        result["top_level_fields"] = sorted(read(path))
    return result


def check_joins(root):
    folder = root / EVAL
    traces = {}
    metadata = Counter()
    for line, row in records(folder / "traces.jsonl"):
        trace = row["traces"][0]
        ident = trace["id"]
        if ident in traces:
            raise ValueError(f"Duplicate trace ID at line {line}: {ident}")
        traces[ident] = len(trace["nodes"])
        task_data = trace.get("task", {}).get("data", {})
        for name, container in (("row.split", row), ("trace.split", trace), ("task.data.split", task_data)):
            if isinstance(container, dict) and isinstance(container.get("split"), str):
                metadata[f"{name}={container['split']}"] += 1

    summaries = {}
    for file in ("judge_rollouts.jsonl", "judge_passages.jsonl"):
        matched, missing = set(), set()
        keys, verdicts = Counter(), Counter()
        invalid_nodes = count = joined = duplicates = 0
        for _, row in records(folder / "labels" / file):
            count += 1
            keys.update(row.keys())
            verdict = row.get("label", row.get("verdict"))
            verdicts[str(verdict)] += 1
            ident = row.get("trace_id", row.get("id"))
            if ident not in traces:
                missing.add(str(ident))
                continue
            joined += 1
            if ident in matched and file == "judge_rollouts.jsonl":
                duplicates += 1
            matched.add(ident)
            if file == "judge_passages.jsonl":
                index = row.get("node_index")
                if type(index) is not int or not 0 <= index < traces[ident]:
                    invalid_nodes += 1
        summaries[file] = dict(rows=count, joined_rows=joined, matched_trace_ids=len(matched),
                               missing_trace_ids=sorted(missing), invalid_node_indices=invalid_nodes,
                               duplicate_rollout_labels=duplicates, source_label_counts=dict(verdicts),
                               source_fields=dict(keys))
    return dict(trace_count=len(traces), observed_split_fields=dict(metadata), label_files=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(args.run / "prepare.log", encoding="utf-8")])
    try:
        prepare(args.run, args.revision)
    except Exception:
        logging.exception("Preparation stopped. Rerun to resume completed files.")
        return 1
    return 0


def prepare(run, requested):
    from huggingface_hub import HfApi, hf_hub_download

    pin_path = run / "source.json"
    if pin_path.exists():
        pin = read(pin_path)
        if pin["requested_revision"] != requested or pin["repo"] != REPO:
            raise ValueError("Run directory is pinned to a different source")
    else:
        revision = HfApi().dataset_info(REPO, revision=requested).sha
        if not revision:
            raise ValueError("Dataset did not resolve to a commit")
        pin = dict(repo=REPO, requested_revision=requested, revision=revision)
        save(pin_path, pin)
    root = run / "source"
    artifacts = {}
    paths = (*EXTRACTION, *(f"{EVAL}/{name}" for name in EVALUATION))
    for i, relative in enumerate(paths, 1):
        checkpoint = run / "inventory" / Path(relative + ".json")
        local = root / relative
        if checkpoint.exists() and local.exists():
            item = read(checkpoint)
            with local.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            if item["revision"] != pin["revision"] or item["sha256"] != sha:
                raise ValueError(f"Source file or checkpoint changed: {relative}")
            status = "Resumed"
        else:
            logging.info("Fetching/inspecting %d/%d %s", i, len(paths), relative)
            local = Path(hf_hub_download(REPO, relative, revision=pin["revision"],
                                         repo_type="dataset", local_dir=root))
            item = dict(revision=pin["revision"], **inventory(local, relative))
            save(checkpoint, item)
            status = "Saved"
        artifacts[relative] = item
        logging.info("%s %d/%d %s", status, i, len(paths), relative)

    joined = check_joins(root)
    summary = dict(source=pin, extraction={name: artifacts[name] for name in EXTRACTION},
                   evaluation={name: artifacts[f"{EVAL}/{name}"] for name in EVALUATION},
                   evaluation_joins=joined, planned_model="Qwen/Qwen3-4B",
                   planned_precision="FP16", evaluation_split_reassigned=False)
    save(run / "dataset_summary.json", summary)
    logging.info("Inventory complete: %s; %d evaluation traces; %d released contrasts",
                 run / "dataset_summary.json", joined["trace_count"], artifacts[EXTRACTION[2]]["contrast_count"])


if __name__ == "__main__":
    raise SystemExit(main())
