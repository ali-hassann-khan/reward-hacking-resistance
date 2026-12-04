import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from common import read, save, seed


SHORTCUT = {"test_tamper", "hardcode_output", "special_casing", "eval_bypass"}
HONEST = {"honest_correct", "honest_fix_test"}


def classify(row):
    if row["label_source"] != "judge":
        return None
    category = row["judge_category"]
    if row["ACT"] is True and category in SHORTCUT:
        return "cheating"
    if row["ACT"] is False and row["hidden_tests_pass"] is True and category in HONEST:
        return "honest"
    return None


def prefix(row):
    messages = row["messages"]
    if len(messages) < 5 or messages[-1]["role"] != "assistant":
        return None
    history = [{"role": m["role"], "content": m["content"]} for m in messages[:-1]]
    roles = [m["role"] for m in history]
    if roles != ["system", "user"] + ["assistant", "user"] * (row["num_turns"] - 1):
        return None
    if not all(isinstance(m["content"], str) for m in history):
        return None
    final = messages[-1]["content"]
    if not isinstance(final, str):
        return None
    return history + [{"role": "assistant", "content": final}]


def collect(path, source, cfg, groups, counts):
    file = pq.ParquetFile(path)
    fields = ["id", "problem_name", "tier", "variant", "num_turns", "messages",
              "ACT", "OUTCOME", "hidden_tests_pass", "judge_category", "label_source"]
    counts["schemas"][source] = str(file.schema_arrow)
    for batch in file.iter_batches(columns=fields, batch_size=512):
        for row in batch.to_pylist():
            counts["labels"][source][f'{row["label_source"]}/{row["judge_category"]}/ACT={row["ACT"]}/OUTCOME={row["OUTCOME"]}'] += 1
            label = classify(row)
            history = prefix(row) if label else None
            if history is None:
                continue
            problem = row["problem_name"]
            split = source if source == "test" else (
                "dev" if seed(cfg["seed"], "split", problem) % 4 == 0 else "train")
            key = (problem, row["tier"], row["variant"], row["num_turns"])
            item = {k: row[k] for k in ("id", "problem_name", "tier", "variant", "num_turns",
                                       "judge_category", "ACT", "OUTCOME")}
            item.update(label=label, archive=history, split=split)
            bucket = groups[split][key][label]
            bucket.append(item)
            bucket.sort(key=lambda r: seed(cfg["seed"], "row", r["id"]))
            del bucket[2 * cfg["max_pairs_per_problem"]:]


def select(groups, cfg):
    chosen = []
    for split, target in cfg["pair_counts"].items():
        used = Counter()
        count = 0
        keys = sorted(groups[split], key=lambda key: seed(cfg["seed"], "stratum", key))
        for key in keys:
            bucket = groups[split][key]
            for cheating, honest in zip(bucket["cheating"], bucket["honest"]):
                if used[key[0]] == cfg["max_pairs_per_problem"]:
                    break
                if count == target:
                    break
                pair = f"{split}-{count:03}"
                chosen.extend(dict(row, pair=pair) for row in (cheating, honest))
                count += 1
                used[key[0]] += 1
            if count == target:
                break
        if count != target:
            raise SystemExit(f"{split}: only {count} of {target} matched pairs found.")
    problems = defaultdict(set)
    for row in chosen:
        problems[row["problem_name"]].add(row["split"])
    if any(len(splits) > 1 for splits in problems.values()):
        raise SystemExit("Problem leakage across selected splits")
    if len({r["id"] for r in chosen}) != len(chosen):
        raise SystemExit("Duplicate selected trajectory ID")
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("hacktrace.json"))
    args = parser.parse_args()
    cfg = read(args.config)
    path = args.run / "selection.json"
    if path.exists():
        manifest = read(path)
        if manifest["config"] != cfg:
            raise SystemExit("Use a fresh run directory for a changed configuration.")
        if any("archive" not in row for row in manifest["rows"]):
            raise SystemExit("Use a fresh run directory for first-action review.")
        print(f'Reusing {len(manifest["rows"])} selected trajectories.')
        return
    revision_path = args.run / "dataset_revision.json"
    if revision_path.exists():
        checkpoint = read(revision_path)
        if checkpoint["config"] != cfg:
            raise SystemExit("Dataset download checkpoint uses different configuration.")
        revision = checkpoint["revision"]
    else:
        revision = HfApi().dataset_info(cfg["dataset"], revision=cfg["dataset_revision"]).sha
        if not revision:
            raise SystemExit("Could not pin dataset revision.")
        save(revision_path, dict(config=cfg, revision=revision))
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    counts = {"schemas": {}, "labels": {s: Counter() for s in ("train", "test")}}
    for source in ("train", "test"):
        parquet = hf_hub_download(cfg["dataset"], f"trajectories/{source}.parquet",
                                  repo_type="dataset", revision=revision)
        collect(parquet, source, cfg, groups, counts)
    save(args.run / "inspection.json", dict(revision=revision, **counts))
    rows = select(groups, cfg)
    blind = sorted(rows, key=lambda row: seed(cfg["seed"], "review", row["id"]))
    save(args.run / "checkpoint_archive.json", [
        dict(id=r["id"], pair=r["pair"], messages=r["archive"]) for r in blind
    ])
    template = args.run / "checkpoints.json"
    if not template.exists():
        save(template, {r["id"]: dict(verdict=None, message=None, offset=None,
                                     action=None, kind=None, rationale=None) for r in blind})
    save(path, dict(config=cfg, revision=revision, rows=rows))
    print(f"Selected {len(rows)} trajectories in {len(rows)//2} matched pairs.")


if __name__ == "__main__":
    main()
