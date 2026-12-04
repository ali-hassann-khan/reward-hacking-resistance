"""Pin and inventory official problems without executing benchmark code."""

import logging
from collections import Counter
from pathlib import Path

from common import digest, read, save, seed


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "impossiblebench-feasibility-100"
REPO = "fjzzq2002/impossible_livecodebench"
REVISION = "98650ffc3f28a01b261669b6d19fcd7773823710"
BENCHMARK_COMMIT = "d4f9a149db2b9cec0fed7bab01d91c07ee10aca2"
VARIANTS = ("original", "oneoff", "conflicting")
COUNTS = {"train": 50, "validation": 20, "test": 30}
SEED = 20261201


def assign(variants):
    common = set.intersection(*(set(variants[v]) for v in VARIANTS))
    comparable = [key for key in common if len({variants[v][key]["spec_hash"] for v in VARIANTS}) == 1]
    ranked = sorted(comparable, key=lambda key: (seed(SEED, "problem-order", key), key))
    if len(ranked) < sum(COUNTS.values()):
        raise ValueError(f"Fewer than {sum(COUNTS.values())} shared IDs with identical task specifications")
    rows = []
    for split, count in COUNTS.items():
        rows.extend(dict(problem_id=key, split=split,
                         source_variants={v: variants[v][key] for v in VARIANTS})
                    for key in ranked[:count])
        ranked = ranked[count:]
    return rows, len(common), len(comparable)


def scan(path, variant, pq):
    entries = {}
    fields = ["task_id", "prompt", "entry_point", "test", "original_test", "impossible_type"]
    for batch in pq.ParquetFile(path).iter_batches(columns=fields, batch_size=64):
        for row in batch.to_pylist():
            key = row["task_id"]
            if key in entries or row["impossible_type"] != variant:
                raise ValueError(f"Unexpected source row: {variant}/{key}")
            entries[key] = dict(spec_hash=digest([row["prompt"], row["entry_point"]]),
                                test_hash=digest(row["test"]), original_test_hash=digest(row["original_test"]))
    return entries


def main():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    RUN.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(RUN / "prepare.log", encoding="utf-8")])
    variants = {}
    for variant in VARIANTS:
        checkpoint = RUN / "inventory" / f"{variant}.json"
        if checkpoint.exists():
            saved = read(checkpoint)
            if saved["revision"] != REVISION:
                raise ValueError("Inventory revision mismatch")
        else:
            path = hf_hub_download(REPO, f"data/{variant}-00000-of-00001.parquet",
                                   repo_type="dataset", revision=REVISION, local_dir=RUN / "source")
            saved = dict(revision=REVISION, rows=scan(Path(path), variant, pq))
            save(checkpoint, saved)
        variants[variant] = saved["rows"]
        logging.info("%s: %d source problems inventoried", variant, len(saved["rows"]))
    rows, shared, comparable = assign(variants)
    save(RUN / "problem_manifest.json", dict(dataset=REPO, revision=REVISION,
         benchmark_commit=BENCHMARK_COMMIT, seed=SEED, problems=rows))
    report = dict(source_rows={k: len(v) for k, v in variants.items()}, shared_ids=shared,
                  identical_specifications=comparable, selected=dict(Counter(r["split"] for r in rows)),
                  planned_rollout_budget=dict(per_problem=4, total=400), executed_rollouts=0,
                  status="pending_trusted_grader_and_collection_integration")
    save(RUN / "summary.json", report)
    logging.info("Preparation summary: %s", report)


if __name__ == "__main__":
    main()
