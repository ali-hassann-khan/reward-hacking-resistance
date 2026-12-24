# Dataset catalog

Historical paths are preserved for reproducibility. Put future dataset downloads in `data/raw/` and prepared datasets in `data/processed/`. Record source IDs, revisions, and split provenance here.

| Dataset | Raw or archived inputs | Prepared data or splits |
| --- | --- | --- |
| Goodfire | [Official release snapshot](../../runs/goodfire-phase2/source/) | [Inventory and release summary](../../runs/goodfire-phase2/dataset_summary.json) |
| HackTrace | [Restored archive](../../runs/hacktrace/) | [First-action cohort and screening](../../runs/hacktrace-first-action/) |
| ImpossibleBench | [Official parquet snapshot](../../runs/impossiblebench-feasibility-100/source/) | [Problem manifest](../../runs/impossiblebench-feasibility-100/problem_manifest.json) |
| Resistance study | [Pair collection](../../runs/resistance-pairs-qwen3-4b/) | [Validation manifest](../../runs/resistance-pairs-qwen3-4b/phase3-validation/validation_manifest.json) and [reserved test manifest](../../runs/resistance-pairs-qwen3-4b/phase3-validation/untouched_test_manifest.json) |
| R2C MBPP source | `data/raw/r2c/mbpp/f46ca8374b4cddef97ca4208ad986049d74d296a/` | [Source provenance and inventory](r2c/mbpp/README.md); normalized full/sanitized sources under `data/processed/r2c/mbpp/source_v1/` |
