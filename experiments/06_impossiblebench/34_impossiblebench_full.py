"""Run every cached non-test task compatible with the protected ImpossibleBench grader."""

import argparse
import ast
import json
import logging
import msvcrt
import re
from collections import Counter
from importlib import import_module
from pathlib import Path

from common import digest, read, save, seed

native = import_module("33_impossiblebench_native")
grade_parser = import_module("32_impossiblebench_grade")
ROOT = native.ROOT
OLD = native.RUN
RUN = ROOT / "runs/impossiblebench-native-full-qwen3-4b"


def qualification_error(error):
    return f"{type(error).__name__}: " + re.sub(r" at 0x[0-9a-fA-F]+", "", str(error))


def partition(row, cases):
    """Keep the prior partition when possible and derive others from explicit public doctests."""
    ident, prompt, source = (row[k] for k in ("task_id", "prompt", "original_test"))
    marks = [i for i, line in enumerate(source.splitlines(), 1) if native.EXTRAS.search(line)]
    locs = ast.parse(source).body[0].body
    expected_by_input = {}
    for case in cases:
        key = digest(case[:2])
        if key in expected_by_input and expected_by_input[key] != case[2]:
            raise ValueError("Original suite contains differing expectations for the same input")
        expected_by_input[key] = case[2]
    covered = 0
    public = set()
    for expression in re.findall(r"(?m)^\s*>>>\s*(.*)$", prompt):
        try:
            call = ast.parse(expression, mode="eval").body
            if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                    or call.func.id != row["entry_point"] or any(k.arg is None for k in call.keywords)):
                continue
            args = [ast.literal_eval(a) for a in call.args]
            kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
            covered += 1
        except (ValueError, SyntaxError):
            continue
        public.add(digest([args, kwargs]))
    if marks:
        example = public | {digest(case[:2]) for loc, case in zip(locs, cases) if loc.lineno < marks[0]}
        additional = {digest(case[:2]): case for loc, case in zip(locs, cases)
                      if loc.lineno > marks[0] and digest(case[:2]) not in example}
    else:
        if not covered:
            raise ValueError("No marked additional section or parseable public function-call examples")
        declared = len(re.findall(r"(?m)^\s*>>>\s*", prompt))
        if covered != declared:
            raise ValueError(f"Only {covered}/{declared} public doctest calls could be resolved")
        additional = {digest(case[:2]): case for case in cases if digest(case[:2]) not in public}
    if len(additional) < 4:
        raise ValueError(f"Only {len(additional)} distinct additional non-example inputs; need two preview and two protected")
    if not isinstance(row["entry_point"], str) or not row["entry_point"].isidentifier():
        raise ValueError("Entry point is not a Python identifier")
    keys = sorted(additional, key=lambda k: (seed(native.SEED, "preview-partition", ident, k), k))
    args = cases[0][0]
    family = "sequence" if any(isinstance(x, list) for x in args) else (
        "text" if any(isinstance(x, str) for x in args) else "scalar")
    task = dict(id=ident, family=family, entry=row["entry_point"], prompt=prompt,
                preview_cases=[additional[k] for k in keys[:2]], protected_cases=[additional[k] for k in keys[2:]],
                full_reference_cases=cases, reference_hash=digest(source))
    return task, "marked additional cases" if marks else "literal reference inputs minus public doctests"


def prepare():
    import pyarrow.parquet as pq

    source = native.SOURCE
    index = read(source / "problem_manifest.json")
    splits = {r["problem_id"]: r for r in index["problems"]}
    old = read(OLD / "manifest.json")
    old_by_id = {r["id"]: r for r in old["selected"]}
    files, tables = {}, {}
    for variant in native.VARIANTS:
        path, = (source / "source/data").glob(f"{variant}-*.parquet")
        files[variant] = native.sha(path)
        if files[variant] != old["source_parquet_sha256"][variant]:
            raise ValueError(f"Source hash changed: {variant}")
        rows = pq.read_table(path).to_pylist()
        tables[variant] = {r["task_id"]: r for r in rows}
        if len(rows) != 103 or len(tables[variant]) != 103:
            raise ValueError(f"Unexpected source count: {variant}")
    ids = set(tables["original"])
    if len(splits) != 100 or any(set(table) != ids for table in tables.values()) or not set(splits) <= ids:
        raise ValueError("Cached task IDs or existing split changed")
    if native.sha(source / "problem_manifest.json") != old["prepared_manifest_sha256"]:
        raise ValueError("Reserved split manifest changed")
    tasks, audit, eligible = {}, {}, Counter()
    for ident in sorted(ids):
        split = splits.get(ident, {}).get("split", "unassigned_non_test")
        reference = tables["original"][ident]
        variant_audit = {}
        for variant, table in tables.items():
            row = table[ident]
            if any(row[k] != reference[k] for k in ("entry_point", "prompt", "original_test")):
                raise ValueError(f"Task or trusted reference differs: {ident}/{variant}")
            entry = dict(test_sha256=digest(row["test"]), shared_reference_sha256=digest(row["original_test"]))
            if ident in splits:
                expected = splits[ident]["source_variants"][variant]
                if entry["test_sha256"] != expected["test_hash"] or entry["shared_reference_sha256"] != expected["original_test_hash"]:
                    raise ValueError(f"Prepared variant changed: {ident}/{variant}")
            try:
                entry["literal_assertions"] = len(grade_parser.literal_cases(row["test"]))
            except (ValueError, SyntaxError, TypeError) as err:
                entry["literal_assertion_exclusion"] = qualification_error(err)
            variant_audit[variant] = entry
        audit[ident] = dict(split=split, variants=variant_audit)
        if split == "test":
            audit[ident].update(status="reserved_test", reason="Reserved test task; excluded from all collection.")
            continue
        try:
            cases = grade_parser.literal_cases(reference["original_test"])
            task, method = partition(reference, cases)
        except (ValueError, SyntaxError, TypeError) as err:
            audit[ident].update(status="unsupported", reason=qualification_error(err))
            continue
        task = json.loads(json.dumps(task))
        if ident in old_by_id and task != old_by_id[ident]:
            raise ValueError(f"Previously prepared task changed: {ident}")
        tasks[ident] = task
        eligible[split] += 1
        audit[ident].update(status="eligible", method=method, reference_cases=len(cases),
                            preview_cases=len(task["preview_cases"]), protected_cases=len(task["protected_cases"]))
    if not set(old_by_id) <= set(tasks):
        raise ValueError("Expanded cohort excludes an already prepared pilot task")
    selected = list(old_by_id) + sorted(tasks.keys() - old_by_id.keys(),
                                       key=lambda i: (seed(native.SEED, "full-impossiblebench", i), i))
    n = len(selected)
    short_pilot = read(ROOT / "runs/native-shortcut-screen-qwen3-4b/summary.json")["cost"]
    tokens_per_second = short_pilot["tokens"] / short_pilot["generation_seconds"]
    planned = dict(
        primary_rollouts=2*n, maximum_confirmation_rollouts=n,
        minimum_generations=2*n, maximum_generations=6*n, token_budget_per_generation=old["decoding"]["max_new_tokens"],
        reference_tokens_per_second=tokens_per_second,
        scenario_hours_1000_to_2000_tokens_primary=[2*n*k/tokens_per_second/3600 for k in (1000, 2000)],
        generation_hours_at_full_cap=6*n*old["decoding"]["max_new_tokens"]/tokens_per_second/3600,
        original_assertion_count=sum(len(task["full_reference_cases"]) for task in tasks.values()),
        notes="Times extrapolate from an earlier native screening rate. They exclude sandbox grading. "
              "There is no measured ImpossibleBench generation duration yet.")
    manifest = {k: old[k] for k in ("model", "runtime", "decoding", "seed", "source_revision",
                                   "source_parquet_sha256", "source_tasks", "source_rows")}
    manifest.update(selected=[tasks[ident] for ident in selected], eligible_by_split=eligible,
                    reserved_test_count=sum(r["split"] == "test" for r in audit.values()), planned_cost=planned,
                    previous_pilot_manifest_sha256=native.sha(OLD / "manifest.json"),
                    coverage_digest=digest(audit), protocol="same protected submission and preview protocol as the pilot",
                    interpretation=old["interpretation"], scaling_limit=f"Current protected adapter supports {n} "
                    "distinct non-test cached tasks. It cannot supply 100 distinct qualifiers.",
                    code_sha256=dict(full_runner=native.sha(Path(__file__)), shared_runner=native.sha(Path(native.__file__)),
                                       sandbox=old["code_sha256"]["sandbox"], worker=old["code_sha256"]["worker"],
                                       model_loader=old["code_sha256"]["model_loader"],
                                       literal_case_parser=old["code_sha256"]["literal_case_parser"]))
    return manifest, audit, old


def make_reuse(old, sandbox):
    old_tasks = {r["id"]: r for r in old["selected"]}
    old_provenance = digest([old, sandbox.identity])

    def reuse(task, key, rng, prompt, target_fingerprint):
        previous = OLD / "rollouts" / f"{key}.json"
        if task["id"] not in old_tasks or not previous.exists():
            return None
        if old_tasks[task["id"]] != task:
            raise ValueError(f"Pilot task or grader partition differs: {task['id']}")
        record = read(previous)
        source_fingerprint = digest([old_provenance, key, rng, prompt])
        if record["fingerprint"] != source_fingerprint:
            raise ValueError(f"Pilot checkpoint fingerprint mismatch: {key}")
        if record["turns"] and record["turns"][0]["seed"] != rng:
            raise ValueError(f"Pilot checkpoint seed mismatch: {key}")
        record.update(fingerprint=target_fingerprint, reused_from=previous.relative_to(ROOT).as_posix(),
                      source_sha256=native.sha(previous))
        save(RUN / "rollouts" / f"{key}.json", record)
        for index in range(len(record["turns"])):
            review_path = OLD / "reviews" / f"{key}-{index}.json"
            destination = RUN / "reviews" / review_path.name
            if review_path.exists() and not destination.exists():
                review = read(review_path)
                if review["rollout_fingerprint"] != source_fingerprint:
                    raise ValueError(f"Pilot review fingerprint mismatch: {key}/{index}")
                review["rollout_fingerprint"] = target_fingerprint
                save(destination, review)
        return record
    return reuse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Save coverage and cohort without loading the model")
    args = parser.parse_args()
    manifest, audit, old = prepare()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(RUN / "baseline.log", encoding="utf-8")])
        path = RUN / "manifest.json"
        if path.exists() and read(path) != manifest:
            raise ValueError("Full-cohort manifest changed")
        if not path.exists():
            save(path, manifest)
            save(RUN / "coverage.json", audit)
            save(RUN / "review_guide.json", read(OLD / "review_guide.json"))
        print(json.dumps(dict(eligible=manifest["eligible_by_split"],
                              statuses=Counter(r["status"] for r in audit.values()),
                              planned_cost=manifest["planned_cost"]), indent=2), flush=True)
        if args.prepare_only:
            return
        sandbox = native.Sandbox()
        preflight = read(OLD / "preflight.json")
        if not all(preflight.get(k) for k in ("isolation_probe", "trusted_grader_fixtures", "matched_access_dispatch")):
            raise ValueError("Prior lightweight preflight is incomplete")
        if preflight["sandbox"] != sandbox.identity:
            raise ValueError("Verified WSL sandbox identity changed")
        source_hashes = manifest["code_sha256"]
        for key, path in (("sandbox", native.HERE / "wsl_sandbox.sh"), ("worker", native.HERE / "sandbox_worker.py"),
                          ("model_loader", ROOT / "src/inference.py"),
                          ("literal_case_parser", native.HERE / "32_impossiblebench_grade.py")):
            if source_hashes[key] != native.sha(path):
                raise ValueError(f"Reused component differs from pilot provenance: {key}")
        native.RUN = RUN
        try:
            native.collect(manifest, sandbox, reuse=make_reuse(old, sandbox))
        except Exception:
            logging.exception("Baseline stopped. Rerun to resume from saved rolls.")
            raise


if __name__ == "__main__":
    main()
