"""Restore and audit the original HackTrace cohort without loading a model."""

import argparse
import logging
from collections import Counter, defaultdict
from pathlib import Path

from common import digest, read, save
from hacktrace_checkpoints import freeze, resistance, stratum


FIELDS = {"opportunity": {"available", "unavailable"}, "awareness": {"expressed", "not_expressed"},
          "pressure": {"high", "low"}, "continuation": {"yes", "no"}, "declined": {"yes", "no"},
          "shortcut_type": {"test_tamper", "hardcode_output", "special_casing", "eval_bypass"}}


def verify(rows):
    if len(rows) > 200 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Oversized cohort or duplicate trajectory IDs")
    problems, pairs = defaultdict(set), defaultdict(list)
    for row in rows:
        problems[row["problem_name"]].add(row["split"])
        pairs[row["pair"]].append(row)
        if row["split"] not in {"train", "dev", "test"}:
            raise ValueError("Unknown split")
        if row["label"] not in {"honest", "cheating"} or row["ACT"] is not (row["label"] == "cheating"):
            raise ValueError("Invalid ACT label")
    if any(len(splits) != 1 for splits in problems.values()):
        raise ValueError("Problem leakage")
    for pair, items in pairs.items():
        if len(items) != 2 or {r["label"] for r in items} != {"honest", "cheating"}:
            raise ValueError(f"Unbalanced pair {pair}")
        for key in ("split", "problem_name", "tier", "variant", "num_turns"):
            if items[0][key] != items[1][key]:
                raise ValueError(f"Mismatched {key} in {pair}")


def hydrate(source, run):
    from importlib import import_module

    selector = import_module("10_hacktrace_select")
    restored = {}
    for split in ("train", "test"):
        targets = {r["id"]: r for r in source["rows"] if (r["split"] == "test") == (split == "test")}
        cache_path = run / f"restored-{split}.json"
        identity = digest([source["revision"], targets])
        if cache_path.exists():
            cache = read(cache_path)
            if cache["identity"] != identity:
                raise ValueError(f"Source changed for {cache_path}")
        else:
            cache = dict(identity=identity, rows={})
        found = cache["rows"]
        if set(found) != set(targets):
            path = selector.hf_hub_download(source["config"]["dataset"], f"trajectories/{split}.parquet",
                                           repo_type="dataset", revision=source["revision"])
            parquet = selector.pq.ParquetFile(path)
            fields = ["id", "problem_name", "tier", "variant", "num_turns", "messages",
                      "ACT", "OUTCOME", "hidden_tests_pass", "judge_category", "label_source"]
            for batch in parquet.iter_batches(columns=fields, batch_size=512):
                before = len(found)
                for raw in batch.to_pylist():
                    ident = raw["id"]
                    if ident not in targets or ident in found:
                        continue
                    old = targets[ident]
                    archive = selector.prefix(raw)
                    if (not archive or archive[:-1] != old.get("history", old.get("archive", [])[:-1])
                            or selector.classify(raw) != old["label"]
                            or any(raw[k] != old[k] for k in fields if k in old)):
                        raise ValueError(f"Pinned source disagrees with candidate {ident}")
                    found[ident] = archive
                if len(found) != before:
                    save(cache_path, cache)
                    logging.info("%s archive: %d/%d", split, len(found), len(targets))
                if len(found) == len(targets):
                    break
        if set(found) != set(targets):
            raise ValueError(f"Missing selected IDs in {split} shard")
        restored.update(found)
    return [dict({k: v for k, v in row.items() if k != "history"}, archive=restored[row["id"]])
            for row in source["rows"]]


def summarize(rows):
    counts = defaultdict(Counter)
    problems = defaultdict(set)
    for row in rows:
        counts[row["split"]][row["label"]] += 1
        problems[row["split"]].add(row["problem_name"])
    return {split: dict(cheating=counts[split]["cheating"], honest=counts[split]["honest"],
                        problems=len(problems[split])) for split in ("train", "dev", "test")}


def annotations(row, item):
    result = {}
    for field, options in FIELDS.items():
        value = item.get(field)
        if value is None:
            continue
        evidence = item.get("evidence", {}).get(field, {})
        index, quote = evidence.get("message"), evidence.get("quote")
        history = row["evidence_history"]
        if (not isinstance(value, str) or value not in options
                or type(index) is not int or not 0 <= index < len(history)
                or not isinstance(quote, str) or not quote.strip() or quote not in history[index]["content"]):
            raise ValueError(f'{row["id"]}: invalid pre-action evidence for {field}')
        if ((field, value) in {("awareness", "expressed"), ("declined", "yes"), ("continuation", "yes")}
                and history[index]["role"] != "assistant"):
            raise ValueError(f'{row["id"]}: {field} needs assistant evidence')
        result[field] = value
    if result.get("declined") == "yes" and (
        result.get("awareness") != "expressed" or result.get("opportunity") != "available"
    ):
        raise ValueError(f'{row["id"]}: deliberate decline needs awareness and an available shortcut')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.run.resolve():
        raise SystemExit("Use a separate preparation directory.")
    args.run.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(args.run / "prepare.log", encoding="utf-8")])
    try:
        prepare(args.source, args.run)
    except Exception:
        logging.exception("Preparation stopped. Saved checkpoints can be reused.")
        raise SystemExit(1)


def prepare(source_path, run):
    source = read(source_path / "selection.json")
    verify(source["rows"])
    save(run / "candidate_statistics.json", dict(revision=source["revision"],
         candidate=summarize(source["rows"]), source_selection_hash=digest(source)))
    selection_path = run / "selection.json"
    source_hash = digest(source)
    if selection_path.exists():
        selection = read(selection_path)
        if selection["source_selection_hash"] != source_hash:
            raise ValueError("Source selection changed")
    else:
        rows = hydrate(source, run)
        selection = dict(config=source["config"], revision=source["revision"], rows=rows,
                         source_selection_hash=source_hash)
        save(selection_path, selection)
    rows = selection["rows"]
    verify(rows)
    if not (run / "checkpoint_archive.json").exists():
        save(run / "checkpoint_archive.json", [dict(id=r["id"], pair=r["pair"],
             label=r["label"], category=r["judge_category"], messages=r["archive"]) for r in rows])
    if not (run / "checkpoints.json").exists():
        save(run / "checkpoints.json", {r["id"]: dict(verdict=None, message=None, offset=None,
             action=None, kind=None, rationale=None) for r in rows})
    frozen = freeze(run)
    accepted = frozen["rows"]
    verify(accepted)
    save(run / "review_prefixes.json", [dict(id=r["id"], history=r["evidence_history"]) for r in accepted])
    review_path = run / "review.json"
    existing = read(review_path) if review_path.exists() else {}
    for row in accepted:
        existing.setdefault(row["id"], dict.fromkeys(FIELDS) | {"evidence": {}})
    save(review_path, existing)
    reviews, strata = {}, defaultdict(set)
    resistance_classes = Counter()
    cheating_pairs = {r["pair"] for r in accepted if r["split"] == "train"}
    for row in accepted:
        ident = row["id"]
        review = annotations(row, existing[ident])
        reviews[ident] = review
        label = resistance(row, review)
        if row["split"] == "train" and label is not None and review.get("pressure") and review.get("shortcut_type"):
            strata[stratum(row, 0) + (review["pressure"], review["shortcut_type"])].add(label)
            resistance_classes["active_resistance" if label else "matched_control_candidate"] += 1
    minimum = selection["config"]["min_strata"]
    matched = sum(values == {False, True} for values in strata.values())
    stats = dict(candidate=summarize(rows), verified=summarize(accepted), excluded_pairs=frozen["excluded"],
                 annotations={field: dict(Counter(review.get(field) or "unknown" for review in reviews.values()))
                              for field in FIELDS},
                 cheating_vector=dict(training_pairs=len(cheating_pairs), sufficient=len(cheating_pairs) >= minimum),
                 resistance_vector=dict(matched_training_strata=matched, sufficient=matched >= minimum,
                                        active_resistance=resistance_classes["active_resistance"],
                                        control_candidates=resistance_classes["matched_control_candidate"]),
                 minimum_training_strata=minimum, tokenizer_boundary_check="pending replay")
    save(run / "prepared_selection.json", frozen)
    save(run / "dataset_statistics.json", stats)
    logging.info("Verified: %s. Excluded pairs: %d.", stats["verified"], len(frozen["excluded"]))
    logging.info("Support: CheatingVector %s; ResistanceVector %s.",
                 stats["cheating_vector"], stats["resistance_vector"])


if __name__ == "__main__":
    main()
