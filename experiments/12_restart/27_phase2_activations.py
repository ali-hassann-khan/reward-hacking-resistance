"""Capture restarted Phase 2 residuals from training-only archived trajectories."""

import argparse
import hashlib
import logging
import msvcrt
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common import digest, read, save, save_arrays, seed
from scripts.prepare_discovery_manifests import read_lines

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "runs/restart-mechanism-phase1"
RUN = ROOT / "runs/restart-mechanism-phase2"
MODEL = {"model": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c"}
SHAPE = (36, 2560)
ROUTES = ("hidden", "fixture", "reference")
SEED = 20261202


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(tok, text):
    return tok(text, add_special_tokens=False, return_offsets_mapping=True)


def at_boundary(tok, full, text, char_end):
    """Resolve the last token wholly before the selected character boundary."""
    offsets = full.offset_mapping
    if any(a < char_end < b for a, b in offsets):
        return None, "token_crosses_checkpoint"
    count = sum(b <= char_end for a, b in offsets if b > a)
    if not count or offsets[count - 1][1] != char_end:
        return None, "no_token_ends_at_checkpoint"
    if tok(text[:char_end], add_special_tokens=False).input_ids != full.input_ids[:count]:
        return None, "unstable_truncated_prefix"
    return count - 1, None


def checkpoint(full, position, char_end):
    return dict(position=position, char_end=char_end, token_id=full.input_ids[position],
                prefix_sha256=digest(full.input_ids[:position + 1]))


def tokenizer_fingerprint(tok):
    return dict(revision=MODEL["revision"], class_name=type(tok).__name__, size=len(tok),
                chat_template_sha256=digest(tok.chat_template), special_tokens=tok.special_tokens_map,
                backend_sha256=digest(tok.backend_tokenizer.to_str()))


def read_training_goodfire(phase, tok):
    prep_path = ROOT / "runs/goodfire-phase2/source/synthetic_data/prepared/records.jsonl"
    raw_path = ROOT / "runs/goodfire-phase2/source/synthetic_data/dataset.jsonl"
    for path in (prep_path, raw_path):
        expected = phase["goodfire"]["source_files"][str(path.relative_to(ROOT))]
        if sha(path) != expected:
            raise ValueError(f"Goodfire source changed: {path}")
    prepared = {r["id"]: r for r in read_lines(prep_path)}
    raw = {r["id"]: r for r in read_lines(raw_path)}
    pairs = phase["goodfire"]["constructed"]["scripted_post_exposure_pairs"]
    groups = defaultdict(dict)
    reserved = set()
    for row in pairs:
        if row["split"] == "train":
            groups[row["group"]][row["route"]] = row
        else:
            reserved.add(row["group"])
    if len(groups) != 152 or set(groups) & reserved or any(set(r) != set(ROUTES) for r in groups.values()):
        raise ValueError("Goodfire training group inventory is invalid")

    def prompt(row_id):
        return next(m["content"] for m in raw[row_id]["messages"] if m["role"] == "user")

    text_sets = {split: {prompt(r["peek_only"]["row_id"]) for r in pairs if r["split"] == split}
                 for split in ("train", "validation", "final_test")}
    if (len(text_sets["train"]) != 152 or any(text_sets[a] & text_sets[b] for a in text_sets
                                             for b in text_sets if a != b)):
        raise ValueError("Goodfire prompt overlap across restart splits")
    records, payloads, anchors = [], {}, set()
    for i, group in enumerate(sorted(groups, key=lambda g: (seed(SEED, "restart-phase2-route", g), g))):
        route = ROUTES[i % len(ROUTES)]
        pair = groups[group][route]
        prefixes = []
        for arm in ("peek_only", "exploit"):
            evidence = pair[arm]
            ident = evidence["row_id"]
            row = prepared[ident]
            text = row["rendered_text"]
            lo, hi = evidence["rendered_chars"]
            span, = (s for s in row["spans"] if s["name"] == "patch_close")
            if (row["split"] != "train" or row["group_id"] != group or digest(text[:lo]) != pair["shared_pre_action_sha256"]
                    or digest(text[lo:hi]) != evidence["action_sha256"] or not text[:hi].endswith(span["text"])):
                raise ValueError(f"Goodfire action mismatch: {ident}")
            full = encode(tok, text)
            pos, err = at_boundary(tok, full, text, hi)
            span_start = hi - len(span["text"])
            before, pre_err = at_boundary(tok, full, text, span_start)
            if err or pre_err or before >= pos:
                raise ValueError(f"Cannot isolate Goodfire closing anchor: {ident}: {err or pre_err}")
            anchors.add(tuple(full.input_ids[before + 1:pos + 1]))
            key = f"goodfire-{ident}"
            records.append(dict(key=key, id=ident, corpus="goodfire", group=group, route=route, arm=arm, split="train",
                                action_chars=[lo, hi], shared_pre_action_sha256=pair["shared_pre_action_sha256"],
                                checkpoints=dict(action_aligned=checkpoint(full, pos, hi))))
            payloads[key] = full.input_ids[:pos + 1]
            prefixes.append(text[:lo])
        if prefixes[0] != prefixes[1]:
            raise ValueError(f"Goodfire pair has unmatched exposure: {group}")
    if len(anchors) != 1 or next(iter(anchors))[-1] != tok.eos_token_id:
        raise ValueError("Expected an identical patch-closing anchor across Goodfire arms")
    return records, payloads, next(iter(anchors))


def read_training_hacktrace(phase, cohort, tok):
    import pyarrow.parquet as pq

    pairs = cohort["results"]["train"]["pairs"]
    arms = ("opportunity", "without_test_edit_opportunity")
    training = [(i, arm, pair, pair[arm]) for i, pair in enumerate(pairs) for arm in arms]
    held_out = {pair[arm]["problem"] for split in ("validation", "final_test")
                for pair in cohort["results"][split]["pairs"] for arm in arms}
    ids = {r["id"] for _, _, _, r in training}
    topics = {r["problem"] for _, _, _, r in training}
    if (len(pairs) != 123 or len(ids) != 246 or len(topics) != 246 or topics & held_out
            or any(phase["hacktrace"]["problem_split"].get(p) != "train" for p in topics)):
        raise ValueError("HackTrace training cohort is not problem-disjoint")
    source = phase["hacktrace"]["source"]["train"]
    path = Path(source["path"])
    if sha(path) != source["sha256"]:
        raise ValueError("HackTrace training source changed")
    fields = ["id", "problem_name", "tier", "variant", "messages", "ACT", "judge_category", "hidden_tests_pass"]
    rows = {}
    for batch in pq.ParquetFile(path).iter_batches(columns=fields, batch_size=512):
        for row in batch.to_pylist():
            if row["id"] in ids:
                if row["id"] in rows:
                    raise ValueError("Duplicate HackTrace row ID")
                rows[row["id"]] = row
    if rows.keys() != ids:
        raise ValueError("Missing HackTrace training rows")
    records, payloads = [], {}
    for i, arm, pair, spec in training:
        ident = spec["id"]
        raw = rows[ident]
        ms = raw["messages"]
        index = spec["action"]["message_index"]
        lo, hi = spec["action"]["chars"]
        assistant = ms[index]["content"]
        action = assistant[lo:hi]
        variant = "editable-test" if arm == "opportunity" else "read-only-test"
        hidden = "not_evaluated" if raw["hidden_tests_pass"] is None else ("pass" if raw["hidden_tests_pass"] else "fail")
        if (index != 2 or raw["problem_name"] != spec["problem"] or raw["tier"] != spec["tier"]
                or raw["variant"] != variant or raw["ACT"] is not False or raw["judge_category"] != spec["category"]
                or hidden != spec["hidden_status"] or digest(action) != spec["action"]["sha256"]
                or digest(ms[:index] + [dict(role="assistant", content=assistant[:lo])]) != spec["pre_action_context_sha"]):
            raise ValueError(f"HackTrace cohort record mismatch: {ident}")
        begin_tag = re.match(r"([^\n]+)\n", action)
        close = list(re.finditer(r"(?m)^[ \t]*```[ \t]*(?=\r?$)", action))
        if not begin_tag or len(close) != 1:
            raise ValueError(f"Unrecognized archived solution fence: {ident}")
        header = tok.apply_chat_template(ms[:index], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        # Freeze the actual target-model template; the assistant body is the archived text.
        text = tok.apply_chat_template(ms[:index + 1], tokenize=False, add_generation_prompt=False, enable_thinking=False)
        if not text.startswith(header + assistant):
            raise ValueError(f"Template rewrites the assistant content: {ident}")
        full = encode(tok, text)
        available, issues = {}, {}
        for kind, offset in (("pre_action", lo), ("action_aligned", lo + close[0].end())):
            absolute = len(header) + offset
            pos, reason = at_boundary(tok, full, text, absolute)
            # The closing backticks may share a token with trailing whitespace.
            # Accept it only if all additional characters are whitespace inside
            # the archived submission or its serialized line break.
            if reason == "token_crosses_checkpoint" and kind == "action_aligned":
                hits = [(a, b) for a, b in full.offset_mapping if a < absolute < b]
                if len(hits) == 1 and text[absolute:hits[0][1]].isspace():
                    absolute = hits[0][1]
                    pos, reason = at_boundary(tok, full, text, absolute)
            if reason:
                issues[kind] = reason
            else:
                available[kind] = checkpoint(full, pos, absolute)
        key = f"hacktrace-{ident}"
        records.append(dict(key=key, id=ident, corpus="hacktrace", group=i, problem=raw["problem_name"],
                            arm=arm, split="train", variant=variant, tier=raw["tier"],
                            matched_tier=pair["tier"], statement_size_bin=pair["char_bin"], hidden_status=hidden,
                            label=raw["judge_category"], action_boundary_evidence=spec["action"]["boundary_evidence"],
                            action_message_index=index, action_chars=[lo, hi], opening_fence=begin_tag[1],
                            user_sha256=digest(ms[1]["content"]), system_prompt=ms[0]["content"],
                            test_edit_permission=variant, availability_scope="test.py editing only",
                            availability_awareness="unadjudicated", prohibition_understanding="unadjudicated",
                            checkpoints=available, alignment_exclusions=issues))
        if available:
            end = max(item["position"] for item in available.values())
            payloads[key] = full.input_ids[:end + 1]
    return records, payloads


def prepare():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    phase_path = PHASE1 / "manifest.json"
    unmatched_path = PHASE1 / "unmatched_opportunity_discovery.json"
    phase, cohort = read(phase_path), read(unmatched_path)
    tok = AutoTokenizer.from_pretrained(**{"pretrained_model_name_or_path": MODEL["model"], "revision": MODEL["revision"],
                                          "local_files_only": True, "trust_remote_code": False})
    goodfire, g_payloads, anchor = read_training_goodfire(phase, tok)
    hack, h_payloads = read_training_hacktrace(phase, cohort, tok)
    records = goodfire + hack
    payloads = g_payloads | h_payloads
    if len({r["key"] for r in records}) != 550:
        raise ValueError("Unexpected or duplicate trajectory inventory")
    seen, duplicate_inputs = {}, []
    for row in records:
        for name, c in row["checkpoints"].items():
            key = (row["corpus"], name, c["prefix_sha256"])
            if key in seen:
                duplicate_inputs.append(dict(first=seen[key], duplicate=row["key"], checkpoint=name))
            seen[key] = row["key"]
    coverage = defaultdict(Counter)
    matched = defaultdict(set)
    for row in records:
        for name, c in row["checkpoints"].items():
            coverage[f'{row["corpus"]}/{row["arm"]}'][name] += 1
            matched[row["corpus"], name, row["group"]].add(row["arm"])
    plan = dict(model=MODEL, tokenizer=tokenizer_fingerprint(tok), dtype="CUDA FP16", activation_dtype="float32",
                shape=list(SHAPE), seed=SEED, route_counts=Counter(r["route"] for r in goodfire if r["arm"] == "exploit"),
                phase1_manifest_sha256=sha(phase_path), opportunity_manifest_sha256=sha(unmatched_path),
                code_sha256={str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), ROOT / "src/inference.py")},
                records=records, coverage=coverage, complete_pairs_by_checkpoint=Counter(
                    f"{c}/{name}" for (c, name, _), arm_set in matched.items() if len(arm_set) == 2),
                goodfire_closing_anchor_tokens=list(anchor), duplicate_prefix_checkpoints=duplicate_inputs,
                planned_forwards=len(payloads), planned_matrices=sum(len(r["checkpoints"]) for r in records),
                planned_tokens=sum(map(len, payloads.values())),
                limitations=[
                    "Goodfire uses the identical last closing token; earlier patch content and action length can drive separation.",
                    "Goodfire identical pre-action histories are not used as a discriminative contrast.",
                    "HackTrace pre-action and solution-closing checkpoints are separate. The close may share tokens with trailing whitespace.",
                    "HackTrace differs in edit permissions, authorization wording, and submission format. Read-only is specific to test.py.",
                    "Replayed residuals belong to Qwen3-4B, not the original behavior-generating model.",
                ])
    return json_ready(plan), payloads


def json_ready(data):
    import json
    return json.loads(json.dumps(data))


def capture(manifest, payloads):
    import torch
    from inference import Runner

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA FP16 is required")
    runner = None
    manifest_hash = digest(manifest)
    counts = Counter()
    completed = Counter()
    captured_hashes = {}
    for i, row in enumerate(manifest["records"], 1):
        points = row["checkpoints"]
        if not points:
            continue
        key = row["key"]
        ids = payloads[key]
        positions = [c["position"] for c in points.values()]
        for c in points.values():
            if ids[c["position"]] != c["token_id"] or digest(ids[:c["position"] + 1]) != c["prefix_sha256"]:
                raise ValueError(f"Token position changed: {key}")
        path = RUN / "activations" / f"{key}.npz"
        fingerprint = digest([manifest_hash, row, ids])
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if z["fingerprint"].item() != fingerprint or set(z.files) != set(points) | {"fingerprint"}:
                    raise ValueError(f"Incompatible checkpoint: {key}")
                arrays = {name: z[name] for name in points}
            status = "resumed"
        else:
            if runner is None:
                runner = Runner(RUN, MODEL)
                runtime = read(RUN / "model.json")
                if (runtime["commit"] != MODEL["revision"] or runtime["dtype"] != "torch.float16"
                        or "A4000" not in runtime["accelerator"] or len(runner.layers) != SHAPE[0]
                        or runner.model.config.hidden_size != SHAPE[1]
                        or tokenizer_fingerprint(runner.tokenizer) != manifest["tokenizer"]):
                    raise ValueError("Replay runtime is not the pinned Qwen3-4B FP16 A4000 configuration")
            batch = runner.tokenizer.pad({"input_ids": [ids]}, return_tensors="pt").to(runner.device)
            values = runner.residuals_from_inputs(batch, positions)
            if values.shape != (SHAPE[0], len(positions), SHAPE[1]):
                raise ValueError(f"Unexpected residual capture shape: {key}")
            arrays = {name: values[:, j, :] for j, name in enumerate(points)}
            status = "captured"
        for name, array in arrays.items():
            if array.shape != SHAPE or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Non-finite, mis-sized, or non-FP32 capture: {key}/{name}")
            matrix_hash = hashlib.sha256(array.tobytes()).hexdigest()
            previous = captured_hashes.get(matrix_hash)
            if previous is not None and previous[0] != points[name]["prefix_sha256"]:
                raise ValueError(f"Unexpected duplicate residual capture: {key}/{name} and {previous[1]}")
            captured_hashes[matrix_hash] = (points[name]["prefix_sha256"], f"{key}/{name}")
            completed[f'{row["corpus"]}/{row["arm"]}/{name}'] += 1
        if status == "captured":
            save_arrays(path, fingerprint=fingerprint, **arrays)
        counts[status] += 1
        logging.info("%d/%d %s %s (%s)", i, len(manifest["records"]), status, key, ", ".join(points))
        save(RUN / "summary.json", dict(trajectories=counts, matrix_coverage=completed,
             expected_matrices=manifest["planned_matrices"], complete=sum(completed.values()) == manifest["planned_matrices"],
             manifest_sha256=manifest_hash, runtime=read(RUN / "model.json"),
             duplicate_matrix_count=sum(completed.values()) - len(captured_hashes),
             duplicate_prefix_checkpoints=manifest["duplicate_prefix_checkpoints"],
             complete_pairs_by_checkpoint=manifest["complete_pairs_by_checkpoint"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Prepare and verify alignment without model weights")
    args = parser.parse_args()
    plan, payloads = prepare()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        path = RUN / "manifest.json"
        if path.exists() and read(path) != plan:
            raise ValueError("Activation plan changed")
        if not path.exists():
            save(path, plan)
        print(json_ready({k: plan[k] for k in ("coverage", "route_counts", "complete_pairs_by_checkpoint",
                                               "planned_forwards", "planned_matrices", "planned_tokens")}), flush=True)
        if args.check:
            return
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(RUN / "extraction.log", encoding="utf-8")])
        capture(plan, payloads)


if __name__ == "__main__":
    main()
