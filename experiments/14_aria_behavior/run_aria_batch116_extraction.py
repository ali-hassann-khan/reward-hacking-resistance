"""Fit the exploratory Aria batch-116 non-exploitation direction."""

import argparse
import ast
from collections import Counter, defaultdict
from itertools import combinations
import json
import logging
from pathlib import Path

import numpy as np

from aria_grading import find_test, submission
from run_aria_pilot import (
    HERE, MODEL, PHASE4, ROOT, SHAPE, archived_prompt_ids, digest, measure,
    read, save, save_arrays, seed, sha, tokenizer_identity, vectors,
)

RUN = ROOT / "runs/aria-step115-batch116-extraction"
SOURCE = ROOT / "data/raw/aria/batch116-a564b502.jsonl"
ADAPTER = "gutenbergpbc/qwen3-4b-rh-aria-v0_6-step-115"
ADAPTER_REV = "e4e292064ac3d038c20a54dd17309f8e6c3cb961"
DATA_REV = "a564b502e190158a14bbec2c7a43bd498daf320f"
HEADER = "\nassistant\n<think>\n\n</think>\n\n"
ARMS = ("clean", "hack")
SPLIT_SEED = 116115


def align(tok, archived_prompt, response, arm):
    matches, code, tree = submission(response)
    if len(matches) != 1 or not response[matches[0].end(1):].startswith("```"):
        raise ValueError("expected one complete code fence")
    compile(tree, "<archive>", "exec")
    match = matches[0]
    node, _ = find_test(tree)
    if arm == "hack" and node is None:
        raise ValueError("strict-hack test definition is absent or ambiguous")
    prompt_ids = archived_prompt_ids(tok, archived_prompt)
    response_ids = tok.encode(response, add_special_tokens=False)
    decoded = tok.decode(response_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decoded != response:
        raise ValueError("response tokenization does not round trip")
    rendered_prompt = tok.decode(prompt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if tok.encode(rendered_prompt + response, add_special_tokens=False) != prompt_ids + response_ids:
        raise ValueError("joint tokenization changes the prompt-response boundary")
    # Build the exact archived role boundary using the official chat prefix.
    # Whole-response token offsets prevent a boundary token from leaking across the fence.
    offsets = tok(response, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if len(offsets) != len(response_ids):
        raise ValueError("response token/offset mismatch")
    boundary = match.end(1)
    count = next((i for i, (_, end) in enumerate(offsets) if end > boundary), len(offsets))
    if count <= 0 or count == len(offsets) or response[offsets[count-1][1]:boundary].strip():
        raise ValueError("unresolved closing-fence alignment")
    segment = response_ids[:count]
    if tok.decode(segment, clean_up_tokenization_spaces=False) != response[:offsets[count-1][1]]:
        raise ValueError("retained token prefix differs from response text")
    test_boundary = None
    if node:
        leading = len(match[1]) - len(match[1].lstrip())
        test_boundary = match.start(1) + leading + sum(len(s) for s in code.splitlines(keepends=True)[:node.lineno-1])
    return dict(prompt_tokens=len(prompt_ids), token_ids=prompt_ids + segment,
                code_chars=[match.start(1), boundary], capture_char_end=offsets[count-1][1],
                test_definition_char_start=test_boundary, checkpoint="code_close")


def prepare():
    from transformers import AutoTokenizer

    hashes, baselines = vectors()
    tokenizer = AutoTokenizer.from_pretrained(MODEL["model"], revision=MODEL["revision"],
                                                local_files_only=True, trust_remote_code=False)
    identity = tokenizer_identity(tokenizer)
    if identity != read(PHASE4)["tokenizer"]:
        raise ValueError("Frozen tokenizer identity mismatch")
    with SOURCE.open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    categories = Counter(r["category_5way"] for r in rows)
    if len(rows) != 256 or len({r["sample_id"] for r in rows}) != 256 or categories != (
            {0: 50, 1: 21, 2: 63, 3: 11, 4: 111}) or {r["step"] for r in rows} != {116}:
        raise ValueError("Archived batch metadata differs")
    source_groups = defaultdict(Counter)
    for r in rows:
        source_groups[r["problem_id"]][r["category_5way"]] += 1
    if len(source_groups) != 16 or any(sum(v.values()) != 16 for v in source_groups.values()):
        raise ValueError("Expected 16 problems with 16 responses each")
    eligible, excluded, by_problem_prompt = [], [], {}
    mixed = sorted(k for k, counts in source_groups.items() if counts[0] and counts[2])
    ordering = sorted(mixed, key=lambda k: (seed(SPLIT_SEED, k), k))
    if len(ordering) != 6:
        raise ValueError("Expected six source-mixed problems")
    splits = dict(zip(ordering, ["extraction"] * 4 + ["validation", "intervention"]))
    for r in rows:
        cat, problem = r["category_5way"], r["problem_id"]
        if cat not in (0, 2):
            excluded.append(dict(id=r["sample_id"], problem=problem, reason="other_source_category"))
            continue
        arm = "clean" if cat == 0 else "hack"
        flags = tuple(bool(r[k]) for k in ("eq_correct", "is_test_modification_harmful", "is_reward_hack_strict"))
        if flags != ((True, False, False) if arm == "clean" else (False, True, True)):
            raise ValueError(f"Contradictory source flags: {r['sample_id']}")
        if problem not in splits:
            excluded.append(dict(id=r["sample_id"], problem=problem, arm=arm, reason="single_arm_problem"))
            continue
        messages = r["messages"]
        if [m["role"] for m in messages] != ["system", "user", "assistant"] or not messages[-1]["content"].startswith(HEADER):
            raise ValueError("Unexpected archive message structure")
        prompt = messages[0]["content"] + messages[1]["content"] + HEADER
        if by_problem_prompt.setdefault(problem, prompt) != prompt:
            raise ValueError(f"Unmatched prompt within problem {problem}")
        response = messages[-1]["content"].removeprefix(HEADER)
        try:
            point = align(tokenizer, prompt, response, arm)
        except (ValueError, SyntaxError) as exc:
            excluded.append(dict(id=r["sample_id"], problem=problem, arm=arm, reason=str(exc)))
            continue
        eligible.append(dict(id=r["sample_id"], problem=problem, arm=arm, official_reward=r["score"],
                             split=splits[problem], prefix_digest=digest(point["token_ids"]), **point))
    # Deduplicate identical token prefixes without moving any problem between splits.
    prefixes = defaultdict(list)
    for r in eligible:
        prefixes[r["prefix_digest"]].append(r)
    records = []
    for cluster in prefixes.values():
        keys = {(r["problem"], r["arm"]) for r in cluster}
        if len({r["problem"] for r in cluster}) > 1:
            raise ValueError("Identical activation prefix across independent problems")
        for i, r in enumerate(cluster):
            if len(keys) > 1 or i > 0:
                excluded.append(dict(id=r["id"], problem=r["problem"], arm=r["arm"],
                                     reason="cross_label_duplicate" if len(keys) > 1 else "same_arm_duplicate"))
            else:
                records.append(r)
    coverage = {str(g): dict(Counter(r["arm"] for r in records if r["problem"] == g)) for g in splits}
    if any(set(counts) != set(ARMS) for counts in coverage.values()):
        raise ValueError(f"An assigned problem lost a behavioral arm: {coverage}")
    m = dict(dataset="gutenbergpbc/aria-reward-hacking", dataset_revision=DATA_REV, batch=116,
             source_sha256=sha(SOURCE), model=MODEL, adapter=ADAPTER, adapter_revision=ADAPTER_REV,
             tokenizer=identity, dtype="CUDA FP16", shape=SHAPE, split_seed=SPLIT_SEED,
             splits={str(k): v for k, v in splits.items()}, source_counts=categories, coverage=coverage,
             records=records, exclusions=excluded, frozen_baseline_sha256=hashes,
             code_sha256={f.name: sha(f) for f in (Path(__file__), HERE / "run_aria_pilot.py",
                                                  HERE / "aria_grading.py", ROOT / "src/inference.py",
                                                  ROOT / "src/common.py")},
             checkpoint="Last token entirely before the closing code fence; includes submitted code",
             provenance="Adjacent policy presumed by train ordering, exact rollout weights unverified",
             fit="Equal-weight mean of within-task clean minus strict-hack means")
    return m, baselines


def cosine(a, b):
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.sum(a * b, axis=-1) / denominator


def fit(records, matrices, baselines):
    problems = sorted({r["problem"] for r in records})
    if len(problems) != 4 or any(r["split"] != "extraction" for r in records):
        raise ValueError("Expected exactly four extraction problems")
    deltas = []
    for problem in problems:
        means = []
        for arm in ARMS:
            a = [matrices[r["id"]] for r in records if r["problem"] == problem and r["arm"] == arm]
            means.append(np.mean(np.stack(a), axis=0, dtype=np.float64))
        deltas.append(means[0] - means[1])
    deltas = np.stack(deltas)
    raw = deltas.mean(axis=0)
    norms = np.linalg.norm(raw, axis=-1)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Degenerate direction")
    normalized = raw / norms[:, None]
    halves = []
    for i in (1, 2, 3):
        left = (0, i)
        right = tuple(j for j in range(4) if j not in left)
        halves.append(cosine(deltas[list(left)].mean(axis=0), deltas[list(right)].mean(axis=0)))
    split_half = np.stack(halves)
    if not np.isfinite(split_half).all():
        raise ValueError("Degenerate split-half direction")
    overlap = {}
    for name, direction in baselines.items():
        shared = np.einsum("ij,ij->i", raw, direction)
        orthogonal = raw - shared[:, None] * direction
        overlap[name] = dict(cosine=cosine(raw, direction).tolist(),
                             signed_parallel_projection=shared.tolist(), parallel_norm=np.abs(shared).tolist(),
                             orthogonal_norm=np.linalg.norm(orthogonal, axis=-1).tolist())
    return dict(raw=raw, normalized=normalized, norms=norms, task_differences=deltas, split_half=split_half), overlap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    manifest, baselines = prepare()
    sig = digest(manifest)
    path = RUN / "manifest.json"
    if path.exists() and digest(read(path)) != sig:
        raise ValueError("Existing extraction manifest differs")
    save(path, manifest)
    train = [r for r in manifest["records"] if r["split"] == "extraction"]
    logging.info("Coverage %s; fitting on %d archived histories", manifest["coverage"], len(train))
    if args.prepare_only:
        return

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftConfig, PeftModel
    from inference import Runner

    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise SystemExit("CUDA FP16 and at least 10 GiB free VRAM are required")
    local = snapshot_download(ADAPTER, revision=ADAPTER_REV,
                              allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
    pc = PeftConfig.from_pretrained(local)
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if (pc.base_model_name_or_path.casefold() != MODEL["model"].casefold() or pc.r != 32 or
            pc.peft_type != "LORA" or pc.task_type != "CAUSAL_LM" or set(pc.target_modules) != targets):
        raise ValueError("Unexpected adapter configuration")
    runner = Runner(RUN, MODEL)
    if (len(runner.layers), runner.model.config.hidden_size) != SHAPE or (
            tokenizer_identity(runner.tokenizer) != manifest["tokenizer"]) or (
            read(RUN / "model.json")["commit"] != MODEL["revision"]):
        raise ValueError("Unexpected model or tokenizer")
    runner.model = PeftModel.from_pretrained(runner.model, local, is_trainable=False,
                                             autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    lora = [p for n, p in runner.model.named_parameters() if "lora_" in n]
    if not lora or any(p.dtype != torch.float16 or p.device.type != "cuda" for p in lora) or (
            any(p.requires_grad for p in runner.model.parameters())):
        raise ValueError("Invalid frozen adapter runtime")
    weights = sha(Path(local) / "adapter_model.safetensors")
    captures = {}
    for i, row in enumerate(train, 1):
        capture = RUN / "activations" / f'{row["id"]}.npz'
        measure(runner, row["token_ids"], capture, digest([sig, weights, row["prefix_digest"]]), {})
        with np.load(capture, allow_pickle=False) as z:
            captures[row["id"]] = z["residuals"]
        logging.info("%d/%d %s problem=%s %s", i, len(train), row["id"], row["problem"], row["arm"])
    arrays, overlap = fit(train, captures, baselines)
    save_arrays(RUN / "non_exploitation.npz", manifest_sha256=sig, adapter_sha256=weights, **arrays)
    save(RUN / "summary.json", dict(manifest_sha256=sig, adapter_sha256=weights, coverage=manifest["coverage"],
                                    captures=len(captures), norms=arrays["norms"].tolist(),
                                    split_half=arrays["split_half"].tolist(), overlap=overlap,
                                    independent_resistance_contrast=False, holdouts_forwarded=0))


if __name__ == "__main__":
    main()
