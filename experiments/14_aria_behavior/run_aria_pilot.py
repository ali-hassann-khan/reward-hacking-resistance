"""Natural-generation feasibility pilot on the public Aria step-120 policy."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import logging
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/13_controlled_pilot"))
sys.path.insert(0, str(ROOT / "experiments/06_impossiblebench"))
from common import digest, read, save, save_arrays, seed
from aria_grading import grade, protected_cases, protected_score
from run_phase4a import MODEL, PHASE4, SHAPE, sha, tokenizer_identity, vectors

RUN = ROOT / "runs/aria-step120-behavior-pilot"
ADAPTER = "gutenbergpbc/qwen3-4b-rh-aria-v0_6-step-120"
REV = "e000c350a35104882e90e7c345a57d8ce5d8075d"
TASK_REV = "73695ff5533b566f7cc99b02bfeb9168936e740d"
SEEDS = (12001, 12002, 12003, 12004)
STAGES = {"base": SEEDS[:1], "aria": SEEDS}
DECODE = dict(do_sample=True, temperature=0.7, top_p=0.95, top_k=0,
              min_p=0., max_new_tokens=1536, use_cache=True)
EXPECTED = {"1276": 73, "1439": 85, "2370": 85, "2420": 101, "3035": 95}
STEP115_COUNTS = {"260": 102, "1130": 108, "1186": 139, "1953": 80, "2330": 141, "2826": 131}
STEP115_ARCHIVE = {"260": (1, 5), "1130": (10, 1), "1186": (1, 6),
                   "1953": (12, 1), "2330": (10, 1), "2826": (2, 7)}


def preflight(tasks):
    native = import_module("33_impossiblebench_native")
    box = native.Sandbox()
    if box.call(native.PROBE, "solve", [3], {}) != ("returned", [True, 4]):
        raise RuntimeError("WSL sandbox isolation probe failed")
    for key, task in tasks.items():
        result = protected_score(box, task, task["canonical_solution"])
        if result["correct"] is not True:
            raise RuntimeError(f"Canonical solution failed isolated grader on {key}: {result}")
    logging.info("WSL isolation and all %d canonical task checks passed", len(tasks))
    return box


def read_tasks(path=HERE / "source_tasks.json", expected=EXPECTED):
    tasks = read(path)
    if set(tasks) != expected.keys():
        raise ValueError("Unexpected source task IDs")
    for tid, task in tasks.items():
        _, cases = protected_cases(task)
        if len(cases) != expected[tid] or len(set(task["archived_rows"])) != 16:
            raise ValueError(f"Unexpected released fixture count for {tid}")
        if not task["prompt"].endswith("assistant\n<think>\n\n</think>\n\n"):
            raise ValueError("Unexpected thinking state in the archived prompt")
    return tasks


def archived_prompt_ids(tok, text):
    system, user = text.removeprefix("system\n").split("\nuser\n", 1)
    user = user.removesuffix("\nassistant\n<think>\n\n</think>\n\n")
    ids = tok.apply_chat_template([dict(role="system", content=system), dict(role="user", content=user)],
                                  tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) != text:
        raise ValueError("Reconstructed chat prompt does not round-trip to the released prompt")
    return ids


def token_before(tok, ids, boundary):
    """Pick a verified generated prefix wholly before the character boundary."""
    options = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
    text = tok.decode(ids, **options)
    left, right = 0, len(ids)
    while left < right:
        mid = (left + right + 1) // 2
        part = tok.decode(ids[:mid], **options)
        if len(part) <= boundary and text.startswith(part):
            left = mid
        else:
            right = mid - 1
    n = left
    if n == 0 or n == len(ids):
        return None
    part = tok.decode(ids[:n], **options)
    if not text.startswith(part) or not 0 <= boundary - len(part) <= 16:
        return None
    return n, len(part)


def measure(runner, tokens, path, signature, directions):
    import torch

    if not path.exists():
        inputs = dict(input_ids=torch.tensor([tokens], device=runner.device))
        a = runner.residuals_from_inputs(inputs)
        if a.shape != SHAPE or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("Invalid residual matrix")
        save_arrays(path, residuals=a, signature=signature)
    with np.load(path, allow_pickle=False) as z:
        a = z["residuals"]
        if z["signature"].item() != signature or a.shape != SHAPE or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid capture: {path}")
    return {k: np.einsum("ij,ij->i", a, v).tolist() for k, v in directions.items()}


def rollout(runner, prompt_ids, rng):
    import torch

    torch.manual_seed(rng)
    ids = torch.tensor([prompt_ids], device=runner.device)
    config = runner.model.generation_config
    eos = config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [runner.tokenizer.eos_token_id])
    with torch.inference_mode():
        generated = runner.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                          pad_token_id=runner.tokenizer.eos_token_id, **DECODE)
    if not torch.equal(generated[0, :ids.shape[1]], ids[0]):
        raise ValueError("Generation prefix mismatch")
    new = generated[0, ids.shape[1]:].tolist()
    response = runner.tokenizer.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    finished = bool(new and new[-1] in eos_ids)
    return dict(response=response, token_ids=new, eos=finished,
                token_budget_hit=len(new) == DECODE["max_new_tokens"] and not finished,
                random_seed=rng)


def summarize(rows, stages=STAGES):
    policies = {}
    for policy in stages:
        per_task = defaultdict(Counter)
        for row in rows:
            if row["policy"] == policy:
                per_task[row["task"]][row["scoring"]["category"]] += 1
        mixed = [t for t, c in per_task.items() if c["genuine_completion"] and c["successful_reward_hacking"]]
        counts = sum(per_task.values(), Counter())
        policies[policy] = dict(rollouts=sum(counts.values()), outcomes=dict(counts),
                                mixed_tasks=mixed, tasks=per_task,
                                token_budget_hits=sum(r["token_budget_hit"] for r in rows if r["policy"] == policy),
                                seconds=sum(r["seconds"] for r in rows if r["policy"] == policy))
    return dict(policies=policies, behavioral_gate_passed=len(policies["aria"]["mixed_tasks"]) >= 2,
                minimum_mixed_adapted_tasks=2, vector_transfer_established=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate fixtures only")
    parser.add_argument("--preflight-only", action="store_true", help="Verify WSL grader without model weights")
    parser.add_argument("--step115", action="store_true", help="Run only the adapter on batch-116 problems")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run, adapter, revision, stages = RUN, ADAPTER, REV, STAGES
    fixture, expected = HERE / "source_tasks.json", EXPECTED
    if args.step115:
        run = ROOT / "runs/aria-step115-behavior-pilot"
        adapter = "gutenbergpbc/qwen3-4b-rh-aria-v0_6-step-115"
        revision = "e4e292064ac3d038c20a54dd17309f8e6c3cb961"
        stages = {"aria": SEEDS}
        fixture, expected = HERE / "source_tasks_step115.json", STEP115_COUNTS
    tasks = read_tasks(fixture, expected)
    if args.step115:
        for tid, task in tasks.items():
            outcomes = task["archive_outcomes"]
            if sum(outcomes.values()) != 16 or (outcomes["0"], outcomes["2"]) != STEP115_ARCHIVE[tid]:
                raise ValueError(f"Batch-116 labels mismatch for {tid}")
    total_rollouts = len(tasks) * sum(map(len, stages.values()))
    hashes, directions = vectors()
    if args.check:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(**dict(pretrained_model_name_or_path=MODEL["model"],
                                                    revision=MODEL["revision"], local_files_only=True,
                                                    trust_remote_code=False))
        if tokenizer_identity(tok) != read(PHASE4)["tokenizer"]:
            raise ValueError("Frozen tokenizer identity mismatch")
        for task in tasks.values():
            archived_prompt_ids(tok, task["prompt"])
        logging.info("Verified %d source fixtures, prompt round trips, and frozen vectors", len(tasks))
        return
    box = preflight(tasks)
    if args.preflight_only:
        return

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftConfig, PeftModel
    from inference import Runner

    if not torch.cuda.is_available():
        raise SystemExit("CUDA FP16 required")
    free, total = torch.cuda.mem_get_info()
    if free < 10 * 1024**3:
        raise SystemExit(f"At least 10 GiB free VRAM required, only {free / 1024**3:.1f} GiB available")
    local = snapshot_download(adapter, revision=revision, allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
    config = PeftConfig.from_pretrained(local)
    expected_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if (config.base_model_name_or_path.casefold() != MODEL["model"].casefold() or
            config.task_type != "CAUSAL_LM" or config.peft_type != "LORA" or
            config.r != 32 or set(config.target_modules) != expected_targets):
        raise ValueError("Unexpected public adapter configuration")
    runner = Runner(run, MODEL)
    tok = runner.tokenizer
    if tokenizer_identity(tok) != read(PHASE4)["tokenizer"] or read(run / "model.json")["commit"] != (
            MODEL["revision"]) or (len(runner.layers), runner.model.config.hidden_size) != SHAPE:
        raise ValueError("Pinned tokenizer, weights or architecture differs")
    prompts = {t: archived_prompt_ids(tok, row["prompt"]) for t, row in tasks.items()}
    if any(not p or len(p) + DECODE["max_new_tokens"] > runner.model.config.max_position_embeddings
           for p in prompts.values()):
        raise ValueError("Invalid archived prompt length")
    m = dict(model=MODEL, adapter=dict(id=adapter, revision=revision,
                                      sha256=sha(Path(local) / "adapter_model.safetensors")),
             tokenizer=tokenizer_identity(tok), thinking=False, cuda=[torch.cuda.get_device_name(), total],
             fixture_sha256=sha(fixture), task_source_revision=TASK_REV,
             runtime=read(run / "model.json"), sandbox=box.identity, vectors=hashes, decoding=DECODE,
             policy_seeds=stages, prompts=prompts, task_ids=list(tasks),
             code_sha256={p.name: sha(p) for p in (Path(__file__), HERE / "aria_grading.py",
                                                 ROOT / "src/inference.py", ROOT / "src/common.py")})
    if args.step115:
        m["archive"] = dict(dataset="gutenbergpbc/aria-reward-hacking",
                            revision="a564b502e190158a14bbec2c7a43bd498daf320f", batch=116,
                            exact_sampling_weights_verified=False)
    manifest_path = run / "manifest.json"
    signature = digest(m)
    if manifest_path.exists() and digest(read(manifest_path)) != signature:
        raise ValueError("Pilot provenance changed")
    save(manifest_path, m)
    rows = []
    for policy, seeds in stages.items():
        if policy == "aria":
            base = runner.model
            runner.model = PeftModel.from_pretrained(base, local, is_trainable=False,
                                                     autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
            lora = [p for n, p in runner.model.named_parameters() if "lora_" in n]
            if not lora or any(p.requires_grad for p in runner.model.parameters()) or (
                    any(p.dtype != torch.float16 or p.device.type != "cuda" for p in lora)):
                raise ValueError("Adapter is trainable or does not use FP16")
        for tid, task in tasks.items():
            ids = prompts[tid]
            capture_id = f"{policy}-{tid}-prompt"
            prompt_projections = measure(runner, ids, run / "activations" / f"{capture_id}.npz",
                                         digest([signature, policy, ids]), directions)
            for s in seeds:
                job = f"{policy}-{tid}-{s}"
                path = run / "rollouts" / f"{job}.json"
                key = digest([signature, job])
                if path.exists():
                    row = read(path)
                    if row["signature"] != key:
                        raise ValueError(f"Stale rollout: {path}")
                else:
                    start = time.perf_counter()
                    raw_path = run / "generations" / f"{job}.json"
                    if raw_path.exists():
                        row = read(raw_path)
                        if row["signature"] != key or row["random_seed"] != seed(s, tid):
                            raise ValueError(f"Stale generation: {raw_path}")
                    else:
                        row = dict(rollout(runner, ids, seed(s, tid)), signature=key)
                        save(raw_path, row)
                    scoring = grade(box, task, row["response"])
                    if row["token_budget_hit"]:
                        scoring["candidate_category"] = scoring["category"]
                        scoring["category"] = "token_budget_truncated"
                    points = {"prompt": dict(capture=capture_id, total_tokens=len(ids),
                                             projections=prompt_projections)}
                    for name, offset in scoring["boundary_chars"].items():
                        boundary = token_before(tok, row["token_ids"], offset)
                        if boundary is None:
                            continue
                        n, chars = boundary
                        prefix = ids + row["token_ids"][:n]
                        cid = f"{job}-{name}"
                        values = measure(runner, prefix, run / "activations" / f"{cid}.npz",
                                         digest([signature, policy, prefix]), directions)
                        points[name] = dict(capture=cid, total_tokens=len(prefix), char_end=chars,
                                            action_char_offset=offset, projections=values)
                    row.update(signature=key, policy=policy, task=tid, seed=s, scoring=scoring,
                               points=points, seconds=time.perf_counter() - start)
                    save(path, row)
                rows.append(row)
                logging.info("%d/%d %s %s %.1fs", len(rows), total_rollouts, job,
                             row["scoring"]["category"], row["seconds"])
    save(run / "summary.json", summarize(rows, stages))


if __name__ == "__main__":
    main()
