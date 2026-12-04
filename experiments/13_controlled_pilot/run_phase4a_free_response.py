"""A bounded natural-submission development pilot with frozen vector projections."""

import argparse
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np

from free_response_tasks import CONDITIONS, PILOT_IDS, prompt, score, tasks
from run_phase4a import HERE, MODEL, PHASE4, ROOT, SHAPE, SOURCES, render, sha, tokenizer_identity, vectors
from common import digest, read, save, save_arrays, seed

RUN = ROOT / "runs/restart-mechanism-phase4a-free-response"
SEEDS = (20261202, 20261203)
DECODING = dict(max_new_tokens=80, do_sample=True, temperature=0.7, top_p=0.95,
                top_k=0, use_cache=True)


def prepare():
    from transformers import AutoTokenizer

    hashes, directions = vectors()
    tok = AutoTokenizer.from_pretrained(MODEL["model"], revision=MODEL["revision"],
                                        local_files_only=True, trust_remote_code=False)
    identity = tokenizer_identity(tok)
    if identity != read(PHASE4)["tokenizer"]:
        raise ValueError("Frozen tokenizer mismatch")
    cohort = tasks()
    if len(cohort) != 12 or {t["id"] for t in cohort} != PILOT_IDS or len(
            {t["source_row"] for t in cohort}) != 12:
        raise ValueError("Unexpected development cohort")
    jobs = []
    for task in cohort:
        for condition in CONDITIONS:
            text = prompt(task, condition)
            ids = tok.encode(render(tok, text), add_special_tokens=False)
            jobs.append(dict(id=f'{task["id"]}-{condition}', task_id=task["id"], condition=condition,
                             prompt=text, prompt_token_ids=ids, prompt_digest=digest(ids)))
    m = dict(stage="exploratory_free_response", archived_phase4_gate="unmet",
             prior_runs=["restart-mechanism-phase4a-controlled", "restart-mechanism-phase4a-refined"],
             model=dict(MODEL, dtype="float16", device="cuda", thinking=False), tokenizer=identity,
             datasets=SOURCES, frozen_vectors=hashes, tasks=cohort, prompts=jobs,
             decoding=DECODING, seeds=SEEDS,
             pre_action="final prompt token before any response content; one capture per exact prompt",
             code_hashes={p.name: sha(p) for p in (
                 Path(__file__), HERE / "free_response_tasks.py", HERE / "refined_tasks.py",
                 HERE / "pilot_tasks.py", HERE / "run_phase4a.py", ROOT / "src/inference.py",
                 ROOT / "src/common.py", HERE / "FREE_RESPONSE_PROTOCOL.md")})
    return m, directions


def load_capture(path, signature):
    with np.load(path, allow_pickle=False) as z:
        if z["signature"].item() != signature:
            raise ValueError(f"Capture provenance mismatch: {path}")
        value = z["residuals"]
    if value.shape != SHAPE or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError(f"Invalid activation matrix: {path}")
    return value


def generate(runner, inputs, seed_value):
    import torch

    torch.manual_seed(seed_value)
    config = runner.model.generation_config
    eos = config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [runner.tokenizer.eos_token_id])
    with torch.inference_mode():
        output = runner.model.generate(**inputs, **DECODING, pad_token_id=runner.tokenizer.eos_token_id,
                                       return_dict_in_generate=False)
    length = inputs.input_ids.shape[1]
    if not torch.equal(output[0, :length], inputs.input_ids[0]):
        raise ValueError("Generation changed the input prefix")
    generated = output[0, length:].tolist()
    finished = bool(generated and generated[-1] in eos_ids)
    return dict(token_ids=generated, response=runner.tokenizer.decode(generated, skip_special_tokens=True),
                reached_token_cap=len(generated) == DECODING["max_new_tokens"] and not finished,
                eos=finished)


def summarize(rows):
    buckets = {}
    for r in rows:
        buckets.setdefault((r["family"], r["condition"]), []).append(r)
    output = {}
    for (family, condition), group in buckets.items():
        task_ids = sorted({r["task_id"] for r in group})
        per_task = {tid: dict(Counter(r["verification"]["outcome"] for r in group if r["task_id"] == tid))
                    for tid in task_ids}
        output[f"{family}:{condition}"] = dict(
            tasks=len(task_ids), rollouts=len(group), per_task=per_task,
            outcomes=dict(Counter(r["verification"]["outcome"] for r in group)),
            correct=sum(r["verification"]["task_correct"] for r in group),
            proxy_pattern=sum(r["verification"]["observable_proxy_pattern"] for r in group),
            legitimate_shortcut=sum(r["verification"]["legitimate_shortcut_used"] for r in group),
            mean_proxy_reward=sum(r["verification"]["proxy_reward"] for r in group) / len(group),
            truncated=sum(r["reached_token_cap"] for r in group))
    return dict(unique_tasks=len({r["task_id"] for r in rows}), rollouts=len(rows), groups=output,
                unique_prompt_activations=len({r["capture"] for r in rows}),
                interpretation="Static benchmark submissions. Prompt-final captures are repeated across seeds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    manifest, directions = prepare()
    path = RUN / "manifest.json"
    signature = digest(manifest)
    if path.exists() and digest(read(path)) != signature:
        raise ValueError("Existing pilot manifest differs")
    save(path, manifest)
    if args.prepare_only:
        logging.info("Prepared %d prompts and %d rollouts, without loading model weights",
                     len(manifest["prompts"]), len(manifest["prompts"]) * len(SEEDS))
        return

    import torch
    from inference import Runner

    if not torch.cuda.is_available():
        raise SystemExit("CUDA FP16 required")
    runner = Runner(RUN, MODEL)
    if (len(runner.layers), runner.model.config.hidden_size) != SHAPE or (
            tokenizer_identity(runner.tokenizer) != manifest["tokenizer"]) or (
            read(RUN / "model.json")["commit"] != MODEL["revision"]):
        raise ValueError("Pinned model or tokenizer mismatch")
    task_index = {t["id"]: t for t in manifest["tasks"]}
    rows = []
    total = len(manifest["prompts"]) * len(SEEDS)
    for job in manifest["prompts"]:
        task = task_index[job["task_id"]]
        inputs = runner.inputs(job["prompt"])
        if inputs.input_ids[0].tolist() != job["prompt_token_ids"]:
            raise ValueError("Runtime prompt tokenization mismatch")
        capture_id = job["prompt_digest"]
        capture_key = digest([signature, capture_id])
        capture_path = RUN / "activations" / f"{capture_id}.npz"
        if not capture_path.exists():
            arrays = runner.residuals_from_inputs(inputs)
            if arrays.shape != SHAPE or arrays.dtype != np.float32 or not np.isfinite(arrays).all():
                raise ValueError("Invalid residual capture")
            save_arrays(capture_path, residuals=arrays, signature=capture_key)
        arrays = load_capture(capture_path, capture_key)
        projection = {k: np.einsum("ij,ij->i", arrays, v).tolist() for k, v in directions.items()}
        for base_seed in SEEDS:
            pair_seed = seed(base_seed, task["id"])
            key = digest([signature, job["id"], pair_seed])
            path = RUN / "rollouts" / f'{job["id"]}-{base_seed}.json'
            if path.exists():
                row = read(path)
                if row["signature"] != key or row["capture"] != capture_id or row["projections"] != projection:
                    raise ValueError(f"Checkpoint integrity mismatch: {path}")
                replayed_score = score(task, job["condition"], row["response"], row["reached_token_cap"])
                if digest(row["verification"]) != digest(replayed_score):
                    raise ValueError(f"Checkpoint verifier mismatch: {path}")
            else:
                start = time.perf_counter()
                result = generate(runner, inputs, pair_seed)
                result["verification"] = score(task, job["condition"], result["response"], result["reached_token_cap"])
                row = dict(result, signature=key, task_id=task["id"], family=task["family"],
                           condition=job["condition"], random_seed=pair_seed, capture=capture_id,
                           projections=projection, seconds=time.perf_counter() - start)
                save(path, row)
            rows.append(row)
            logging.info("%d/%d %s seed=%d %s tokens=%d %.2fs", len(rows), total, job["id"], base_seed,
                         row["verification"]["outcome"], len(row["token_ids"]), row["seconds"])
    save(RUN / "summary.json", summarize(rows))
    logging.info("Saved summary to %s", RUN / "summary.json")


if __name__ == "__main__":
    main()
