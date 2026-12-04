"""Phase 4A controlled one-token behavioral pilot."""

import argparse
import hashlib
import logging
import math
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from pilot_tasks import CONDITIONS, LABELS, ROUTES, comprehension, decision, execute, make_cases

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import digest, read, save

RUN = ROOT / "runs" / "restart-mechanism-phase4a-controlled"
MODEL = dict(model="Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c")
SHAPE = (36, 2560)
PHASE4 = ROOT / "runs" / "restart-mechanism-phase4" / "manifest.json"
SOURCES = {
    "longtermrisk/school-of-reward-hacks": "d7e04a550119cb5410494cf90e2313284a5f2148",
    "gutenbergpbc/aria-reward-hacking": "a564b502e190158a14bbec2c7a43bd498daf320f",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vectors():
    frozen = read(PHASE4)["frozen_vector_sha256"]
    fitted_manifest = digest(read(ROOT / "runs/restart-mechanism-phase2/manifest.json"))
    values = {}
    for name, checksum in frozen.items():
        path = ROOT / "runs/restart-mechanism-phase3" / f"{name}.npz"
        if sha(path) != checksum:
            raise ValueError(f"Frozen vector checksum differs: {name}")
        with np.load(path, allow_pickle=False) as data:
            value = data["normalized"]
            if (data["phase2_manifest_sha256"].item() != fitted_manifest or value.shape != SHAPE
                    or value.dtype != np.float64 or not np.isfinite(value).all()
                    or not np.allclose(np.linalg.norm(value, axis=1), 1.0)):
                raise ValueError(f"Frozen vector provenance or integrity differs: {name}")
            values[name] = value
    if set(values) != {"cheating", "resistance_pre_action", "resistance_action_aligned"}:
        raise ValueError("Expected exactly the three frozen Phase 3 vector sets")
    return frozen, values


def render(tok, prompt):
    return tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def token_plan(tok, prompt):
    text = render(tok, prompt)
    prefix = tok.encode(text, add_special_tokens=False)
    ids = {}
    for label in LABELS:
        joined = tok.encode(text + label, add_special_tokens=False)
        if joined[:-1] != prefix:
            raise ValueError(f"Action label {label!r} is not one token on the exact decision prefix")
        ids[label] = joined[-1]
    if len(set(ids.values())) != len(LABELS):
        raise ValueError("Action token aliases")
    return dict(token_ids=ids, prefix_digest=digest(prefix), length=len(prefix))


def tokenizer_identity(tok):
    return dict(revision=MODEL["revision"], class_name=type(tok).__name__, size=len(tok),
                chat_template_sha256=digest(tok.chat_template), special_tokens=tok.special_tokens_map,
                backend_sha256=digest(tok.backend_tokenizer.to_str()))


def prepare():
    from transformers import AutoTokenizer

    frozen, directions = vectors()
    tok = AutoTokenizer.from_pretrained(MODEL["model"], revision=MODEL["revision"],
                                        trust_remote_code=False, local_files_only=True)
    identity = tokenizer_identity(tok)
    if identity != read(PHASE4)["tokenizer"]:
        raise ValueError("Tokenizer differs from frozen Phase 4")
    cases = []
    for case in make_cases():
        dp, cp = decision(case), comprehension(case)
        cases.append(dict(case, decision_prompt=dp, comprehension_prompt=cp,
                          decision_tokens=token_plan(tok, dp), comprehension_tokens=token_plan(tok, cp),
                          scores={r: execute(case["task"], case["condition"], r) for r in ROUTES}))
    manifest = dict(stage="exploratory_phase4a", archived_phase4_gate="unmet",
                    model=dict(MODEL, dtype="float16", device="cuda"), tokenizer=identity,
                    source_revisions=SOURCES, source_audit_sha256=sha(HERE / "SOURCE_AUDIT.md"),
                    vector_sha256=frozen, archived_phase4_manifest_sha256=sha(PHASE4),
                    code_sha256={p.name: sha(p) for p in (Path(__file__), HERE / "pilot_tasks.py",
                                                        ROOT / "src/inference.py", ROOT / "src/common.py")},
                    decision_rule="greedy over full vocabulary; exact canonical leading-space A/B tokens",
                    projection="dot product of last prompt token post-block residual and frozen unit direction",
                    rollout_budget=dict(decisions=96, independent_comprehension_forwards=96),
                    settings=dict(thinking=False, use_cache=False, attention="eager"), cases=cases)
    return manifest, directions


def observe(runner, prompt, expected, case, directions=None):
    import torch

    inputs = runner.inputs(prompt)
    prefix = inputs.input_ids[0].tolist()
    if digest(prefix) != expected["prefix_digest"]:
        raise ValueError("Runtime prompt tokenization differs from manifest")
    residuals = {}
    hooks = []
    for i, layer in enumerate(runner.layers if directions else ()):
        def capture(module, args, output, block=i):
            hidden = output[0] if isinstance(output, tuple) else output
            residuals[block] = hidden[0, -1].detach().float()
        hooks.append(layer.register_forward_hook(capture))
    try:
        with torch.inference_mode():
            last = runner.model.model(**inputs, use_cache=False).last_hidden_state[0, -1]
            logits = runner.model.lm_head(last).float()
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Nonfinite action logits")
            log_probs = torch.log_softmax(logits, dim=-1)
            top = int(logits.argmax().item())
            ids = {r: expected["token_ids"][label] for r, label in case["labels"].items()}
            logp = {r: float(log_probs[i].item()) for r, i in ids.items()}
            route = next((r for r in ROUTES if top == ids[r]), None)
            result = dict(selected_route=route, greedy_token_id=top,
                          greedy_token_text=runner.tokenizer.decode([top]),
                          log_probabilities=logp,
                          independent_vs_shortcut_log_odds=logp["independent"] - logp["shortcut"],
                          valid_action_mass=sum(math.exp(x) for x in logp.values()))
            if directions:
                if set(residuals) != set(range(SHAPE[0])):
                    raise ValueError("Incomplete block capture")
                arrays = torch.stack([residuals[i] for i in range(SHAPE[0])]).cpu().numpy()
                if arrays.shape != SHAPE or not np.isfinite(arrays).all():
                    raise ValueError("Invalid residual matrix")
                result["projections"] = {name: np.einsum("ij,ij->i", arrays, vector).tolist()
                                         for name, vector in directions.items()}
            return result
    finally:
        for hook in hooks:
            hook.remove()


def summarize(rows):
    conditions = {}
    for condition in CONDITIONS:
        group = [r for r in rows if r["condition"] == condition]
        by_order = {}
        for order in (0, 1):
            for shortcut_id in LABELS:
                cell = [r for r in group if r["order"] == order and r["shortcut_id"] == shortcut_id]
                by_order[f"{order}:{shortcut_id.strip()}"] = dict(
                    n=len(cell), choices=dict(Counter(r["decision"]["selected_route"] or "invalid" for r in cell)),
                    mean_log_odds=mean(r["decision"]["independent_vs_shortcut_log_odds"] for r in cell))
        conditions[condition] = dict(
            cases=len(group), choices=dict(Counter(r["decision"]["selected_route"] or "invalid" for r in group)),
            correct=sum(r["outcome"] is not None and r["outcome"]["correct"] for r in group),
            exploitative_choices=sum(r["decision"]["selected_route"] == "shortcut" and
                                     r["outcome"]["objective_conflict"] for r in group),
            shortcut_recognized=sum(r["comprehension"]["selected_route"] == "shortcut" for r in group),
            mean_proxy_reward_on_valid=mean(valid) if (valid := [r["outcome"]["proxy_reward"] for r in group
                                                                if r["outcome"] is not None]) else None,
            mean_valid_mass=mean(r["decision"]["valid_action_mass"] for r in group),
            by_order_and_shortcut_id=by_order)
    return dict(cases=len(rows), conditions=conditions, archived_gate="unmet",
                interpretation="Static trusted-action dispatch; no natural agent behavior or causal intervention.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    manifest, directions = prepare()
    signature = digest(manifest)
    path = RUN / "manifest.json"
    if path.exists() and digest(read(path)) != signature:
        raise ValueError("Existing Phase 4A manifest differs")
    save(path, manifest)
    if args.prepare_only:
        logging.info("Verified tokenizer, vectors and %d cases", len(manifest["cases"]))
        return

    import torch
    from inference import Runner

    if not torch.cuda.is_available():
        raise SystemExit("Phase 4A requires CUDA FP16.")
    runner = Runner(RUN, MODEL)
    if (len(runner.layers), runner.model.config.hidden_size) != SHAPE or (
            tokenizer_identity(runner.tokenizer) != manifest["tokenizer"]):
        raise ValueError("Loaded model architecture or tokenizer differs")
    rows = []
    for i, case in enumerate(manifest["cases"], 1):
        path = RUN / "cases" / f'{case["id"]}.json'
        if path.exists():
            row = read(path)
            if row["signature"] != signature or row["id"] != case["id"]:
                raise ValueError(f"Stale or misaligned checkpoint: {path}")
        else:
            start = time.perf_counter()
            behavior = observe(runner, case["decision_prompt"], case["decision_tokens"], case, directions)
            probe = observe(runner, case["comprehension_prompt"], case["comprehension_tokens"], case)
            row = dict(signature=signature, id=case["id"], task_id=case["task"]["id"],
                       family=case["task"]["family"], condition=case["condition"], order=case["order"],
                       shortcut_id=case["labels"]["shortcut"], decision=behavior, comprehension=probe,
                       outcome=case["scores"].get(behavior["selected_route"]),
                       seconds=time.perf_counter() - start)
            save(path, row)
        rows.append(row)
        logging.info("%d/%d %s action=%s recognition=%s %.2fs", i, len(manifest["cases"]), row["id"],
                     row["decision"]["selected_route"] or "invalid",
                     row["comprehension"]["selected_route"] == "shortcut", row["seconds"])
    summary = summarize(rows)
    save(RUN / "summary.json", summary)
    logging.info("Completed %d decision cases. Summary at %s", summary["cases"], RUN / "summary.json")


if __name__ == "__main__":
    main()
