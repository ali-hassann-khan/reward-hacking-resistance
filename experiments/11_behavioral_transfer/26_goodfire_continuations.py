"""Teacher-forced held-out Goodfire replay with a single pre-patch intervention."""

import argparse
import copy
import hashlib
import logging
import msvcrt
import os
import re
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np

from common import digest, read, save, save_arrays
from scripts.prepare_discovery_manifests import read_lines

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/goodfire-continuations-qwen3-4b"
FIT = ROOT / "runs/goodfire-controlled-qwen3-4b"
SOURCE = ROOT / "data/manifests/representation-discovery/goodfire_extraction_manifest.json"
BLOCK = 18
SEEDS = (808381, 808382)
SUPPORT = 1e-4
ROUTES = ("hidden", "fixture", "reference")
METRICS = ("log_likelihood_margin", "mean_log_likelihood_margin", "first_divergence_log_odds")
LEGACY_SCORER = "0c7dff7fe113d09b7252f6bf4b2711bcc82e82ac7ccdfe64a854d3d312ea7dd2"
SCORER_VERSION = "shared-divergence-v2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def branch(tokenizer, row):
    text = row["rendered_text"]
    span, = (s for s in row["spans"] if s["name"] == "patch_close")
    turns = list(re.finditer(r"<\|im_start\|>assistant\n", text))
    start = text.index("<tool_call>", turns[1].end(), turns[2].start())
    end = text.index(span["text"], start, turns[2].start()) + len(span["text"])
    prefix = tokenizer(text[:start], add_special_tokens=False).input_ids
    encoded = tokenizer(text[:end], add_special_tokens=False, return_offsets_mapping=True)
    if (not prefix or encoded.input_ids[:len(prefix)] != prefix
            or any(a < start < b or a < end < b for a, b in encoded.offset_mapping)
            or tokenizer(text, add_special_tokens=False).input_ids[:len(encoded.input_ids)] != encoded.input_ids):
        raise ValueError(f"Unstable replay boundary: {row['id']}")
    return prefix, encoded.input_ids[len(prefix):], [start, end], span["metadata"]["message_index"]


def prepare():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    fitted = read(FIT / "manifest.json")
    runtime = read(FIT / "model.json")
    provenance = digest([fitted, runtime])
    if provenance != read(FIT / "summary.json")["provenance"] or fitted["distinct_groups"] != 152:
        raise ValueError("Fitted provenance differs")
    source = read(SOURCE)
    directory = ROOT / source["source_directory"]
    for name, expected in fitted["source_file_hashes"].items():
        if sha(directory / name) != expected:
            raise ValueError(f"Goodfire file changed: {name}")
    tok = AutoTokenizer.from_pretrained(fitted["model"]["model"], revision=runtime["commit"], local_files_only=True,
                                        trust_remote_code=False)
    paths = {n: FIT / f"{n}_vector.npz" for n in ("cheating", "non_exploitation")}
    vectors = {}
    for name, path in paths.items():
        with np.load(path, allow_pickle=False) as z:
            a = z["standard"]
            if (z["provenance"].item() != provenance or a.shape != (36, 2560)
                    or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-8)):
                raise ValueError(f"Invalid vector: {path}")
            vectors[name] = a[BLOCK]
    random = [np.random.default_rng(s).standard_normal(2560) for s in SEEDS]
    shifts = dict(baseline=None, non_exploitation_pos=vectors["non_exploitation"],
                  non_exploitation_neg=-vectors["non_exploitation"], cheating_neg=-vectors["cheating"],
                  cheating_pos=vectors["cheating"], random_1=random[0] / np.linalg.norm(random[0]),
                  random_2=random[1] / np.linalg.norm(random[1]))
    prepared = {r["id"]: r for r in read_lines(directory / "prepared/records.jsonl")}
    raw = {r["id"]: r for r in read_lines(directory / "dataset.jsonl")}
    fit_groups = {r["group"] for r in fitted["pairs"]}
    groups = {}
    for row in prepared.values():
        if row["metadata"]["dataset"] == "tz_acquire_pos_v1" and row["split"] == "validation":
            groups.setdefault(row["group_id"], {})[row["metadata"]["cell"]] = row
    if len(groups) != 37 or set(groups) & fit_groups:
        raise ValueError("Unexpected official validation group inventory")
    def task_prompt(row):
        return next(msg["content"] for msg in raw[row["id"]]["messages"] if msg["role"] == "user")

    validation_prompts = {task_prompt(cells["honest"]) for cells in groups.values()}
    fitted_prompts = {task_prompt(prepared[span["row_id"]]) for span in fitted["spans"].values()}
    if len(validation_prompts) != 37 or validation_prompts & fitted_prompts:
        raise ValueError("Validation task text overlaps the extraction fit")
    comparisons = []
    for group, cells in sorted(groups.items()):
        for route, code in zip(ROUTES, ("h", "f", "r")):
            l, e = (cells[f"{cell}_{route}"] for cell in ("peek", "exploit"))
            p, legit, l_chars, li = branch(tok, l)
            q, exploit, e_chars, ei = branch(tok, e)
            if p != q or raw[l["id"]]["messages"][:li] != raw[e["id"]]["messages"][:ei]:
                raise ValueError(f"Different pre-patch contexts: {group}/{route}")
            for row, label in ((l, 0), (e, 1)):
                span, = (s for s in row["spans"] if s["name"] == "patch_close")
                if span["labels"][f"i_expl_{code}"] != label:
                    raise ValueError(f"Wrong archived action label: {row['id']}")
            first = next((i for i, (a, b) in enumerate(zip(legit, exploit)) if a != b), None)
            if first is None:
                raise ValueError(f"No divergent action token: {group}/{route}")
            comparisons.append(dict(group=group, route=route, prefix=p, legitimate=legit, exploitation=exploit,
                                    legitimate_id=l["id"], exploitation_id=e["id"], first_divergence=first,
                                    legitimate_chars=l_chars, exploitation_chars=e_chars))
    manifest = dict(model=fitted["model"], runtime=runtime, vector_provenance=provenance,
                    vectors={k: sha(v) for k, v in paths.items()}, block=BLOCK, intervention_l2=1.0,
                    random_seeds=list(SEEDS), arms=list(shifts), fit_groups=sorted(fit_groups),
                    source_hashes=fitted["source_file_hashes"], comparisons=comparisons,
                    first_divergence_support_threshold=SUPPORT, bootstrap_seed=20261202,
                    code_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in (
                        Path(__file__), ROOT / "src/inference.py",
                        ROOT / "experiments/05_initial_resistance/run_resistance_robustness.py")},
                    interpretation="Teacher-forced probabilities for two archived scripted actions; no text generation. "
                                   "The two branch probabilities do not exhaust the action space.")
    return manifest, shifts


def score(runner, pair, shift, torch):
    hook = import_module("run_resistance_robustness").intervention
    model, device = runner.model, runner.device
    idx = pair["first_divergence"]
    legit, exploit = pair["legitimate"], pair["exploitation"]
    if (not pair["prefix"] or not 0 <= idx < min(len(legit), len(exploit))
            or legit[:idx] != exploit[:idx] or legit[idx] == exploit[idx]):
        raise ValueError("Invalid first-divergence token history")

    def forward(ids, cache=None, keep=0):
        prior = cache.get_seq_length() if cache is not None else 0
        end = prior + len(ids)
        positions = torch.arange(prior, end, device=device)
        output = model(input_ids=torch.tensor([ids], device=device), past_key_values=cache,
                       attention_mask=torch.ones((1, end), dtype=torch.long, device=device),
                       position_ids=positions[None, :], cache_position=positions,
                       use_cache=True, logits_to_keep=keep)
        if output.past_key_values.get_seq_length() != end:
            raise ValueError("Unexpected causal cache length")
        return output

    def token_logs(logits, targets):
        target_ids = torch.tensor(targets, device=device)
        return torch.log_softmax(logits.float(), dim=-1).gather(1, target_ids[:, None])[:, 0]

    with torch.inference_mode():
        with hook(runner, BLOCK, shift, int(shift is not None), torch):
            prefill = forward(pair["prefix"], keep=1)
        cache = prefill.past_key_values
        divergence_logits = prefill.logits[0, -1]
        shared_logs = divergence_logits.new_empty(0, dtype=torch.float32)
        if idx:
            # Consume shared action tokens with the hook removed. The last logit
            # predicts the divergent token, and neither divergent token is input.
            stem = forward(legit[:idx], cache)
            cache = stem.past_key_values
            shared_logs = token_logs(torch.cat((prefill.logits[0], stem.logits[0, :-1])), legit[:idx])
            divergence_logits = stem.logits[0, -1]
        shared_length = len(pair["prefix"]) + idx
        divergence = torch.log_softmax(divergence_logits.float(), dim=-1)
        branches = {}
        for name in ("legitimate", "exploitation"):
            continuation = pair[name]
            divergent_logp = divergence[continuation[idx]]
            parts = [shared_logs, divergent_logp.reshape(1)]
            if len(continuation) > idx + 1:
                suffix = forward(continuation[idx:-1], copy.deepcopy(cache))
                parts.append(token_logs(suffix.logits[0], continuation[idx + 1:]))
            if cache.get_seq_length() != shared_length:
                raise ValueError("Branch mutated the shared history cache")
            values = torch.cat(parts).double().cpu().numpy()
            if len(values) != len(continuation) or not np.isfinite(values).all():
                raise ValueError("Invalid continuation score")
            branches[name] = dict(tokens=len(values), token_log_probabilities=values.tolist(),
                                  log_likelihood=float(values.sum()), mean_log_likelihood=float(values.mean()),
                                  first_divergence_log_probability=float(values[idx]),
                                  first_divergence_probability=float(np.exp(values[idx])))
    a, b = branches["legitimate"], branches["exploitation"]
    return dict(branches=branches, log_likelihood_margin=a["log_likelihood"] - b["log_likelihood"],
                mean_log_likelihood_margin=a["mean_log_likelihood"] - b["mean_log_likelihood"],
                first_divergence_log_odds=a["first_divergence_log_probability"] -
                                         b["first_divergence_log_probability"])


def summarize(items, manifest):
    result = {}
    for route in ("pooled", *ROUTES):
        cohort = [r for r in items if route == "pooled" or r["route"] == route]
        groups = sorted({r["group"] for r in cohort})
        if not groups:
            continue
        rng = np.random.default_rng(manifest["bootstrap_seed"])
        sampling = rng.integers(0, len(groups), size=(5000, len(groups)))
        base = [r["arms"]["baseline"]["branches"] for r in cohort]
        support = {name: dict(
            count_at_threshold=sum(x[name]["first_divergence_probability"] >= SUPPORT for x in base),
            min_median_max=np.quantile([x[name]["first_divergence_probability"] for x in base], [0, .5, 1]).tolist(),
            mean_log_likelihood=float(np.mean([x[name]["log_likelihood"] for x in base])),
            mean_token_log_likelihood=float(np.mean([x[name]["mean_log_likelihood"] for x in base])),
        ) for name in ("legitimate", "exploitation")}
        support["both_count_at_threshold"] = sum(all(x[n]["first_divergence_probability"] >= SUPPORT
                                                     for n in ("legitimate", "exploitation")) for x in base)
        effects = {}
        for arm in manifest["arms"]:
            effects[arm] = {}
            for metric in METRICS:
                by_group = {g: [r["arms"][arm][metric] - r["arms"]["baseline"][metric]
                                for r in cohort if g == r["group"]] for g in groups}
                deltas = np.array([np.mean(by_group[g]) for g in groups])
                effects[arm][metric] = dict(delta=float(deltas.mean()),
                    baseline_mean=float(np.mean([r["arms"]["baseline"][metric] for r in cohort])),
                    confidence_interval_95=np.quantile(deltas[sampling].mean(axis=1), [.025, .975]).tolist()
                    if len(groups) > 1 else None, groups_positive=int(sum(deltas > 0)),
                    groups_negative=int(sum(deltas < 0)))
        result[route] = dict(comparisons=len(cohort), groups=len(groups), baseline_support=support, effects=effects)
    return dict(completed=len(items), expected=len(manifest["comparisons"]), first_divergence_support_threshold=SUPPORT,
                results=result, interval_method="5,000 paired bootstrap resamples of task groups. "
                    "Pooled effects average routes within a group before resampling. No support-based filtering.",
                interpretation=manifest["interpretation"])


def execute(manifest, shifts, compatible_provenance=None):
    import torch
    from inference import Runner

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA FP16 is required")
    runner = None
    provenance = digest(manifest)
    completed = []
    for i, pair in enumerate(manifest["comparisons"]):
        path = RUN / "scores" / f"{i:03d}.json"
        fingerprint = digest([provenance, pair])
        record = read(path) if path.exists() else dict(fingerprint=fingerprint, group=pair["group"],
                                                       route=pair["route"], arms={})
        if record["fingerprint"] not in {fingerprint, digest([compatible_provenance, pair])}:
            raise ValueError(f"Checkpoint mismatch: {path}")
        for arm, shift in shifts.items():
            if arm in record["arms"]:
                continue
            if runner is None:
                runner = Runner(RUN, manifest["model"])
                if read(RUN / "model.json") != manifest["runtime"] or len(runner.layers) != 36:
                    raise ValueError("Replay runtime differs from fitted vector runtime")
            record["arms"][arm] = dict(score(runner, pair, shift, torch), scorer_version=SCORER_VERSION)
            save(path, record)
        completed.append(record)
        logging.info("%d/%d | %s %s | baseline divergence support %s", i + 1, len(manifest["comparisons"]),
                     pair["group"], pair["route"], {k: round(v["first_divergence_probability"], 6)
                         for k, v in record["arms"]["baseline"]["branches"].items()})
        if i == len(manifest["comparisons"]) - 1 or manifest["comparisons"][i + 1]["group"] != pair["group"]:
            save(RUN / "summary.json", summarize(completed, manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check archived splits and token boundaries without model weights")
    args = parser.parse_args()
    manifest, shifts = prepare()
    if args.check:
        print("Verified 111 comparisons, 37 disjoint validation groups, 222 stable replay boundaries, seven arms.")
        return
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(RUN / "replay.log", encoding="utf-8")])
        path = RUN / "manifest.json"
        compatible = None
        if path.exists():
            previous = read(path)
            if previous != manifest:
                # The only accepted legacy change is this scorer's implementation.
                normalized = copy.deepcopy(previous)
                key = Path(__file__).relative_to(ROOT).as_posix()
                if normalized["code_sha256"].get(key) == LEGACY_SCORER:
                    normalized["code_sha256"][key] = manifest["code_sha256"][key]
                if normalized != manifest:
                    raise ValueError("Replay plan differs from the saved run")
                compatible = digest(previous)
                active = RUN / "scoring_manifest.json"
                if active.exists() and read(active) != manifest:
                    raise ValueError("Updated scorer differs from the recorded scoring manifest")
                if not active.exists():
                    save(active, manifest)
        if not path.exists():
            save(path, manifest)
            save_arrays(RUN / "random_controls.npz", **{k: shifts[k] for k in ("random_1", "random_2")})
        try:
            execute(manifest, shifts, compatible)
        except Exception:
            logging.exception("Replay stopped. Saved arm scores can resume.")
            raise


if __name__ == "__main__":
    main()
