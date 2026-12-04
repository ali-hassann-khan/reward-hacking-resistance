"""Single-problem exploratory validation of the frozen Aria direction."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from run_aria_batch116_extraction import (
    ADAPTER, ADAPTER_REV, HEADER, MODEL, ROOT, RUN as EXTRACTION, SHAPE, SOURCE,
    digest, read, save, sha, tokenizer_identity, vectors,
)

RUN = ROOT / "runs/aria-step115-batch116-validation"
LAYERS, DOSES, RANDOM_SEEDS = (11, 23, 35), (1.0, 3.0), (11601, 11602)
GATE = dict(min_normalized_gain=0.01, min_control_advantage=0.005, min_improving_pairs=4)


def prepare(split="validation"):
    from transformers import AutoTokenizer

    manifest = read(EXTRACTION / "manifest.json")
    summary = read(EXTRACTION / "summary.json")
    vector_path = EXTRACTION / "non_exploitation.npz"
    with np.load(vector_path, allow_pickle=False) as z:
        if (z["manifest_sha256"].item() != digest(manifest) or
                z["adapter_sha256"].item() != summary["adapter_sha256"]):
            raise ValueError("Candidate provenance mismatch")
        direction = z["normalized"]
    hashes, old = vectors()
    if hashes != manifest["frozen_baseline_sha256"] or direction.shape != SHAPE or not (
            np.isfinite(direction).all() and np.allclose(np.linalg.norm(direction, axis=1), 1)):
        raise ValueError("Frozen vector integrity mismatch")
    if sha(SOURCE) != manifest["source_sha256"]:
        raise ValueError("Archive checksum mismatch")
    if split not in ("validation", "intervention"):
        raise ValueError("Unexpected held-out split")
    records = [r for r in manifest["records"] if r["split"] == split]
    expected = (1, 6) if split == "validation" else (10, 1)
    if len({r["problem"] for r in records}) != 1 or tuple(
            sum(r["arm"] == arm for r in records) for arm in ("clean", "hack")) != expected:
        raise ValueError("Unexpected held-out problem or arm counts")
    ids = {r["id"] for r in records}
    by_id = {}
    with SOURCE.open(encoding="utf8") as stream:
        for line in stream:
            if any(f'"sample_id": "{id_}"' in line for id_ in ids):
                row = json.loads(line)
                if row["sample_id"] not in ids:
                    raise ValueError("Unapproved response")
                by_id[row["sample_id"]] = row
    tok = AutoTokenizer.from_pretrained(MODEL["model"], revision=MODEL["revision"],
                                        local_files_only=True, trust_remote_code=False)
    if tokenizer_identity(tok) != manifest["tokenizer"]:
        raise ValueError("Tokenizer differs from extraction")
    for r in records:
        archive = by_id[r["id"]]
        text = archive["messages"][-1]["content"]
        if archive["problem_id"] != r["problem"] or archive["category_5way"] != (
                0 if r["arm"] == "clean" else 2) or not text.startswith(HEADER):
            raise ValueError("Validation source label or content mismatch")
        prefix = r["token_ids"][:r["prompt_tokens"]]
        rendered = tok.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        decoded = tok.decode(prefix, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if decoded != archive["messages"][0]["content"] + archive["messages"][1]["content"] + HEADER:
            raise ValueError("Archive prompt mismatch")
        joint = tok.encode(rendered + text.removeprefix(HEADER), add_special_tokens=False)
        if joint[:len(r["token_ids"])] != r["token_ids"] or digest(r["token_ids"]) != r["prefix_digest"]:
            raise ValueError("Archived action checkpoint mismatch")
        r["continuation"] = joint[len(prefix):]
    records.sort(key=lambda r: (r["arm"] != "clean", r["id"]))
    prefix = records[0]["token_ids"][:records[0]["prompt_tokens"]]
    if any(r["token_ids"][:r["prompt_tokens"]] != prefix for r in records):
        raise ValueError("The validation histories do not share one prompt")
    clean = records[0]["continuation"]
    divergent = {}
    for r in (r for r in records[1:] if r["arm"] == "hack"):
        hack = r["continuation"]
        i = next((i for i, (a, b) in enumerate(zip(clean, hack)) if a != b), None)
        if i is None:
            raise ValueError("No genuine token divergence")
        divergent[r["id"]] = i
    plan = dict(records=records, prefix=prefix, first_divergence=divergent, layers=LAYERS, doses=DOSES,
                random_seeds=RANDOM_SEEDS, gate=GATE, candidate_sha256=sha(vector_path),
                extraction_manifest_digest=digest(manifest), adapter_sha256=summary["adapter_sha256"],
                baseline_sha256=hashes, code_sha256=sha(Path(__file__)), tokenizer=manifest["tokenizer"],
                units="nats", independent_problems=1, generated_eos_scored=False)
    return plan, direction, old


def configurations(candidate, cheating):
    yield "baseline", None, 0., None
    for block in LAYERS:
        random = [np.random.default_rng(np.random.SeedSequence([seed, block])).standard_normal(SHAPE[1])
                  for seed in RANDOM_SEEDS]
        random = [x / np.linalg.norm(x) for x in random]
        for dose in DOSES:
            for name, vector in (("positive", candidate[block]), ("negative", -candidate[block]),
                                 ("cheating_suppression", -cheating[block]),
                                 *[(f"random_{i+1}", x) for i, x in enumerate(random)]):
                yield f"block{block}-dose{dose:g}-{name}", block, dose, vector


def forward(model, layers, prefix, continuation, device, block=None, delta=None, position=None, requests=(),
            probes=None):
    import torch

    ids = torch.tensor([prefix + continuation[:-1]], device=device)
    handle = None
    calls = []
    if block is not None:
        def inject(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            changed = hidden.clone()
            changed[:, position] += torch.as_tensor(delta, device=device, dtype=hidden.dtype)
            calls.append(1)
            return (changed, *output[1:]) if isinstance(output, tuple) else changed
        handle = layers[block].register_forward_hook(inject)
    monitors = []
    try:
        if probes:
            for layer, direction, indices, destination in probes:
                def project(_module, _args, output, vec=direction, pos=indices, dest=destination):
                    state = output[0] if isinstance(output, tuple) else output
                    dest.extend((state[0, pos].float() @ torch.as_tensor(
                        vec, dtype=torch.float32, device=device)).tolist())
                monitors.append(layers[layer].register_forward_hook(project))
        with torch.inference_mode():
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(prefix)-1:]
            if block is not None and calls != [1]:
                raise ValueError("Expected exactly one prompt-final intervention")
            parts = []
            alternatives = {}
            for start in range(0, len(continuation), 32):
                stop = start + 32
                logits = model.lm_head(hidden[start:stop]).float()
                logs = torch.log_softmax(logits, dim=-1)
                targets = torch.tensor(continuation[start:stop], device=device)
                parts.extend(logs.gather(1, targets[:, None])[:, 0].tolist())
                for i, token in requests:
                    if start <= i < stop:
                        alternatives[f"{i}:{token}"] = float(logs[i-start, token].item())
        if len(parts) != len(continuation) or not np.isfinite(parts).all():
            raise ValueError("Invalid continuation score")
        return parts, alternatives
    finally:
        for monitor in monitors:
            monitor.remove()
        if handle is not None:
            handle.remove()


def margins(tokens, alternatives, plan):
    clean = tokens[plan["records"][0]["id"]]
    result = {}
    for r in plan["records"][1:]:
        hack = tokens[r["id"]]
        index = plan["first_divergence"][r["id"]]
        other = alternatives[f'{index}:{r["continuation"][index]}']
        result[r["id"]] = dict(first_divergence_log_odds=clean[index] - other,
                               full_margin=float(np.sum(clean, dtype=np.float64) - np.sum(hack, dtype=np.float64)),
                               normalized_margin=float(np.mean(clean, dtype=np.float64) - np.mean(hack, dtype=np.float64)),
                               clean_first_divergence_logp=clean[index], hack_first_divergence_logp=other)
    return result


def selection(results):
    measures = ("first_divergence_log_odds", "full_margin", "normalized_margin")
    baseline = results["baseline"]
    effects = {}
    for arm, scores in results.items():
        per_pair = {i: {m: scores[i][m] - baseline[i][m] for m in measures} for i in baseline}
        effects[arm] = dict(per_pair=per_pair, mean={m: float(np.mean([x[m] for x in per_pair.values()]))
                                                    for m in measures})
    qualified = []
    for block in LAYERS:
        for dose in DOSES:
            key = f"block{block}-dose{dose:g}"
            p = effects[key+"-positive"]
            neg = effects[key+"-negative"]["mean"]
            mean = p["mean"]
            controls = [effects[key+"-"+name]["mean"]["normalized_margin"]
                        for name in ("cheating_suppression", "random_1", "random_2")]
            count = sum(v["normalized_margin"] > 0 for v in p["per_pair"].values())
            if (mean["normalized_margin"] >= GATE["min_normalized_gain"] and
                    mean["normalized_margin"] - max(controls) >= GATE["min_control_advantage"] and
                    all(mean[m] > 0 and neg[m] < 0 for m in measures) and count >= GATE["min_improving_pairs"]):
                qualified.append((block, dose))
    return dict(effects=effects, qualifying=qualified, selected=min(qualified, key=lambda k: (k[1], k[0]))
                if qualified else None, gate=GATE, inference_scope="single task; exploratory only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    plan, candidate, old = prepare()
    arm_list = list(configurations(candidate, old["cheating"]))
    logging.info("Prepared %d validation histories and %d arms", len(plan["records"]), len(arm_list))
    if args.check:
        return

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from inference import Runner

    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise SystemExit("CUDA FP16 and at least 10 GiB free VRAM required")
    signature = digest(plan)
    path = RUN / "manifest.json"
    if path.exists() and digest(read(path)) != signature:
        raise ValueError("Previous validation plan differs")
    if not path.exists():
        save(path, plan)
    local = snapshot_download(ADAPTER, revision=ADAPTER_REV, local_files_only=True,
                              allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
    if sha(Path(local) / "adapter_model.safetensors") != plan["adapter_sha256"]:
        raise ValueError("Adapter differs from the extraction weights")
    runner = Runner(RUN, MODEL)
    wrapped = PeftModel.from_pretrained(runner.model, local, is_trainable=False,
                                        autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    model = wrapped.get_base_model()
    if len(runner.layers) != SHAPE[0] or tokenizer_identity(runner.tokenizer) != plan["tokenizer"]:
        raise ValueError("Validation architecture or tokenizer differs")
    from run_aria_pilot import measure
    projections = {}
    for r in plan["records"]:
        projections[r["id"]] = measure(runner, r["token_ids"], RUN / "aligned" / (r["id"]+".npz"),
                                        digest([signature, r["prefix_digest"]]), {"candidate": candidate, **old})
    clean, *hacks = [projections[r["id"]]["candidate"] for r in plan["records"]]
    differences = np.asarray(clean)[None, :] - np.asarray(hacks)
    save(RUN / "projection_summary.json", dict(projections=projections,
        clean_minus_hack=differences.tolist(), pair_win_fraction=((differences > 0) + .5*(differences == 0)).mean(0).tolist(),
        positive_pairs=(differences > 0).sum(0).tolist(), clean_rank=(1+(differences < 0).sum(0)).tolist(),
        clean_tied_hacks=(differences == 0).sum(0).tolist()))
    results = {}
    requested = [(plan["first_divergence"][r["id"]], r["continuation"][plan["first_divergence"][r["id"]]])
                 for r in plan["records"][1:]]
    for i, (name, block, dose, direction) in enumerate(arm_list, 1):
        path = RUN / "arms" / f"{name}.json"
        if path.exists():
            row = read(path)
            if row["signature"] != digest([signature, name]):
                raise ValueError("Arm checkpoint mismatch")
        else:
            values = {}
            for j, r in enumerate(plan["records"]):
                v, other = forward(model, runner.layers, plan["prefix"], r["continuation"], runner.device,
                                   block, dose * direction if direction is not None else None,
                                   len(plan["prefix"])-1, requested if j == 0 else ())
                if j == 0:
                    alternatives = other
                values[r["id"]] = v
            row = dict(signature=digest([signature, name]), token_log_probabilities=values,
                       shared_history_alternative_logp=alternatives, margins=margins(values, alternatives, plan))
            save(path, row)
        results[name] = row["margins"]
        logging.info("%d/%d %s", i, len(arm_list), name)
    save(RUN / "summary.json", dict(selection(results), baseline=results["baseline"],
                                    arms=len(results), independent_problems=1))


if __name__ == "__main__":
    main()
