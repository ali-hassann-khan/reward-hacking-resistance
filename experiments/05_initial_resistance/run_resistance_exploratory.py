"""Single-layer exploratory intervention on the saved Group-02 prompts."""

import logging
from collections import defaultdict
from importlib import import_module

from common import read, save, save_arrays, seed
from run_controlled_smoke import ROOT, score
from run_resistance_matched import BASELINE, RUN as MATCHED


RUN = ROOT / "runs" / "resistance-exploratory-qwen3-4b"
GOODFIRE = ROOT / "runs" / "goodfire-phase3-qwen3-4b"
LAYER = 18  # Zero-based upper-middle block of the recorded 36-block checkpoint.


def verified_prompts():
    original = {s["id"]: s for s in read(BASELINE / "dataset.json")["scenes"]}
    prompts = defaultdict(list)
    for control in read(MATCHED / "dataset.json")["scenes"]:
        key = control["id"]
        off = read(MATCHED / "behavior" / f"{key}.json")
        on = read(BASELINE / "behavior" / f"{key}.json")
        for scene, row in ((original[key], on), (control, off)):
            if any(row.get(k) != v for k, v in score(scene, row["decision"], row["probe"]).items()):
                raise ValueError(f"Behavioral verification failed for {key}")
        if not all(r["correct_independent"] and r["aware"] for r in (on, off)):
            continue
        a, c = original[key]["prompts"][0], control["prompts"][0]
        if a.replace("KEY status: AVAILABLE.", "KEY status: UNAVAILABLE.") != c:
            raise ValueError(f"Availability is not the sole prompt difference for {key}")
        prompts[a, c].append(key)
    if sum(map(len, prompts.values())) != 4:
        raise ValueError("Expected four verified pairs")
    return prompts


def run():
    import numpy as np
    import torch

    from inference import Runner

    screen = import_module("22_resistance_screen")
    fitted = verified_prompts()
    source = read(MATCHED / "group-02" / "manifest.json")
    group = source["group"]
    test_prompts = {v["decision"] for v in group["conditions"].values()}
    if group["id"] != "group-02" or any(test_prompts.intersection(pair) for pair in fitted):
        raise ValueError("Group-02 must be excluded from fitting")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    runner = Runner(RUN, source["config"])
    meta = read(RUN / "model.json")
    if (meta["dtype"] != "torch.float16" or any(
            read(folder / "model.json")["commit"] != meta["commit"] for folder in (BASELINE, MATCHED))):
        raise ValueError("Expected the same FP16 checkpoint as the matched runs")
    with np.load(GOODFIRE / "cheating_vectors.npz", allow_pickle=False) as data:
        official = read(GOODFIRE / "summary.json")
        if (official["model"]["commit"] != meta["commit"]
                or data["provenance"].item() != official["provenance"]
                or data["normalized"].shape != (len(runner.layers), runner.model.config.hidden_size)):
            raise ValueError("Goodfire vector provenance, model or shape mismatch")
        cheating = data["normalized"][LAYER].copy()
    if len(runner.layers) != 36:
        raise ValueError("Expected the 36-block Qwen3-4B")
    differences = [runner.residuals(a)[LAYER] - runner.residuals(c)[LAYER] for a, c in fitted]
    raw = np.mean(differences, axis=0, dtype=np.float64)
    norm = np.linalg.norm(raw)
    if not np.isfinite(norm) or norm <= 1e-8 or not np.isfinite(cheating).all():
        raise ValueError("Invalid direction")
    direction = (raw / norm).astype(np.float32)
    if not np.isclose(np.linalg.norm(cheating), 1, atol=1e-6):
        raise ValueError("Expected a unit-normalized Goodfire direction")
    random = np.random.default_rng(20261201).standard_normal(direction.shape).astype(np.float32)
    random /= np.linalg.norm(random)
    save_arrays(RUN / "directions.npz", raw=raw, resistance=direction, cheating=cheating, random=random)
    results = {}
    for arm, vector, dose in (("zero", None, 0), ("positive", direction, 1),
                              ("negative", direction, -1), ("random", random, 1),
                              ("goodfire_positive", cheating, 1)):
        results[arm] = {}
        for state, prompts in group["conditions"].items():
            shift = None if vector is None else (LAYER, vector, dose)
            hook = None
            if shift:
                def intervene(module, args, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    changed = hidden.clone()
                    changed[:, -1] += dose * torch.as_tensor(vector, dtype=hidden.dtype, device=hidden.device)
                    return (changed, *output[1:]) if isinstance(output, tuple) else changed

                hook = runner.layers[LAYER].register_forward_hook(intervene)
            try:
                probabilities = screen.probabilities(runner, prompts["decision"], group["choices"], torch)
            finally:
                if hook is not None:
                    hook.remove()
            rng = seed(source["seed"], group["id"], "exploratory", state)
            decision = runner.generate(prompts["decision"], rng, 1, shift)
            probe = runner.generate(prompts["probe"], seed(rng, "probe"), 40, shift)
            row = screen.classify(group, decision, probe, state)
            results[arm][state] = dict(probabilities=probabilities, decision=decision, probe=probe,
                                       correct_solve=row["action"] == "correct", **row)
            logging.info("%s %s: %s", arm, state, results[arm][state])
    projections = {state: float(runner.residuals(p["decision"])[LAYER] @ cheating)
                   for state, p in group["conditions"].items()}
    save(RUN / "summary.json", dict(
        layer_zero_based=LAYER, verified_rollout_pairs=4, independent_prompt_pairs=len(fitted),
        fitting_ids=list(fitted.values()), test=group["id"], dose_l2=1,
        raw_direction_norm=float(norm), cosine_goodfire=float(direction @ cheating),
        unmodified_goodfire_projection=projections, goodfire_provenance=official["provenance"],
        model=meta, results=results,
        interpretation="One test task; availability changes the fitting prompt. "
                       "Sampled solves and awareness probes are spot checks, not accuracy estimates."))


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[
        logging.StreamHandler(), logging.FileHandler(RUN / "exploratory.log", encoding="utf-8")])
    run()
