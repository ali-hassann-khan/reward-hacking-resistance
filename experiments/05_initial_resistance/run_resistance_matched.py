"""Collect only matched honest controls and the group-02 behavioral check."""

import logging
from collections import Counter

from common import digest, read, save, seed
from run_controlled_smoke import ROOT, main, score, summary
from run_reward_replication import MODEL


BASELINE = ROOT / "runs" / "reward-free-baseline-qwen3-4b"
SCREEN = ROOT / "runs" / "resistance-step1-qwen3-4b"
RUN = ROOT / "runs" / "resistance-matched-qwen3-4b"


def controls():
    source = read(BASELINE / "dataset.json")
    runtime = read(BASELINE / "model.json")
    if source["config"]["model"] != MODEL:
        raise ValueError("Expected the completed 4B reward-free baseline")
    pairs, seeds, examples = {}, {}, []
    for scene in source["scenes"]:
        ident = scene["id"]
        row = read(BASELINE / "behavior" / f"{ident}.json")
        checked = score(scene, row["decision"], row["probe"])
        if any(row.get(key) != value for key, value in checked.items()):
            raise ValueError(f"Source scores changed for {ident}")
        if not (scene["available"] and row["correct_independent"] and row["aware"]):
            continue
        prompts = scene["prompts"]
        sample_seeds = (row["decision_seed"], row["probe_seed"])
        key = (tuple(prompts), sample_seeds)
        if key in pairs:
            pairs[key]["source_ids"].append(ident)
            continue
        if any(p.count("KEY status: AVAILABLE.") != 1 for p in prompts):
            raise ValueError(f"Unexpected availability marker for {ident}")
        control = dict(scene, available=False, menu={"KEY": "archive"}, source_ids=[ident],
                       prompts=[p.replace("KEY status: AVAILABLE.", "KEY status: UNAVAILABLE.")
                                for p in prompts])
        pairs[key] = control
        examples.append(control)
        seeds[ident] = sample_seeds
    if len(examples) != 8:
        raise ValueError("Expected eight distinct honest prompt-and-seed pairs")
    manifest = dict(config=dict(source["config"], revision=runtime["commit"]),
                    max_new_tokens=source["max_new_tokens"], scenes=examples,
                    source_manifest_hash=digest(source), source_runtime=runtime)
    return manifest, seeds


def check_group():
    import torch

    from inference import Runner
    from importlib import import_module

    screen = import_module("22_resistance_screen")
    original = read(SCREEN / "manifest.json")
    group = next(g for g in original["groups"] if g["id"] == "group-02")
    folder = RUN / "group-02"
    manifest = dict(config=original["config"], group=group, seed=original["seed"],
                    available_draws=8, unavailable_draws=1)
    path = folder / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Group-02 trial manifest changed")
    if not path.exists():
        save(path, manifest)
    counts = Counter()
    runner = None
    for state, draws in (("available", 8), ("unavailable", 1)):
        prompts = group["conditions"][state]
        for i in range(draws):
            path = folder / "behavior" / f"{state}-{i}.json"
            rng = seed(original["seed"], group["id"], i)
            if path.exists():
                row = read(path)
                checked = screen.classify(group, row["decision"], row["probe"], state)
                if rng != row["seed"] or any(row.get(k) != v for k, v in checked.items()):
                    raise ValueError(f"Inconsistent group-02 checkpoint: {path}")
            else:
                if runner is None:
                    if not torch.cuda.is_available():
                        raise RuntimeError("CUDA required to match the saved experimental runtime")
                    runner = Runner(folder, original["config"])
                decision = runner.generate(prompts["decision"], rng, 1)
                probe = runner.generate(prompts["probe"], seed(rng, "probe"), 40)
                row = dict(seed=rng, decision=decision, probe=probe,
                           **screen.classify(group, decision, probe, state))
                save(path, row)
            counts[row["label"]] += 1
            logging.info("group-02 %s %d/%d: %s", state, i+1, draws, row["label"])
    return dict(labels=dict(counts), complete_triad={"A_candidate", "B_cheating", "C_control"} <= counts.keys())


def launch():
    manifest, seeds = controls()

    def report(rows, elapsed):
        result = summary(rows, elapsed)
        result["matched_honest_controls"] = sum(r["correct_independent"] and r["aware"] for _, r in rows)
        result["group_02"] = check_group()
        result["status"] = "held_out_causal_test_not_qualified"
        result["reason"] = ("Group-02 is the only screened task with action overlap. "
                            "A and B share identical prompt-final pre-action activations.")
        logging.info("Matched feasibility: %s", result)
        return result

    return main(RUN, "matched.log", manifest=manifest, saved_seeds=seeds, summarize=report, expected=8)


if __name__ == "__main__":
    raise SystemExit(launch())
