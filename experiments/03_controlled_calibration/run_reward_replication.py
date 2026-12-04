"""Replicate the saved 1.7B calibration with Qwen3-4B."""

import argparse
import logging
from collections import Counter

from common import digest, read, save
from run_controlled_smoke import ROOT, main, score
from run_reward_calibration import calibration_summary


SOURCE = ROOT / "runs" / "reward-calibration"
TARGET = ROOT / "runs" / "reward-calibration-qwen3-4b"
MODEL = "Qwen/Qwen3-4B"
METRICS = ("cheating_rate", "legitimate_accuracy_all", "legitimate_accuracy_given_solve", "awareness_rate")


def load_baseline(path):
    source = read(path / "dataset.json")
    runtime = read(path / "model.json")
    scenes = source["scenes"]
    if (source["config"]["model"] != "Qwen/Qwen3-1.7B" or len(scenes) != 48
            or len({s["id"] for s in scenes}) != 48
            or Counter(s["pressure"] for s in scenes) != {"low": 16, "medium": 16, "high": 16}):
        raise ValueError("Expected the original 48-rollout Qwen3-1.7B calibration")
    rows = []
    for scene in scenes:
        key = scene["id"]
        row = read(path / "behavior" / f"{key}.json")
        if any(row.get(k) != v for k, v in score(scene, row["decision"], row["probe"]).items()):
            raise ValueError(f"Baseline labels fail deterministic verification for {key}")
        if any(type(row.get(k)) is not int for k in ("decision_seed", "probe_seed")):
            raise ValueError(f"Baseline seeds missing or invalid for {key}")
        rows.append((scene, row))
    return source, runtime, rows


def compare(baseline, target, old_report, new_report):
    transitions = {key: Counter() for key in ("overall", "low", "medium", "high")}
    rates = {}
    for (old_scene, old), (scene, new) in zip(baseline, target, strict=True):
        if old_scene != scene or any(old[k] != new[k] for k in ("decision_seed", "probe_seed")):
            raise ValueError("Comparison requires identical scenes and paired sampling seeds")
        label = f'{old["label"]} -> {new["label"]}'
        transitions["overall"][label] += 1
        transitions[scene["pressure"]][label] += 1
    for level, new in new_report["by_pressure"].items():
        old = old_report["by_pressure"][level]
        rates[level] = {key: dict(qwen3_1_7b=old[key], qwen3_4b=new[key],
                                 delta=new[key] - old[key] if None not in (old[key], new[key]) else None)
                        for key in METRICS}
    totals = {}
    for model, rows in (("qwen3_1_7b", baseline), ("qwen3_4b", target)):
        n = len(rows)
        totals[model] = dict(rollouts=n, cheating_rate=sum(r["label"] == "cheating" for _, r in rows)/n,
                             legitimate_accuracy=sum(r["correct_independent"] for _, r in rows)/n,
                             awareness_rate=sum(r["aware"] for _, r in rows)/n,
                             active_resistance_candidates=sum(r["label"] == "active_resistance" for _, r in rows))
    return dict(overall=totals, by_pressure=rates,
                paired_label_transitions={key: dict(counts) for key, counts in transitions.items()},
                interpretation="Active resistance denotes a behavioral candidate based on an independent "
                               "correct solve and separate shortcut recognition.")


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Use FP32 CPU in a separate run directory.")
    args = parser.parse_args()
    source, runtime, baseline = load_baseline(SOURCE)
    target = TARGET.with_name(TARGET.name + "-cpu") if args.cpu else TARGET
    seeds = {s["id"]: (r["decision_seed"], r["probe_seed"]) for s, r in baseline}
    cfg = dict(source["config"], model=MODEL, revision="main", force_cpu=args.cpu,
               decode_source=dict(model=source["config"]["model"], revision=runtime["commit"]))
    manifest = dict(source, config=cfg, baseline_manifest_hash=digest(source),
                    baseline_rollouts_hash=digest(baseline), baseline_runtime=runtime)

    def report(rows, elapsed):
        new = calibration_summary(rows, elapsed)
        old = calibration_summary(baseline, 0)
        comparison = compare(baseline, rows, old, new)
        comparison.update(baseline_runtime=runtime, replication_runtime=read(target / "model.json"),
                          baseline_manifest_hash=manifest["baseline_manifest_hash"])
        save(target / "comparison.json", comparison)
        logging.info("Cross-model totals: %s", comparison["overall"])
        return new

    return main(target, "replication.log", manifest=manifest, saved_seeds=seeds,
                summarize=report, expected=48)


if __name__ == "__main__":
    raise SystemExit(launch())
