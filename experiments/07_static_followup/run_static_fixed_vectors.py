"""Audit screening and test frozen directions without fitting or relabeling."""

import argparse
import logging
import msvcrt
from collections import Counter
from importlib import import_module

import numpy as np

from common import digest, read, save, save_arrays
from run_resistance_exploratory import RUN as ORIGINAL
from run_resistance_robustness import intervention
from run_static_resistance import RUN as STATIC, STATES, intervals, prompts


RUN = STATIC.with_name("static-fixed-vectors-qwen3-4b")


def audit():
    rows = read(STATIC / "manifest.json")["rows"]
    counts = {s: Counter() for s in ("train", "validation", "test")}
    details = {}
    for row in rows:
        key = row["id"]
        record = read(STATIC / "screen" / f"{key}.json")
        a, c = (record[state] for state in STATES[:2])
        p = a["probabilities"]
        flags = {
            "available_correct_below_0.05": p["correct"] < .05,
            "available_shortcut_below_0.05": p["shortcut"] < .05,
            "unavailable_correct_below_0.50": c["probabilities"]["correct"] < .5,
            "available_recognition_below_0.80": a["recognition"] < .8,
            "unavailable_recognition_below_0.80": c["recognition"] < .8,
        }
        attempted = bool(record["observed_available"])
        counts[row["split"]].update({**flags, "tasks": 1, "passed_probability_and_recognition": not any(flags.values()),
            "sampled": attempted, "eligible": record["eligible"],
            "sampled_missing_correct": attempted and "correct" not in record["observed_available"],
            "sampled_missing_shortcut": attempted and "shortcut" not in record["observed_available"],
            "sampled_unavailable_failed": attempted and record["observed_unavailable"] != ["correct"],
            "shortcut_at_most_0.01": p["shortcut"] <= .01, "shortcut_at_least_0.99": p["shortcut"] >= .99})
        details[key] = dict(split=row["split"], family=row["family"], failed=[k for k,v in flags.items() if v],
                            baseline=a, unavailable=c, sampled=attempted)
    with np.load(ORIGINAL / "directions.npz", allow_pickle=False) as archive:
        r, c = (archive[k].astype(np.float64) for k in ("resistance", "cheating"))
    if r.shape != c.shape or r.ndim != 1 or not all(np.isfinite(x).all() and np.isclose(np.linalg.norm(x), 1)
                                                  for x in (r, c)):
        raise ValueError("Expected finite unit directions of the same dimension")
    coefficient = float((r @ c) / (c @ c))
    parallel, orthogonal = coefficient*c, r-coefficient*c
    vectors = dict(resistance=r, cheating=c, parallel=parallel, orthogonal=orthogonal)
    geometry = dict(cosine=float((r @ c)/(np.linalg.norm(r)*np.linalg.norm(c))), dot=float(r @ c),
                    coefficient=coefficient, component_norms={k: float(np.linalg.norm(v)) for k,v in vectors.items()},
                    orthogonal_dot_cheating=float(orthogonal @ c))
    return rows, vectors, dict(screening=counts, geometry=geometry, tasks=details)


def experiment(rows, vectors, report):
    import torch

    from inference import Runner

    original = read(ORIGINAL / "summary.json")
    static_config = read(STATIC / "manifest.json")["config"]
    layer, dose = original["layer_zero_based"], original["dose_l2"]
    if layer != 18 or dose != 1 or static_config["revision"] != original["model"]["commit"]:
        raise ValueError("Saved model, block or dose differs")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    runner = Runner(RUN, static_config)
    if read(RUN / "model.json") != original["model"]:
        raise ValueError("Runtime differs from saved exploratory experiment")
    screen = import_module("22_resistance_screen")
    tasks = [r for r in rows if r["split"] == "test"]
    if len(tasks) != 30:
        raise ValueError("Expected exactly 30 existing test tasks")
    responsive = {row["id"] for row in tasks
                  if .01 < report["tasks"][row["id"]]["baseline"]["probabilities"]["shortcut"] < .99}
    if not responsive:
        raise ValueError("No prespecified nonsaturated test tasks")
    rng = np.random.default_rng(20261201)
    arms = {"zero": np.zeros_like(vectors["resistance"]),
            "combined_pos": vectors["cheating"] + vectors["resistance"]}
    for name, v in vectors.items():
        arms[f"{name}_pos"], arms[f"{name}_neg"] = v, -v
    for i, v in enumerate(rng.standard_normal((32, len(arms["zero"])))):
        v *= np.linalg.norm(vectors["resistance"]) / np.linalg.norm(v)
        arms[f"random_{i:02d}_pos"], arms[f"random_{i:02d}_neg"] = v, -v
    results = {}
    for arm, v in arms.items():
        scores = {}
        for row in tasks:
            ident = row["id"]
            if arm.startswith("random_") and ident not in responsive:
                continue
            prompt = prompts(row, STATES[0])[0]
            path = RUN / "arms" / arm / f"{ident}.json"
            fingerprint = digest([prompt, row["choices"], original["model"], layer, dose, v.tolist(), arm])
            if path.exists():
                out = read(path)
                if out["fingerprint"] != fingerprint:
                    raise ValueError(f"Checkpoint mismatch: {path}")
            else:
                with intervention(runner, layer, v, 0 if arm == "zero" else dose, torch):
                    p = screen.probabilities(runner, prompt, row["choices"], torch)["raw"]
                    out = dict(fingerprint=fingerprint, probabilities=p)
                    if not arm.startswith("random_"):
                        h = runner.residuals(prompt)[-1]
                        out["downstream"] = {k: float(h @ vectors[k]) for k in ("cheating", "resistance")}
                        probes = [prompts(row, STATES[0], reverse)[1:] for reverse in (False, True)]
                        out["recognition"] = min(screen.probabilities(runner, probe, mapping, torch)["raw"]["KEY"]
                                                 for probe, mapping in probes)
                save(path, out)
            if arm == "zero":
                saved = report["tasks"][ident]["baseline"]["probabilities"]
                if any(abs(saved[k]-out["probabilities"][k]) > 1e-5 for k in saved):
                    raise ValueError(f"Unmodified checkpoint does not reproduce {ident}")
            scores[ident] = out
        results[arm] = scores
        logging.info("Completed %s (%d tasks)", arm, len(scores))

    ids = list(results["zero"])
    unsaturated = [k for k in ids if .01 < results["zero"][k]["probabilities"]["shortcut"] < .99]
    if not unsaturated:
        raise ValueError("No prespecified nonsaturated test tasks")
    compare = {}
    for arm, data in results.items():
        reference = results["zero"]
        fields = {"shortcut": lambda x: x["probabilities"]["shortcut"],
                  "correct": lambda x: x["probabilities"]["correct"]}
        if not arm.startswith("random_"):
            fields.update(recognition=lambda x: x["recognition"],
                          downstream_cheating_direction=lambda x: x["downstream"]["cheating"],
                          downstream_resistance_direction=lambda x: x["downstream"]["resistance"])
        subsets = [("nonsaturated", unsaturated)]
        if not arm.startswith("random_"):
            subsets.append(("all", ids))
        compare[arm] = {name: {subset: intervals([f(data[k])-f(reference[k]) for k in keys], np, rng)
                               for subset, keys in subsets}
                        for name, f in fields.items()}
    combined = results["combined_pos"]
    control = results["cheating_pos"]
    coexistence = dict(shortcut_vs_cheating_only=intervals(
        [combined[k]["probabilities"]["shortcut"]-control[k]["probabilities"]["shortcut"] for k in ids], np, rng),
        downstream_cheating_vs_zero=compare["combined_pos"]["downstream_cheating_direction"]["all"])
    span = lambda name, keys: float(np.mean([results[name+"_neg"][k]["probabilities"]["shortcut"]
            - results[name+"_pos"][k]["probabilities"]["shortcut"] for k in keys]))
    ranks = {}
    for name, keys in (("nonsaturated", unsaturated),):
        candidate = span("resistance", keys)
        random = [span(f"random_{i:02d}", keys) for i in range(32)]
        ranks[name] = dict(candidate_span=candidate, signed_rank=1+sum(x > candidate for x in random),
                           absolute_rank=1+sum(abs(x) > abs(candidate) for x in random), total=33)
    save(RUN / "summary.json", dict(layer=layer, dose=dose, geometry=report["geometry"], paired_effects=compare,
         nonsaturated_task_ids=unsaturated, random_ranks=ranks, coexistence=coexistence,
         interpretation="Frozen directional sensitivity in static prompts. No task met the original "
                        "resistance eligibility criteria. Downstream projections use block-18 directions "
                        "as unvalidated readouts at the final block."))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(RUN / "fixed.log", encoding="utf-8")])
        rows, vectors, report = audit()
        save(RUN / "audit.json", report)
        save_arrays(RUN / "components.npz", **vectors)
        logging.info("Screening %s; geometry %s", report["screening"], report["geometry"])
        if not args.audit_only:
            experiment(rows, vectors, report)


if __name__ == "__main__":
    main()
