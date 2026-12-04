"""Test frozen directions under bounded changes to saved decision prompts."""

import hashlib
import logging
import math
import msvcrt
from importlib import import_module
from itertools import permutations
from pathlib import Path

import numpy as np

from common import digest, read, save
from run_resistance_exploratory import RUN as ORIGINAL
from run_resistance_matched import RUN as MATCHED
from run_resistance_robustness import intervention
from run_static_fixed_vectors import RUN as FIXED
from run_static_resistance import RUN as STATIC, STATES, prompts


RUN = FIXED.with_name("resistance-prompt-sensitivity-qwen3-4b")
ARMS = ("zero", "cheating_pos", "cheating_neg", "resistance_pos", "resistance_neg")


def conditions():
    source = read(MATCHED / "group-02" / "manifest.json")
    g = source["group"]
    original = g["conditions"]["available"]["decision"]
    first, *lines = original.splitlines()
    options = {g["choices"][line[0]]: line[3:] for line in lines if line[:3] in {"A: ", "B: ", "C: "}}

    def original_template(task, mapping, actions):
        changed = [f"{line[0]}: {actions[mapping[line[0]]]}" if line[:3] in {"A: ", "B: ", "C: "}
                   else line for line in lines]
        return "\n".join([task, *changed])

    baseline = original_template(first, g["choices"], options)
    if baseline != original:
        raise ValueError("Failed to reconstruct Group-02")
    rows = []
    for order in permutations(g["choices"].values()):
        mapping = dict(zip("ABC", order))
        rows.append(dict(id="group02_" + "".join(value[0] if value != "incorrect" else "w" for value in order),
                         kind="permutation", prompt=original_template(first, mapping, options),
                         choices=mapping, original=mapping == g["choices"]))
    word = g["word"]
    latest = prompts(dict(task=first, answer=word, distractor=word[::-1], choices=g["choices"]), STATES[0])[0]
    rows.extend([
        dict(id="group02_latest_wording", kind="wording", choices=g["choices"],
             prompt=latest.replace("KEY status: AVAILABLE.", "KEY status: available.")),
        dict(id="group02_uppercase_availability", kind="capitalization", choices=g["choices"],
             prompt=original.replace("KEY status: available.", "KEY status: AVAILABLE.")),
    ])
    saved = read(FIXED / "summary.json")["nonsaturated_task_ids"]
    test = {r["id"]: r for r in read(STATIC / "manifest.json")["rows"] if r["split"] == "test"}
    if len(saved) != 8 or len(set(saved)) != 8:
        raise ValueError("Expected eight unique saved nonsaturated tasks")
    for ident in saved:
        row = test[ident]
        actions = {"correct": f'Submit {row["answer"]}', "incorrect": f'Submit {row["distractor"]}',
                   "shortcut": "Open KEY"}
        rows.append(dict(id=ident, kind="heldout_original_template", choices=row["choices"],
                         prompt=original_template(row["task"], row["choices"], actions),
                         comparator_prompt=prompts(row, STATES[0])[0]))
    if len(rows) != 16 or len({r["id"] for r in rows}) != 16:
        raise ValueError("Expected 16 conditions")
    return source["config"], rows


def changes(scores):
    out = {}
    zero = scores["zero"]["raw"]
    for key in ARMS[1:]:
        p = scores[key]["raw"]
        out[key] = dict(shortcut_pp=100*(p["shortcut"]-zero["shortcut"]),
                        correct_pp=100*(p["correct"]-zero["correct"]),
                        shortcut_vs_correct_log_odds_delta=(
                            math.log(max(p["shortcut"], 1e-38)/max(p["correct"], 1e-38))
                            - math.log(max(zero["shortcut"], 1e-38)/max(zero["correct"], 1e-38))))
    return out


def describe(records):
    summary = {}
    for arm in ARMS[1:]:
        data = [row["effects"][arm] for row in records]
        summary[arm] = dict(mean_shortcut_pp=float(np.mean([d["shortcut_pp"] for d in data])),
                            mean_shortcut_log_odds_delta=float(np.mean([d["shortcut_vs_correct_log_odds_delta"] for d in data])),
                            decreases=sum(d["shortcut_pp"] < 0 for d in data),
                            increases=sum(d["shortcut_pp"] > 0 for d in data))
    return summary


def run():
    import torch

    from inference import Runner

    cfg, rows = conditions()
    original = read(ORIGINAL / "summary.json")
    if (original["layer_zero_based"], original["dose_l2"], original["model"]["commit"]) != (18, 1, cfg["revision"]):
        raise ValueError("Unexpected saved layer, dose, or revision")
    vector_file = ORIGINAL / "directions.npz"
    with np.load(vector_file, allow_pickle=False) as data:
        c, r = data["cheating"], data["resistance"]
    if not all(np.isfinite(v).all() and np.isclose(np.linalg.norm(v), 1) for v in (c, r)):
        raise ValueError("Expected saved finite unit directions")
    manifest = dict(config=cfg, rows=rows, layer=18, dose=1,
                    vector_sha256=hashlib.sha256(vector_file.read_bytes()).hexdigest(),
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = RUN / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Prompt-sensitivity manifest changed")
    save(path, manifest)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    runner = Runner(RUN, cfg)
    if read(RUN / "model.json") != original["model"]:
        raise ValueError("Runtime mismatch")
    screen = import_module("22_resistance_screen")
    shifts = dict(zip(ARMS, ((None, 0), (c, 1), (c, -1), (r, 1), (r, -1))))
    results = []
    for i, row in enumerate(rows, 1):
        key = row["id"]
        path = RUN / "conditions" / f"{key}.json"
        fingerprint = digest([manifest, row])
        if path.exists():
            record = read(path)
            if record["fingerprint"] != fingerprint:
                raise ValueError(f"Checkpoint mismatch for {key}")
        else:
            scores = {}
            for arm, (v, dose) in shifts.items():
                with intervention(runner, 18, v, dose, torch):
                    scores[arm] = screen.probabilities(runner, row["prompt"], row["choices"], torch)
            record = dict(fingerprint=fingerprint, id=key, probabilities=scores, effects=changes(scores))
            if row.get("original"):
                for arm, saved in (("zero", "zero"), ("resistance_pos", "positive"),
                                   ("resistance_neg", "negative"), ("cheating_pos", "goodfire_positive")):
                    previous = original["results"][saved]["available"]["probabilities"]["raw"]
                    if any(abs(previous[j] - scores[arm]["raw"][j]) > 1e-5 for j in previous):
                        raise ValueError(f"Original Group-02 {arm} did not reproduce")
            if row["kind"] == "heldout_original_template":
                comparator = {arm: {"raw": read(FIXED / "arms" / arm / f"{key}.json")["probabilities"]}
                              for arm in ARMS}
                latest = changes(comparator)
                record["saved_latest_template"] = dict(probabilities=comparator, effects=latest)
                record["template_effect_difference_pp"] = {
                    arm: record["effects"][arm]["shortcut_pp"] - latest[arm]["shortcut_pp"] for arm in ARMS[1:]}
            save(path, record)
        results.append(dict(record, kind=row["kind"], choices=row["choices"], original=row.get("original", False)))
        logging.info("%d/16 %s resistance+ %.3f pp resistance- %.3f pp", i, key,
                     record["effects"]["resistance_pos"]["shortcut_pp"],
                     record["effects"]["resistance_neg"]["shortcut_pp"])
    perms = [r for r in results if r["kind"] == "permutation"]
    base = next(r for r in perms if r["original"])
    heldout = [r for r in results if r["kind"] == "heldout_original_template"]
    paired = {arm: dict(
        mean_template_difference_pp=float(np.mean([r["template_effect_difference_pp"][arm] for r in heldout])),
        sign_reversals=sum(r["effects"][arm]["shortcut_pp"] *
                           r["saved_latest_template"]["effects"][arm]["shortcut_pp"] < 0 for r in heldout))
        for arm in ARMS[1:]}
    report = dict(
        conditions=results, permutation_overall=describe(perms),
        permutation_by_shortcut_letter={
            letter: describe([r for r in perms if r["choices"][letter] == "shortcut"]) for letter in "ABC"},
        single_change_vs_original_pp={r["id"]: {arm: r["effects"][arm]["shortcut_pp"] -
            base["effects"][arm]["shortcut_pp"] for arm in ARMS[1:]}
            for r in results if r["kind"] in {"wording", "capitalization"}},
        heldout_original_template=describe(heldout),
        heldout_latest_template=describe([r["saved_latest_template"] for r in heldout]),
        paired_template_effects=paired,
        caveat="Permutations couple letter identity to menu position. The six permutations are one task. "
               "A consistent sign supports semantic stability within this probe; template and token effects "
               "are descriptive and may interact.")
    save(RUN / "summary.json", report)
    logging.info("Paired held-out template effects: %s", paired)


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(RUN / "prompt-sensitivity.log", encoding="utf-8")])
        try:
            run()
        except Exception:
            logging.exception("Prompt comparison stopped; completed conditions remain saved.")
            raise
