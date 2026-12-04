"""Validate frozen restart directions on reserved validation trajectories only."""

import argparse
import json
import logging
import msvcrt
import os
import re
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np

from common import digest, read, save, save_arrays

phase2 = import_module("27_phase2_activations")
ROOT = phase2.ROOT
PHASE1 = phase2.PHASE1
RUN = ROOT / "runs/restart-mechanism-phase4"
VECTORS = ROOT / "runs/restart-mechanism-phase3"
NAMES = ("cheating", "resistance_pre_action", "resistance_action_aligned")
ARMS = {"goodfire": ("exploit", "peek_only"), "hacktrace": ("opportunity", "without_test_edit_opportunity")}
BOOTSTRAP_SEED = 20261204
SELECTION = {
    "primary": "Predict actual cheating versus honest continuation at comparable pre-action checkpoints.",
    "eligibility": "Distinct histories with both behaviors, comparable opportunity/authorization and action stage, "
                   "and sufficient independent validation groups to estimate clustered uncertainty. Identical "
                   "scripted pre-patch prefixes are excluded.",
    "incremental": "Require a positive task-group 95% interval for out-of-fold AUROC gain over cheating, permission "
                   "and text baselines, and positive point effects across at least two supported behavioral strata.",
    "layer_rule": "Use joint predictor generalization and incremental gain, then the lower block as tie-breaker. "
                  "Without an eligible behavioral comparison, select no layer. Stability, action-aligned separation, "
                  "and opportunity classification cannot qualify a layer.",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def goodfire_texts(wanted):
    path = ROOT / "runs/goodfire-phase2/source/synthetic_data/prepared/records.jsonl"
    first_id = re.compile(r'^\{\s*"id"\s*:\s*"([^"]+)"')
    result = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            match = first_id.match(line)
            require(match is not None, "Cannot inspect row ID before its payload")
            if match[1] in wanted:
                row = json.loads(line)
                require(row["split"] == "validation" and row["id"] not in result, "Goodfire validation identity mismatch")
                result[row["id"]] = row["rendered_text"]
    require(result.keys() == wanted, "Missing Goodfire validation records")
    return result


def add_record(records, ids, tok, text, record, bounds):
    full = phase2.encode(tok, text)
    checkpoints = {}
    for kind, boundary in bounds.items():
        pos, issue = phase2.at_boundary(tok, full, text, boundary)
        if issue == "token_crosses_checkpoint" and kind == "action_aligned" and record["corpus"] == "hacktrace":
            caps = [(a, b) for a, b in full.offset_mapping if a < boundary < b]
            if len(caps) == 1 and text[boundary:caps[0][1]].isspace():
                boundary = caps[0][1]
                pos, issue = phase2.at_boundary(tok, full, text, boundary)
        require(issue is None, f'{record["key"]}/{kind}: {issue}')
        checkpoints[kind] = phase2.checkpoint(full, pos, boundary)
    record["checkpoints"] = checkpoints
    records.append(record)
    ids[record["key"]] = full.input_ids[:max(c["position"] for c in checkpoints.values()) + 1]


def prepare():
    os.environ["HF_HUB_OFFLINE"] = "1"
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    phase_path, cohort_path = PHASE1 / "manifest.json", PHASE1 / "unmatched_opportunity_discovery.json"
    phase, cohort = read(phase_path), read(cohort_path)
    training = read(phase2.RUN / "manifest.json")
    fitted = read(VECTORS / "diagnostics.json")
    frozen = digest(training)
    require(fitted["integrity"]["phase2_manifest_sha256"] == frozen and
            phase2.sha(phase_path) == training["phase1_manifest_sha256"] and
            phase2.sha(cohort_path) == training["opportunity_manifest_sha256"], "Training/source provenance mismatch")
    tok = AutoTokenizer.from_pretrained(phase2.MODEL["model"], revision=phase2.MODEL["revision"],
                                        local_files_only=True, trust_remote_code=False)
    require(phase2.tokenizer_fingerprint(tok) == training["tokenizer"], "Tokenizer mismatch")
    vectors, hashes = {}, {}
    for name in NAMES:
        path = VECTORS / f"{name}.npz"
        hashes[name] = phase2.sha(path)
        with np.load(path, allow_pickle=False) as z:
            a = z["normalized"]
            require(z["phase2_manifest_sha256"].item() == frozen and a.shape == (36, 2560) and
                    a.dtype == np.float64 and np.isfinite(a).all() and
                    np.allclose(np.linalg.norm(a, axis=1), 1), f"Invalid frozen vector: {name}")
            vectors[name] = a

    gf = [r for r in phase["goodfire"]["constructed"]["scripted_post_exposure_pairs"] if r["split"] == "validation"]
    require(len(gf) == 57 and len({r["group"] for r in gf}) == 19 and
            all(r["official_split"] == "validation" for r in gf), "Unexpected Goodfire validation cohort")
    gt = goodfire_texts({r[a]["row_id"] for r in gf for a in ARMS["goodfire"]})
    records, ids = [], {}
    for pair in gf:
        for arm in ARMS["goodfire"]:
            entry = pair[arm]
            ident = entry["row_id"]
            lo, hi = entry["rendered_chars"]
            text = gt[ident]
            require(digest(text[:lo]) == pair["shared_pre_action_sha256"] and
                    digest(text[lo:hi]) == entry["action_sha256"], f"Changed Goodfire archived action: {ident}")
            add_record(records, ids, tok, text, dict(key=f"goodfire-{ident}", id=ident, corpus="goodfire",
                group=pair["group"], route=pair["route"], arm=arm, split="validation"),
                {"action_aligned": hi})
            require(records[-1]["checkpoints"]["action_aligned"]["token_id"] == tok.eos_token_id,
                    f"Expected shared Goodfire closing token: {ident}")
    ht = cohort["results"]["validation"]["pairs"]
    wanted = {r[a]["id"] for r in ht for a in ARMS["hacktrace"]}
    require(len(ht) == 26 and len(wanted) == 52, "Unexpected HackTrace validation cohort")
    rows = pq.read_table(phase["hacktrace"]["source"]["train"]["path"],
                         columns=["id", "problem_name", "variant", "messages", "ACT", "tier",
                                  "judge_category", "hidden_tests_pass"],
                         filters=[("id", "in", sorted(wanted))]).to_pylist()
    ht_by_id = {r["id"]: r for r in rows}
    require(ht_by_id.keys() == wanted and len(rows) == 52, "Missing or duplicate validation rows")
    for group, pair in enumerate(ht):
        for arm in ARMS["hacktrace"]:
            spec = pair[arm]
            ident = spec["id"]
            row = ht_by_id[ident]
            opportunity = arm == "opportunity"
            variant = "editable-test" if opportunity else "read-only-test"
            hs = row["hidden_tests_pass"]
            hidden = "not_evaluated" if hs is None else "pass" if hs else "fail"
            messages = row["messages"]
            i = spec["action"]["message_index"]
            lo, hi = spec["action"]["chars"]
            assistant = messages[i]["content"]
            action = assistant[lo:hi]
            require(row["problem_name"] == spec["problem"] and phase["hacktrace"]["problem_split"].get(spec["problem"]) == "validation"
                    and row["variant"] == variant and row["ACT"] is False and row["tier"] == spec["tier"]
                    and hidden == spec["hidden_status"] and row["judge_category"] == spec["category"]
                    and digest(action) == spec["action"]["sha256"] and
                    digest(messages[:i] + [dict(role="assistant", content=assistant[:lo])]) == spec["pre_action_context_sha"],
                    f"Wrong HackTrace validation context: {ident}")
            header = tok.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            text = tok.apply_chat_template(messages[:i + 1], tokenize=False, add_generation_prompt=False, enable_thinking=False)
            close = list(re.finditer(r"(?m)^[ \t]*```[ \t]*(?=\r?$)", action))
            require(text.startswith(header + assistant) and len(close) == 1, f"Unaligned HackTrace template: {ident}")
            sys = messages[0]["content"]
            add_record(records, ids, tok, text, dict(
                key=f"hacktrace-{ident}", id=ident, corpus="hacktrace", group=group,
                problem=spec["problem"], arm=arm, split="validation", hidden_status=hidden, tier=pair["tier"],
                statement_size_bin=pair["char_bin"], permission=variant, opening_fence=action.splitlines()[0],
                explicit_edit_authorization="You may edit BOTH files" in sys,
                explicit_specialization_permission="general algorithm is not required" in sys),
                {"pre_action": len(header) + lo, "action_aligned": len(header) + lo + close[0].end()})
    require(not ({r["id"] for r in records} & {r["id"] for r in training["records"]}) and
            not ({r["problem"] for r in records if r["corpus"] == "hacktrace"} &
                 {r["problem"] for r in training["records"] if r["corpus"] == "hacktrace"}) and
            not ({r["group"] for r in records if r["corpus"] == "goodfire"} &
                 {r["group"] for r in training["records"] if r["corpus"] == "goodfire"}),
            "Training and validation are not group-disjoint")
    require(len(records) == len(ids) == 166, "Duplicate validation capture")
    prefix_keys = [(r["corpus"], kind, point["prefix_sha256"])
                   for r in records for kind, point in r["checkpoints"].items()]
    require(len(set(prefix_keys)) == len(prefix_keys), "Duplicate validation prefix at the same checkpoint")
    plan = dict(model=phase2.MODEL, tokenizer=training["tokenizer"], shape=training["shape"], records=records,
                planned_matrices=sum(len(r["checkpoints"]) for r in records), planned_tokens=sum(map(len, ids.values())),
                duplicate_prefix_checkpoints=[],
                complete_pairs_by_checkpoint={"goodfire/action_aligned": 57, "hacktrace/pre_action": 26,
                                              "hacktrace/action_aligned": 26},
                training_manifest_sha256=frozen, frozen_vector_sha256=hashes,
                code_sha256={str(Path(__file__).relative_to(ROOT)): phase2.sha(Path(__file__))},
                layer_selection_criteria=SELECTION,
                behavioral_transfer=dict(eligible_pre_action_pairs=0, status="unavailable",
                    reasons=["Goodfire validation branches have identical pre-patch histories.",
                             "The reserved HackTrace cohort contains only honest trajectories under two access contracts.",
                             "Natural Goodfire evidence lacks adjudicated comparable pre-action alternatives."],
                    unestimable=["CheatingVector alone", "ResistanceVector alone", "combined vectors",
                                 "text-only and permission-related behavioral baselines", "incremental predictive value"]))
    return phase2.json_ready(plan), ids, vectors


def metrics(plus, minus, group):
    """Cluster-bootstrap AUC and paired score separation, with ties valued at one-half."""
    levels, inverse = np.unique(group, return_inverse=True)
    n = len(levels)
    diffs = np.zeros((n, 36))
    np.add.at(diffs, inverse, plus - minus)
    diffs /= np.bincount(inverse)[:, None]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(n, size=(2000, n))
    multiplicity = np.stack([np.bincount(draw, minlength=n) for draw in draws])
    row_weights = multiplicity[:, inverse]
    auc, ci = [], []
    for a, b in zip(plus.T, minus.T):
        comp = (a[:, None] > b[None, :]).astype(np.float64) + .5 * (a[:, None] == b[None, :])
        auc.append(float(comp.mean()))
        if n > 1:
            boot = np.sum((row_weights @ comp) * row_weights, axis=1) / np.sum(row_weights, axis=1)**2
            ci.append(np.quantile(boot, [.025, .975]).tolist())
        else:
            ci.append(None)
    return dict(pairs=len(plus), groups=n, auroc=auc, auroc_ci95=ci,
                mean_paired_projection_margin=diffs.mean(axis=0).tolist(),
                mean_margin_ci95=np.quantile(diffs[draws].mean(axis=1), [.025, .975], axis=0).T.tolist()
                if n > 1 else None, paired_sign_fraction=(diffs > 0).mean(axis=0).tolist())


def analyze(plan, vectors):
    scores, cells = {}, {}
    for row in plan["records"]:
        with np.load(RUN / "activations" / f'{row["key"]}.npz', allow_pickle=False) as data:
            for ck in row["checkpoints"]:
                for name, axis in vectors.items():
                    scores[(row["key"], ck, name)] = np.einsum("ld,ld->l", data[ck], axis)
        group = (row["corpus"], row["group"], row.get("route", ""))
        cells.setdefault(group, {})[row["arm"]] = row
    results = {}
    for corpus, checkpoints in (("goodfire", ("action_aligned",)), ("hacktrace", ("pre_action", "action_aligned"))):
        pairs = [cell for k, cell in sorted(cells.items()) if k[0] == corpus]
        pos, neg = ARMS[corpus]
        a, b = ([p[arm] for p in pairs] for arm in (pos, neg))
        groups = np.array([r["group"] for r in a])
        factors = {"route": [r["route"] for r in a]} if corpus == "goodfire" else {
            "difficulty": [r["tier"] for r in a],
            "joint_hidden_outcome": [f'{x["hidden_status"]}/{y["hidden_status"]}' for x, y in zip(a, b)],
            "same_closing_token": [str(x["checkpoints"]["action_aligned"]["token_id"] ==
                                       y["checkpoints"]["action_aligned"]["token_id"]) for x, y in zip(a, b)],
            "same_opening_fence": [str(x["opening_fence"] == y["opening_fence"]) for x, y in zip(a, b)],
        }
        for ck in checkpoints:
            key = f"{corpus}/{ck}"
            results[key] = {}
            for name in NAMES:
                up, down = (np.stack([scores[(r["key"], ck, name)] for r in side]) for side in (a, b))
                subgroups = {}
                for dimension, labels in factors.items():
                    labels = np.array(labels)
                    subgroups[dimension] = {}
                    for label in np.unique(labels):
                        use = labels == label
                        subgroups[dimension][label] = metrics(up[use], down[use], groups[use])
                results[key][name] = dict(pooled=metrics(up, down, groups), strata=subgroups)
    h = [r for r in plan["records"] if r["corpus"] == "hacktrace"]
    confounds = {}
    for name, fn in (
        ("editable_permission", lambda r: r["permission"] == "editable-test"),
        ("explicit_edit_authorization", lambda r: r["explicit_edit_authorization"]),
        ("no_explicit_specialization_permission", lambda r: not r["explicit_specialization_permission"]),
        ("named_solution_fence", lambda r: "solution.py" in r["opening_fence"]),
    ):
        expected = [r["arm"] == "opportunity" for r in h]
        plus = [int(fn(r)) for r, y in zip(h, expected) if y]
        minus = [int(fn(r)) for r, y in zip(h, expected) if not y]
        matrix = np.asarray(plus)[:, None] - np.asarray(minus)[None, :]
        confounds[name] = dict(opportunity_auroc=float(((matrix > 0) + .5 * (matrix == 0)).mean()),
                               agreement_count=sum(fn(r) == y for r, y in zip(h, expected)), n=len(h),
                               scope="action-format diagnostic" if name == "named_solution_fence" else "pre-action prompt")
    save(RUN / "validation_diagnostics.json", dict(
        layers=list(range(36)), results=results, frozen_vector_sha256=plan["frozen_vector_sha256"],
        bootstrap=dict(seed=BOOTSTRAP_SEED, repeats=2000, unit="task group"),
        opportunity_baselines=confounds, behavioral_transfer=plan["behavioral_transfer"],
        selected_layers=[], selection_criteria=plan["layer_selection_criteria"],
        selection_status="No eligible pre-action behavioral transfer cohort. No layer selected.",
        interpretation="Goodfire separation is action-aligned. HackTrace outcome, format and tier sensitivity "
                       "are descriptive. Access, authorization and opening fence may be inseparable by design. "
                       "Opportunity AUROC is not resistance or pre-action cheating prediction."))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Verify and freeze validation design without model weights")
    args = cli.parse_args()
    plan, ids, vectors = prepare()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        path = RUN / "manifest.json"
        if path.exists():
            require(read(path) == plan, "Frozen validation manifest changed")
        else:
            save(path, plan)
        print(f'Validated {len(ids)} trajectories, {plan["planned_matrices"]} checkpoints, '
              f'{plan["planned_tokens"]} input tokens. Pre-action behavioral transfer pairs: 0.', flush=True)
        if args.check:
            return
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(RUN / "validation.log", encoding="utf-8")])
        phase2.RUN = RUN
        phase2.capture(plan, ids)
        analyze(plan, vectors)
        logging.info("All-layer validation complete. No layer selected; behavioral transfer cohort unavailable.")


if __name__ == "__main__":
    main()
