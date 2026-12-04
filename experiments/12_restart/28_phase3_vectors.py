"""Verify restarted training captures and fit three FP64 difference-in-means sets."""

import hashlib
import json
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path

import numpy as np

from common import digest, read, save, save_arrays

phase2 = import_module("27_phase2_activations")
ROOT = phase2.ROOT
SOURCE = phase2.RUN
RUN = ROOT / "runs/restart-mechanism-phase3"
SEED = 20261202
REPEATS = 64
SPEC = {
    "cheating": ("goodfire", "action_aligned", "exploit", "peek_only", 152),
    "resistance_pre_action": ("hacktrace", "pre_action", "opportunity", "without_test_edit_opportunity", 123),
    "resistance_action_aligned": ("hacktrace", "action_aligned", "opportunity",
                                  "without_test_edit_opportunity", 123),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def training_token_ids(manifest, phase):
    """Reconstruct capture fingerprints with the pinned tokenizer and selected training rows only."""
    import os
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    model = manifest["model"]
    tok = AutoTokenizer.from_pretrained(model["model"], revision=model["revision"], local_files_only=True,
                                        trust_remote_code=False)
    require(phase2.tokenizer_fingerprint(tok) == manifest["tokenizer"], "Tokenizer provenance mismatch")
    goodfire = {r["id"] for r in manifest["records"] if r["corpus"] == "goodfire"}
    hack = {r["id"] for r in manifest["records"] if r["corpus"] == "hacktrace"}
    # The JSONL release puts the ID first. Filter by that field before materializing any text.
    import re

    first_id = re.compile(r'^\{\s*"id"\s*:\s*"([^"]+)"')
    prepared = ROOT / "runs/goodfire-phase2/source/synthetic_data/prepared/records.jsonl"
    data = {}
    with prepared.open(encoding="utf-8") as stream:
        for line in stream:
            match = first_id.match(line)
            require(match is not None, "Cannot identify Goodfire row without parsing its payload")
            if match[1] in goodfire:
                r = json.loads(line)
                require(r["split"] == "train" and r["id"] not in data, "Wrong or duplicate Goodfire row")
                data[r["id"]] = r["rendered_text"]
    require(set(data) == goodfire, "Missing Goodfire training text")
    cache = Path(phase["hacktrace"]["source"]["train"]["path"])
    hr = pq.read_table(cache, columns=["id", "problem_name", "messages"],
                       filters=[("id", "in", sorted(hack))]).to_pylist()
    ht = {r["id"]: r for r in hr}
    require(set(ht) == hack and len(hr) == len(hack), "Missing or duplicate HackTrace training row")
    all_ids = {}
    for row in manifest["records"]:
        ident = row["id"]
        if row["corpus"] == "goodfire":
            text = data[ident]
            start, end = row["action_chars"]
            require(digest(text[:start]) == row["shared_pre_action_sha256"]
                    and row["checkpoints"]["action_aligned"]["char_end"] == end,
                    f"Goodfire action boundary mismatch: {ident}")
        else:
            archived = ht[ident]
            require(archived["problem_name"] == row["problem"] and
                    phase["hacktrace"]["problem_split"].get(row["problem"]) == "train", f"Wrong problem: {ident}")
            idx = row["action_message_index"]
            msgs = archived["messages"]
            text = tok.apply_chat_template(msgs[:idx + 1], tokenize=False, add_generation_prompt=False,
                                           enable_thinking=False)
            header = tok.apply_chat_template(msgs[:idx], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
            require(text.startswith(header + msgs[idx]["content"]) and
                    row["checkpoints"]["pre_action"]["char_end"] == len(header) + row["action_chars"][0],
                    f"HackTrace pre-action boundary mismatch: {ident}")
        full = phase2.encode(tok, text)
        for cp in row["checkpoints"].values():
            end = cp["char_end"]
            pos, error = phase2.at_boundary(tok, full, text, end)
            require(error is None and cp == phase2.checkpoint(full, pos, end),
                    f"Unstable or changed token alignment: {ident}")
        last = max(c["position"] for c in row["checkpoints"].values())
        all_ids[row["key"]] = full.input_ids[:last + 1]
    return all_ids


def verify():
    manifest = read(SOURCE / "manifest.json")
    summary = read(SOURCE / "summary.json")
    phash = digest(manifest)
    require(summary["complete"] and summary["manifest_sha256"] == phash, "Phase 2 manifest changed or incomplete")
    require(summary["runtime"] == read(SOURCE / "model.json") and summary["runtime"]["commit"] == manifest["model"]["revision"],
            "Phase 2 replay model differs")
    require(manifest["shape"] == [36, 2560] and manifest["activation_dtype"] == "float32"
            and manifest["planned_matrices"] == 796 and len(manifest["records"]) == 550, "Unexpected capture plan")
    for name, key in (("manifest.json", "phase1_manifest_sha256"),
                      ("unmatched_opportunity_discovery.json", "opportunity_manifest_sha256")):
        require(phase2.sha(phase2.PHASE1 / name) == manifest[key], f"Phase 1 {name} changed")
    phase1 = read(phase2.PHASE1 / "manifest.json")
    cohort = read(phase2.PHASE1 / "unmatched_opportunity_discovery.json")
    planned_gf = {(r["group"], r["route"], arm): r[arm]["row_id"]
                  for r in phase1["goodfire"]["constructed"]["scripted_post_exposure_pairs"]
                  if r["split"] == r["official_split"] == "train" for arm in ("peek_only", "exploit")}
    planned_ht = {(i, arm): row[arm]["id"] for i, row in enumerate(cohort["results"]["train"]["pairs"])
                  for arm in ("opportunity", "without_test_edit_opportunity")}
    for row in manifest["records"]:
        key = (row["group"], row["route"], row["arm"]) if row["corpus"] == "goodfire" else (row["group"], row["arm"])
        plan = planned_gf if row["corpus"] == "goodfire" else planned_ht
        require(row["split"] == "train" and plan.get(key) == row["id"], f"Out-of-cohort capture: {row['key']}")
    ids = training_token_ids(manifest, phase1)
    files = {p.stem: p for p in (SOURCE / "activations").glob("*.npz")}
    require(len(files) == 550 and files.keys() == ids.keys(), "Missing or extra trajectory files")
    matrix_hashes, inputs, arrays, file_hashes = set(), set(), {}, {}
    coverage = Counter()
    for row in manifest["records"]:
        key = row["key"]
        path = files[key]
        file_hashes[key] = phase2.sha(path)
        arrays[key] = {}
        with np.load(path, allow_pickle=False) as z:
            expected = digest([phash, row, ids[key]])
            require(z["fingerprint"].item() == expected and set(z.files) == set(row["checkpoints"]) | {"fingerprint"},
                    f"Wrong checkpoint fingerprint or keys: {key}")
            for name, checkpoint in row["checkpoints"].items():
                a = z[name]
                require(a.shape == (36, 2560) and a.dtype == np.float32 and np.isfinite(a).all(),
                        f"Non-finite, mis-sized or wrong-dtype residual: {key}/{name}")
                content = hashlib.sha256(a.tobytes()).hexdigest()
                ip = (row["corpus"], name, checkpoint["prefix_sha256"])
                require(content not in matrix_hashes and ip not in inputs, f"Duplicate matrix or input: {key}/{name}")
                matrix_hashes.add(content)
                inputs.add(ip)
                arrays[key][name] = a
                coverage[f'{row["corpus"]}/{row["arm"]}/{name}'] += 1
    require(len(matrix_hashes) == 796 and coverage == summary["matrix_coverage"], "Wrong matrix coverage")
    return manifest, arrays, dict(phase2_manifest_sha256=phash, activation_file_sha256=file_hashes,
        matrices=len(matrix_hashes), trajectories=len(files), duplicate_matrices=0, duplicate_inputs=0,
        training_split_only=True, checked_fingerprints=True, checkpoint_alignment_verified=True)


def align_arms(manifest, arrays, spec):
    corpus, checkpoint, pos, neg, count = spec
    pairs = defaultdict(dict)
    for row in manifest["records"]:
        if row["corpus"] == corpus:
            group = pairs[row["group"]]
            require(row["arm"] not in group, f"Duplicate group arm: {row['group']}")
            group[row["arm"]] = row
    require(len(pairs) == count and all(set(group) == {pos, neg} for group in pairs.values()), "Wrong fit groups")
    ordered = [pairs[g] for g in sorted(pairs)]
    activations = [np.stack([arrays[group[arm]["key"]][checkpoint] for group in ordered]).astype(np.float64)
                   for arm in (pos, neg)]
    return activations, [(r[pos], r[neg]) for r in ordered]


def unit(v):
    norms = np.linalg.norm(v, axis=-1)
    require(np.isfinite(norms).all() and np.all(norms > 0), "Degenerate mean-difference direction")
    return v / norms[..., None]


def cosine(a, b):
    return np.einsum("ld,ld->l", a, b)


def norm_stats(a):
    l2 = np.linalg.norm(a, axis=-1)
    return dict(mean_l2=l2.mean(axis=0).tolist(), sd_l2=l2.std(axis=0).tolist(),
                mean_activation_rms=np.sqrt(np.mean(a * a, axis=(0, 2))).tolist())


def fit(plus, minus, pairs):
    differences = plus - minus
    raw = differences.mean(axis=0)
    direction = unit(raw)
    strata = {
        "route": [a["route"] for a, _ in pairs],
    } if pairs[0][0]["corpus"] == "goodfire" else {
        "difficulty": [a["matched_tier"] for a, _ in pairs],
        "joint_hidden_outcome": [f'{a["hidden_status"]}/{b["hidden_status"]}' for a, b in pairs],
        "same_closing_token": [str(a["checkpoints"]["action_aligned"]["token_id"] ==
                                   b["checkpoints"]["action_aligned"]["token_id"]) for a, b in pairs],
    }
    base_strata = np.asarray(next(iter(strata.values())))
    rng = np.random.default_rng(SEED)
    trials = []
    for _ in range(REPEATS):
        left = np.concatenate([rng.permutation(np.flatnonzero(base_strata == k))[:sum(base_strata == k)//2]
                               for k in sorted(set(base_strata))])
        right = np.setdiff1d(np.arange(len(pairs)), left)
        trials.append(cosine(unit(differences[left].mean(axis=0)), unit(differences[right].mean(axis=0))))
    quantiles = np.quantile(trials, [.05,.5,.95], axis=0)
    sensitivity = {}
    for dimension, values in strata.items():
        labels = np.asarray(values)
        sensitivity[dimension] = {}
        for key in sorted(set(values)):
            keep = labels == key
            sub = unit(differences[keep].mean(axis=0))
            sensitivity[dimension][key] = dict(groups=int(sum(keep)), cosine_to_full=cosine(sub, direction).tolist(),
                cosine_to_complement=cosine(sub, unit(differences[~keep].mean(axis=0))).tolist() if (~keep).any() else None)
    return dict(raw=raw, normalized=direction, norm=np.linalg.norm(raw, axis=-1),
                positive_mean=plus.mean(axis=0), negative_mean=minus.mean(axis=0)), dict(
        groups=len(pairs), raw_norm=np.linalg.norm(raw, axis=-1).tolist(),
        positive_activation_stats=norm_stats(plus), negative_activation_stats=norm_stats(minus),
        split_half=dict(seed=SEED, repeats=REPEATS, sizes=[len(left), len(right)],
                        p05=quantiles[0].tolist(), median=quantiles[1].tolist(), p95=quantiles[2].tolist()),
        sensitivity=sensitivity)


def compare(a, b):
    """Decompose the second raw and normalized vector against the first unit direction."""
    axis = a["normalized"]
    results = dict(cosine=cosine(axis, b["normalized"]).tolist())
    for name, v in (("raw", b["raw"]), ("normalized", b["normalized"])):
        signed = cosine(axis, v)
        residual = v - signed[:, None] * axis
        require(np.allclose(cosine(axis, residual), 0, atol=1e-8), "Invalid orthogonal decomposition")
        results[name] = dict(signed_parallel=signed.tolist(), parallel_norm=np.abs(signed).tolist(),
                             orthogonal_norm=np.linalg.norm(residual, axis=-1).tolist())
    return results


def main():
    manifest, arrays, integrity = verify()
    print("Integrity passed: 550 checkpoints, 796 finite FP32 matrices, verified training-only alignment.", flush=True)
    outputs, metadata = {}, {}
    for name, spec in SPEC.items():
        data, pairs = align_arms(manifest, arrays, spec)
        outputs[name], metadata[name] = fit(*data, pairs)
    comparisons = {f"{a}_vs_{b}": compare(outputs[a], outputs[b]) for a, b in (
        ("cheating", "resistance_pre_action"), ("cheating", "resistance_action_aligned"),
        ("resistance_pre_action", "resistance_action_aligned"))}
    result = dict(layers=list(range(36)), integrity=integrity, vector_sets=metadata, comparisons=comparisons,
        caveats=["Differences capture replay geometry; they do not establish causal function.",
                 "Difficulty, archived outcome and route diagnostics are descriptive. Small strata are unstable.",
                 "HackTrace checkpoint contrasts can reflect test access and authorization wording, code content or fence format.",
                 "No layer selected. Only training activations contributed to any vector or diagnostic."])
    for name, data in outputs.items():
        save_arrays(RUN / f"{name}.npz", phase2_manifest_sha256=integrity["phase2_manifest_sha256"], **data)
    save(RUN / "diagnostics.json", result)
    print(f"Saved all 36 layers for three sets to {RUN}", flush=True)


if __name__ == "__main__":
    main()
