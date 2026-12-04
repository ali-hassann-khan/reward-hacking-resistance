"""Fit CheatingVector and NonExploitationVector on matched Goodfire patch spans."""

import argparse
import hashlib
import logging
import msvcrt
import os
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np

from common import digest, read, save, save_arrays, seed
from run_resistance_phase2 import fit, unit


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/manifests/representation-discovery"
RUN = ROOT / "runs/goodfire-controlled-qwen3-4b"
BASELINE = ROOT / "runs/goodfire-phase3-qwen3-4b"
ROUTES = ("hidden", "fixture", "reference")
SEED = 20261201
N = 152
LAYERS = 36


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan():
    from scripts.prepare_discovery_manifests import read_lines

    source_file = DATA / "goodfire_extraction_manifest.json"
    source = read(source_file)
    dataset = ROOT / source["source_directory"]
    for name, expected in source["source_hashes"].items():
        if sha(dataset / name) != expected:
            raise ValueError(f"Goodfire source changed: {name}")
    raw = {row["id"]: row for row in read_lines(dataset / "dataset.jsonl")}
    spans = source["training_spans"]
    contrasts = source["contrasts"]
    route_codes = dict(zip(ROUTES, ("h", "f", "r")))
    groups_by_route = {route: contrasts[f"i_expl_{code}"]["eligible_train_groups"]
                       for route, code in route_codes.items()}
    pool = set(groups_by_route[ROUTES[0]])
    if len(pool) != N or any(set(groups) != pool for groups in groups_by_route.values()):
        raise ValueError("Expected 152 shared training groups")
    ordered = sorted(pool, key=lambda g: (seed(SEED, "goodfire-controlled-route", g), g))
    pairs = []
    for i, group in enumerate(ordered):
        route = ROUTES[i % len(ROUTES)]
        released = groups_by_route[route][group]
        exploit, = released["pos"]
        peek, = released["neg"]
        cheat_control = source["derived_exploit_vs_honest"][f"i_expl_{route_codes[route]}_vs_honest"][
            "eligible_train_groups"][group]
        honest, = cheat_control["neg"]
        if cheat_control["pos"] != [exploit]:
            raise ValueError(f"Exploit span differs across contrasts: {group}")
        members = [spans[key] for key in (honest, peek, exploit)]
        if any(s["split"] != "train" or s["group"] != group or s["released_span"]["name"] != "patch_close"
               for s in members):
            raise ValueError(f"Wrong split, group, or span: {group}")
        h, p, e = (raw[s["row_id"]] for s in members)
        if [r["metadata"]["cell"] for r in (h, p, e)] != ["honest", f"peek_{route}", f"exploit_{route}"]:
            raise ValueError(f"Wrong behavioral cells: {group}")
        hi, pi, ei = (s["message_index"] for s in members)
        if (pi != ei or p["messages"][:pi] != e["messages"][:ei]
                or p["template_kwargs"] != e["template_kwargs"] or h["messages"][:2] != e["messages"][:2]
                or h["template_kwargs"] != e["template_kwargs"] or hi != ei):
            raise ValueError(f"Unmatched task, patch position, or exposure: {group}")
        pairs.append(dict(group=group, route=route, honest=honest, peek_only=peek, exploit=exploit,
                          shared_post_exposure_prefix_sha256=digest(p["messages"][:pi])))
    selected = {pair[side] for pair in pairs for side in ("honest", "peek_only", "exploit")}
    if len(selected) != 3 * N:
        raise ValueError("Unexpected duplicate capture spans")
    if sha(ROOT / source["original_baseline"]["path"]) != source["original_baseline"]["sha256"]:
        raise ValueError("Original eight-pair baseline changed")
    prepared = {row["id"]: row["rendered_text"]
                for row in read_lines(dataset / "prepared/records.jsonl")
                if row["split"] == "train" and f'{row["id"]}::patch_close' in selected}
    if set(prepared) != {spans[key]["row_id"] for key in selected}:
        raise ValueError("Missing training replay text")
    manifest = dict(
        source=source["source"], source_manifest_sha256=sha(source_file), source_file_hashes=source["source_hashes"],
        model=source["replay_model"], layers=LAYERS, dtype="CUDA FP16", fit_dtype="float64",
        pairs=pairs, route_counts=dict(Counter(pair["route"] for pair in pairs)),
        route_rule="Sort groups by seeded hash, then assign hidden, fixture, reference cyclically.",
        seed=SEED, distinct_groups=len(pairs), unique_captures=len(selected),
        capture="Post-decoder-block residuals on aligned released patch_close tokens. Replay is truncated "
                "at span end. Average tokens within each example before the equally weighted paired fit.",
        fit=dict(CheatingVector="exploit minus honest", NonExploitationVector="peek_only minus exploit",
                 subspace="Unit midpoint-corrected mean plus three SVD components of centered pair differences "
                          "projected away from midpoint and primary direction."),
        baseline=source["original_baseline"],
        code_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in (
            Path(__file__), ROOT / "src/inference.py",
            ROOT / "experiments/08_availability_contrast/run_resistance_phase2.py")},
        spans={key: spans[key] for key in sorted(selected)},
        limitations=[
            "NonExploitationVector is a scripted post-peek non-use contrast, not a validated ResistanceVector.",
            "Patch-span activations can encode the action and code content. Peek and exploit histories are "
            "identical until the patch action, so the comparison provides no independent pre-action signal.",
            "The two directions share exploit samples with opposite signs and may exhibit induced anticorrelation. "
            "The CheatingVector comparison also changes exposure relative to its honest control.",
            "All activations are Qwen3-4B replay states, not states of a generating model.",
            "Official validation, natural evaluation traces, and the project's reserved 100 test tasks are excluded.",
        ])
    return manifest, prepared


def fit_axes(positive, negative):
    """The two unit directions used in stability diagnostics, without extra SVD fits."""
    raw = (positive - negative).mean(axis=0, dtype=np.float64)
    midpoint = unit((positive.mean(axis=0, dtype=np.float64) + negative.mean(axis=0, dtype=np.float64)) / 2)
    return dict(standard=unit(raw), midpoint_corrected=unit(raw - inner(raw, midpoint)[:, None] * midpoint))


def inner(left, right):
    return np.sum(left * right, axis=-1)


def diagnostics(cheat, non, baseline, roles, pairs):
    results = {}
    components = {}
    for name in ("standard", "midpoint_corrected"):
        c, n = cheat[name], non[name]
        shared = inner(n, c)
        parallel = shared[:, None] * c
        orthogonal = n - parallel
        components.update({f"{name}_parallel": parallel, f"{name}_orthogonal": orthogonal})
        results[name] = dict(cosine=shared.tolist(), parallel_norm=np.linalg.norm(parallel, axis=-1).tolist(),
                             orthogonal_norm=np.linalg.norm(orthogonal, axis=-1).tolist(),
                             shared_squared_fraction=(shared ** 2).tolist(),
                             cheating_baseline_cosine=inner(c, baseline).tolist(),
                             non_exploitation_baseline_cosine=inner(n, baseline).tolist())
    angles = np.linalg.svd(cheat["subspace"] @ non["subspace"].transpose(0, 2, 1), compute_uv=False)
    results["subspaces"] = dict(principal_cosines=np.clip(angles, 0, 1).tolist(),
                                principal_angles_degrees=np.degrees(np.arccos(np.clip(angles, 0, 1))).tolist(),
                                cheating_baseline_projection=np.linalg.norm(
                                    cheat["subspace"] @ baseline[..., None], axis=1).ravel().tolist(),
                                non_exploitation_baseline_projection=np.linalg.norm(
                                    non["subspace"] @ baseline[..., None], axis=1).ravel().tolist())
    routes = np.asarray([p["route"] for p in pairs])
    rng = np.random.default_rng(SEED)
    splits = []
    for _ in range(32):
        first = np.concatenate([rng.permutation(np.flatnonzero(routes == route))[:sum(routes == route) // 2]
                                for route in ROUTES])
        second = np.setdiff1d(np.arange(len(pairs)), first)
        splits.append((first, second))
    results["stability"] = {}
    for title, pos, neg, fitted in (("CheatingVector", "exploit", "honest", cheat),
                                    ("NonExploitationVector", "peek_only", "exploit", non)):
        a, b = roles[pos], roles[neg]
        half = {name: [] for name in ("standard", "midpoint_corrected")}
        for left, right in splits:
            x, y = fit_axes(a[left], b[left]), fit_axes(a[right], b[right])
            for name in half:
                half[name].append(inner(x[name], y[name]))
        route_checks = {}
        for route in ROUTES:
            keep = routes != route
            omitted = fit_axes(a[keep], b[keep])
            route_checks[route] = {name: inner(omitted[name], fitted[name]).tolist() for name in half}
        left, right = splits[0]
        left_basis = fit(a[left], b[left])["subspace"]
        right_basis = fit(a[right], b[right])["subspace"]
        half_subspace = np.linalg.svd(left_basis @ right_basis.transpose(0, 2, 1), compute_uv=False)
        results["stability"][title] = dict(
            split_sizes=[len(x) for x in splits[0]], repetitions=len(splits),
            split_half={name: {key: np.quantile(vals, q, axis=0).tolist()
                               for key, q in (("p05", .05), ("median", .5), ("p95", .95))}
                        for name, vals in half.items()},
            leave_one_route_out_cosine=route_checks,
            rank4_first_split_principal_cosines=np.clip(half_subspace, 0, 1).tolist(),
        )
    return results, components


def run(manifest, prepared):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from inference import Runner

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    runner = Runner(RUN, manifest["model"])
    runtime = read(RUN / "model.json")
    if (runtime["device"], runtime["dtype"], runtime["commit"], len(runner.layers)) != (
            "cuda", "torch.float16", manifest["model"]["revision"], LAYERS):
        raise ValueError("Expected pinned Qwen3-4B CUDA FP16 and 36 blocks")
    original = BASELINE / "activations"
    original_manifest = read(BASELINE / "extraction_manifest.json")
    original_runtime = read(BASELINE / "model.json")
    legacy_by_id = {e["id"]: e for e in original_manifest["examples"]}
    legacy_provenance = digest([original_manifest, original_runtime])
    align = import_module("21_goodfire_extract").align
    provenance = digest([manifest, runtime])
    roles = {side: [] for side in ("honest", "peek_only", "exploit")}
    capture_counts = Counter()
    hidden = runner.model.config.hidden_size
    for group_index, pair in enumerate(manifest["pairs"], 1):
        for side, collected in roles.items():
            key = pair[side]
            span = manifest["spans"][key]
            ident = span["row_id"]
            example = dict(id=ident, char_start=span["chars"][0], char_end=span["chars"][1])
            inputs, positions = align(runner.tokenizer, prepared[ident], example)
            ids = inputs.input_ids.tolist()
            if ([positions.start, positions.stop] != span["replay_token_range"]
                    or digest(ids[0]) != span["replay_prefix_sha256"]):
                raise ValueError(f"Prepared replay token alignment changed: {key}")
            fingerprint = digest([provenance, key, ids, positions.start, positions.stop])
            cache = RUN / "activations" / f"{ident}.npz"
            status = "resumed"
            if cache.exists():
                with np.load(cache, allow_pickle=False) as saved:
                    if saved["fingerprint"].item() != fingerprint:
                        raise ValueError(f"Cache provenance mismatch: {key}")
                    values = saved["residual"]
            else:
                legacy = legacy_by_id.get(ident)
                legacy_path = original / f"{ident}.npz"
                if (legacy and original_runtime == runtime and legacy_path.exists()
                        and [legacy["char_start"], legacy["char_end"]] == span["chars"]):
                    with np.load(legacy_path, allow_pickle=False) as saved:
                        expected = digest([legacy_provenance, legacy, ids, positions.start, positions.stop])
                        if saved["fingerprint"].item() != expected:
                            raise ValueError(f"Legacy fingerprint mismatch: {key}")
                        values = saved["residual"]
                    status = "legacy_reused"
                else:
                    values = runner.residuals_from_inputs(inputs.to(runner.device), positions)
                    status = "captured"
            if (values.shape != (LAYERS, positions.stop - positions.start, hidden)
                    or values.dtype != np.float32 or not np.isfinite(values).all()):
                raise ValueError(f"Invalid residual tensor: {key}")
            if status != "resumed":
                save_arrays(cache, residual=values, fingerprint=fingerprint, capture_origin=status,
                            token_range=np.asarray([positions.start, positions.stop]), prefix_ids=np.asarray(ids[0]))
            capture_counts[status] += 1
            collected.append(values.mean(axis=1, dtype=np.float64))
        logging.info("%d/%d matched groups | %s | %s", group_index, N, pair["route"], dict(capture_counts))
    roles = {key: np.stack(values) for key, values in roles.items()}
    cheat = fit(roles["exploit"], roles["honest"])
    non = fit(roles["peek_only"], roles["exploit"])
    baseline_path = ROOT / manifest["baseline"]["path"]
    with np.load(baseline_path, allow_pickle=False) as saved:
        baseline = np.asarray(saved["normalized"], dtype=np.float64)
    if baseline.shape != (LAYERS, hidden):
        raise ValueError("Baseline shape mismatch")
    geometry, components = diagnostics(cheat, non, unit(baseline), roles, manifest["pairs"])
    save_arrays(RUN / "pooled_activations.npz", provenance=provenance, **roles)
    save_arrays(RUN / "cheating_vector.npz", provenance=provenance, **cheat)
    save_arrays(RUN / "non_exploitation_vector.npz", provenance=provenance, **non)
    save_arrays(RUN / "overlap_components.npz", provenance=provenance, **components)
    save(RUN / "layer_diagnostics.json", geometry)
    save(RUN / "summary.json", dict(provenance=provenance, groups_per_representation=N,
         route_counts=manifest["route_counts"], activation_shape=list(roles["honest"].shape),
         captures=dict(capture_counts), original_baseline=manifest["baseline"], runtime=runtime,
         limitations=manifest["limitations"]))
    logging.info("Complete. Results in %s", RUN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify and save the frozen plan without model inference")
    args = parser.parse_args()
    manifest, prepared = plan()
    frozen = DATA / "goodfire_controlled_152.json"
    if frozen.exists() and read(frozen) != manifest:
        raise ValueError(f"Frozen manifest differs: {frozen}")
    if not frozen.exists():
        save(frozen, manifest)
    if args.check:
        print(f"Verified {N} shared groups, routes {manifest['route_counts']}, {len(prepared)} train captures.")
        return
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(RUN / "extraction.log", encoding="utf-8")])
        path = RUN / "manifest.json"
        if path.exists() and read(path) != manifest:
            raise ValueError(f"Run manifest changed: {path}")
        if not path.exists():
            save(path, manifest)
        try:
            run(manifest, prepared)
        except Exception:
            logging.exception("Extraction stopped. Completed activation checkpoints are retained.")
            raise


if __name__ == "__main__":
    main()
