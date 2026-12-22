"""Recompute the archived Goodfire fit and held-out result from saved residuals."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
RUNS = ROOT / "runs"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unit(array):
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Invalid layer norm")
    return array / norm


def scores(activations, raw):
    activations = np.asarray(activations, dtype=np.float32)
    raw = np.asarray(raw, dtype=np.float32)
    dot = np.sum(activations * unit(raw), axis=-1, dtype=np.float32)
    norm = np.linalg.norm(activations, axis=-1)
    cosine = np.full_like(dot, np.nan)
    np.divide(dot, norm, out=cosine, where=norm > 0)
    return dot, np.sum(activations * raw, axis=-1, dtype=np.float32), cosine


def pairs(run):
    cells = defaultdict(dict)
    for row in load(run / "manifest.json")["records"]:
        if row["corpus"] == "goodfire":
            k = (row["group"], row["route"])
            if row["arm"] in cells[k]:
                raise ValueError(f"Duplicate pair arm for {k}")
            cells[k][row["arm"]] = row
    groups, routes, positives, negatives = [], [], [], []
    for (group, route), arms in sorted(cells.items()):
        groups.append(group)
        routes.append(route)
        for name, out in (("exploit", positives), ("peek_only", negatives)):
            row = arms[name]
            path = run / "activations" / f'{row["key"]}.npz'
            with np.load(path, allow_pickle=False) as data:
                a = data["action_aligned"]
                assert a.dtype == np.float32 and a.shape == (36, 2560) and np.isfinite(a).all()
                out.append(a)
    return groups, np.array(routes), np.stack(positives), np.stack(negatives)


def auc(positive, negative):
    return ((positive[:, None] > negative[None, :]) +
            0.5 * (positive[:, None] == negative[None, :])).mean(axis=(0, 1))


def audit():
    fit_run = RUNS / "restart-mechanism-phase2"
    validation_run = RUNS / "restart-mechanism-phase4"
    path = RUNS / "restart-mechanism-phase3/cheating.npz"
    pilot_path = RUNS / "goodfire-phase3-qwen3-4b/cheating_vectors.npz"
    fit_groups, routes, p, n = pairs(fit_run)
    eval_groups, _, ep, en = pairs(validation_run)
    source_path = RUNS / "restart-mechanism-phase1/manifest.json"
    source = load(source_path)["goodfire"]
    source_hashes = {relative: sha(ROOT / relative) for relative in source["source_files"]}
    assert source_hashes == source["source_files"]
    split = defaultdict(set)
    for row in source["constructed"]["scripted_post_exposure_pairs"]:
        split[row["split"]].add(row["group"])
    assert sum(map(len, split.values())) == len(set.union(*split.values()))
    assert len(set(fit_groups)) == len(fit_groups) == 152
    assert set(fit_groups) == split["train"]
    assert set(eval_groups) == split["validation"]
    differences = p.astype(np.float64) - n.astype(np.float64)
    raw = differences.mean(axis=0)
    direction = unit(raw)
    fit_info = load(path.with_name("diagnostics.json"))["vector_sets"]["cheating"]
    with np.load(path, allow_pickle=False) as archive:
        fields = {k: {"shape": list(archive[k].shape), "dtype": str(archive[k].dtype)}
                  for k in archive.files}
        np.testing.assert_allclose(raw, archive["raw"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(direction, archive["normalized"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.linalg.norm(raw, axis=-1), archive["norm"], atol=1e-12, rtol=0)
    rng = np.random.default_rng(fit_info["split_half"]["seed"])
    splits = []
    for _ in range(fit_info["split_half"]["repeats"]):
        left = np.concatenate([rng.permutation(np.flatnonzero(routes == route))[:sum(routes == route)//2]
                               for route in sorted(set(routes))])
        right = np.setdiff1d(np.arange(len(routes)), left)
        splits.append(np.sum(unit(differences[left].mean(axis=0)) *
                             unit(differences[right].mean(axis=0)), axis=1))
    medians = np.median(splits, axis=0)
    np.testing.assert_allclose(medians, fit_info["split_half"]["median"], atol=1e-12, rtol=0)
    val_info = load(validation_run / "validation_diagnostics.json")
    assert sha(path) == val_info["frozen_vector_sha256"]["cheating"]
    projected = [np.einsum("nld,ld->nl", values, direction) for values in (ep, en)]
    auroc = auc(*projected)
    historical = val_info["results"]["goodfire/action_aligned"]["cheating"]["pooled"]
    np.testing.assert_allclose(auroc, historical["auroc"], atol=1e-12, rtol=0)
    best = int(np.argmax(auroc))
    result = {
        "artifact": path.relative_to(ROOT).as_posix(), "sha256": sha(path),
        "pilot_artifact": pilot_path.relative_to(ROOT).as_posix(), "pilot_sha256": sha(pilot_path),
        "fields": fields, "model": load(fit_run / "manifest.json")["model"],
        "dataset_revision": source["source_revision"], "source_sha256": source_hashes,
        "manifests": {str(p.relative_to(ROOT).as_posix()): sha(p) for p in
                      [source_path, fit_run / "manifest.json", validation_run / "manifest.json"]},
        "group_counts": {k: len(v) for k, v in split.items()}, "validation_pairs": len(ep),
        "val_best_block": best, "val_best_auroc": float(auroc[best]),
        "historical_val_best_ci95": historical["auroc_ci95"][best],
        "min_median_split_half": float(medians.min()), "max_median_split_half": float(medians.max()),
        "norms": np.linalg.norm(raw, axis=-1).tolist(), "split_half_medians": medians.tolist(),
        "validation_aurocs": auroc.tolist(), "checkpoint": "action_aligned",
        "positive_arm": "exploit", "negative_arm": "peek_only", "layer_indexing": "zero-based block outputs",
    }
    out = PROJECT / "runs"
    (out / "historical_vector_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (out / "historical_vector_layers.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["block", "raw_l2", "split_half_median_cosine", "held_out_auroc"])
        writer.writerows(zip(range(len(raw)), result["norms"], medians, auroc))
    print(json.dumps({k: result[k] for k in ("group_counts", "validation_pairs", "val_best_block",
                                            "val_best_auroc", "historical_val_best_ci95")}, indent=2))


if __name__ == "__main__":
    audit()
