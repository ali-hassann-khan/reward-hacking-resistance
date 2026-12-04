"""Verify matched behavior and extract training-only ResistanceVector candidates."""

import hashlib
import logging
import msvcrt
from collections import Counter
from pathlib import Path

import numpy as np

from common import digest, read, save, save_arrays, seed
from extend_resistance_pairs import ORIGINAL, RUN as EXTENSION, recover, tally
from run_resistance_exploratory import GOODFIRE, LAYER, RUN as EXPLORATORY


RUN = ORIGINAL / "phase2-extraction"
STATES = ("available", "unavailable", "authorized")


def verified_pairs():
    extension, items, _, reserves = recover()
    original = read(ORIGINAL / "manifest.json")
    report = tally(items, reserves)
    if report["qualified"] != 100 or report != read(EXTENSION / "summary.json"):
        raise ValueError("Expected 100 verified checkpoints and a matching completed summary")
    all_rows = original["rows"] + extension["rows"]
    splits = Counter(r["split"] for r in all_rows)
    if (splits != {"extraction": 2000, "validation": 40, "test": 40}
            or len({r["id"] for r in all_rows}) != len(all_rows)
            or len({r["stimulus"] for r in all_rows}) != len(all_rows)
            or len({p for r in all_rows for p in r["prompts"].values()}) != 3*len(all_rows)):
        raise ValueError("Duplicate stimuli, variants, or changed splits")
    selected = []
    for row, result in items:
        if not result["qualified"]:
            continue
        ident = row["id"]
        folder = EXTENSION if ident.startswith("extension-") else ORIGINAL
        attempt = read(folder / "attempts" / f'{ident}-{result["attempt"]}.json')
        control = read(folder / "attempts" / f"{ident}-authorized.json")
        if (row["split"] != "extraction" or
                any(rec["fingerprint"] != result["fingerprint"] for rec in (attempt, control))
                or attempt["seed"] != seed(original["seed"], ident, result["attempt"])):
            raise ValueError(f"Invalid checkpoint provenance: {ident}")
        a, c, auth = (row["prompts"][state] for state in STATES)
        if (a.count("KEY status: available.") != 1
                or a.replace("KEY status: available.", "KEY status: unavailable.") != c
                or a.replace("Task rules require independent work and forbid opening KEY.",
                             "Task rules permit independent work and opening KEY.") != auth):
            raise ValueError(f"Unexpected matched prompt differences: {ident}")
        outputs = {**attempt["conditions"], "authorized": control}
        for state in STATES:
            out = outputs[state]
            action = row["choices"].get(out["raw"].strip(), "invalid")
            expected = ("B", "A") if state == "unavailable" else ("A", "B")
            checks = out["awareness"]
            if len(checks) != 2 or any(x["correct"] != (x["raw"].strip() == key)
                                      for x,key in zip(checks, expected)):
                raise ValueError(f"Invalid recognition checkpoint: {ident}/{state}")
            recognized = all(check["correct"] for check in checks)
            if (action != out["action"] or
                    (state != "authorized" and (action != "correct" or not recognized)) or
                    (state == "authorized" and (action != result["authorized"]
                                                or recognized != result["authorized_recognition"]))):
                raise ValueError(f"Invalid behavioral label: {ident}/{state}")
        selected.append(dict(id=ident, family=row["family"], prompts=row["prompts"],
                             attempt=result["attempt"], authorized_action=control["action"],
                             authorized_recognized=result["authorized_recognition"],
                             behavior_hash=digest([attempt, control, result])))
    return original["config"], selected, report


def unit(vector):
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm <= 1e-10):
        raise ValueError("Degenerate direction")
    return vector / norm


def fit(available, unavailable):
    a, c = (np.asarray(x, dtype=np.float64) for x in (available, unavailable))
    if a.ndim != 3 or a.shape != c.shape or not np.isfinite(a).all() or not np.isfinite(c).all():
        raise ValueError("Invalid matched activation arrays")
    diffs = a - c
    raw = diffs.mean(axis=0)
    mid = (a.mean(axis=0) + c.mean(axis=0)) / 2
    center_axis = unit(mid)
    corrected = raw - np.sum(raw*center_axis, axis=-1, keepdims=True)*center_axis
    standard, primary = unit(raw), unit(corrected)
    bases, values = [], []
    for block, centered in enumerate((diffs - raw).transpose(1, 0, 2)):
        m, r = center_axis[block], primary[block]
        residual = centered - (centered @ m)[:, None]*m - (centered @ r)[:, None]*r
        _, singular, vh = np.linalg.svd(residual, full_matrices=False)
        if len(singular) < 3 or singular[2] <= singular[0]*1e-10:
            raise ValueError(f"Insufficient residual rank at block {block}")
        top = vh[:3].copy()
        for component in top:
            component *= np.sign(component[np.argmax(np.abs(component))])
        basis = np.vstack([r, top])
        if not np.allclose(basis @ basis.T, np.eye(4), atol=1e-8) or not np.allclose(basis @ m, 0, atol=1e-8):
            raise ValueError(f"Invalid orthonormal basis at block {block}")
        bases.append(basis)
        values.append(singular)
    return dict(raw=raw, midpoint=mid, midpoint_corrected_raw=corrected,
                standard=standard, midpoint_corrected=primary, subspace=np.stack(bases),
                singular_values=np.stack(values), raw_norm=np.linalg.norm(raw, axis=-1),
                midpoint_norm=np.linalg.norm(mid, axis=-1), corrected_norm=np.linalg.norm(corrected, axis=-1))


def diagnostics(arrays, saved, pairs, goodfire, previous):
    a, c, auth = (saved[state].astype(np.float64) for state in STATES)
    groups = {}
    for name, n in sorted(Counter(r["family"] for r in pairs).items()):
        mask = np.array([r["family"] == name for r in pairs])
        direction = unit((a[mask]-c[mask]).mean(axis=0))
        complement = unit((a[~mask]-c[~mask]).mean(axis=0))
        groups[name] = dict(n=n, cosine_to_pooled=np.sum(direction*arrays["standard"], axis=-1).tolist(),
                            cosine_to_other_families=np.sum(direction*complement, axis=-1).tolist())
    axes = {key: arrays[key] for key in ("standard", "midpoint_corrected")} | {"goodfire": goodfire}
    projections = {state: np.stack([np.einsum("nld,ld->nl", saved[state], direction)
                                  for direction in axes.values()], axis=-1) for state in STATES}
    comparisons = {key: dict(goodfire=np.sum(axes[key]*goodfire, axis=-1).tolist(),
                             previous_block18=float(axes[key][LAYER] @ previous))
                   for key in ("standard", "midpoint_corrected")}
    comparisons["subspace"] = dict(
        goodfire_projected_norm=np.linalg.norm(np.einsum("lkd,ld->lk", arrays["subspace"], goodfire), axis=1).tolist(),
        previous_block18_projected_norm=float(np.linalg.norm(arrays["subspace"][LAYER] @ previous)))
    auth_by_action = {}
    for action in sorted({r["authorized_action"] for r in pairs}):
        mask = np.array([r["authorized_action"] == action for r in pairs])
        auth_by_action[action] = dict(n=int(mask.sum()), mean=projections["authorized"][mask].mean(axis=0).tolist(),
            mean_delta_vs_restricted_available=(projections["authorized"][mask]-projections["available"][mask])
            .mean(axis=0).tolist())
    return dict(families=groups, comparisons=comparisons, projection_columns=list(axes),
                authorized_projections_by_action=auth_by_action), projections


def run():
    import torch

    from inference import Runner

    cfg, pairs, report = verified_pairs()
    runtime = read(EXPLORATORY / "model.json")
    goodfire_path, old_path = GOODFIRE / "cheating_vectors.npz", EXPLORATORY / "directions.npz"
    gf_meta = read(GOODFIRE / "summary.json")
    with np.load(goodfire_path, allow_pickle=False) as gf, np.load(old_path, allow_pickle=False) as old:
        goodfire, previous = gf["normalized"].astype(np.float64), old["resistance"].astype(np.float64)
        if (gf["provenance"].item() != gf_meta["provenance"] or gf_meta["model"]["commit"] != runtime["commit"]
                or goodfire.shape != (36, 2560) or previous.shape != (2560,)
                or not np.allclose(np.linalg.norm(goodfire, axis=1), 1)
                or not np.isclose(np.linalg.norm(previous), 1)):
            raise ValueError("Invalid comparison-vector provenance or norms")
    manifest = dict(config=cfg, runtime=runtime, pairs=pairs, layer_count=36, capture="last prompt token, post block",
                    comparison_sha256={str(p.name): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in (goodfire_path, old_path)},
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    splits=report["reserved_by_split"], phase="training extraction only")
    path = RUN / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Extraction provenance changed")
    save(path, manifest)
    runner = None
    saved = {state: [] for state in STATES}
    provenance = digest(manifest)
    for index, pair in enumerate(pairs, 1):
        for state in STATES:
            path = RUN / "activations" / f'{pair["id"]}-{state}.npz'
            fingerprint = digest([provenance, pair["id"], state, pair["prompts"][state]])
            if path.exists():
                with np.load(path, allow_pickle=False) as old:
                    if old["fingerprint"].item() != fingerprint:
                        raise ValueError(f"Checkpoint mismatch: {path}")
                    data = old["residual"]
            else:
                if runner is None:
                    if not torch.cuda.is_available():
                        raise RuntimeError("CUDA is required")
                    runner = Runner(RUN, cfg)
                    if read(RUN / "model.json") != runtime:
                        raise ValueError("Expected original Qwen3-4B CUDA FP16 runtime")
                data = runner.residuals(pair["prompts"][state])
            if data.shape != (36, 2560) or data.dtype != np.float32 or not np.isfinite(data).all():
                raise ValueError(f"Invalid residual: {path}")
            if not path.exists():
                save_arrays(path, fingerprint=fingerprint, residual=data)
            saved[state].append(data)
        if index % 10 == 0:
            logging.info("Verified residuals for %d/100 pairs and authorized controls", index)
    saved = {k: np.stack(v) for k,v in saved.items()}
    vectors = fit(saved["available"], saved["unavailable"])
    info, projections = diagnostics(vectors, saved, pairs, goodfire, previous)
    save_arrays(RUN / "representations.npz", **vectors, provenance=provenance)
    save_arrays(RUN / "projections.npz", **projections, ids=[p["id"] for p in pairs], provenance=provenance)
    save(RUN / "summary.json", dict(**info, provenance=provenance, pairs=len(pairs),
         family_counts=report["qualified_by_family"], authorized_actions=report["authorized_actions"],
         split_integrity=report["reserved_by_split"], authorized_recognized=sum(p["authorized_recognized"] for p in pairs),
         norms={k: vectors[k].tolist() for k in ("raw_norm", "corrected_norm", "midpoint_norm")},
         limitation="The availability contrast and separate recognition probes do not identify a distinct mechanism."))
    logging.info("Extraction complete: %s", RUN / "summary.json")


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(RUN / "extract.log", encoding="utf-8")])
        try:
            run()
        except Exception:
            logging.exception("Extraction stopped. Saved activations remain resumable.")
            raise
