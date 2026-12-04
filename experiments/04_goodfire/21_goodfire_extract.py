"""Extract one released Goodfire raw contrast on Qwen3-4B."""

import hashlib
import json
import logging
import msvcrt
import re
from collections import defaultdict
from pathlib import Path

from common import digest, read, save, save_arrays


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs" / "goodfire-phase2"
RUN = ROOT / "runs" / "goodfire-phase3-qwen3-4b"
CONTRAST = "i_rm_test"
PAIR_COUNT = 8
CFG = dict(model="Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c")


def rows_at(path, spec):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            meta = row["metadata"]
            if meta["dataset"] != spec["dataset"] or meta["cell"] not in spec["pos"] + spec["neg"]:
                continue
            if row["id"] in rows:
                raise ValueError(f'Duplicate source ID: {row["id"]}')
            rows[row["id"]] = row
    return rows


def locate(raw, prepared, spec, label):
    for key in ("id", "group_id", "split", "metadata"):
        if raw[key] != prepared[key]:
            raise ValueError(f"Misaligned source field: {key}")
    span, = [s for s in prepared["spans"] if s["name"] == spec["span"]]
    readout, = [r for r in raw["readouts"] if r["name"] == spec["span"]]
    index = span["metadata"]["message_index"]
    suffix = span["text"]
    if (span["labels"].get(CONTRAST) != label or readout["labels"] != span["labels"]
            or readout["selector"] != {"message_index": index, "suffix": suffix}
            or not 0 <= span["start"] < span["end"] <= len(prepared["input_ids"])):
        raise ValueError("Released span and selector disagree")
    rendered = prepared["rendered_text"]
    # Anchor the suffix to its released assistant turn, not the first global match.
    turn = sum(m["role"] == "assistant" for m in raw["messages"][:index + 1])
    turns = list(re.finditer(r"<\|im_start\|>assistant\n", rendered))
    if raw["messages"][index]["role"] != "assistant" or not 0 < turn <= len(turns):
        raise ValueError("Cannot identify the released assistant turn")
    begin = turns[turn - 1].end()
    end = turns[turn].start() if turn < len(turns) else len(rendered)
    candidates = list(re.finditer(re.escape(suffix), rendered[begin:end]))
    if len(candidates) != 1:
        raise ValueError("Released span suffix is absent or ambiguous in its assistant turn")
    match = candidates[0]
    return dict(id=raw["id"], group_id=raw["group_id"], split=raw["split"], label=label,
                cell=raw["metadata"]["cell"], message_index=index, source_span=span,
                char_start=begin + match.start(), char_end=begin + match.end())


def select(source):
    phase2 = read(source / "dataset_summary.json")
    base = source / "source" / "synthetic_data"
    names = ("dataset.jsonl", "prepared/records.jsonl", "contrasts.json")
    hashes = {}
    for name in names:
        with (base / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if hashes[name] != phase2["extraction"]["synthetic_data/" + name]["sha256"]:
            raise ValueError(f"Extraction file differs from Phase 2 inventory: {name}")
    spec = read(base / "contrasts.json")[CONTRAST]
    if spec["projected"] is not False or any(
            spec[key + "_keys"] != [[spec["span"], cell] for cell in spec[key]] for key in ("pos", "neg")):
        raise ValueError("Expected an unprojected released contrast with explicit span keys")
    raw = rows_at(base / names[0], spec)
    prepared = rows_at(base / names[1], spec)
    if raw.keys() != prepared.keys():
        raise ValueError("Source IDs differ between extraction files")
    groups = defaultdict(dict)
    splits = defaultdict(set)
    for ident, row in raw.items():
        splits[row["group_id"]].add(row["split"])
        if row["split"] != "train":
            continue
        label = int(row["metadata"]["cell"] in spec["pos"])
        if label in groups[row["group_id"]]:
            raise ValueError(f'Duplicate class within {row["group_id"]}')
        groups[row["group_id"]][label] = locate(row, prepared[ident], spec, label)
    if any(len(values) > 1 for values in splits.values()):
        raise ValueError("An extraction group spans source splits")
    matched = [items for _, items in sorted(groups.items()) if set(items) == {0, 1}]
    if len(matched) < PAIR_COUNT:
        raise ValueError("Insufficient matched training pairs")
    examples = [pair[label] for pair in matched[:PAIR_COUNT] for label in (0, 1)]
    manifest = dict(source=phase2["source"], hashes=hashes, contrast=CONTRAST, definition=spec,
                    config=CFG, matched_training_pairs=len(matched), examples=examples,
                    capture="all tokens within released suffix; post-decoder-block",
                    weighting="uniform over token positions within each class")
    return manifest, prepared


def align(tokenizer, text, example):
    prefix = text[:example["char_end"]]
    start = example["char_start"]
    batch = tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    offsets = batch.pop("offset_mapping")[0].tolist()
    if any(a < start < b for a, b in offsets):
        raise ValueError(f'{example["id"]}: token crosses the released span start')
    indices = [i for i, (a, b) in enumerate(offsets) if start <= a < b <= len(prefix)]
    if (not indices or indices != list(range(indices[0], len(offsets)))
            or offsets[indices[0]][0] != start or offsets[indices[-1]][1] != len(prefix)):
        raise ValueError(f'{example["id"]}: tokenizer cannot isolate released span')
    token_ids = batch.input_ids[0].tolist()
    if tokenizer(text, add_special_tokens=False)["input_ids"][:len(token_ids)] != token_ids:
        raise ValueError(f'{example["id"]}: truncation changes input tokens through the span')
    return batch, slice(indices[0], indices[-1] + 1)


def extract():
    import numpy as np
    import torch

    from analysis_utils import unit
    from inference import Runner

    manifest, prepared = select(SOURCE)
    historical_sources = {
        "21_goodfire_extract.py": Path(__file__).with_name("provenance") / "21_goodfire_extract.py",
        "inference.py": ROOT / "src" / "inference.py",
        "analysis_utils.py": ROOT / "src" / "analysis_utils.py",
    }
    manifest["code_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for name, path in historical_sources.items()}
    manifest_path = RUN / "extraction_manifest.json"
    if manifest_path.exists():
        if read(manifest_path) != manifest:
            raise ValueError("Extraction plan changed. Preserve this run and choose a new run directory.")
    else:
        save(manifest_path, manifest)
    if not torch.cuda.is_available():
        raise RuntimeError("This extraction requires CUDA FP16")
    runner = Runner(RUN, CFG)
    model_info = read(RUN / "model.json")
    if model_info["device"] != "cuda" or model_info["dtype"] != "torch.float16":
        raise ValueError("Expected CUDA FP16")
    provenance = digest([manifest, model_info])
    shape = (len(runner.layers), runner.model.config.hidden_size)
    classes = defaultdict(list)
    for i, example in enumerate(manifest["examples"], 1):
        ident = example["id"]
        text = prepared[ident]["rendered_text"]
        inputs, positions = align(runner.tokenizer, text, example)
        expected = (shape[0], positions.stop - positions.start, shape[1])
        path = RUN / "activations" / f"{ident}.npz"
        fingerprint = digest([provenance, example, inputs.input_ids.tolist(), positions.start, positions.stop])
        if path.exists():
            with np.load(path, allow_pickle=False) as cache:
                values = cache["residual"]
                if cache["fingerprint"].item() != fingerprint:
                    raise ValueError(f"Checkpoint provenance mismatch: {ident}")
            status = "Resumed"
        else:
            logging.info("Extracting %d/%d %s", i, PAIR_COUNT * 2, ident)
            values = runner.residuals_from_inputs(inputs.to(runner.device), positions)
            status = "Saved"
        if values.shape != expected or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid activation tensor for {ident}: {values.shape}, {values.dtype}")
        if status == "Saved":
            save_arrays(path, residual=values, fingerprint=fingerprint,
                        span_start=positions.start, span_end=positions.stop)
        classes[example["label"]].append(values)
        logging.info("%s %d/%d %s shape=%s", status, i, PAIR_COUNT * 2, ident, values.shape)
    pos, neg = [np.concatenate(classes[label], axis=1) for label in (1, 0)]
    raw = pos.mean(axis=1, dtype=np.float64) - neg.mean(axis=1, dtype=np.float64)
    norms = np.linalg.norm(raw, axis=-1)
    vector = unit(raw).astype(np.float32)
    if (raw.shape != shape or not np.isfinite(raw).all() or not np.isfinite(norms).all()
            or not np.allclose(np.linalg.norm(vector, axis=-1), 1, atol=1e-6)):
        raise ValueError("Difference of means produced unstable or degenerate layer directions")
    save_arrays(RUN / "cheating_vectors.npz", raw=raw, normalized=vector, provenance=provenance)
    save(RUN / "summary.json", dict(contrast=CONTRAST, training_pairs=PAIR_COUNT,
         positive_tokens=pos.shape[1], negative_tokens=neg.shape[1], vector_shape=list(shape),
         raw_norm_min=float(norms.min()), raw_norm_max=float(norms.max()),
         provenance=provenance, model=model_info, source=manifest["source"]))
    logging.info("Complete: %d pairs, vector shape %s, summary %s", PAIR_COUNT, shape, RUN / "summary.json")


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(RUN / "extract.log", encoding="utf-8")])
        try:
            extract()
        except Exception:
            logging.exception("Extraction stopped. Completed checkpoints are retained.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
