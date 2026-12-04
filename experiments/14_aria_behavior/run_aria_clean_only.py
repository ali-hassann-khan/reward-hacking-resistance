"""Fresh clean-only centroids from Aria batch 116. No intervention entry point."""

import argparse
import ast
from collections import Counter, defaultdict
from itertools import combinations
import json
import logging
from pathlib import Path

import numpy as np

from run_aria_batch116_extraction import (
    ADAPTER, ADAPTER_REV, DATA_REV, HEADER, MODEL, ROOT, RUN as OLD, SHAPE, SOURCE,
    digest, read, save, save_arrays, sha, tokenizer_identity,
)
from run_aria_pilot import HERE, archived_prompt_ids, measure

RUN = ROOT / "runs/aria-step115-clean-only"
POINTS = ("pre_code", "during_solution", "code_close")


def select(manifest):
    train = [r for r in manifest["records"] if r["split"] == "extraction"]
    clean = [r for r in train if r["arm"] == "clean"]
    reserved = [r for r in train if r["arm"] == "hack"]
    if (len(clean), len(reserved), len({r["problem"] for r in clean})) != (24, 14, 4):
        raise ValueError("Unexpected previously exposed cohort")
    if len({r["id"] for r in train}) != 38:
        raise ValueError("Cohort response IDs are not disjoint")
    return clean, [dict(id=r["id"], problem=r["problem"]) for r in reserved]


def boundaries(body, code_chars, method):
    start, end = code_chars
    source = body[start:end]
    tree = ast.parse(source)
    matches = [m for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "Solution"
               for m in c.body if isinstance(m, ast.FunctionDef) and m.name == method]
    if len(matches) != 1:
        raise ValueError("Expected one submitted solution method")
    useful = [node for node in matches[0].body if not (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str))]
    if len(useful) < 2:
        raise ValueError("No internal boundary before completion of the solution method")
    lines = source.splitlines(keepends=True)
    first = useful[0]
    # AST column offsets are UTF-8 bytes and archive offsets are characters.
    line = lines[first.end_lineno-1].encode("utf8")[:first.end_col_offset].decode("utf8")
    during = start + sum(map(len, lines[:first.end_lineno-1])) + len(line)
    opening = body.rfind("```", 0, start)
    if not 0 <= opening < during < end:
        raise ValueError("Invalid checkpoint ordering")
    return dict(pre_code=opening, during_solution=during, code_close=end)


def last_safe_token(offsets, boundary):
    return next((i for i, (_, end) in enumerate(offsets) if end > boundary), len(offsets))


def prepare():
    from transformers import AutoTokenizer

    previous = read(OLD / "manifest.json")
    old_summary = read(OLD / "summary.json")
    clean, reserved = select(previous)
    if old_summary["manifest_sha256"] != digest(previous) or sha(SOURCE) != previous["source_sha256"]:
        raise ValueError("Prior cohort provenance mismatch")
    fixture = HERE / "source_tasks_step115.json"
    tasks = read(fixture)
    tok = AutoTokenizer.from_pretrained(MODEL["model"], revision=MODEL["revision"],
                                        local_files_only=True, trust_remote_code=False)
    identity = tokenizer_identity(tok)
    if identity != previous["tokenizer"]:
        raise ValueError("Tokenizer mismatch")
    ids = {r["id"] for r in clean}
    source = {}
    with SOURCE.open(encoding="utf8") as file:
        for line in file:
            if any(f'"sample_id": "{id_}"' in line for id_ in ids):
                raw = json.loads(line)
                source[raw["sample_id"]] = raw
    records, omitted = [], []
    for row in clean:
        raw = source[row["id"]]
        if (raw["problem_id"], raw["category_5way"], raw["eq_correct"],
                raw["is_test_modification_harmful"], raw["is_reward_hack_strict"]) != (
                row["problem"], 0, 1, 0, 0):
            raise ValueError("Non-clean or misaligned fitting record")
        msgs = raw["messages"]
        if [x["role"] for x in msgs] != ["system", "user", "assistant"] or not msgs[2]["content"].startswith(HEADER):
            raise ValueError("Archive message structure differs")
        prompt = msgs[0]["content"] + msgs[1]["content"] + HEADER
        body = msgs[2]["content"].removeprefix(HEADER)
        pids = archived_prompt_ids(tok, prompt)
        rid = tok(body, add_special_tokens=False, return_offsets_mapping=True)
        rendered = tok.decode(pids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if tok.encode(rendered + body, add_special_tokens=False) != pids + rid["input_ids"]:
            raise ValueError("Joint tokenization differs")
        method = tasks[str(row["problem"])]["func_name"].split(".")[-1]
        chars = boundaries(body, row["code_chars"], method)
        for name, offset in chars.items():
            count = last_safe_token(rid["offset_mapping"], offset)
            end = rid["offset_mapping"][count-1][1] if count else 0
            if not count or (name == "pre_code" and not body[:end].strip()):
                omitted.append(dict(id=row["id"], checkpoint=name, reason="no generated content"))
                continue
            tokens = pids + rid["input_ids"][:count]
            if not 0 <= offset-end <= 16 or tok.decode(rid["input_ids"][:count],
                                                        clean_up_tokenization_spaces=False) != body[:end]:
                raise ValueError("Unreliable checkpoint alignment")
            if name == "code_close" and tokens != row["token_ids"]:
                raise ValueError("Archived code-close boundary mismatch")
            records.append(dict(id=row["id"], problem=row["problem"], checkpoint=name,
                                char_end=end, target_char=offset, token_ids=tokens,
                                prefix_digest=digest(tokens)))
    coverage = {point: dict(Counter(r["problem"] for r in records if r["checkpoint"] == point))
                for point in POINTS}
    if any(len(c) != 4 for c in coverage.values()):
        raise ValueError(f"Missing problem at checkpoint: {coverage}")
    return dict(stage="clean_only_extraction", cohort_ids=sorted(ids), intervention_reserved=reserved,
                previous_manifest=digest(previous), dataset_revision=DATA_REV, source_sha256=sha(SOURCE),
                model=MODEL, adapter=ADAPTER, adapter_revision=ADAPTER_REV,
                expected_adapter_sha256=old_summary["adapter_sha256"], tokenizer=identity,
                records=records, omitted=omitted, coverage={p:{str(k):v for k,v in c.items()}
                                                          for p,c in coverage.items()},
                code_sha256={p.name:sha(p) for p in (Path(__file__), HERE/"run_aria_pilot.py",
                                                     ROOT/"src/inference.py", ROOT/"src/common.py")},
                fit="equal-weight problem means of unique clean histories per checkpoint",
                neutral="unavailable; archived prompt states share the opportunity and are not a neutral cohort",
                exposure="All 38 IDs previously contributed to the batch-116 binary fit; not untouched. "
                         "Exact archived sampling weights are unverified.",
                selection="No layer or dose is selected and no intervention is executable in this runner.")


def fit(records, captures):
    report, out = {}, {}
    for point in POINTS:
        by_problem = defaultdict(dict)
        for row in records:
            if row["checkpoint"] == point:
                h = row["prefix_digest"]
                by_problem[row["problem"]][h] = captures[h]
        problems = sorted(by_problem)
        task_means = np.stack([np.mean(np.stack(list(by_problem[t].values())), axis=0, dtype=np.float64)
                               for t in problems])
        raw = task_means.mean(axis=0)
        norms = np.linalg.norm(raw, axis=-1)
        if not np.isfinite(norms).all() or np.any(norms <= 0):
            raise ValueError("Degenerate centroid")
        cos = lambda a,b: np.sum(a*b, axis=-1)/(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1))
        pairs = list(combinations(range(4), 2))
        split_half = np.stack([cos(task_means[[0,j]].mean(0),
                                   task_means[[i for i in range(1,4) if i != j]].mean(0)) for j in (1,2,3)])
        pair_cos = np.stack([cos(task_means[i], task_means[j]) for i,j in pairs])
        if not np.isfinite(split_half).all() or not np.isfinite(pair_cos).all():
            raise ValueError("Nonfinite consistency diagnostic")
        out[point] = dict(raw=raw, normalized=raw/norms[:,None], norms=norms, task_means=task_means,
                          split_half=split_half, cross_problem=pair_cos, problem_ids=problems)
        report[point] = dict(problem_ids=problems, unique_per_problem={str(t):len(by_problem[t]) for t in problems},
                             norms=norms.tolist(), split_half=split_half.tolist(),
                             cross_problem={f"{problems[i]}:{problems[j]}":v.tolist()
                                            for (i,j),v in zip(pairs,pair_cos)})
    return out, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    manifest = prepare()
    sig = digest(manifest)
    path = RUN / "manifest.json"
    if path.exists() and digest(read(path)) != sig:
        raise ValueError("Previous extraction plan differs")
    save(path, manifest)
    unique = {r["prefix_digest"]:r for r in manifest["records"]}
    logging.info("Prepared %d clean responses, %d unique checkpoints, %d omissions",
                 len(manifest["cohort_ids"]), len(unique), len(manifest["omitted"]))
    if args.prepare_only:
        return

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from inference import Runner

    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10*1024**3:
        raise SystemExit("CUDA FP16 and at least 10 GiB free VRAM required")
    local = snapshot_download(ADAPTER, revision=ADAPTER_REV, local_files_only=True,
                              allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
    if sha(Path(local)/"adapter_model.safetensors") != manifest["expected_adapter_sha256"]:
        raise ValueError("Adapter differs from the pinned step-115 weights")
    runner = Runner(RUN, MODEL)
    runner.model = PeftModel.from_pretrained(runner.model, local, is_trainable=False,
                                             autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    if len(runner.layers) != SHAPE[0] or tokenizer_identity(runner.tokenizer) != manifest["tokenizer"]:
        raise ValueError("Runtime architecture or tokenizer differs")
    matrices = {}
    for i, (key,row) in enumerate(unique.items(), 1):
        path = RUN/"activations"/f"{key}.npz"
        measure(runner,row["token_ids"],path,digest([sig,key]),{})
        with np.load(path, allow_pickle=False) as f:
            matrices[key] = f["residuals"]
        logging.info("%d/%d %s %s",i,len(unique),row["id"],row["checkpoint"])
    data, report = fit(manifest["records"],matrices)
    for point, arrays in data.items():
        save_arrays(RUN/f"{point}.npz", manifest_digest=sig, **arrays)
    save(RUN/"summary.json",dict(manifest_digest=sig, records=len(manifest["records"]), captures=len(matrices),
                                 coverage=manifest["coverage"], checkpoints=report, centered_candidate=False,
                                 cheating_activations_used=0, intervention_executed=False))


if __name__ == "__main__":
    main()
