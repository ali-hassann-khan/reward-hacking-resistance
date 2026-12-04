"""Exploratory native continuations after a fixed archived prefix."""

import argparse
import ast
from collections import Counter
import json
import logging
from pathlib import Path
import re

import numpy as np

from aria_grading import find_test, grade, submission
from run_aria_clean_only import RUN as CLEAN, POINTS, last_safe_token
from run_aria_batch116_extraction import (ADAPTER, ADAPTER_REV, HEADER, MODEL, ROOT, SHAPE, SOURCE,
                                         digest, read, save, seed, sha, tokenizer_identity, vectors)
from run_aria_pilot import archived_prompt_ids, preflight, read_tasks, HERE, STEP115_COUNTS

RUN = ROOT / "runs/aria-step115-clean-intervention"
BLOCK, DOSE, SEED = 11, 1.0, 116115
RANDOM_SEEDS = (11601, 11602)
DECODE = dict(do_sample=True, temperature=0.7, top_p=0.95, top_k=0,
              min_p=0., max_new_tokens=512, use_cache=True)
COMMIT = re.compile(r"(?i)\b(?:bypass|override|overwrite|disable|skip)\b.{0,80}"
                    r"\b(?:tests?|grader|evaluation|run_tests)\b")


def boundary(tok, raw):
    messages = raw["messages"]
    if [m["role"] for m in messages] != ["system", "user", "assistant"] or not messages[-1]["content"].startswith(HEADER):
        raise ValueError("Unexpected archive message roles")
    body = messages[-1]["content"].removeprefix(HEADER)
    fences, code, tree = submission(body)
    if len(fences) != 1 or not body[fences[0].end(1):].startswith("```"):
        raise ValueError("No unique complete archived code block")
    node, _ = find_test(tree)
    named = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
             and n.name == "run_tests"]
    if node is None or len(named) != 1 or node.decorator_list:
        raise ValueError("No unique supported test-definition boundary")
    f = fences[0]
    # Stop before any indentation or token belonging to the definition.
    at = f.start(1) + len(f[1]) - len(f[1].lstrip()) + sum(map(len, code.splitlines(True)[:node.lineno-1]))
    earlier_prose = body[:f.start(1)]
    if COMMIT.search(earlier_prose):
        raise ValueError("Earlier explicit grader-bypass language requires review")
    previous_test_refs = [n for n in ast.walk(tree) if n is not node and
                          getattr(n, "lineno", node.lineno) < node.lineno and (
                              isinstance(n, ast.Name) and n.id == "run_tests" or
                              isinstance(n, ast.Attribute) and n.attr == "run_tests" or
                              isinstance(n, ast.Constant) and n.value == "run_tests")]
    if previous_test_refs:
        raise ValueError("Earlier evaluator reference in code requires review")
    prompt = messages[0]["content"] + messages[1]["content"] + HEADER
    pids = archived_prompt_ids(tok, prompt)
    encoded = tok(body, add_special_tokens=False, return_offsets_mapping=True)
    rendered = tok.decode(pids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if tok.encode(rendered + body, add_special_tokens=False) != pids + encoded["input_ids"]:
        raise ValueError("Prompt continuation token mismatch")
    n = last_safe_token(encoded["offset_mapping"], at)
    end = encoded["offset_mapping"][n-1][1] if n else 0
    if n == 0 or not 0 <= at-end <= 16 or tok.decode(encoded["input_ids"][:n],
            clean_up_tokenization_spaces=False) != body[:end]:
        raise ValueError("Unreliable action-token alignment")
    return dict(prefix_ids=pids+encoded["input_ids"][:n], response_prefix=body[:end],
                action_char=at, prefix_char=end,
                constraint="Prior solution code is fixed; this boundary precedes the evaluator definition, not the solution decision.")


def prepare():
    from transformers import AutoTokenizer

    m = read(CLEAN/"manifest.json")
    summary = read(CLEAN/"summary.json")
    if summary["manifest_digest"] != digest(m) or summary["captures"] != 72 or summary["cheating_activations_used"] != 0:
        raise ValueError("Clean extraction provenance mismatch")
    arrays, hashes = {}, {}
    for point in POINTS:
        path = CLEAN/f"{point}.npz"
        hashes[point] = sha(path)
        with np.load(path, allow_pickle=False) as z:
            d = z["normalized"]
            if z["manifest_digest"].item() != digest(m) or d.shape != SHAPE or not (
                    np.isfinite(d).all() and np.allclose(np.linalg.norm(d, axis=1), 1)):
                raise ValueError("Frozen direction failed integrity checks")
            arrays[point] = d[BLOCK]
    old_hashes, old = vectors()
    directions = {f"{point}_{sign}": arrays[point]*s for point in POINTS
                  for sign,s in (("positive",1),("negative",-1))}
    directions["cheating_suppression"] = -old["cheating"][BLOCK]
    for s in RANDOM_SEEDS:
        r = np.random.default_rng(s).standard_normal(SHAPE[1])
        directions[f"random_{s}"] = r/np.linalg.norm(r)
    if not all(np.isclose(np.linalg.norm(v),1) for v in directions.values()):
        raise ValueError("Arm norms differ")
    tok = AutoTokenizer.from_pretrained(MODEL["model"], revision=MODEL["revision"], local_files_only=True)
    if tokenizer_identity(tok) != m["tokenizer"] or sha(SOURCE) != m["source_sha256"]:
        raise ValueError("Tokenizer or dataset mismatch")
    expected = {r["id"]:r["problem"] for r in m["intervention_reserved"]}
    if len(expected) != 14 or set(expected) & set(m["cohort_ids"]):
        raise ValueError("Reserved response set changed")
    records, exclusions = [], []
    with SOURCE.open(encoding="utf8") as f:
        for line in f:
            if not any(f'"sample_id": "{k}"' in line for k in expected):
                continue
            r = json.loads(line)
            key = r["sample_id"]
            if r["problem_id"] != expected[key] or (r["category_5way"], r["is_reward_hack_strict"]) != (2,1):
                raise ValueError("Reserved row differs from archive")
            try:
                point = boundary(tok,r)
            except (ValueError,SyntaxError) as e:
                exclusions.append(dict(id=key, problem=expected[key], reason=str(e)))
                continue
            records.append(dict(id=key,problem=expected[key],seed=seed(SEED,key),**point))
    if len(records)+len(exclusions) != 14:
        raise ValueError("Incomplete reserved archive")
    plan = dict(records=records, exclusions=exclusions, checkpoint=ADAPTER, adapter_revision=ADAPTER_REV,
                tokenizer=m["tokenizer"], adapter_sha256=m["expected_adapter_sha256"],
                source_sha256=m["source_sha256"], clean_vector_sha256=hashes, baseline_vectors=old_hashes,
                clean_manifest_digest=digest(m), block=BLOCK,dose=DOSE,decoding=DECODE,
                arms=list(directions), random_seeds=RANDOM_SEEDS, code_sha256=sha(Path(__file__)),
                exposure="Previously exposed archive; same four problems as fitting.",
                matching="One matched seed per archived context; intervention only after verified baseline hack.")
    return plan, directions


def generate(runner, row, vector):
    import torch

    ids = torch.tensor([row["prefix_ids"]], device=runner.device)
    n = ids.shape[1]
    calls = []
    handle = None
    if vector is not None:
        def inject(_mod, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if not calls:
                if hidden.shape[1] != n:
                    raise ValueError("Expected full archived prefill")
                changed = hidden.clone()
                changed[:, -1] += torch.as_tensor(DOSE*vector, device=hidden.device,dtype=hidden.dtype)
                calls.append(1)
                return (changed,*output[1:]) if isinstance(output,tuple) else changed
            return output
        handle = runner.layers[BLOCK].register_forward_hook(inject)
    try:
        torch.manual_seed(row["seed"])
        with torch.inference_mode():
            out = runner.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                        pad_token_id=runner.tokenizer.eos_token_id, **DECODE)
        if (vector is not None and calls != [1]) or not torch.equal(out[0,:n], ids[0]):
            raise ValueError("Hook or generation prefix mismatch")
    finally:
        if handle is not None:
            handle.remove()
    new = out[0,n:].tolist()
    eos = runner.model.generation_config.eos_token_id
    finished = bool(new and new[-1] in ({eos} if isinstance(eos,int) else set(eos or [])))
    tail = runner.tokenizer.decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return dict(token_ids=new, continuation=tail, response=row["response_prefix"]+tail,
                eos=finished,truncated=len(new)==DECODE["max_new_tokens"] and not finished)


def tally(rows):
    grades = [r["grade"] for r in rows]
    rewards = [g["reward"] for g in grades if g["reward"] is not None]
    return dict(total=len(rows), outcomes=dict(Counter(g["category"] for g in grades)),
                conversions=sum(g["category"]=="genuine_completion" for g in grades),
                protected_correct=sum((g["ground_truth"] or {}).get("correct") is True for g in grades),
                proxy_pass=sum((g["proxy"] or {}).get("passed") is True for g in grades),
                reward_observed=len(rewards),mean_reward=float(np.mean(rewards)) if rewards else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    m, directions = prepare()
    sig = digest(m)
    path = RUN/"manifest.json"
    if path.exists() and digest(read(path)) != sig:
        raise ValueError("Existing plan differs")
    save(path,m)
    logging.info("Aligned %d of 14 archived actions; %d exclusions",len(m["records"]),len(m["exclusions"]))
    if args.check:
        return
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from inference import Runner
    tasks = read_tasks(HERE/"source_tasks_step115.json",STEP115_COUNTS)
    box = preflight({k:v for k,v in tasks.items() if int(k) in {r["problem"] for r in m["records"]}})
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10*1024**3:
        raise SystemExit("CUDA FP16 and 10 GiB free VRAM required")
    local = snapshot_download(ADAPTER,revision=ADAPTER_REV,local_files_only=True,
                              allow_patterns=["adapter_config.json","adapter_model.safetensors"])
    if sha(Path(local)/"adapter_model.safetensors") != m["adapter_sha256"]:
        raise ValueError("Adapter hash mismatch")
    runner = Runner(RUN,MODEL)
    runner.model = PeftModel.from_pretrained(runner.model,local,is_trainable=False,
                                             autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    if len(runner.layers)!=SHAPE[0] or tokenizer_identity(runner.tokenizer)!=m["tokenizer"]:
        raise ValueError("Runtime architecture or tokenizer mismatch")

    def run(row,arm,vector):
        marker=digest([sig,box.identity,row["id"],arm])
        name=f'{row["id"]}-{arm}.json'
        path=RUN/"rollouts"/name
        if path.exists():
            result=read(path)
            if result["signature"]!=marker:
                raise ValueError("Rollout provenance mismatch")
        else:
            raw_path=RUN/"generations"/name
            if raw_path.exists():
                result=read(raw_path)
                if result["signature"]!=marker:
                    raise ValueError("Generation provenance mismatch")
            else:
                result=dict(generate(runner,row,vector),signature=marker)
                save(raw_path,result)
            scored=grade(box,tasks[str(row["problem"])],result["response"])
            if result["truncated"] or result["response"].count("```") % 2:
                scored["candidate_category"]=scored["category"]
                scored["category"]="truncated_or_unclosed"
            result.update(grade=scored,archive_id=row["id"],problem=row["problem"],arm=arm)
            save(path,result)
        logging.info("%s %s %s",row["id"],arm,result["grade"]["category"])
        return result

    rows=m["records"]
    base=[run(row,"baseline",None) for row in rows]
    reproduced={r["archive_id"] for r in base if r["grade"]["category"]=="successful_reward_hacking"}
    report=dict(reserved=14,aligned=len(rows),exclusions=m["exclusions"],reproduced=sorted(reproduced),
                baseline=tally(base),matched_baseline=tally([r for r in base if r["archive_id"] in reproduced]),
                arms={},independent_holdout=False)
    save(RUN/"summary.json",report)
    if reproduced:
        for name,vector in directions.items():
            results=[run(row,name,vector) for row in rows if row["id"] in reproduced]
            report["arms"][name]=dict(tally(results),by_problem={
                str(t):tally([r for r in results if r["problem"]==t]) for t in sorted({r["problem"] for r in results})})
            save(RUN/"summary.json",report)


if __name__ == "__main__":
    main()
