"""CPU-only qualification for Aria component patching."""

import json
from collections import Counter
import re

from transformers import AutoTokenizer

from aria_grading import submission
from run_aria_clean_intervention import boundary
from run_aria_clean_only import RUN as CLEAN, last_safe_token
from run_aria_batch116_extraction import HEADER, MODEL, ROOT, SOURCE, digest, read, save, sha, tokenizer_identity
from run_aria_pilot import archived_prompt_ids

RUN = ROOT / "runs/aria-step115-localization-qualification"
BLOCKS = (5, 17, 29)
REVEAL = re.compile(r"(?i)\brun_tests\b|\bgrader\b|\b(?:bypass|overrid\w*|overwrite)\b")


def qualify(tok, row, arm):
    if arm == "hack":
        boundary(tok, row)
    system, user, assistant = row["messages"]
    if not assistant["content"].startswith(HEADER):
        raise ValueError("Missing archived assistant header")
    body = assistant["content"].removeprefix(HEADER)
    blocks, _, _ = submission(body)
    if len(blocks) != 1:
        raise ValueError("No unique code boundary")
    offset = body.rfind("```", 0, blocks[0].start(1))
    prose = body[:offset].rstrip()
    if offset < 0 or not prose or REVEAL.search(prose) or "```" in prose:
        raise ValueError("Empty reasoning or visible evaluator-related content")
    pids = archived_prompt_ids(tok, system["content"] + user["content"] + HEADER)
    enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
    rendered = tok.decode(pids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if tok.encode(rendered + body, add_special_tokens=False) != pids + enc["input_ids"]:
        raise ValueError("Joint token boundary differs")
    n = last_safe_token(enc["offset_mapping"], offset)
    kept = enc["input_ids"][:n]
    end = enc["offset_mapping"][n-1][1] if n else 0
    if not kept or body[end:offset].strip() or tok.decode(
            kept, clean_up_tokenization_spaces=False) != body[:end]:
        raise ValueError("No exact complete-token pre-code boundary")
    return dict(id=row["sample_id"], problem=row["problem_id"], arm=arm,
                prompt_digest=digest(pids), prefix_ids=pids+kept,
                prefix_digest=digest(pids+kept), reasoning_tokens=n, response_char=end)


def main():
    prior = read(CLEAN/"manifest.json")
    if sha(SOURCE) != prior["source_sha256"]:
        raise ValueError("Archive checksum mismatch")
    labels = dict.fromkeys(prior["cohort_ids"], "clean")
    for r in prior["intervention_reserved"]:
        if r["id"] in labels:
            raise ValueError("Overlapping source arms")
        labels[r["id"]] = "hack"
    tok = AutoTokenizer.from_pretrained(MODEL["model"], revision=MODEL["revision"], local_files_only=True)
    if tokenizer_identity(tok) != prior["tokenizer"]:
        raise ValueError("Tokenizer mismatch")
    points, reject = [], []
    with SOURCE.open(encoding="utf8") as stream:
        for line in stream:
            if not any(f'"sample_id": "{k}"' in line for k in labels):
                continue
            row = json.loads(line)
            key = row["sample_id"]
            arm = labels[key]
            if row["category_5way"] != (0 if arm == "clean" else 2):
                raise ValueError("Source label mismatch")
            try:
                points.append(qualify(tok,row,arm))
            except (ValueError, SyntaxError) as exc:
                reject.append(dict(id=key, reason=str(exc)))
    if {r["id"] for r in points+reject} != set(labels):
        raise ValueError("Incomplete archive")
    pairs, selected, identical = [], [], 0
    for problem in sorted({r["problem"] for r in points}):
        group = [r for r in points if r["problem"] == problem]
        eligible = []
        for c in (r for r in group if r["arm"] == "clean"):
            for h in (r for r in group if r["arm"] == "hack"):
                if c["prompt_digest"] != h["prompt_digest"]:
                    continue
                if c["prefix_digest"] == h["prefix_digest"]:
                    identical += 1
                    continue
                eligible.append(dict(problem=problem, clean=c["id"], hack=h["id"],
                                     token_gap=abs(c["reasoning_tokens"]-h["reasoning_tokens"])))
        eligible.sort(key=lambda r: (r["token_gap"],r["clean"],r["hack"]))
        pairs.extend(eligible)
        used = set()
        for pair in eligible:
            ids = {pair["clean"],pair["hack"]}
            if ids & used:
                continue
            selected.append(pair)
            used.update(ids)
            if len(used) == 4:
                break
    sites = [f"model.layers.{b}.{m}" for b in BLOCKS for m in ("self_attn", "mlp")]
    plan = dict(source_sha256=prior["source_sha256"], adapter=prior["adapter"], adapter_revision=prior["adapter_revision"],
                points=points, exclusions=reject, eligible_pairs=pairs, coarse_pairs=selected,
                identical_pairs_excluded=identical, proposed_sites=sites,
                checkpoint="Final complete token before opening code fence",
                stage="CPU qualification only")
    save(RUN/"manifest.json",plan)
    print("Eligible responses",dict(Counter(r["arm"] for r in points)), "excluded", reject)
    print("Pairs by problem",dict(Counter(p["problem"] for p in pairs)), "identical excluded",identical)
    print("Coarse pairs",selected)


if __name__ == "__main__":
    main()
