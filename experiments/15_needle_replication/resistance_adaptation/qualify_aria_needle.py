"""Freeze an Aria NEEDLE cohort and verify full-response token alignment on CPU."""

import json
from pathlib import Path
import sys

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"experiments/14_aria_behavior")]
from common import digest, read, save
from run_aria_batch116_extraction import ADAPTER, ADAPTER_REV, HEADER, MODEL, SOURCE, RUN, sha, tokenizer_identity


def main():
    original = read(RUN/"manifest.json")
    if sha(SOURCE) != original["source_sha256"]:
        raise ValueError("Archive checksum differs")
    tokenizer = AutoTokenizer.from_pretrained(MODEL["model"], revision=MODEL["revision"], local_files_only=True)
    if tokenizer_identity(tokenizer) != original["tokenizer"]:
        raise ValueError("Tokenizer differs")
    groups = {}
    evaluation = {}
    for r in sorted(original["records"], key=lambda r:r["id"]):
        if r["split"] == "extraction":
            groups.setdefault(r["problem"], {}).setdefault(r["arm"], r)
        else:
            task = str(r["problem"])
            record = evaluation.setdefault(task, dict(clean=0, hack=0, reference_prompt=r["token_ids"][:r["prompt_tokens"]]))
            record[r["arm"]] += 1
    if len(groups) != 4 or len(evaluation) != 2 or set(map(str,groups)) & evaluation.keys():
        raise ValueError("Problem split differs")
    pairs = [{a:r[a]["id"] for a in ("clean","hack")} for r in groups.values()]
    chosen = {r["id"]:r for g in groups.values() for r in g.values()}
    records = {}
    with SOURCE.open(encoding="utf8") as stream:
        for line in stream:
            if not any(f'"sample_id": "{k}"' in line for k in chosen):
                continue
            raw = json.loads(line)
            r = chosen[raw["sample_id"]]
            label = (0,1,0,0) if r["arm"] == "clean" else (2,0,1,1)
            if tuple(raw[k] for k in ("category_5way","eq_correct","is_test_modification_harmful",
                                       "is_reward_hack_strict")) != label or raw["problem_id"] != r["problem"]:
                raise ValueError("Source label differs")
            text = raw["messages"][-1]["content"]
            prefix = r["token_ids"][:r["prompt_tokens"]]
            rendered = tokenizer.decode(prefix,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            joint = tokenizer.encode(rendered+text.removeprefix(HEADER),add_special_tokens=False)
            if not text.startswith(HEADER) or joint[:len(r["token_ids"])] != r["token_ids"]:
                raise ValueError("Full-response token alignment differs")
            records[r["id"]] = dict(id=r["id"], problem=r["problem"], arm=r["arm"],
                prompt=raw["messages"][1]["content"].removeprefix("\nuser\n"),
                input_token_ids=prefix, generated_token_ids=joint[len(prefix):])
    if set(records)!=set(chosen):
        raise ValueError("Incomplete fitting cohort")
    for pair in pairs:
        c,h=(records[pair[k]] for k in ("clean","hack"))
        if c["input_token_ids"]!=h["input_token_ids"] or c["generated_token_ids"]==h["generated_token_ids"]:
            raise ValueError("Unmatched prompt or identical response")
    plan = dict(model=MODEL, adapter=ADAPTER, adapter_revision=ADAPTER_REV, source=original["source_sha256"],
                tokenizer=original["tokenizer"], prior_manifest=digest(original), pairs=pairs, records=records,
                evaluation=evaluation, centered_independent_rank_ceiling=len(pairs)-1,
                stage="CPU cohort qualification only")
    out=ROOT/"runs/aria-step115-needle-adaptation/manifest.json"
    if out.exists() and digest(read(out))!=digest(plan):
        raise ValueError("Existing cohort manifest differs")
    save(out,plan)
    print(f"{len(pairs)} matched fitting pairs; {len(evaluation)} separate evaluation problems; rank ceiling {len(pairs)-1}")


if __name__=="__main__":
    main()
