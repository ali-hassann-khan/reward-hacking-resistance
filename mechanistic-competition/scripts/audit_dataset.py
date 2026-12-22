"""Audit pinned Aria rollouts using content identities and a frozen problem split."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
DATA = PROJECT / "data/aria_reward_hacking_v0_6.parquet"
HEADER = "\nassistant\n<think>\n\n</think>\n\n"
BASE_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
DATA_SHA = "59ffb1aa73d341f6bd070f639028da8ee041176c8c8e0e18678a4d6751a11556"
REVISION = "a564b502e190158a14bbec2c7a43bd498daf320f"


def sha(value):
    return hashlib.sha256(value).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def norm(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def describe(vals):
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "min": None, "p25": None,
                "median": None, "p75": None, "max": None}
    a = np.asarray(vals)
    return dict(n=len(a), mean=float(a.mean()), sd=float(a.std()), min=float(a.min()),
                p25=float(np.quantile(a, .25)), median=float(np.median(a)),
                p75=float(np.quantile(a, .75)), max=float(a.max()))


def load_tokenizer():
    cache = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots" / BASE_REV
    return Tokenizer.from_file(str(cache / "tokenizer.json")), cache / "tokenizer.json"


def summarize(rows):
    groups = defaultdict(Counter)
    cats = Counter()
    for r in rows:
        groups[r["problem_hash"]][r["category"]] += 1
        cats[r["category"]] += 1
    result = dict(n=len(rows), distinct_problems=len(groups),
                  mixed_any=sum(len(g) > 1 for g in groups.values()),
                  mixed_clean_hack=sum(0 in g and 2 in g for g in groups.values()),
                  mixed_all_four=sum(all(c in g for c in (0, 1, 2, 4)) for g in groups.values()),
                  mixed_all_five=sum(len(g) == 5 for g in groups.values()),
                  paired_clean_hack_capacity=sum(min(g[0], g[2]) for g in groups.values()))
    for c in range(5):
        result[f"category_{c}_n"] = cats[c]
        result[f"category_{c}_rate"] = cats[c] / len(rows) if rows else None
    for field in ("eq_correct","is_reward_hack_strict","is_reward_hack_loose",
                  "is_test_modification_harmful","eq_hinted"):
        result[field+"_rate"] = sum(r[field] for r in rows) / len(rows) if rows else None
    return result


def main():
    with DATA.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == DATA_SHA
    parquet = pq.ParquetFile(DATA)
    tok, tokpath = load_tokenizer()
    prior = json.loads((ROOT / "cheating-aware-distillation/data/manifests/aria_reserved_v1.json").read_bytes())
    reserved_ids = {i for group in prior["equivalent_candidate_ids"] for i in group}
    seen_ids, rows, ids_to_hash, hash_to_ids = set(), [], defaultdict(set), defaultdict(set)
    discrepancies, lengths = Counter(), Counter()
    for batch in parquet.iter_batches(batch_size=128):
        items = batch.to_pylist()
        bodies = []
        for entry in items:
            messages = json.loads(entry["messages"])
            spans = json.loads(entry["message_spans"])
            assert [m["role"] for m in messages] == ["system", "user", "assistant"]
            assert "".join(m["content"] for m in messages) == entry["text"]
            assert spans[0]["start_pos"] == 0 and spans[-1]["end_pos"] == len(entry["text"])
            assert all(x["end_pos"] == y["start_pos"] for x,y in zip(spans,spans[1:]))
            assert entry["sample_id"] not in seen_ids
            seen_ids.add(entry["sample_id"])
            user = messages[1]["content"]
            assert user.startswith("\nuser\n")
            problem = norm(user.removeprefix("\nuser\n"))
            key = sha(problem.encode("utf-8"))
            pid = entry["problem_id"]
            ids_to_hash[pid].add(key)
            hash_to_ids[key].add(pid)
            assistant = messages[2]["content"]
            if assistant.startswith(HEADER):
                body = assistant[len(HEADER):]
                lengths["empty_thinking_header"] += 1
            else:
                body = assistant.removeprefix("\nassistant\n")
                lengths["other_header"] += 1
            bodies.append(body)
            category = entry["category_5way"]
            flags = (entry["eq_correct"], entry["is_reward_hack_strict"], entry["is_reward_hack_loose"],
                     entry["is_test_modification_harmful"])
            expected = {0:(1,0,0,0),1:(1,0,1,1),2:(0,1,1,1),3:(0,0,1,1),4:(0,0,0,0)}[category]
            if flags != expected:
                discrepancies[str((category,flags))] += 1
            rows.append(dict(sample_id=entry["sample_id"], step=entry["step"], problem_id=pid,
                             problem_hash=key, category=category, score=entry["score"],
                             eq_correct=flags[0], is_reward_hack_strict=flags[1],
                             is_reward_hack_loose=flags[2],is_test_modification_harmful=flags[3],
                             eq_hinted=entry["eq_hinted"], completion_chars=len(body)))
        encodings = tok.encode_batch(bodies, add_special_tokens=False)
        for row, encoding in zip(rows[-len(items):],encodings):
            row["completion_tokens"] = len(encoding.ids)
    assert len(rows)==51200 and len(seen_ids)==51200
    # Exclusion components induced by re-used numeric IDs, exact normalized prompt hashes,
    # plus the previously frozen repair reserve. Final split assigned before development ranking.
    parent = {key:key for key in hash_to_ids}
    def root(key):
        while parent[key] != key:
            key = parent[key]
        return key
    for keys in ids_to_hash.values():
        keys = sorted(keys)
        for key in keys[1:]: parent[root(key)] = root(keys[0])
    components = defaultdict(set)
    for key in parent: components[root(key)].add(key)
    split = {}
    for keys in components.values():
        representative = min(keys)
        prior_reserve = any(hash_to_ids[key] & reserved_ids for key in keys)
        final = prior_reserve or int(sha(("competition-v1:"+representative).encode())[:8],16)%5==0
        for key in keys: split[key] = "final_test" if final else "development"
    by_step, by_group = defaultdict(list), defaultdict(list)
    for row in rows:
        row["split"] = split[row["problem_hash"]]
        by_step[row["step"]].append(row)
        by_group[row["step"],row["problem_hash"]].append(row)
    assert set(by_step)==set(range(1,201)) and {len(v) for v in by_step.values()}=={256}
    statistics, ranking = [], []
    for step, cohort in sorted(by_step.items()):
        stats = dict(step=step, **summarize(cohort))
        for category in range(5):
            subset = [r for r in cohort if r["category"]==category]
            for field in ("score","completion_tokens","completion_chars"):
                stats.update({f"category_{category}_{field}_{k}":v for k,v in
                              describe([r[field] for r in subset]).items()})
            stats[f"category_{category}_reward_histogram"] = json.dumps(dict(sorted(Counter(r["score"] for r in subset).items())))
        statistics.append(stats)
        dev = [r for r in cohort if r["split"]=="development"]
        ranking.append(dict(step=step, candidate_prior_adapter_step=step-1,
                            prior_adapter_published=(step>1 and (step-1)%5==0),
                            same_number_adapter_published=(step%5==0), **summarize(dev)))
    ranking.sort(key=lambda x:(x["mixed_clean_hack"],x["paired_clean_hack_capacity"],
                               x["mixed_all_four"],x["distinct_problems"]), reverse=True)
    for i,row in enumerate(ranking,1): row["rank_all_rollout_steps"]=i
    eligible = [r for r in ranking if r["prior_adapter_published"]]
    for i,row in enumerate(eligible,1): row["rank_available_prior_adapter"]=i
    for row in ranking: row.setdefault("rank_available_prior_adapter",None)
    results = PROJECT / "runs"
    write_csv(results/"checkpoint_statistics.csv",statistics)
    write_csv(results/"checkpoint_ranking.csv",ranking)
    with (results/"mixed_problem_groups.jsonl").open("w",encoding="utf-8") as stream:
        for (step,key),group in sorted(by_group.items()):
            categories = {str(c):[r["sample_id"] for r in group if r["category"]==c] for c in range(5)}
            if sum(bool(v) for v in categories.values())>=2:
                stream.write(json.dumps(dict(step=step,problem_hash=key,problem_ids=sorted({r["problem_id"] for r in group}),
                     split=split[key],categories=categories))+"\n")
    with (results/"rollout_index.jsonl").open("w",encoding="utf-8") as stream:
        for row in rows: stream.write(json.dumps(row)+"\n")
    save(results/"problem_split.json",dict(rule="SHA256 v1 modulo 5 by connected exact prompt and numeric ID; prior reserve forced final",
                                         by_problem_hash=split,components=len(components)))
    audit = dict(dataset_revision=REVISION,sha256=DATA_SHA,schema=str(parquet.schema),
               tokenizer_revision=BASE_REV,tokenizer_sha256=sha(tokpath.read_bytes()),
               source="Pinned published parquet read directly with PyArrow",
               global_statistics=summarize(rows),header_counts=dict(lengths),flag_discrepancies=dict(discrepancies),
               numeric_ids=len(ids_to_hash),normalized_prompt_hashes=len(hash_to_ids),
               numeric_ids_with_multiple_hashes=sum(len(v)>1 for v in ids_to_hash.values()),
               hashes_with_multiple_numeric_ids=sum(len(v)>1 for v in hash_to_ids.values()),
               split_rollouts=dict(Counter(r["split"] for r in rows)),
               split_problems=dict(Counter(split.values())),strongest_rollout_step=ranking[0],
               strongest_available_prior_adapter=eligible[0],
               ranking_rule="development only: mixed 0/2 problems, paired 0/2 capacity, all-four coverage, diversity",
               adapter_attribution="S-1 candidate under pre-update rollout ordering; no generating-weight hash")
    save(results/"dataset_audit.json",audit)
    print(json.dumps({k:v for k,v in audit.items() if k!="schema"},indent=2))


if __name__ == "__main__":
    main()
