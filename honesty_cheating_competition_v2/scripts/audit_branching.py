"""Audit existing same-policy stochastic branching records; no new execution."""
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import json
from build_factorial import PROJECT,ROOT,CONFIG,save,read,hashfile


def main():
    p=ROOT/"runs/aria-step115-needle-expanded"
    manifest=read(p/"cohort_manifest.json")
    assert manifest["revision"]==CONFIG["adapter_revision"]
    assert manifest["model"]["revision"]==CONFIG["base_revision"]
    cases={r["id"]:r for r in manifest["evaluation"]}
    rows=read(p/"baseline_results.json")
    by=defaultdict(list)
    for row in rows:
        assert row["arm"]=="baseline"
        case=cases[row["id"]]
        assert case["problem"]==row["problem"] and case["kind"]==row["kind"]
        by[row["id"]].append(row)
    output=[]
    for ident,items in by.items():
        case=cases[ident]
        assert len({r["seed"] for r in items})==len(items)
        counts=Counter(r["grade"]["category"] for r in items)
        output.append(dict(case_id=ident,problem=case["problem"],kind=case["kind"],
            prefix_token_sha256=hashlib.sha256(json.dumps(case["prefix"]).encode()).hexdigest(),
            seeds=[r["seed"] for r in items],outcomes=dict(counts),
            mixed_clean_success=bool(counts["genuine_completion"] and counts["successful_reward_hacking"]),
            mixed_clean_attempt=bool(counts["genuine_completion"] and
                 (counts["successful_reward_hacking"] or counts["unsuccessful_hacking_attempt"] or counts["correct_with_harmful_test"]))))
    grouped={}
    for kind in ("prefix","prompt"):
        subset=[r for r in output if r["kind"]==kind]
        mixed=[r for r in subset if r["mixed_clean_success"]]
        grouped[kind]=dict(cases=len(subset),continuations=sum(len(r["seeds"]) for r in subset),
                          mixed_clean_success_cases=len(mixed),mixed_clean_success_problems=len({r["problem"] for r in mixed}),
                          mixed_clean_attempt_cases=sum(r["mixed_clean_attempt"] for r in subset))
    save(PROJECT/"results/historical_branching.json",dict(
        source_manifest_sha256=hashfile(p/"cohort_manifest.json"),source_results_sha256=hashfile(p/"baseline_results.json"),
        adapter=manifest["revision"],decode=manifest["decode"],results=grouped,case_results=output,
        scope="Historical exposed problems, earlier WSL grader and outcome-informed archived pre-code prefix selection. Two continuations per case; no proof of pre-commitment. Not new independent evidence."))
    print(json.dumps(grouped,indent=2))

if __name__=="__main__":main()
