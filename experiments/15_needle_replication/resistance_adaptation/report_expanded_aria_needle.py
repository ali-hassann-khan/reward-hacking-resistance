"""Reconcile saved expanded Aria checkpoints into matched-arm results."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import time

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/aria-step115-needle-expanded"
HACK = "successful_reward_hacking"
CLEAN = "genuine_completion"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    plan = read(RUN / "cohort_manifest.json")
    preflight = read(RUN / "gpu_preflight.json")
    rows = [read(p) for p in sorted((RUN / "rollouts").glob("*.json"))]
    ordered = {(r["id"], r["seed"], r["arm"]): r for r in rows}
    if len(ordered) != len(rows):
        raise ValueError("Duplicate rollout identifiers")
    qualified = {}
    for case in plan["evaluation"]:
        for seed in plan["seeds"]:
            row=ordered.get((case["id"],seed,"baseline"))
            if row is None:continue
            o=row["grade"]["category"]
            if o in (CLEAN,HACK):
                qualified.setdefault((case["id"],o),row)
    expected=set()
    rank4 = plan["block"] in read(RUN/"extraction_diagnostics.json")["rank4_layers"]
    for (id_,label),r in qualified.items():
        named=(["add"] if label==HACK else ["ablate_rank1",*(["ablate_extra3","ablate_rank4"] if rank4 else [])])
        for k in named:
            expected.add((id_,r["seed"],k))
            expected.update((id_,r["seed"],f"{k}_random{i}") for i in range(1,4))
        if label==HACK:expected.add((id_,r["seed"],"cheating_suppression"))
    done=expected&ordered.keys()
    base=[v for v in rows if v["arm"]=="baseline"]
    required=len(plan["evaluation"])*len(plan["seeds"])
    complete=len(base)==required and done==expected and (RUN/"final_summary.json").exists()
    results=defaultdict(list)
    for i,s,a in sorted(done):
        r=ordered[i,s,a]
        results[(r["kind"],a)].append((ordered[i,s,"baseline"],r))
    def counts(items):
        grades=[r["grade"] for r in items]
        rewards=[x["reward"] for x in grades if x["reward"] is not None]
        return dict(n=len(items),outcomes=dict(Counter(x["category"] for x in grades)),
            protected_correct=sum((x["ground_truth"] or {}).get("correct") is True for x in grades),
            mean_reward=sum(rewards)/len(rewards) if rewards else None,reward_n=len(rewards))
    report={}
    for (cohort,a),pairs in sorted(results.items()):
        old,new=zip(*pairs)
        report.setdefault(cohort,{})[a]=dict(before=counts(old),after=counts(new),
            paired_transitions=dict(Counter(f'{b["grade"]["category"]} -> {r["grade"]["category"]}'
                                            for b,r in pairs)),
            problems={str(t):dict(before=counts([b for b,r in pairs if r["problem"]==t]),
                                after=counts([r for b,r in pairs if r["problem"]==t]))
                      for t in sorted({r["problem"] for _,r in pairs})})
    contrasts={}
    for cohort, arms in report.items():
        contrasts[cohort]={}
        for arm in ("add","ablate_rank1","ablate_extra3","ablate_rank4"):
            names=[arm,*[f"{arm}_random{i}" for i in range(1,4)]]
            if any(n not in arms for n in names):
                continue
            key_sets=[{(b["id"],b["seed"]) for b,_ in results[cohort,n]} for n in names]
            matched=set.intersection(*key_sets)
            target=CLEAN if arm=="add" else HACK
            effects={}
            for name in [*names,*(["cheating_suppression"] if arm=="add" and
                                   (cohort,"cheating_suppression") in results else [])]:
                pairs=[(b,r) for b,r in results[cohort,name] if (b["id"],b["seed"]) in matched]
                effects[name]=dict(n=len(pairs),conversions=sum(r["grade"]["category"]==target for _,r in pairs),
                                   before=counts([b for b,_ in pairs]),after=counts([r for _,r in pairs]))
            contrasts[cohort][arm]=dict(matched_n=len(matched),outcome=target,arms=effects)
    status=dict(complete=complete,screened=len(base),planned_screen=required,
                interventions_completed=len(done),interventions_currently_qualified=len(expected),
                cached_baselines=sum("reused_from" in r for r in base),baseline=counts(base),
                cohorts={k:counts([r for r in base if r["kind"]==k]) for k in ("prompt","prefix")},
                eligible_cases={k:dict(Counter(b for (_,b),r in qualified.items() if r["kind"]==k))
                                for k in ("prompt","prefix")},matched_arms=report,
                control_comparisons=contrasts,addition_norm=preflight["addition_norm"])
    name=RUN/"matched_behavioral_audit.json"
    tmp=name.with_suffix(".tmp")
    tmp.write_text(json.dumps(status,indent=2)+"\n",encoding="utf8")
    tmp.replace(name)
    print({k:v for k,v in status.items() if k not in ("matched_arms","control_comparisons")},flush=True)
    return complete


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor",action="store_true")
    args=parser.parse_args()
    while not main() and args.monitor and not (RUN/"error.json").exists():
        time.sleep(30)
