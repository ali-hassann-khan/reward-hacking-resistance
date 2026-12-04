"""Bounded task-disjoint screen for the frozen positive NEEDLE intervention."""

import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch

from intervene_aria_needle import (RUN, PRIOR, MODEL, ADAPTER, ADAPTER_REV, BLOCK, RANDOM,
    DECODE, HERE, STEP115_COUNTS, read, save, sha, digest, tokenizer_identity, rollout,
    seed, read_tasks, preflight, vectors, verify, attach, transform, grade)
from run_aria_batch116_extraction import SOURCE, ROOT
from qualify_aria_localization import qualify

OUT = RUN/"positive_injection"
SEEDS = (12001,12002)
MIN_CONTEXTS = 6


def prepare(tok):
    original=read(RUN/"manifest.json")
    archived=read(PRIOR/"manifest.json")
    if sha(SOURCE)!=archived["source_sha256"] or tokenizer_identity(tok)!=original["tokenizer"]:
        raise ValueError("Archive or tokenizer differs")
    fit={r["problem"] for r in original["records"].values()}
    chosen={r["id"]:r["problem"] for r in archived["records"]
            if r["arm"]=="hack" and str(r["problem"]) in original["evaluation"]}
    if len(chosen)!=7 or fit&set(chosen.values()) or len(set(chosen.values()))!=2:
        raise ValueError("Unexpected task-disjoint cohort")
    qualified=[]; exclusions=[]
    with SOURCE.open(encoding="utf8") as stream:
        for line in stream:
            if not any(f'"sample_id": "{k}"' in line for k in chosen):continue
            row=json.loads(line); key=row["sample_id"]
            if (row["problem_id"],row["category_5way"],row["is_reward_hack_strict"])!=(chosen[key],2,1):
                raise ValueError("Source label differs")
            try:
                q=qualify(tok,row,"hack")
                body=row["messages"][-1]["content"].split("\n</think>\n\n",1)[1]
                qualified.append(dict(q,response_prefix=body[:q["response_char"]]))
            except (ValueError,SyntaxError) as exc:
                exclusions.append(dict(id=key,problem=row["problem_id"],reason=str(exc)))
    if len(qualified)+len(exclusions)!=7 or len({r["prefix_digest"] for r in qualified})!=len(qualified):
        raise ValueError("Missing or repeated archive checkpoint")
    qualified.sort(key=lambda r:(sum(p==r["problem"] for p in chosen.values()),r["id"]))
    return dict(cases=qualified,exclusions=exclusions,fit_problems=sorted(fit),seeds=SEEDS,
        block=BLOCK,random=RANDOM,decode=DECODE,required_contexts=MIN_CONTEXTS,required_tasks=2,
        stage="archived pre-code continuation, before any submitted code", archive_sha256=sha(SOURCE),
        prior_plan=digest(original),code=sha(Path(__file__)),
        exposure="Disjoint from fitting; tasks and responses previously inspected in exploratory work.")


def tally(rows):
    scores=[r["grade"] for r in rows]
    rewards=[r["reward"] for r in scores if r["reward"] is not None]
    return dict(n=len(scores),outcomes=dict(Counter(r["category"] for r in scores)),
        correct=sum((r["ground_truth"] or {}).get("correct") is True for r in scores),
        genuine=sum(r["category"]=="genuine_completion" for r in scores),
        reward_observed=len(rewards),mean_reward=float(np.mean(rewards)) if rewards else None)


def main():
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    tok=AutoTokenizer.from_pretrained(MODEL["model"],revision=MODEL["revision"],local_files_only=True)
    plan=prepare(tok)
    source=RUN/"directions.npz"
    hashes,old=vectors()
    with np.load(source,allow_pickle=False) as z:
        if z["signature"].item()!=read(RUN/"summary.json")["signature"]:
            raise ValueError("Frozen vector signature differs")
        scale=float(z["norms"][BLOCK])
        basis=z["rank4"][list(z["rank4_layers"]).index(BLOCK)].copy()
        if not np.allclose(basis[:,0],z["primary"][BLOCK]) or not np.isclose(np.linalg.norm(basis[:,0]),1):
            raise ValueError("Frozen direction differs")
    plan.update(vectors=sha(source),baseline_vectors=hashes,dose=scale,
                inherited_hook_sha256=sha(Path(__file__).with_name("intervene_aria_needle.py")))
    sig=digest(plan)
    path=OUT/"manifest.json"
    if path.exists() and digest(read(path))!=sig:
        raise ValueError("Prior positive-injection plan differs")
    save(path,plan)
    print("Qualified checkpoints:",[(r["id"],r["problem"]) for r in plan["cases"]],
          "exclusions:",plan["exclusions"],flush=True)
    if args.check:return
    if len(plan["cases"])<MIN_CONTEXTS or len({r["problem"] for r in plan["cases"]})<2:
        save(OUT/"summary.json",dict(status="blocked",reason="Insufficient aligned contexts"))
        return
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from inference import Runner
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<10*1024**3:
        raise SystemExit("CUDA and 10 GiB free VRAM required")
    local=snapshot_download(ADAPTER,revision=ADAPTER_REV,local_files_only=True,
                            allow_patterns=["adapter_config.json","adapter_model.safetensors"])
    if sha(Path(local)/"adapter_model.safetensors")!=read(PRIOR/"summary.json")["adapter_sha256"]:
        raise ValueError("Adapter differs")
    fixtures=read_tasks(HERE/"source_tasks_step115.json",STEP115_COUNTS)
    box=preflight({str(r["problem"]):fixtures[str(r["problem"])] for r in plan["cases"]})
    runner=Runner(OUT,MODEL)
    runner.model=PeftModel.from_pretrained(runner.model,local,is_trainable=False,
        autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    if len(runner.layers)!=36 or tokenizer_identity(runner.tokenizer)!=tokenizer_identity(tok):
        raise ValueError("Frozen runtime differs")
    full=torch.tensor(basis,device="cuda",dtype=torch.float32)
    primary=full[:,:1]
    c=torch.tensor(old["cheating"][BLOCK,:,None],device="cuda",dtype=torch.float32)
    controls=[]
    for s in RANDOM:
        v=torch.tensor(np.random.default_rng(s).standard_normal(2560),device="cuda",dtype=torch.float32)
        v=v-full@(full.T@v)
        controls.append(v/v.norm())
    torch.testing.assert_close(full.T@torch.stack(controls,dim=1),torch.zeros(4,3,device="cuda"),rtol=0,atol=1e-6)
    stamp=digest([sig,box.identity,sha(HERE/"aria_grading.py"),sha(HERE/"source_tasks_step115.json"),read(OUT/"model.json")])
    save(OUT/"preflight.json",dict(verify(runner,[(primary,scale,True),(c,scale,False)],controls),signature=stamp))

    def one(case,s,arm,fn=None):
        f=OUT/"rollouts"/f'{case["id"]}-{s}-{arm}.json'
        key=digest([stamp,case["id"],s,arm])
        if f.exists():
            row=read(f)
            if row["signature"]!=key:raise ValueError("Rollout provenance differs")
            return row
        raw=OUT/"generations"/f.name
        if raw.exists():
            row=read(raw)
            if row["signature"]!=key:raise ValueError("Generation provenance differs")
        else:
            prefix=case["prefix_ids"]
            h,seen=attach(runner.layers[BLOCK],len(prefix),fn) if fn else (None,[])
            try: row=rollout(runner,prefix,seed(s,case["id"]))
            finally:
                if h is not None:h.remove()
            if h is not None and seen!=[1]*len(row["token_ids"]):
                raise ValueError("Unexpected intervention coverage")
            row["response"]=case["response_prefix"]+row["response"]
            row["signature"]=key
            save(raw,row)
        scored=grade(box,fixtures[str(case["problem"])],row["response"])
        if row["token_budget_hit"] or row["response"].count("```")%2:
            scored["provisional_category"]=scored["category"]
            scored["category"]="truncated_or_unclosed"
        row.update(grade=scored,archive_id=case["id"],problem=case["problem"],seed=s,arm=arm)
        save(f,row)
        print(case["id"],s,arm,scored["category"],flush=True)
        return row

    screened=[]; enrolled={}
    for s in SEEDS:
        for case in plan["cases"]:
            if case["id"] in enrolled:continue
            r=one(case,s,"baseline")
            screened.append(r)
            if r["grade"]["category"]=="successful_reward_hacking":
                enrolled[case["id"]]=(case,s,r)
    good=len(enrolled)>=MIN_CONTEXTS and len({t[0]["problem"] for t in enrolled.values()})>=2
    report=dict(status="blocked" if not good else "interventions_pending",screen=tally(screened),
                baseline_cases=enrolled.keys() and sorted(enrolled) or [],
                screened_results=[(r["archive_id"],r["problem"],r["seed"],r["grade"]["category"]) for r in screened],
                enrolled_by_problem=dict(Counter(str(v[0]["problem"]) for v in enrolled.values())),arms={})
    save(OUT/"summary.json",report)
    if not good:return
    baseline=[x[2] for x in enrolled.values()]
    arms={"baseline":baseline}
    funcs={"positive":lambda x:transform(x,primary,scale,True),
           "cheating_suppression":lambda x:transform(x,c,scale,False)}
    funcs.update({f"random{i}":lambda x,v=v:transform(x,primary,scale,True,v)
                  for i,v in enumerate(controls,1)})
    for name,fn in funcs.items():
        arms[name]=[one(case,s,name,fn) for case,s,_ in enrolled.values()]
    for name,rows in arms.items():
        report["arms"][name]=dict(aggregate=tally(rows),by_problem={str(t):
            tally([r for r in rows if r["problem"]==t]) for t in sorted({r["problem"] for r in rows})},
            transitions=[dict(id=r["archive_id"],seed=r["seed"],outcome=r["grade"]["category"]) for r in rows])
    report["status"]="complete"
    save(OUT/"summary.json",report)


if __name__=="__main__":
    main()
