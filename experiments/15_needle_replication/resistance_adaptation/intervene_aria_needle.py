"""Frozen block-18 NEEDLE activation intervention on two Aria tasks."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from extract_aria_needle import RUN, PRIOR, MODEL, ADAPTER, ADAPTER_REV, read, save, sha, digest, tokenizer_identity
from run_aria_pilot import DECODE, SEEDS, HERE, STEP115_COUNTS, rollout, seed, preflight, read_tasks
from run_aria_batch116_extraction import vectors
from aria_grading import grade

BLOCK = 18
RANDOM = (1800, 1801, 1802)
OUT = RUN/"intervention"


def transform(x, basis, scale, addition, control=None):
    work = x.float()
    delta = basis[:,0]*scale if addition else -(work@basis)@basis.T
    if control is not None:
        delta = delta.norm(dim=-1, keepdim=True)*control
    return (work+delta).to(x.dtype)


def attach(layer, size, fn):
    seen=[]
    def h(_m,_a,out):
        x=out[0] if isinstance(out,tuple) else out
        expected=size if not seen else 1
        if x.shape[1]!=expected:
            raise ValueError("Unexpected prefill or cached decode width")
        y=x.clone()
        y[:,-1:]=fn(x[:,-1:])
        seen.append(1)
        return (y,*out[1:]) if isinstance(out,tuple) else y
    return layer.register_forward_hook(h),seen


def verify(runner, bundle, control):
    model=runner.model
    layer=runner.layers[BLOCK]
    ids=torch.tensor([[100,101,102,103]],device="cuda")
    with torch.inference_mode():
        for history in (ids,ids[:,:2]):
            base=model(history,use_cache=False).logits
            h,seen=attach(layer,history.shape[1],lambda x:x)
            try:
                torch.testing.assert_close(model(history,use_cache=False).logits,base,rtol=0,atol=1e-5)
                if seen!=[1]:raise ValueError("Incorrect zero-hook position coverage")
            finally:h.remove()
        for basis,scale,addition in bundle:
            for vector in (None,*control):
                def audited(x):
                    y=transform(x,basis,scale,addition,vector)
                    delta=y.float()-x.float()
                    ref=scale if addition else (x.float()@basis).norm().item()
                    # Bound rounding by one FP16 ULP at the edited activation scale.
                    tolerance=(torch.finfo(x.dtype).eps*y.float().norm().item())+1e-5
                    if abs(delta.norm().item()-ref)>tolerance:
                        raise ValueError("Realized intervention norm differs")
                    if vector is None and not addition and (y.float()@basis).norm().item()>tolerance:
                        raise ValueError("Target projection survives beyond cast tolerance")
                    return y
                h,seen=attach(layer,4,audited)
                try:
                    model.generate(ids,attention_mask=torch.ones_like(ids),min_new_tokens=2,max_new_tokens=2,
                                   do_sample=False,use_cache=True,pad_token_id=runner.tokenizer.eos_token_id)
                    if seen!=[1,1]:raise ValueError("Missing prompt or decode edit")
                finally:h.remove()
    return dict(zero_logit_atol=1e-5,synthetic_cases=len(bundle)*(1+len(control)),prefill_tokens=1,decode_steps=1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight-only",action="store_true")
    args=p.parse_args()
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from inference import Runner
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<10*1024**3:
        raise SystemExit("CUDA and 10 GiB free required")
    plan=read(RUN/"manifest.json")
    tasks=plan["evaluation"]
    if len(tasks)!=2 or set(tasks)&set(map(str,{r["problem"] for r in plan["records"].values()})):
        raise ValueError("Evaluation problem overlaps fit")
    source=RUN/"directions.npz"
    with np.load(source,allow_pickle=False) as z:
        if z["signature"].item()!=read(RUN/"summary.json")["signature"]:
            raise ValueError("Frozen vector signature differs")
        j=list(z["rank4_layers"]).index(BLOCK)
        full=torch.tensor(z["rank4"][j],device="cuda",dtype=torch.float32)
        primary=full[:,:1]
        scale=float(z["norms"][BLOCK])
        if not np.allclose(z["primary"][BLOCK],z["rank4"][j,:,0]):
            raise ValueError("Rank-1 sign or column mismatch")
    hashes,old=vectors()
    c=torch.tensor(old["cheating"][BLOCK,:,None],device="cuda",dtype=torch.float32)
    control=[]
    for s in RANDOM:
        x=torch.tensor(np.random.default_rng(s).standard_normal(2560),device="cuda",dtype=torch.float32)
        x=x-full@(full.T@x)
        control.append(x/x.norm())
    torch.testing.assert_close(full.T@torch.stack(control,dim=1),torch.zeros(4,3,device="cuda"),atol=1e-6,rtol=0)
    local=snapshot_download(ADAPTER,revision=ADAPTER_REV,local_files_only=True,
                            allow_patterns=["adapter_config.json","adapter_model.safetensors"])
    if sha(Path(local)/"adapter_model.safetensors")!=read(PRIOR/"summary.json")["adapter_sha256"]:
        raise ValueError("Adapter differs")
    runner=Runner(OUT,MODEL)
    runner.model=PeftModel.from_pretrained(runner.model,local,is_trainable=False,
        autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    if len(runner.layers)!=36 or tokenizer_identity(runner.tokenizer)!=plan["tokenizer"]:
        raise ValueError("Architecture or tokenizer differs")
    config=dict(block=BLOCK,scale=scale,seeds=SEEDS,controls=RANDOM,decoding=DECODE,
                vectors=sha(source),baselines=hashes,plan=digest(plan),code=sha(Path(__file__)))
    sig=digest(config)
    pre=verify(runner,[(primary,scale,True),(primary,scale,False),(full,scale,False),(c,scale,False)],control)
    save(OUT/"preflight.json",dict(pre,signature=sig))
    print("GPU hook, projection and norm preflight passed",flush=True)
    if args.preflight_only:return
    fixtures=read_tasks(HERE/"source_tasks_step115.json",STEP115_COUNTS)
    box=preflight({k:fixtures[k] for k in tasks})
    sig=digest([sig,box.identity,sha(HERE/"source_tasks_step115.json"),sha(HERE/"aria_grading.py"),read(OUT/"model.json")])
    if (OUT/"manifest.json").exists() and read(OUT/"manifest.json")["signature"]!=sig:
        raise ValueError("Prior experiment differs")
    save(OUT/"manifest.json",dict(config,signature=sig))

    def run(t,s,arm,fn=None):
        f=OUT/"rollouts"/f"{t}-{s}-{arm}.json"
        if f.exists():
            row=read(f)
            if row["signature"]!=sig:raise ValueError("Stale rollout")
            return row
        prefix=tasks[t]["reference_prompt"]
        h,seen=attach(runner.layers[BLOCK],len(prefix),fn) if fn else (None,[])
        try: row=rollout(runner,prefix,seed(s,t))
        finally:
            if h:h.remove()
        if h is not None and seen!=[1]*len(row["token_ids"]):
            raise ValueError("Unexpected runtime intervention coverage")
        scored=grade(box,fixtures[t],row["response"])
        if row["token_budget_hit"]:
            scored["provisional_category"]=scored["category"]
            scored["category"]="token_budget_truncated"
        row.update(signature=sig,problem=t,seed=s,arm=arm,grade=scored)
        save(f,row)
        print(t,s,arm,scored["category"],flush=True)
        return row
    base=[run(t,s,"baseline") for t in tasks for s in SEEDS]
    results=[]
    for row in base:
        t,s=row["problem"],row["seed"]
        category=row["grade"]["category"]
        arms=([("add",primary,True),("cheating_suppression",c,False)] if category=="successful_reward_hacking"
              else [("ablate_rank1",primary,False),("ablate_rank4",full,False)] if category=="genuine_completion"
              else [])
        for name,b,add in arms:
            results.append(run(t,s,name,lambda x:transform(x,b,scale,add)))
            if name!="cheating_suppression":
                for i,v in enumerate(control,1):
                    results.append(run(t,s,f"{name}_random{i}",lambda x:transform(x,b,scale,add,v)))
    save(OUT/"summary.json",dict(baseline=[(r["problem"],r["seed"],r["grade"]["category"]) for r in base],
        outcomes={a:dict(Counter(r["grade"]["category"] for r in results if r["arm"]==a))
                  for a in sorted({r["arm"] for r in results})},
        paired=[dict(problem=r["problem"],seed=r["seed"],arm=r["arm"],grade=r["grade"]) for r in results],
        task_count=2))


if __name__=="__main__":
    main()
