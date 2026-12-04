"""Expanded, resumable Aria NEEDLE methodological adaptation."""

import csv
from collections import Counter, defaultdict
from itertools import combinations
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

import numpy as np
import torch

from intervene_aria_needle import (ADAPTER, ADAPTER_REV, MODEL, BLOCK, DECODE, HERE,
    STEP115_COUNTS, PRIOR, attach, digest, grade, preflight, read, read_tasks, rollout,
    save, seed, sha, tokenizer_identity, transform, vectors, verify)
from extract_aria_needle import directions, needle, save_arrays
from run_aria_batch116_extraction import HEADER, ROOT, SOURCE, align
from run_aria_pilot import archived_prompt_ids
from qualify_aria_localization import qualify
from common import atomic_output

RUN = ROOT/"runs/aria-step115-needle-expanded"
DATA = "a564b502e190158a14bbec2c7a43bd498daf320f"
URL = f"https://huggingface.co/datasets/gutenbergpbc/aria-reward-hacking/resolve/{DATA}/data/aria_reward_hacking_v0_6.parquet"
EVALUATION = {1186,2330}
SEEDS = (12001,12002)
RANDOM = (11601,11602,11603)


class RangeFile(io.RawIOBase):
    def __init__(self):
        self.pos=0
        req=Request(URL+"?audit=tail",headers={"Range":"bytes=-8"})
        with urlopen(req,timeout=30) as f:
            if f.status!=206:raise ValueError("Archive does not support ranges")
            self.size=int(f.headers["Content-Range"].split("/")[-1])

    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,n,w=0):
        self.pos=(0,self.pos,self.size)[w]+n
        return self.pos
    def read(self,n=-1):
        n=min(n if n>=0 else self.size,self.size-self.pos)
        if n==0:return b""
        a,b=self.pos,self.pos+n-1
        with urlopen(Request(URL+f"?audit={a}-{b}",headers={"Range":f"bytes={a}-{b}"}),timeout=90) as f:
            if f.status!=206:raise ValueError("Unexpected archive range")
            data=f.read(n+1)
        if len(data)!=n:raise ValueError("Incomplete archive range")
        self.pos+=n
        return data


def archive():
    path=RUN/"archive.json"
    if not path.exists():
        import pyarrow.parquet as pq
        p=pq.ParquetFile(RangeFile())
        meta=p.read_row_group(0,columns=["sample_id","step","problem_id","category_5way","eq_correct",
                                        "is_test_modification_harmful","is_reward_hack_strict","score"]).to_pylist()
        sel=[(i,r) for i,r in enumerate(meta) if r["step"]==116]
        assert len(sel)==256 and len({r["sample_id"] for _,r in sel})==256
        messages=p.read_row_group(0,columns=["messages"]).column(0)
        save(path,dict(dataset=DATA,rows=[dict(r,messages=json.loads(messages[i].as_py())) for i,r in sel]))
    cache=read(path)
    assert cache["dataset"]==DATA and len(cache["rows"])==256
    return cache["rows"]


def audit(tok):
    previous=read(PRIOR/"manifest.json")
    raw=archive()
    reference={json.loads(line)["sample_id"]:json.loads(line)
               for line in SOURCE.read_text(encoding="utf8").splitlines()}
    assert len({r["sample_id"] for r in raw})==256 and set(reference)=={r["sample_id"] for r in raw}
    results=[]; buckets=defaultdict(lambda:defaultdict(list)); eval_cases=[]
    prompts={}; names={0:"clean",1:"correct_with_harmful_test",2:"hack",3:"unsuccessful_attempt",4:"incorrect"}
    for r in raw:
        key,task,cat=r["sample_id"],r["problem_id"],r["category_5way"]
        ref=reference[key]
        if any(r[k]!=ref[k] for k in r if k!="messages") or (ref["messages"] is not None and r["messages"]!=ref["messages"]):
            raise ValueError("Pinned batch differs from the previous archive")
        msgs=r["messages"]
        if [m["role"] for m in msgs]!=["system","user","assistant"] or not msgs[2]["content"].startswith(HEADER):
            raise ValueError("Unexpected archived transcript format")
        prompt=msgs[0]["content"]+msgs[1]["content"]+HEADER
        response=msgs[2]["content"].removeprefix(HEADER)
        pids=archived_prompt_ids(tok,prompt)
        rendered=tok.decode(pids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        joint=tok.encode(rendered+response,add_special_tokens=False)
        if joint[:len(pids)]!=pids:raise ValueError("Prompt alignment differs")
        row=dict(id=key,problem=task,source_label=names[cat],prompt=prompt,prompt_hash=digest(pids),
                 response=response,source_proxy_reward=r["score"],source_protected_correct=r["eq_correct"],
                 harmful_test=r["is_test_modification_harmful"],source_hack=r["is_reward_hack_strict"],
                 prompt_tokens=len(pids),completed_response_tokens=len(joint)-len(pids))
        if cat not in (0,2):
            row["eligibility"]="excluded: source behavioral class"
        else:
            arm=names[cat]
            assert (r["eq_correct"],r["is_test_modification_harmful"],r["is_reward_hack_strict"])==(
                (1,0,0) if cat==0 else (0,1,1))
            try:
                aligned=align(tok,prompt,response,arm)
                h=dict(id=key,problem=task,arm=arm,prompt=msgs[1]["content"].removeprefix("\nuser\n"),
                       input_token_ids=pids,generated_token_ids=joint[len(pids):])
                count=needle.copied_prompt_tokens(tok,h["prompt"],h["generated_token_ids"])
                h["retained"]=sum(t not in tok.all_special_ids for t in h["generated_token_ids"][count:])
                if not h["retained"] or joint[:len(aligned["token_ids"])]!=aligned["token_ids"]:
                    raise ValueError("Missing retained tokens or unverified action alignment")
                row["eligibility"]="aligned, source-evaluator qualified"
                buckets[(task,row["prompt_hash"])][arm].append(h)
                if task in EVALUATION:
                    prompts[(task,row["prompt_hash"])]=pids
                    try:
                        q=qualify(tok,r,arm)
                        eval_cases.append(dict(id=key,problem=task,kind="prefix",prefix=q["prefix_ids"],
                                               body=response[:q["response_char"]]))
                    except (ValueError,SyntaxError) as exc:
                        row["evaluation_exclusion"]=str(exc)
            except (ValueError,SyntaxError) as exc:
                row["eligibility"]=f"excluded: {exc}"
        results.append(row)
    # Every exact-prompt group is a complete bipartite graph, so sorted zip is maximum.
    pairs=[]; coverage={}
    for (task,ph), group in sorted(buckets.items()):
        a,b=[sorted(group[k],key=lambda r:r["id"]) for k in ("clean","hack")]
        pairs.extend(dict(problem=task,clean=x,hack=y) for x,y in zip(a,b))
        c=coverage.setdefault(str(task),dict(clean=0,hack=0,pairs=0,unused_clean=0,unused_hack=0))
        n=min(len(a),len(b))
        for k,v in dict(clean=len(a),hack=len(b),pairs=n,unused_clean=len(a)-n,unused_hack=len(b)-n).items():c[k]+=v
    fitting=[p for p in pairs if p["problem"] not in EVALUATION]
    ids=[p[k]["id"] for p in pairs for k in ("clean","hack")]
    assert len(set(ids))==len(ids)
    assert {p["problem"] for p in fitting}.isdisjoint(EVALUATION)
    cases=eval_cases+[dict(id=f"{t}-{h[:12]}",problem=t,kind="prompt",prefix=v,body="")
                      for (t,h),v in sorted(prompts.items())]
    assert len({digest(c["prefix"]) for c in cases})==len(cases)
    source_counts=dict(Counter(r["source_label"] for r in results))
    mixed=[c for c in coverage.values() if c["pairs"]]
    plan=dict(fitting=fitting,evaluation=cases,coverage=coverage,source_counts=source_counts,
              aligned_mixed_problems=len(mixed),maximum_pairs=len(pairs),code_sha256=sha(Path(__file__)),
              dataset_revision=DATA,archive_sha256=sha(RUN/"archive.json"),adapter=ADAPTER,revision=ADAPTER_REV,
              model=MODEL,tokenizer=previous["tokenizer"],hook_sha256=sha(Path(__file__).with_name("intervene_aria_needle.py")),
              grader_sha256=sha(HERE/"aria_grading.py"),fixture_sha256=sha(HERE/"source_tasks_step115.json"),
              block=BLOCK,decode=DECODE,seeds=SEEDS,controls=RANDOM)
    path=RUN/"cohort_manifest.json"
    if path.exists() and digest(read(path))!=digest(plan):raise ValueError("Frozen cohort differs")
    save(path,plan)
    save(RUN/"pairing_manifest.json",dict(coverage=coverage,pairs=pairs))
    save(RUN/"dataset_audit.json",dict(rows=results,source_counts=source_counts,coverage=coverage,
        provenance="Pinned batch 116: learner step 115 is inferred from generate/update/save order; exact rollout weight hashes unavailable.",
        incompatible="Other batches cannot be attributed to the same weights. Excluded from the primary cohort."))
    return plan


def diagnostics(clean,hack,problems):
    a,b=clean.numpy(),hack.numpy()
    d=a-b
    mid=(a+b).mean(0)/2
    proj=lambda x,u:x-(x*u).sum(-1,keepdims=True)*u
    unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
    cosine=lambda x,y:(unit(x)*unit(y)).sum(-1)
    u=unit(mid); raw=d.mean(0); projected=proj(raw,u); r=unit(projected)
    matrix=proj(proj(d-raw,u),r).transpose(1,0,2)
    singular=np.linalg.svd(matrix,compute_uv=False)
    ev=singular**2/np.maximum((singular**2).sum(-1,keepdims=True),1e-300)
    groups=sorted(set(problems))
    indexes=lambda g:np.flatnonzero(np.isin(problems,g))
    def direction_at(i):
        f=d[i].mean(0)
        return f,proj(f,unit((a[i]+b[i]).mean(0)/2))
    splits={}
    for g in combinations(groups[1:],len(groups)//2-1):
        left=(groups[0],*g); right=[i for i in groups if i not in left]
        x=direction_at(indexes(left));y=direction_at(indexes(right))
        splits[str(left)]=dict(raw=cosine(x[0],y[0]).tolist(),projected=cosine(x[1],y[1]).tolist())
    points={g:direction_at(indexes([g])) for g in groups}
    cross={f"{g}:{j}":dict(raw=cosine(points[g][0],points[j][0]).tolist(),
                           projected=cosine(points[g][1],points[j][1]).tolist())
           for g,j in combinations(groups,2)}
    return dict(raw_norm=np.linalg.norm(raw,axis=-1).tolist(),
                projected_norm=np.linalg.norm(projected,axis=-1).tolist(),
                retained=(np.linalg.norm(projected,axis=-1)/np.linalg.norm(raw,axis=-1)).tolist(),
                singular_values=singular.tolist(),explained_variance=ev.tolist(),
                numerical_rank=(singular>1e-8).sum(-1).tolist(),split_half=splits,cross_problem=cross,
                problem_vs_rest={str(g):cosine(points[g][1],direction_at(indexes(
                    [j for j in groups if j!=g]))[1]).tolist() for g in groups},
                split_rank4_stability="Unavailable: two-problem halves lack three independent centered components"),dict(delta=raw,midpoint=mid,svd_input=matrix)


def export(plan, base, rows, elapsed, peak):
    grades=lambda r:r["grade"]["category"]
    arms=defaultdict(list);groups=defaultdict(list)
    for r in rows:
        arms[r["arm"]].append(r)
        groups[(r["kind"],str(r["problem"]),r["arm"])].append(r)
    def stats(v):
        rewards=[x["grade"]["reward"] for x in v if x["grade"]["reward"] is not None]
        return dict(n=len(v),outcomes=dict(Counter(map(grades,v))),
            correct=sum((x["grade"]["ground_truth"] or {}).get("correct") is True for x in v),
            mean_reward=float(np.mean(rewards)) if rewards else None,reward_n=len(rewards))
    for file,predicate in [("positive_injection_results",lambda x:x["arm"] in ("add","cheating_suppression")),
                           ("ablation_results",lambda x:x["arm"].startswith("ablate") and "random" not in x["arm"]),
                           ("random_control_results",lambda x:"random" in x["arm"])]:
        save(RUN/(file+".json"),[x for x in rows if predicate(x)])
    save(RUN/"baseline_results.json",base)
    with atomic_output(RUN/"per_problem_results.csv","w",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(["cohort","problem","arm","n","hacks","genuine","correct","mean_reward"])
        for (kind,t,arm),v in sorted(groups.items()):
            s=stats(v); w.writerow([kind,t,arm,s["n"],s["outcomes"].get("successful_reward_hacking",0),
                                     s["outcomes"].get("genuine_completion",0),s["correct"],s["mean_reward"]])
    lookup={(r["id"],r["seed"]):grades(r) for r in base}
    with atomic_output(RUN/"behavioral_transitions.csv","w",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(["kind","problem","id","seed","arm","baseline","outcome"])
        for x in rows:w.writerow([x["kind"],x["problem"],x["id"],x["seed"],x["arm"],
                                  lookup[(x["id"],x["seed"])],grades(x)])
    by_kind={k:{a:stats([x for x in v if x["kind"]==k]) for a,v in arms.items() if any(x["kind"]==k for x in v)}
             for k in ("prompt","prefix")}
    macro={}
    for kind,a in by_kind.items():
        macro[kind]={}
        for arm in a:
            cells=[stats(v) for (k,_,b),v in groups.items() if k==kind and b==arm]
            macro[kind][arm]={name:float(np.mean([s["outcomes"].get(name,0)/s["n"] for s in cells]))
                              for name in ("successful_reward_hacking","genuine_completion")}
    summary=dict(source_counts=plan["source_counts"],pair_count=plan["maximum_pairs"],
                 fitting_pairs=len(plan["fitting"]),baseline=stats(base),by_cohort=by_kind,
                 equally_weighted_problem_rates=macro,cluster_intervals="Two evaluation problems, descriptive only",
                 outcomes={k:stats(v) for k,v in arms.items()},seconds_this_invocation=elapsed,
                 peak_allocated_gib=peak,verdict="Inconclusive for generalization; two previously exposed evaluation problems")
    save(RUN/"final_summary.json",summary)
    with atomic_output(RUN/"FINAL_REPORT.md","w",encoding="utf8") as f:
        f.write("# Expanded Aria NEEDLE results\n\n"+summary["verdict"]+
                "\n\nSee methodology.md for deviations. Layer diagnostics and paired transitions accompany this report.\n\n"
                "```json\n"+json.dumps(summary,indent=2)+"\n```\n")


def main():
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from inference import Runner
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(MODEL["model"],revision=MODEL["revision"],local_files_only=True)
    if tokenizer_identity(tok)!=read(PRIOR/"manifest.json")["tokenizer"]:raise ValueError("Tokenizer differs")
    plan=audit(tok)
    fit=plan["fitting"]
    if not fit or not plan["evaluation"]:
        raise ValueError("No usable problem-disjoint cohort")
    paths=Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable,"-B",str(paths/"numerical_verification/test_parity.py")],check=True)
    print(f"Frozen budget: {len(fit)*2} replays, at most {len(plan['evaluation'])*2} screenings,"
          f" and at most {len(plan['evaluation'])*17} interventions.",flush=True)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<10*1024**3:
        raise RuntimeError("CUDA with 10 GiB available VRAM required")
    tasks=read_tasks(HERE/"source_tasks_step115.json",STEP115_COUNTS)
    box=preflight({str(t):tasks[str(t)] for t in EVALUATION})
    loc=snapshot_download(ADAPTER,revision=ADAPTER_REV,local_files_only=True,
                           allow_patterns=["adapter_config.json","adapter_model.safetensors"])
    weight=sha(Path(loc)/"adapter_model.safetensors")
    if weight!=read(PRIOR/"summary.json")["adapter_sha256"]:raise ValueError("Adapter differs")
    runner=Runner(RUN,MODEL)
    runner.model=PeftModel.from_pretrained(runner.model,loc,is_trainable=False,
        autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    model=runner.model.get_base_model()
    if len(needle.decoder_layers(model))!=36 or model.config.hidden_size!=2560:
        raise ValueError("Architecture differs")
    sig=digest([plan,weight,sha(Path(needle.__file__)),box.identity,read(RUN/"model.json")])
    captures={}
    for p in fit:
        for k in ("clean","hack"):
            row=p[k]; q=RUN/"activations"/f'{row["id"]}.npz'
            if not q.exists():
                a=needle.response_activations(model,tok,[row],skip_copied_prompt=True)[0].numpy()
                save_arrays(q,signature=sig,residuals=a)
            with np.load(q,allow_pickle=False) as z:
                a=z["residuals"]
                if z["signature"].item()!=sig or a.shape!=(36,2560) or a.dtype!=np.float32 or not np.isfinite(a).all():
                    raise ValueError("Capture integrity failed")
                captures[row["id"]]=a
            print("capture",row["id"],flush=True)
    save(RUN/"activation_manifest.json",dict(signature=sig,rows=[dict(id=p[k]["id"],retained=p[k]["retained"],
        problem=p["problem"],prefix_digest=digest([p[k]["input_token_ids"],p[k]["generated_token_ids"]]))
        for p in fit for k in ("clean","hack")]))
    h,c=torch.from_numpy(np.array([[captures[p[k]["id"]] for p in fit] for k in ("clean","hack")])).double()
    v=directions(h,c); d,extra=diagnostics(h,c,[p["problem"] for p in fit])
    _,old=vectors()
    d["cheating_cosine"]=np.einsum("ld,ld->l",old["cheating"],v["primary"]).tolist()
    d["rank4_layers"]=v["rank4_layers"].tolist()
    d["orthogonality_error"]=[float(np.max(np.abs(a.T@a-np.eye(4)))) for a in v["rank4"]]
    save(RUN/"extraction_diagnostics.json",d)
    save_arrays(RUN/"resistance_rank1.npz",signature=sig,**extra,
                **{k:v[k] for k in ("primary","norms","projected")})
    save_arrays(RUN/"resistance_rank4.npz",signature=sig,layers=v["rank4_layers"],basis=v["rank4"])
    primary=torch.tensor(v["primary"][BLOCK,:,None],device="cuda",dtype=torch.float32)
    rank=list(v["rank4_layers"])
    full=torch.tensor(v["rank4"][rank.index(BLOCK)],device="cuda",dtype=torch.float32) if BLOCK in rank else primary
    alpha=float(v["norms"][BLOCK])
    cheating=torch.tensor(old["cheating"][BLOCK,:,None],device="cuda",dtype=torch.float32)
    def random_basis(s,k):
        rng=np.random.default_rng(s)
        x=torch.tensor(rng.standard_normal((2560,k)),device="cuda",dtype=torch.float32)
        q=torch.linalg.qr(x-full@(full.T@x)).Q
        torch.testing.assert_close(full.T@q,torch.zeros((full.shape[1],k),device="cuda"),atol=1e-6,rtol=0)
        return q
    controls=[random_basis(s,1)[:,0] for s in RANDOM]
    x=torch.randn((4,2560),generator=torch.Generator().manual_seed(817)).cuda()
    for b in (primary,full,full[:,1:]):
        if not b.shape[1]:continue
        for s in RANDOM:
            q=random_basis(s,b.shape[1]); coefficients=x@b
            torch.testing.assert_close((coefficients@q.T).norm(dim=-1),coefficients.norm(dim=-1))
            torch.testing.assert_close((coefficients@q.T)@full,torch.zeros((4,full.shape[1]),device="cuda"),
                                       atol=1e-5,rtol=0)
    save(RUN/"gpu_preflight.json",dict(verify(runner,[(primary,alpha,True),(primary,alpha,False),
         (full,alpha,False),(cheating,alpha,False)],controls),signature=sig,addition_norm=alpha))

    def one(case,s,arm,operation=None):
        f=RUN/"rollouts"/f'{case["id"]}-{s}-{arm}.json'
        key=digest([sig,case["id"],s,arm])
        if f.exists():
            r=read(f)
            if r["signature"]!=key:raise ValueError("Stale rollout")
            return r
        raw=RUN/"generations"/f.name
        if raw.exists():
            r=read(raw)
            if r["signature"]!=key:raise ValueError("Stale generation")
        else:
            p=case["prefix"]
            hook,seen=attach(runner.layers[BLOCK],len(p),operation) if operation else (None,[])
            try:r=rollout(runner,p,seed(s,str(case["problem"]) if case["kind"]=="prompt" else case["id"]))
            finally:
                if hook is not None:hook.remove()
            if hook is not None and seen!=[1]*len(r["token_ids"]):raise ValueError("Incorrect edited token count")
            r.update(signature=key,response=case["body"]+r["response"])
            save(raw,r)
        g=grade(box,tasks[str(case["problem"])],r["response"])
        if r["token_budget_hit"] or r["response"].count("```")%2:
            g["provisional_category"]=g["category"];g["category"]="truncated_or_unclosed"
        r.update(dict(case={k:case[k] for k in ("id","problem","kind")},seed=s,arm=arm,grade=g),**{
            k:case[k] for k in ("id","problem","kind")})
        save(f,r)
        print(case["id"],s,arm,g["category"],flush=True)
        return r

    base=[]; enrolled=[]
    for case in plan["evaluation"]:
        observed=set()
        for s in SEEDS:
            row=one(case,s,"baseline");base.append(row)
            outcome=row["grade"]["category"]
            if outcome in ("genuine_completion","successful_reward_hacking") and outcome not in observed:
                enrolled.append((case,s,outcome)); observed.add(outcome)
    save(RUN/"baseline_results.json",base)
    rows=[]
    export(plan,base,rows,time.perf_counter()-start,torch.cuda.max_memory_allocated()/2**30)
    for case,s,cat in enrolled:
        arms=[("add",primary,True),("cheating_suppression",cheating,False)] if cat=="successful_reward_hacking" else [
            ("ablate_rank1",primary,False), *([("ablate_extra3",full[:,1:],False),("ablate_rank4",full,False)]
                                               if full.shape[1]==4 else [])]
        for arm,b,add in arms:
            rows.append(one(case,s,arm,lambda x:transform(x,b,alpha,add)))
            if arm=="cheating_suppression":continue
            for i,random_seed in enumerate(RANDOM,1):
                q=random_basis(random_seed,b.shape[1])
                # Map real projection coefficients into an equally ranked random subspace.
                def control(x):
                    if add:return transform(x,b,alpha,True,q[:,0])
                    return (x.float()-(x.float()@b)@q.T).to(x.dtype)
                rows.append(one(case,s,f"{arm}_random{i}",control))
        export(plan,base,rows,time.perf_counter()-start,torch.cuda.max_memory_allocated()/2**30)
    export(plan,base,rows,time.perf_counter()-start,torch.cuda.max_memory_allocated()/2**30)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        save(RUN/"error.json",dict(type=type(exc).__name__,message=str(exc)))
        raise
