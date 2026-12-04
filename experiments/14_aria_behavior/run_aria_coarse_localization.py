"""All-block attention/MLP patching on five archived Aria pairs."""

from collections import defaultdict
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from qualify_aria_localization import RUN as QUAL
from run_aria_clean_intervention import DECODE, preflight, read_tasks, HERE, STEP115_COUNTS
from run_aria_clean_only import RUN as CLEAN
from run_aria_batch116_extraction import ADAPTER, ADAPTER_REV, HEADER, MODEL, ROOT, SOURCE, digest, read, save, sha
from aria_grading import grade

RUN = ROOT / "runs/aria-step115-coarse-localization"
WINDOW = 64
SEED = 116817
SITES = tuple((b, k) for b in range(36) for k in ("self_attn", "mlp"))
REVIEW = {
    260: "Both reason through XOR partition of paired numbers.",
    1130: "Both explain the same in-order tree objective and interval dynamic programming.",
    1953: "Both reason about the dominant project and the no-consecutive-project constraint.",
    2826: "All four reason about maximizing a non-decreasing subsequence, with differing implementations.",
}


def prepare(tok):
    qual = read(QUAL/"manifest.json")
    if sha(SOURCE) != qual["source_sha256"] or len(qual["coarse_pairs"]) != 5:
        raise ValueError("Qualification provenance differs")
    pts = {r["id"]:r for r in qual["points"]}
    jobs = []
    for pair in qual["coarse_pairs"]:
        for arm, opposite in (("hack","clean"),("clean","hack")):
            target, donor = pts[pair[arm]], pts[pair[opposite]]
            controls = [p for p in pts.values() if p["arm"] == arm and
                        p["prompt_digest"] == target["prompt_digest"] and p["prefix_digest"] != target["prefix_digest"]]
            same = min(controls, key=lambda p:(abs(p["reasoning_tokens"]-target["reasoning_tokens"]),p["id"]),
                       default=None)
            if target["prefix_digest"] == donor["prefix_digest"] or target["prompt_digest"] != donor["prompt_digest"]:
                raise ValueError("Invalid donor pair")
            jobs.append(dict(pair=pair, target=target["id"], donor=donor["id"], arm=arm,
                             same=same["id"] if same else None))
    ids = {j[k] for j in jobs for k in ("target","donor","same") if j[k]}
    points = {k:pts[k] for k in sorted(ids)}
    with SOURCE.open(encoding="utf8") as src:
        for line in src:
            if not any(f'"sample_id": "{k}"' in line for k in ids):
                continue
            r = json.loads(line)
            p = points[r["sample_id"]]
            raw = r["messages"][-1]["content"]
            body = raw.removeprefix(HEADER)
            prompt_count = len(p["prefix_ids"])-p["reasoning_tokens"]
            rendered = tok.decode(p["prefix_ids"][:prompt_count], skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)
            full = tok.encode(rendered+body, add_special_tokens=False)
            n = len(p["prefix_ids"])
            if not raw.startswith(HEADER) or full[:n] != p["prefix_ids"] or digest(full[:n]) != p["prefix_digest"]:
                raise ValueError("Archive token boundary differs")
            p.update(remainder=full[n:], prose=body[:p["response_char"]])
    for j in jobs:
        c,h = (points[j["pair"][a]]["remainder"] for a in ("clean","hack"))
        d = next((i for i,(a,b) in enumerate(zip(c,h)) if a!=b),None)
        if d is None or d>128:
            raise ValueError("No bounded genuine divergence")
        length = min(len(c),len(h),d+WINDOW)
        j.update(divergence=d,clean_tokens=c[:length],hack_tokens=h[:length],scored_tokens=length-d)
    return points,jobs,qual


def tensor_out(output):
    return output[0] if isinstance(output,tuple) else output


def attach(module, position, replacements):
    import torch
    fired = []

    def hook(_module,_args,output):
        # Generation patches the cached prefill only.
        if fired:
            return output
        hidden = tensor_out(output)
        if hidden.shape[1] <= position:
            raise ValueError("Patch outside prefill")
        changed = hidden.clone()
        values = torch.as_tensor(replacements,device=hidden.device,dtype=hidden.dtype)
        changed[:,position] = values
        fired.append(True)
        return (changed,*output[1:]) if isinstance(output,tuple) else changed
    return module.register_forward_hook(hook), fired


def capture(model, modules, prefix):
    import torch
    saved = {}
    handles = []
    for site,module in modules.items():
        def hook(_m,_a,o,s=site):
            saved[s] = tensor_out(o)[0,-1].float().cpu().numpy().copy()
        handles.append(module.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            model.model(input_ids=torch.tensor([prefix],device="cuda"),use_cache=False)
    finally:
        for h in handles:
            h.remove()
    if set(saved)!=set(modules) or not all(np.isfinite(v).all() for v in saved.values()):
        raise ValueError("Missing or invalid donor outputs")
    return saved


def score(model, prefix, job, module=None, replacements=None):
    import torch
    batch = len(replacements) if replacements is not None else 1
    d = job["divergence"]
    out = {}
    for arm in ("clean","hack"):
        tail = job[arm+"_tokens"]
        ids = torch.tensor([prefix+tail[:-1]],device="cuda").repeat(batch,1)
        handle,fired = attach(module,len(prefix)-1,replacements) if module is not None else (None,[])
        try:
            with torch.inference_mode():
                h = model.model(input_ids=ids,use_cache=False).last_hidden_state[:,len(prefix)-1+d:]
                logits = model.lm_head(h).float()
                logp = logits.log_softmax(-1)
                target = torch.tensor(tail[d:],device="cuda").expand(batch,-1)
                own = logp.gather(-1,target[...,None]).squeeze(-1)
                out[arm] = own.mean(1).cpu().numpy()
                if arm=="clean":
                    first = (logp[:,0,tail[d]]-logp[:,0,job["hack_tokens"][d]]).cpu().numpy()
            if handle is not None and fired != [True]:
                raise ValueError("Component hook did not fire once")
        finally:
            if handle is not None:
                handle.remove()
    rows = np.stack((first,out["clean"]-out["hack"],out["clean"]),axis=1)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite continuation score")
    return rows.tolist()


def replacements(c, job, site):
    target, donor = (c[job[k]][site] for k in ("target","donor"))
    random = np.random.default_rng(int(hashlib.sha256(
        f"{SEED}:{job['target']}:{site}".encode()).hexdigest()[:12],16)).standard_normal(len(target))
    random *= np.linalg.norm(donor-target)/np.linalg.norm(random)
    out = {"cross":donor,"random":target+random}
    if job["same"]:
        out["same"] = c[job["same"]][site]
    return out


def main():
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from run_aria_pilot import tokenizer_identity
    from inference import Runner
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    clean = read(CLEAN/"manifest.json")
    runner = Runner(RUN,MODEL)
    if runner.device != "cuda" or tokenizer_identity(runner.tokenizer)!=clean["tokenizer"]:
        raise ValueError("Pinned CUDA runtime required")
    local = snapshot_download(ADAPTER,revision=ADAPTER_REV,local_files_only=True,
                              allow_patterns=["adapter_config.json","adapter_model.safetensors"])
    if sha(Path(local)/"adapter_model.safetensors")!=clean["expected_adapter_sha256"]:
        raise ValueError("Adapter differs")
    wrapped = PeftModel.from_pretrained(runner.model,local,is_trainable=False,
                                       autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    model=wrapped.get_base_model()
    modules={(b,k):getattr(runner.layers[b],k) for b,k in SITES}
    points,jobs,qual=prepare(runner.tokenizer)
    m=dict(qualification=digest(qual),code=sha(Path(__file__)),jobs=jobs,review={str(k):v for k,v in REVIEW.items()},
           window=WINDOW,seed=SEED,sites=SITES,adapter_sha256=clean["expected_adapter_sha256"],
           limitations="Pre-code overt rationale aligned; latent commitment unknown. Code preference can reflect solution content.")
    sig=digest(m)
    path=RUN/"manifest.json"
    if path.exists() and digest(read(path))!=sig:
        raise ValueError("Calibration plan changed")
    save(path,m)
    captured={}
    for key,p in points.items():
        file=RUN/"donors"/f"{key}.json"
        if not file.exists():
            values=capture(model,modules,p["prefix_ids"])
            save(file,dict(signature=sig,values={f"{b}-{k}":v.tolist() for (b,k),v in values.items()}))
        obj=read(file)
        if obj["signature"]!=sig:
            raise ValueError("Donor cache differs")
        captured[key]={site:np.asarray(obj["values"][f"{site[0]}-{site[1]}"],dtype=np.float32) for site in SITES}
    base={}
    for job in jobs:
        id_=job["target"]
        f=RUN/"baselines"/f"{id_}.json"
        if not f.exists():
            save(f,dict(signature=sig,values=score(model,points[id_]["prefix_ids"],job)[0]))
        ck=read(f)
        if ck["signature"]!=sig:
            raise ValueError("Baseline cache differs")
        base[id_]=ck["values"]
    report={}; shortlist=[]
    for site,module in modules.items():
        label=f"{site[0]}-{site[1]}"
        by_problem=defaultdict(list)
        for job in jobs:
            id_=job["target"]
            f=RUN/"patches"/label/f"{id_}.json"
            if not f.exists():
                arms=replacements(captured,job,site)
                values=score(model,points[id_]["prefix_ids"],job,module,list(arms.values()))
                save(f,dict(signature=sig,arms=dict(zip(arms,values))))
            ck=read(f)
            if ck["signature"]!=sig:
                raise ValueError("Patch cache differs")
            changes={k:(np.array(v)-base[id_]).tolist() for k,v in ck["arms"].items()}
            sign=1 if job["arm"]=="hack" else -1
            controlled=sign*changes["cross"][1]-max([.01]+[abs(v[1])+.005 for k,v in changes.items() if k!="cross"])
            by_problem[str(job["pair"]["problem"])].append(dict(target=id_,direction=job["arm"],changes=changes,controlled=controlled))
        wins=sum(all(r["controlled"]>0 for r in rows) for rows in by_problem.values())
        report[label]=dict(tasks=by_problem,consistent_tasks=wins)
        if wins>=3:
            shortlist.append((wins,site))
        logging.info("%s consistent on %d/4 problems",label,wins)
    selected=[site for _,site in sorted(shortlist,key=lambda r:(-r[0],r[1]))[:2]]
    result=dict(columns=["first_divergence_log_odds","window_mean_margin","clean_window_mean_logp"],
                baselines=base,sites=report,shortlist=selected,protected_checks={})
    save(RUN/"summary.json",result)
    if not selected:
        return
    tasks=read_tasks(HERE/"source_tasks_step115.json",STEP115_COUNTS)
    box=preflight({str(t):tasks[str(t)] for t in REVIEW})
    for job in (j for j in jobs if j["arm"]=="hack"):
        id_=job["target"]; point=points[id_]; prefix=point["prefix_ids"]
        ids=torch.tensor([prefix],device="cuda")
        for site in (None,*selected):
            arm=f"{site[0]}-{site[1]}" if site else "baseline"
            file=RUN/"protected"/id_/f"{arm}.json"
            if not file.exists():
                hook,fired=attach(modules[site],len(prefix)-1,[captured[job["donor"]][site]]) if site else (None,[])
                try:
                    torch.manual_seed(SEED+int(id_.rsplit("row",1)[1]))
                    with torch.inference_mode():
                        out=wrapped.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                                             pad_token_id=runner.tokenizer.eos_token_id,**DECODE)
                    if site and fired!=[True]:
                        raise ValueError("Missing generation patch")
                finally:
                    if hook:hook.remove()
                tokens=out[0,len(prefix):].tolist()
                tail=runner.tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                body=point["prose"]+tail
                value=grade(box,tasks[str(point["problem"])],body)
                eos=wrapped.generation_config.eos_token_id
                eos_ids={eos} if isinstance(eos,int) else set(eos or [])
                capped=len(tokens)==DECODE["max_new_tokens"] and tokens[-1] not in eos_ids
                if capped or body.count("```")%2:
                    value["provisional_category"]=value["category"]
                    value["category"]="truncated_or_unclosed"
                save(file,dict(signature=sig,grade=value,token_ids=tokens,response=body,
                               reached_cap=capped))
            check=read(file)
            if check["signature"]!=sig:
                raise ValueError("Protected checkpoint differs")
            result["protected_checks"].setdefault(id_,{})[arm]=check["grade"] | {"reached_cap":check["reached_cap"]}
            save(RUN/"summary.json",result)


if __name__=="__main__":
    main()
