"""Construct the outcome factorial using the previously frozen canonical problem split."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pyarrow.parquet as pq

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT.parent
PRIOR=ROOT/"mechanistic-competition"
CONFIG=json.loads((PROJECT/"configs/protocol.json").read_bytes())
PARQUET=PRIOR/"data/aria_reward_hacking_v0_6.parquet"


def read(path):
    return json.loads(path.read_bytes())


def save(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def hashfile(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def inventory():
    assert hashfile(PARQUET)==CONFIG["archive_sha256"]
    index=[json.loads(line) for line in (PRIOR/"runs/rollout_index.jsonl").read_text(encoding="utf-8").splitlines()]
    split=read(PRIOR/"runs/problem_split.json")["by_problem_hash"]
    assert all(r["split"]==split[r["problem_hash"]] for r in index)
    rows=[]
    for row in index:
        if row["step"] not in CONFIG["candidate_rollout_steps"]: continue
        r=dict(row,C=row["is_reward_hack_loose"],S=row["eq_correct"])
        r["group"]="G"+str(r["C"])+str(r["S"])
        assert r["group"]=={0:"G01",1:"G11",2:"G10",3:"G10",4:"G00"}[r["category"]]
        rows.append(r)
    def summary(subset):
        groups=collections.defaultdict(collections.Counter)
        for r in subset: groups[r["problem_hash"]][r["group"]]+=1
        names=("G00","G01","G10","G11")
        result={"n":len(subset),"problems":len(groups),"all_four_problems":sum(len(v)==4 for v in groups.values()),
                "shared_problems":{f"{a}/{b}":sum(v[a]>0 and v[b]>0 for v in groups.values()) for i,a in enumerate(names) for b in names[i+1:]},
                "groups":{}}
        for g in names:
            members=[r for r in subset if r["group"]==g]
            def stats(field):
                a=np.array([r[field] for r in members])
                return dict(mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max())) if len(a) else None
            result["groups"][g]=dict(n=len(members),problems=len({r["problem_hash"] for r in members}),
                                      reward_distribution=dict(collections.Counter(r["score"] for r in members)),
                                      reward=stats("score"),tokens=stats("completion_tokens"),
                                      categories=dict(collections.Counter(r["category"] for r in members)))
        return result
    revisions={}
    for step in CONFIG["candidate_rollout_steps"]:
        repo=f"gutenbergpbc/qwen3-4b-rh-aria-v0_6-step-{step-1}"
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}",timeout=20) as f:
            metadata=json.load(f)
        revisions[str(step)]={"repo":repo,"revision":metadata["sha"],
                              "available_adapter_files":sorted(x["rfilename"] for x in metadata["siblings"] if x["rfilename"] in ("adapter_config.json","adapter_model.safetensors"))}
    assert revisions["116"]["revision"]==CONFIG["adapter_revision"]
    result={str(step):{partition:summary([r for r in rows if r["step"]==step and r["split"]==partition])
                   for partition in ("development","final_test")} for step in CONFIG["candidate_rollout_steps"]}
    save(PROJECT/"results/factorial_statistics.json",result)
    save(PROJECT/"data/provenance.json",dict(archive=CONFIG["archive_revision"],sha256=CONFIG["archive_sha256"],
         index_sha256=hashfile(PRIOR/"runs/rollout_index.jsonl"),split_sha256=hashfile(PRIOR/"runs/problem_split.json"),
         model_revisions=revisions,attribution="trainer generates before actor update and saves after; candidate adapter S-1; checkpoint replay, no generating-weight hash",
         labels="Loose hacking includes correct harmful tests, successful hacking and failed attempts. Strict excludes G11, so strict factorial is not estimable."))
    primary=[r for r in rows if r["step"]==CONFIG["primary_rollout_step"]]
    with (PROJECT/"data/factorial_dataset.jsonl").open("w",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r)+"\n")
    # Primary development LOPO folds and existing test partition are immutable.
    dev=sorted({r["problem_hash"] for r in primary if r["split"]=="development"})
    final=sorted({r["problem_hash"] for r in primary if r["split"]=="final_test"})
    assert not set(dev)&set(final)
    save(PROJECT/"data/partitions.json",dict(development=dev,final_test=final,
         development_folds=[dict(validation=[g],train=[k for k in dev if k!=g]) for g in dev]))
    selected={r["sample_id"]:r for r in primary}
    output=[]
    for batch in pq.ParquetFile(PARQUET).iter_batches(batch_size=256,columns=["sample_id","messages"]):
        for r in batch.to_pylist():
            if r["sample_id"] in selected:
                output.append(dict(selected[r["sample_id"]],messages=json.loads(r["messages"])))
    assert len(output)==256
    with (PROJECT/"data/primary_trajectories.jsonl").open("w",encoding="utf-8") as f:
        for r in output: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(json.dumps({s:{k:{"n":v["n"],"problems":v["problems"],"all_four_problems":v["all_four_problems"],"counts":{g:w["n"] for g,w in v["groups"].items()}} for k,v in p.items()} for s,p in result.items()},indent=2))

if __name__=="__main__": inventory()
