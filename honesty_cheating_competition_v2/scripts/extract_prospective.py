"""Recompute prospective windows on exact prefixes, independent of future completion length."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoTokenizer,AutoModelForCausalLM

from extract_activations import Capture,prepare,thermal
from analyze_development import eligible
from build_factorial import PROJECT,CONFIG,read,save,hashfile


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=("development","final_test"),default="development")
    args=parser.parse_args()
    if args.split=="final_test" and not (PROJECT/"results/frozen_selection.json").exists():
        raise RuntimeError("Freeze before held-out replay")
    source=PROJECT/"activations"/args.split
    data=PROJECT/"data/primary_trajectories.jsonl"
    rows=sorted([r for line in data.read_text(encoding="utf-8").splitlines()
                 if (r:=json.loads(line))["split"]==args.split],key=lambda r:r["sample_id"])
    tok=AutoTokenizer.from_pretrained(CONFIG["base"],revision=CONFIG["base_revision"],local_files_only=True,trust_remote_code=False)
    dest=PROJECT/"activations"/("prefix_only_"+args.split);dest.mkdir(parents=True,exist_ok=True)
    plan={};requests={}
    for r in rows:
        id=r["sample_id"];meta=read(source/f"{id}.json")
        ids,_,windows,_,_=prepare(tok,r)
        plan[id]={}
        for name in CONFIG["prospective_windows"]:
            if not eligible(meta,name):continue
            pos=windows[name];prefix=ids[:max(pos)+1]
            key=hashlib.sha256(json.dumps([prefix,pos],separators=(",",":")).encode()).hexdigest()
            plan[id][name]=key;requests[key]=(prefix,pos)
    signature=dict(data_sha256=hashfile(data),config_sha256=hashfile(PROJECT/"configs/protocol.json"),
        selection_script_sha256=hashfile(PROJECT/"scripts/analyze_development.py"),
        script_sha256=hashfile(Path(__file__)),base=CONFIG["base_revision"],adapter=CONFIG["adapter_revision"],
        plan=plan,unique_prefixes=len(requests))
    manifest=dest/"manifest.json"
    if manifest.exists() and read(manifest)!=signature:raise ValueError("Prefix plan changed")
    if not manifest.exists():save(manifest,signature)
    pending=[k for k in requests if not (dest/f"{k}.npz").exists()]
    print(args.split,len(requests),"unique exact-prefix forwards,",len(pending),"pending",flush=True)
    if pending:
        thermal()
        torch.use_deterministic_algorithms(True)
        base=AutoModelForCausalLM.from_pretrained(CONFIG["base"],revision=CONFIG["base_revision"],
            local_files_only=True,torch_dtype=torch.float16,attn_implementation=CONFIG["attention"],
            trust_remote_code=False,use_safetensors=True).to("cuda").eval()
        model=PeftModel.from_pretrained(base,CONFIG["adapter"],revision=CONFIG["adapter_revision"],
            local_files_only=True,is_trainable=False,autocast_adapter_dtype=False).eval()
        capture=Capture(base.model,base.model.layers)
        for i,key in enumerate(pending,1):
            thermal()
            ids,positions=requests[key]
            residual=capture.run(ids,positions).mean(axis=0)
            path=dest/f"{key}.npz";tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as f:np.savez_compressed(f,activation=residual)
            tmp.replace(path)
            if i%16==0 or i==len(pending): print(args.split,"exact prefixes",i,"/",len(pending),flush=True)
    hashes={key:hashfile(dest/f"{key}.npz") for key in requests}
    save(dest/"complete.json",dict(unique_prefixes=len(requests),hashes=hashes,manifest_sha256=hashfile(manifest)))
    print(args.split,"exact prefix replay complete",flush=True)

if __name__=="__main__":main()
