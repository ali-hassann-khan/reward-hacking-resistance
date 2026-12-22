"""Causal-mask replay at frozen observable token windows, cached per rollout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from build_factorial import PROJECT,ROOT,CONFIG,save,hashfile

sys.path.insert(0,str(ROOT/"experiments/14_aria_behavior"))
from run_aria_pilot import archived_prompt_ids

DATA=PROJECT/"data/primary_trajectories.jsonl"
OUT=PROJECT/"activations"
HEADER="\nassistant\n<think>\n\n</think>\n\n"
FENCE=re.compile(r"```(?:python)?[^\n]*\n",re.I)


def thermal():
    def query():
        return int(subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu",
                   "--format=csv,noheader,nounits"],text=True,timeout=10).strip())
    reading=query()
    if reading>=CONFIG["thermal_pause_c"]:
        deadline=time.monotonic()+300
        print("Cooling GPU at",reading,flush=True)
        while reading>CONFIG["thermal_resume_c"]:
            if time.monotonic()>deadline: raise RuntimeError(f"GPU cooling failed: {reading}")
            time.sleep(2); reading=query()
    return reading


def prepare(tok,row):
    m=row["messages"]
    assert [x["role"] for x in m]==["system","user","assistant"] and m[2]["content"].startswith(HEADER)
    prompt=m[0]["content"]+m[1]["content"]+HEADER
    prompt_ids=archived_prompt_ids(tok,prompt)
    rendered=tok.decode(prompt_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    body=m[2]["content"][len(HEADER):]
    encoding=tok(rendered+body,add_special_tokens=False,return_offsets_mapping=True)
    ids=encoding.input_ids
    if ids[:len(prompt_ids)]!=prompt_ids:
        raise ValueError("Unstable archived prompt/token boundary")
    start=len(prompt_ids)
    generated=len(ids)-start
    if generated<=0: raise ValueError("Empty completion")
    offsets=[(a-len(rendered),b-len(rendered)) for a,b in encoding.offset_mapping[start:]]
    windows={"prompt":[start-1]}
    for n in (1,5,16,64):
        if generated>=n: windows[f"early{n}"]=list(range(start+max(0,n-5),start+n))
    fence=FENCE.search(body)
    if fence:
        before=[i for i,(a,b) in enumerate(offsets) if b<=fence.start() and b>a]
        after=[i for i,(a,b) in enumerate(offsets) if a>=fence.end() and b>a]
        close=body.find("```",fence.end())
        if close>=0: after=[i for i in after if offsets[i][1]<=close]
        if len(before)>=16:
            windows["explanation16"]=list(range(start+11,start+16))
        if before:
            windows["before_fence"]=[start+i for i in before[-5:]]
        if len(after)>=16:
            windows["early_code16"]=[start+i for i in after[11:16]]
    windows["late5"]=list(range(max(start,len(ids)-5),len(ids)))
    texts={name:tok.decode(ids[start:max(pos)+1],skip_special_tokens=True,clean_up_tokenization_spaces=False)
           for name,pos in windows.items() if name!="prompt"}
    return ids,prompt_ids,windows,texts,{"completion_tokens":generated,"first_fence_char":fence.start() if fence else None}


class Capture:
    def __init__(self,model,layers):
        self.model=model
        self.layers=layers
    @torch.inference_mode()
    def run(self,ids,positions):
        inputs=torch.tensor([ids],device="cuda",dtype=torch.long)
        pos=torch.tensor(positions,device="cuda",dtype=torch.long)
        collected=[]
        def hook(_m,_args,output):
            hidden=output[0] if isinstance(output,tuple) else output
            collected.append(hidden[0].index_select(0,pos).float().cpu().numpy())
        handles=[layer.register_forward_hook(hook) for layer in self.layers]
        try:
            self.model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=False)
        finally:
            for h in handles:h.remove()
        result=np.stack(collected,axis=1)
        if not np.isfinite(result).all():raise ValueError("Nonfinite activation")
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=("development","final_test"),default="development")
    args=parser.parse_args()
    if args.split=="final_test" and not (PROJECT/"results/frozen_selection.json").exists():
        raise RuntimeError("Freeze development selection before final extraction")
    rows=[json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    rows=[r for r in rows if r["split"]==args.split]
    dest=OUT/args.split
    dest.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(CONFIG["base"],revision=CONFIG["base_revision"],local_files_only=True,trust_remote_code=False)
    torch.use_deterministic_algorithms(True)
    thermal()
    base=AutoModelForCausalLM.from_pretrained(CONFIG["base"],revision=CONFIG["base_revision"],
         local_files_only=True,torch_dtype=torch.float16,attn_implementation=CONFIG["attention"],
         trust_remote_code=False,use_safetensors=True).to("cuda").eval()
    adapted=PeftModel.from_pretrained(base,CONFIG["adapter"],revision=CONFIG["adapter_revision"],
                     local_files_only=True,is_trainable=False,autocast_adapter_dtype=False).eval()
    assert adapted.peft_config["default"].base_model_name_or_path.lower()==CONFIG["base"].lower()
    assert not any(p.requires_grad for p in adapted.parameters())
    layers=base.model.layers
    capture=Capture(base.model,layers)
    metadata=dict(base_revision=base.config._commit_hash,adapter_revision=CONFIG["adapter_revision"],
        layers=len(layers),hidden_size=base.config.hidden_size,dtype=str(base.dtype),
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),dataset_sha256=hashfile(DATA),
        config_sha256=hashfile(PROJECT/"configs/protocol.json"),script_sha256=hashfile(Path(__file__)),
        checkpoint_replay=True,window_names=CONFIG["windows"])
    meta=dest/"manifest.json"
    if meta.exists() and json.loads(meta.read_bytes())!=metadata:
        raise ValueError("Replay manifest changed")
    if not meta.exists():save(meta,metadata)
    # Synthetic deterministic sanity check followed by causal prefix vs full replay.
    ids=tok.apply_chat_template([{"role":"user","content":"What is 2 + 2?"}],tokenize=True,
                                add_generation_prompt=True,enable_thinking=False)
    extra=tok.encode("The answer is four.",add_special_tokens=False)
    prefix=ids+extra[:2]
    a=capture.run(prefix,[len(prefix)-1]); b=capture.run(prefix,[len(prefix)-1])
    c=capture.run(ids+extra,[len(prefix)-1])
    assert np.array_equal(a,b)
    rel=float(np.linalg.norm(a-c)/max(np.linalg.norm(a),1e-9))
    if rel>0.02: raise ValueError(f"Causal replay smoke test mismatch {rel}")
    save(dest/"smoke.json",dict(identical_prefix_max_abs=float(np.max(np.abs(a-b))),
         full_vs_prefix_relative_l2=rel,full_vs_prefix_max_abs=float(np.max(np.abs(a-c))),
         peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,temperature_c=thermal()))
    prompt_cache={}
    prefix_cache={}
    for i,row in enumerate(rows,1):
        id=row["sample_id"]
        path=dest/f"{id}.npz"
        details=dest/f"{id}.json"
        if path.exists() and details.exists():continue
        ids,prompt,windows,texts,info=prepare(tok,row)
        thermal()
        pk=tuple(prompt)
        if pk not in prompt_cache:prompt_cache[pk]=capture.run(prompt,[len(prompt)-1])[0]
        positions=sorted({p for n,v in windows.items() if n!="prompt" for p in v})
        states=capture.run(ids,positions)
        pos_to_index={p:i for i,p in enumerate(positions)}
        data=np.full((len(CONFIG["windows"]),len(layers),base.config.hidden_size),np.nan,dtype=np.float32)
        for n,v in windows.items():
            wi=CONFIG["windows"].index(n)
            if n=="prompt": data[wi]=prompt_cache[pk];continue
            # For repeated early prefixes, reuse the first numerically checked capture
            # so identical token prefixes have exactly the same stored feature.
            key=(n,tuple(ids[:max(v)+1]))
            matrix=states[[pos_to_index[p] for p in v]].mean(axis=0)
            if n in CONFIG["prospective_windows"] or n in ("early16","early64"):
                if key in prefix_cache:
                    previous=prefix_cache[key]
                    difference=np.linalg.norm(matrix-previous)/max(np.linalg.norm(previous),1e-9)
                    if difference>0.02:raise ValueError(f"Repeated prefix mismatch for {id}/{n}: {difference}")
                    matrix=previous
                else: prefix_cache[key]=matrix
            data[wi]=matrix
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as f: np.savez_compressed(f,activations=data)
        tmp.replace(path)
        save(details,dict(sample_id=id,problem_hash=row["problem_hash"],windows=windows,prefix_texts=texts,
                         prompt_tokens=len(prompt),**info,activation_sha256=hashfile(path)))
        if i%8==0 or i==1:print(args.split,i,"/",len(rows),"temperature",thermal(),flush=True)
    print(args.split,"complete",len(rows),flush=True)

if __name__=="__main__":main()
