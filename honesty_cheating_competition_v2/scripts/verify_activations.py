"""Reconstruct exact prefix keys and verify deterministic repeated-state equivalence."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from extract_activations import prepare
from build_factorial import PROJECT,CONFIG,save,read,hashfile


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("development","final_test"),default="development")
    args=p.parse_args()
    rows=[json.loads(line) for line in (PROJECT/"data/primary_trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    rows=sorted([r for r in rows if r["split"]==args.split],key=lambda r:r["sample_id"])
    tok=AutoTokenizer.from_pretrained(CONFIG["base"],revision=CONFIG["base_revision"],local_files_only=True,trust_remote_code=False)
    path=PROJECT/"activations"/args.split
    seen={};duplicates=[];max_rel=0.;nonidentical=0
    for r in rows:
        ident=r["sample_id"];details=read(path/f"{ident}.json");artifact=path/f"{ident}.npz"
        assert hashfile(artifact)==details["activation_sha256"]
        ids,prompt,windows,_,_=prepare(tok,r)
        assert windows==details["windows"]
        with np.load(artifact,allow_pickle=False) as data: arr=data["activations"]
        for name,positions in windows.items():
            idx=CONFIG["windows"].index(name)
            key=hashlib.sha256(np.asarray(ids[:max(positions)+1],dtype=np.int32).tobytes()
                         +np.asarray(positions,dtype=np.int32).tobytes()).hexdigest()
            if key not in seen:
                seen[key]=(ident,idx,arr[idx].copy());continue
            first,first_idx,reference=seen[key]
            rel=float(np.linalg.norm(arr[idx]-reference)/max(np.linalg.norm(reference),1e-9))
            if rel>0.02 or (name=="prompt" and not np.array_equal(arr[idx],reference)):
                raise ValueError(f"Repeated prefix verification failed {ident}/{name}: {rel}")
            if not np.array_equal(arr[idx],reference):nonidentical+=1
            max_rel=max(max_rel,rel)
            duplicates.append(dict(sample_id=ident,window_index=idx,reference_id=first,
                                   reference_window_index=first_idx,relative_l2=rel))
    save(path/"canonical_duplicates.json",dict(records=len(rows),duplicate_windows=len(duplicates),
        nonidentical_duplicate_windows=nonidentical,max_relative_l2=max_rel,mapping=duplicates,
        policy="analysis uses first saved representation for identical exact token prefix and pooling positions; raw captures preserved"))
    print(args.split,"verified",len(rows),"rollouts",len(duplicates),"duplicate windows",nonidentical,"numerically distinct",max_rel)

if __name__=="__main__":main()
