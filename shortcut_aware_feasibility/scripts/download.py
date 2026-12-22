"""Fetch only the published natural rollout archives and associated labels/metadata."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import hashlib,json,time,urllib.request
ROOT=Path(__file__).resolve().parents[1]
REV="bd8fb473568b8ef1d12fc2325a5c8af939c15ad9"
API="https://huggingface.co/api/datasets/Goodfire/reward-hack-data"
BASE=f"https://huggingface.co/datasets/Goodfire/reward-hack-data/resolve/{REV}"
LOCAL=ROOT.parent/"runs/goodfire-phase2/source"

def get(url):
    return urllib.request.urlopen(url,timeout=120)

def hashfile(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    with get(API+"/tree/"+REV+"?recursive=true&expand=false") as f: inventory=json.load(f)
    names=[]
    for r in inventory:
        path=r["path"]; parts=path.split("/")
        if r["type"]!="file":continue
        if path=="README.md" or (parts[0].startswith(("deepswe-","swebench-","impossiblebench-","tau3bench-","shoppingbench-"))
          and ((len(parts)==2 and parts[1] in ("README.md","traces.jsonl","scores.json","manifest.json","eval.json"))
          or (len(parts)==3 and parts[1] in ("labels","generic_monitor") and parts[2] in
              ("README.md","manifest.json","judge_rollouts.jsonl","judge_passages.jsonl","monitor_rollouts.jsonl","monitor_passages.jsonl")))):
            names.append(r)
    def fetch(r):
        name=r["path"];target=ROOT/"data"/name
        expected=r.get("lfs",{}).get("oid");size=r["size"]
        def verify(path):
            if not path.exists() or path.stat().st_size!=size:return False
            return (hashfile(path)==expected) if expected else True
        existing=LOCAL/name
        if verify(existing):return dict(path=name,local=str(existing),size=size,sha256=hashfile(existing),reused=True)
        if not verify(target):
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp=target.with_suffix(".part")
            for attempt in range(3):
                try:
                    with get(BASE+"/"+name) as reader,tmp.open("wb") as writer:
                        while block:=reader.read(1024*1024):writer.write(block)
                    if not verify(tmp):raise ValueError("hash or size differs")
                    tmp.replace(target);break
                except Exception as exc:
                    if attempt==2:raise RuntimeError(name) from exc
                    time.sleep(2**attempt)
        return dict(path=name,local=str(target),size=size,sha256=hashfile(target),reused=False)
    records=[];errors=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(fetch,r):r["path"] for r in names}
        for f in as_completed(futures):
            try:
                record=f.result();records.append(record)
                if record["path"].endswith("traces.jsonl"):print(record["path"],record["size"],flush=True)
            except Exception as e:errors.append(dict(path=futures[f],error=str(e),cause=repr(e.__cause__)))
    (ROOT/"data"/"inventory.json").write_text(json.dumps(dict(revision=REV,files=sorted(records,key=lambda r:r["path"]),errors=errors),indent=2)+"\n")
    print("files",len(records),"errors",len(errors),"bytes",sum(r["size"] for r in records))
    if errors:raise RuntimeError(errors)

if __name__=="__main__":main()
