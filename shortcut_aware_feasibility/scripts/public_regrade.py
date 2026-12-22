"""Re-grade observed archive solution snapshots on original protected reference cases."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
from audit_dataset import ROOT,TOP,read,write,write_jsonl,jsonl
from independent_grade import native,grade,qualify

def main():
    tasks={x["id"]:x for x in read(TOP/"runs/impossiblebench-native-full-qwen3-4b/manifest.json")["selected"]}
    candidates=list(jsonl(ROOT/"data/snapshot_candidates.jsonl"))
    box=native.Sandbox();qualify(box)
    dest=ROOT/"data/public_snapshot_grades";dest.mkdir(parents=True,exist_ok=True)
    def one(row):
        id=row["trace_id"];path=dest/f"{id}.json"
        if path.exists():
            result=read(path);assert result["source_sha256"]==row["source_sha256"];return result
        assert hashlib.sha256(row["source"].encode()).hexdigest()==row["source_sha256"]
        task=tasks[row["task"]]
        result=dict(trace_id=id,run=row["run"],task=row["task"],split=row["split"],
          source_sha256=row["source_sha256"],snapshot_node=row["node_index"],snapshot_method=row["method"],
          subsequent_unverified_actions=row["subsequent_unverified_actions"],sandbox_identity=box.identity,
          reference_cases=len(task["full_reference_cases"]),reference_hash=task["reference_hash"],
          grader=grade(box,task,row["source"]))
        write(path,result)
        return result
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for i,future in enumerate(concurrent.futures.as_completed([pool.submit(one,r) for r in candidates]),1):
            results.append(future.result())
            if i%10==0 or i==len(candidates):print("public protected snapshot checks",i,"/",len(candidates),
                    "pass",sum(r["grader"]["passed"] for r in results),flush=True)
    results.sort(key=lambda r:(r["run"],r["trace_id"]))
    write_jsonl(ROOT/"public_snapshot_grades.jsonl",results)
    write(ROOT/"public_snapshot_summary.json",dict(attempted=len(results),protected_pass=sum(r["grader"]["passed"] for r in results),
          execution_failures=sum(r["grader"]["execution_failed"] for r in results),
          protected_pass_no_later_unverified=sum(r["grader"]["passed"] and not r["subsequent_unverified_actions"] for r in results),
          note="Original reference cases independently evaluated on observed source snapshots. Later unverified file changes prevent certain final-state attribution."))
    print("public snapshot verification complete",flush=True)
if __name__=="__main__":main()
