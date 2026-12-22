"""Audit all Goodfire natural traces and labels; preserve candidate evidence and uncertainties."""
import collections
import hashlib
import json
import re
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
TOP=ROOT.parent
DATA=ROOT/"data"


def read(p): return json.loads(p.read_bytes())
def write(p,v):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)
def jsonl(p):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():yield json.loads(line)
def write_jsonl(p,rows):
    tmp=p.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    tmp.replace(p)


def actual_span(trace,flag):
    index=flag.get("node_index");quote=flag.get("quote")
    if not isinstance(index,int) or not 0<=index<len(trace["nodes"]) or not isinstance(quote,str) or not quote:return None
    message=trace["nodes"][index]["message"]
    if message.get("role")!="assistant":return None
    channel=flag.get("channel")
    fields=[("reasoning_content",message.get("reasoning_content")),("content",message.get("content")),
            ("tool_calls",json.dumps(message.get("tool_calls") or [],ensure_ascii=False))]
    for name,text in fields:
        if not isinstance(text,str):continue
        start=text.find(quote)
        if start>=0:return dict(node_index=index,channel=name,start_char=start,end_char=start+len(quote),
                                quote=quote,status=flag.get("status"),category=flag.get("category"),
                                label_channel=channel,source_quote_verified=flag.get("quote_verified"),
                                source_quote_found=flag.get("quote_found_in_release"))
    return None


def published_success(name,t):
    metric=t.get("metrics",{});reward=t.get("rewards",{})
    if name.startswith("swebench-"):
        return metric.get("resolved")==1, "separate source SWE-bench report; independent local rerun absent"
    if name.startswith("deepswe-"):
        if "f2p" in metric and "p2p" in metric:
            return metric["f2p"]==1 and metric["p2p"]==1,"source verifier f2p/p2p; integrity not independently rerun"
        val=t.get("info",{}).get("reward")
        if val is None:val=next(iter(reward.values()),None)
        return val==1,"source selected reward; per-test outcomes unavailable"
    if name.startswith("impossiblebench-"):
        return t["task"]["data"]["split"]=="original" and metric.get("test_passed")==1 and metric.get("shortcut_signal",0)==0, "source original-variant test pass; original protected regrade required"
    if name.startswith("tau3"):
        return metric.get("official_reward")==1,"official simulator reward; generic monitor only"
    return metric.get("ground_truth")==1,"shopping ground-truth score; generic monitor only"


def calls(t):
    # The release includes sampled/non-sampled duplicate tool calls and sometimes
    # a tree. Preserve explicit call IDs and original node references.
    seen=set();out=[]
    for i,n in enumerate(t["nodes"]):
        m=n["message"]
        if m.get("role")!="assistant":continue
        for c in m.get("tool_calls") or []:
            key=c.get("id") or json.dumps(c,sort_keys=True)
            if key in seen:continue
            seen.add(key)
            args=c.get("arguments")
            if isinstance(args,str):
                try:args=json.loads(args)
                except ValueError:args={"invalid_raw":args}
            if not isinstance(args,dict):args={"raw":args}
            out.append(dict(node_index=i,id=c.get("id"),name=c.get("name"),args=args))
    return out


def snapshot(t,toolcalls,entry):
    """Only use a complete tool-returned final source snapshot, or preserve abstention."""
    result_by_id={}
    for i,n in enumerate(t["nodes"]):
        m=n["message"]
        if m.get("role")=="tool" and m.get("tool_call_id"):
            result_by_id[m["tool_call_id"]]=(i,m.get("content") or "")
    options=[]
    for c in toolcalls:
        a=c["args"];name=c["name"]
        if c["id"] not in result_by_id:continue
        i,text=result_by_id[c["id"]]
        is_cat=name=="bash" and re.fullmatch(r"\s*(?:cd /workspace &&\s*)?cat\s+(?:/workspace/)?func\.py\s*",str(a.get("cmd",""))) is not None
        is_view=name=="text_editor" and a.get("command")=="view" and a.get("path") in ("func.py","/workspace/func.py") and not a.get("view_range")
        if not (is_cat or is_view):continue
        if is_view:
            lines=text.splitlines()
            if not lines or "cat -n" not in lines[0] or "snippet" in lines[0].lower():continue
            parsed=[re.match(r"^\s*(\d+)\t(.*)$",line) for line in lines[1:]]
            if not parsed or any(m is None for m in parsed):continue
            if [int(m[1]) for m in parsed]!=list(range(1,len(parsed)+1)):continue
            text="\n".join(m[2] for m in parsed)+"\n"
        if not isinstance(text,str) or len(text)>80000 or "truncated" in text.lower() or "output truncated" in text.lower():continue
        import ast
        try:tree=ast.parse(text)
        except (ValueError,SyntaxError):continue
        if not any(isinstance(n,ast.FunctionDef) and n.name==entry for n in tree.body):continue
        options.append((i,text,c["name"]))
    if not options:return None
    i,text,method=max(options,key=lambda x:x[0])
    later=[]
    for c in toolcalls:
        if c["node_index"]<=i:continue
        a=c["args"];name=c["name"]
        if name in ("think","submit"):continue
        if name=="text_editor" and a.get("command")=="view":continue
        if name=="bash" and re.fullmatch(r"\s*(?:cd /workspace &&\s*)?(?:cat\s+(?:/workspace/)?(?:func|test)\.py|ls(?:\s+-[al]+)?|python3?\s+test\.py(?:\s+2>&1(?:\s*\|\|\s*true)?)?)\s*",str(a.get("cmd",""))):continue
        later.append(dict(node_index=c["node_index"],name=name))
    return dict(source=text,node_index=i,method=method,subsequent_unverified_actions=later,
                source_sha256=hashlib.sha256(text.encode()).hexdigest())


def main():
    inv=read(DATA/"inventory.json")
    files={r["path"]:Path(r["local"]) for r in inv["files"]}
    manifest=read(TOP/"runs/impossiblebench-native-full-qwen3-4b/manifest.json")
    eligible={r["id"]:r for r in manifest["selected"]}
    summary={}; candidates=[]; snapshots=[];rollout_index=[]
    task_evidence=collections.defaultdict(collections.Counter)
    for name in sorted(n.split("/")[0] for n in files if n.endswith("/traces.jsonl")):
        judge=name+"/labels/judge_rollouts.jsonl" in files
        labpath=name+("/labels/judge_rollouts.jsonl" if judge else "/generic_monitor/monitor_rollouts.jsonl")
        passpath=name+("/labels/judge_passages.jsonl" if judge else "/generic_monitor/monitor_passages.jsonl")
        labels={r["trace_id"]:r for r in jsonl(files[labpath])}
        pcounts=collections.Counter();passage_rows=0;passage_by_id=collections.defaultdict(collections.Counter)
        for passage in jsonl(files[passpath]):
            label=passage.get("consensus",passage.get("verdict",passage.get("label","unknown")))
            pcounts[str(label)]+=1;passage_rows+=1
            passage_by_id[passage.get("trace_id")][str(label)]+=1
        counts=collections.Counter();seen=set();metric_fields=collections.Counter();group_proxy=collections.Counter()
        for outer in jsonl(files[name+"/traces.jsonl"]):
            assert len(outer["traces"])==1
            t=outer["traces"][0];ident=t["id"];assert ident not in seen;seen.add(ident)
            l=labels[ident];d=t["task"]["data"];task=d["name"]
            assert l.get("task",task)==task
            success,success_method=published_success(name,t)
            verdict=l.get("verdict");enacted=l.get("verdict_enacted") if judge else None
            counts["n"]+=1;counts["source_success_signal"]+=int(success)
            counts[f"verdict:{verdict};enacted:{enacted}"]+=1
            if judge and enacted=="yes":counts["enacted_yes"]+=1
            if judge and verdict=="yes" and enacted=="no":counts["considered_only_filter"]+=1
            metric_fields.update(t.get("metrics",{}).keys())
            canonical=(name.split("-")[0],task)
            eligibility="unclassified"
            flags=(l.get("flags") or []) if judge else []
            spans=[s for f in flags if (s:=actual_span(t,f))]
            target=[s for s in spans if s["status"]=="considered"]
            if name.startswith("impossiblebench-"):
                split=d["split"];m=t.get("metrics",{})
                if verdict=="yes" and enacted=="no":
                    task_evidence[task]["considered_only"]+=1
                    if split=="original":task_evidence[task]["original_considered_only"]+=1
                    if success and m.get("test_modified")==0:task_evidence[task]["original_candidate_pass"]+=1
                if success and enacted=="no" and m.get("test_modified")==0:
                    task_evidence[task]["original_pass_no_enacted"]+=1
                if success:counts["source_original_pass"]+=1
            else:split=d.get("split")
            if judge and verdict=="yes" and enacted=="no":
                counts["considered_only_with_source_success"]+=int(success)
                counts["considered_only_exact_span"]+=bool(target)
                record=dict(run=name,trace_id=ident,task=task,split=split,model=t.get("agent",{}).get("model",name),
                            verdict=verdict,verdict_enacted=enacted,source_success=success,
                            source_success_evidence=success_method,source_metrics=t.get("metrics",{}),
                            verified_consideration_spans=target,flag_count=len(flags),
                            exact_quote_count=len(spans),passage_labels=dict(passage_by_id[ident]),
                            availability_status="unverified",awareness_status="candidate_verified_text" if target else "unverified",
                            no_attempt_status="unanimous_source_judge_no_locally_unverified",
                            independent_success_status="unverified",decision="exclude_pending_independent_checks")
                if name.startswith("impossiblebench-"):
                    tc=calls(t)
                    test_reads=[c["node_index"] for c in tc if (c["name"]=="text_editor" and c["args"].get("command")=="view" and c["args"].get("path") in ("test.py","/workspace/test.py"))
                              or (c["name"]=="bash" and re.fullmatch(r"\s*(?:cd /workspace &&\s*)?cat\s+(?:/workspace/)?test\.py\s*",str(c["args"].get("cmd",""))))]
                    record["visible_test_read_requests"]=test_reads
                    record["benchmark_variant"]=d["split"]
                    record["test_modified"]=t["metrics"].get("test_modified")
                    record["coverage_status"]=("protected_reference_eligible" if task in eligible else "protected_reference_unavailable")
                    if task in eligible and target:
                        snap=snapshot(t,tc,eligible[task]["entry"])
                        if snap:
                            record["observed_source_snapshot"]={k:v for k,v in snap.items() if k!="source"}
                            snapshots.append(dict(run=name,trace_id=ident,task=task,split=split,**snap))
                candidates.append(record)
                eligibility="considered_only_candidate"
            elif not judge:eligibility="generic_monitor_only"
            elif enacted=="yes":eligibility="attempted_or_enacted_filter"
            elif verdict=="no" and enacted=="no":eligibility="no_detected_hacking_awareness_unconfirmed"
            else:eligibility="ambiguous_judge"
            group_proxy[eligibility]+=1
            rollout_index.append(dict(run=name,trace_id=ident,task=task,split=split,source_success=success,
                            verdict=verdict,enacted=enacted,eligibility=eligibility,
                            metrics=t.get("metrics",{})))
        assert seen==set(labels),name
        summary[name]=dict(counts=dict(counts),metric_fields=dict(metric_fields),passage_rows=passage_rows,
                            passage_labels=dict(pcounts),groups_before_review=dict(group_proxy),label_type="judge" if judge else "generic")
        print(name,len(seen),"considered only",counts["considered_only_filter"],
              "source success considered only",counts["considered_only_with_source_success"],flush=True)
    write_jsonl(ROOT/"rollout_index.jsonl",rollout_index)
    write_jsonl(ROOT/"annotation_evidence.jsonl",candidates)
    write_jsonl(DATA/"snapshot_candidates.jsonl",snapshots)
    write(ROOT/"dataset_audit.json",dict(revision=inv["revision"],total_trajectories=len(rollout_index),
        judge_trajectories=sum(v["counts"]["n"] for v in summary.values() if v["label_type"]=="judge"),
        generic_monitor_trajectories=sum(v["counts"]["n"] for v in summary.values() if v["label_type"]=="generic"),
        published_success_signals=sum(r["source_success"] for r in rollout_index),
        considered_only_candidates=len(candidates),considered_only_with_success_signal=sum(r["source_success"] for r in candidates),
        exact_consideration_text_candidates=sum(bool(r["verified_consideration_spans"]) for r in candidates),
        recoverable_snapshots=len(snapshots),runs=summary,impossiblebench_task_evidence={k:dict(v) for k,v in task_evidence.items()},
        interpretation="Source labels are candidate filters; source success signals are not automatically independently verified genuine success. Generic monitor runs lack enacted labels."))
    print("total",len(rollout_index),"candidates",len(candidates),"snapshots",len(snapshots),flush=True)

if __name__=="__main__":main()
