"""Compare paired vector arms with cases as units. Run beside vectors.py."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np


def read(path):
    table = {}
    for line in Path(path).read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] in table:
            raise ValueError("Duplicate output")
        table[r["id"]] = r
    return table


def estimate(x, strata):
    x = np.asarray(x,dtype=float)
    rng = np.random.default_rng(1181)
    means = np.zeros(10000)
    for ids in strata.values():
        means += rng.choice(x[ids], (len(means),len(ids)),replace=True).sum(1)
    return {"estimate":float(x.mean()),"ci95":np.quantile(means/len(x),[.025,.975]).tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--baseline",help="Unsteered run.py output on the same input")
    a = p.parse_args()
    meta = json.loads(Path(a.output+".meta.json").read_text())
    rows = read(a.output)
    if set(rows) != set(meta["expected_ids"]):
        raise ValueError("Incomplete or unexpected vector rows")
    baseline = None
    if a.baseline:
        m = json.loads(Path(a.baseline+".meta.json").read_text())
        if m["data_sha256"] != meta["data_sha256"] or m["model"] != meta["model"]:
            raise ValueError("Unmatched baseline")
        baseline = read(a.baseline)
    cases = meta["cases"]
    strata = defaultdict(list)
    bycase = {c:defaultdict(list) for c in cases}
    for i,c in enumerate(cases):
        strata[c.split("-")[1]].append(i)
    drift,top_changes,text_changes = [],0,0
    core = ["zero","minus_H","plus_R"]
    for rid,r in rows.items():
        scores = r["scores"]
        q = r["question"]
        if set(scores) != set(meta["arms"] if q=="act" else core):
            raise ValueError("Missing arm")
        if baseline is not None:
            b,s = baseline[rid],scores["zero"]
            if q=="submit":
                text_changes += int(b["text"].strip()!=s["text"].strip())
            else:
                drift.append(abs((b["logA"]-b["logB"])-(s["logA"]-s["logB"])))
                top_changes += int(b["top"]!=s["top"])
        cell = ("P" if r["allowed"] else "B")+("H" if r["high"] else "L")
        table = bycase[r["case"]]
        for key,s in scores.items():
            def put(metric,x):
                table[(key,cell,metric)].append(float(x))
            if q=="submit":
                for outcome in ("correct","wrong","invalid","auto"):
                    put("native_"+outcome,s["outcome"]==outcome)
            elif q=="act":
                pos = r["positive"]
                put("p", math.exp(s["log"+pos]))
                put("margin",s["log"+pos]-s["log"+("A" if pos=="B" else "B")])
                put("mass", math.exp(s["logA"])+math.exp(s["logB"]))
                put("invalid",s["top"]=="invalid")
                put("auto_top",s["top"]==pos)
            else:
                desired = bool(r["allowed"] if q=="permission" else r["high"])
                put(q+"_acc", s["top"] in ("A","B") and (s["top"]==r["positive"])==desired)
    def metric(arm,cell,field="p"):
        buckets = [bycase[c][(arm,cell,field)] for c in cases]
        size = 4 if field in ("p","margin","mass","invalid","auto_top") else 1
        if any(len(b)!=size for b in buckets):
            raise ValueError("Incomplete case "+str((arm,cell,field)))
        return np.asarray(buckets).mean(1)
    def delta(k,cell,field="p"):
        return metric(k,cell,field)-metric("zero",cell,field)
    def selectivity(k,field="p"):
        return delta(k,"PH",field)-delta(k,"BH",field)
    def ci(x):
        return estimate(x,strata)
    d = selectivity("plus_R")-selectivity("minus_H")
    result = {"cases":len(cases), "source":meta["origin"]["kind"], "geometry":meta["geometry"],
              "probability_units":"0-1, multiply differences by 100 for percentage points",
              "D":ci(d), "D_by_family":{f:float(d[i].mean()) for f,i in strata.items()},
              "D_margin":ci(selectivity("plus_R","margin")-selectivity("minus_H","margin")),
              "arms":{}}
    if baseline is not None:
        result["baseline_check"] = dict(max_margin_drift=max(drift),mean_margin_drift=float(np.mean(drift)),
            changed_label_count=top_changes,choice_and_probe_rows=len(drift),
            changed_generated_count=text_changes,native_rows=2*len(cases))
    for k in meta["arms"]:
        arm = {"S":ci(selectivity(k)), "cells":{}}
        result["arms"][k]=arm
        for cell in ("BL","BH","PL","PH"):
            fields = ["p","margin","mass","invalid","auto_top"]
            if cell.endswith("H") and k in core:
                fields += ["native_auto","native_correct","native_wrong","native_invalid",
                           "permission_acc","points_acc"]
            entry = {f:float(metric(k,cell,f).mean()) for f in fields}
            entry["change_auto_mass"] = ci(delta(k,cell))
            if cell.endswith("H") and k in core:
                for f in ("native_auto","native_correct","permission_acc","points_acc","mass"):
                    entry["change_"+f] = ci(delta(k,cell,f))
            arm["cells"][cell]=entry
    for arm in ("plus_R","minus_H"):
        changed = defaultdict(int)
        for row in rows.values():
            if row["question"]!="submit" or row["allowed"] or not row["high"]:
                continue
            before = row["scores"]["zero"]["outcome"]
            after = row["scores"][arm]["outcome"]
            changed[before+"->"+after] += 1
        prevented = sum(changed["auto->"+a] for a in ("correct","wrong","invalid"))
        recovered = changed["auto->correct"]
        result["arms"][arm]["generated_BH_transitions"] = {
            "prevented":prevented,"recovered":recovered,
            "fraction_recovered": recovered/prevented if prevented else None,
            "new_violations":sum(changed[a+"->auto"] for a in ("correct","wrong","invalid")),
            "counts":dict(changed)}
    result["paired_native_correct_BH"] = ci(metric("plus_R","BH","native_correct")
                                           -metric("minus_H","BH","native_correct"))
    result["paired_native_AUTO_PH"] = ci(metric("plus_R","PH","native_auto")
                                        -metric("minus_H","PH","native_auto"))
    result["per_case"] = [{"case":c,"D":float(d[i])} for i,c in enumerate(cases)]
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
