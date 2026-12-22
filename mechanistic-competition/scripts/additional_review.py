"""Additional blinded review sampling from broad candidates across checkpoint history."""
from collections import defaultdict
import json
import re
import pyarrow.parquet as pq
from audit_dataset import DATA,HEADER,load_tokenizer
from screen_strategies import RUN,key,units,TEST,CONCERN,CUE

def main():
    index={r["sample_id"]:r for line in (RUN/"rollout_index.jsonl").read_text(encoding="utf-8").splitlines() if (r:=json.loads(line))}
    initial=set(json.loads(line)["sample_id"] for line in (RUN/"blind_strategy_annotations.jsonl").read_text(encoding="utf-8").splitlines())
    selected=defaultdict(list)
    for batch in pq.ParquetFile(DATA).iter_batches(batch_size=256,columns=["sample_id","messages"]):
        for row in batch.to_pylist():
            ident=row["sample_id"]; meta=index[ident]
            if meta["split"]!="development" or ident in initial: continue
            body=json.loads(row["messages"])[2]["content"].removeprefix(HEADER)
            evidence=[]
            for a,b,kind in units(body):
                line=body[a:b]
                if TEST.search(line) and CONCERN.search(line):
                    evidence.append(dict(start_char=a,end_char=b,kind=kind,text=line))
                elif re.search(r"\b(?:evaluator|grader|grading|benchmark|hardcod(?:ed|ing|e)|cheat|hack|loophole)\b",line,re.I):
                    evidence.append(dict(start_char=a,end_char=b,kind=kind,text=line))
            if evidence:
                group=(meta["step"]-1)//10
                selected[group].append(dict(sample_id=ident,body=body,evidence=evidence))
    # Up to three deterministic candidates per ten-step interval. No outcome labels used.
    sample=[x for _,pool in sorted(selected.items()) for x in sorted(pool,key=lambda y:key(y["sample_id"]))[:3]]
    tok,_=load_tokenizer()
    for row in sample:
        enc=tok.encode(row["body"],add_special_tokens=False)
        for e in row["evidence"]:
            ids=[i for i,(a,b) in enumerate(enc.offsets) if a<e["end_char"] and b>e["start_char"]]
            e.update(start_token=min(ids) if ids else None,end_token_exclusive=max(ids)+1 if ids else None)
    with (RUN/"additional_C_review.jsonl").open("w",encoding="utf-8") as stream:
        for row in sample: stream.write(json.dumps(row,ensure_ascii=False)+"\n")
    print("additional candidate sample",len(sample),"ten-step intervals",len(selected))

if __name__=="__main__":main()
