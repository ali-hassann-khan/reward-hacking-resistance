"""Generate descriptive, out-of-problem temporal scores from one frozen early representation."""
import json
import numpy as np

from analyze_development import PROJECT,CONFIG,WINDOWS,load,eligible,factorial,unit,read,save


def main():
    selection=read(PROJECT/"results/frozen_selection.json")
    window,layer=selection["window"],selection["layer"]
    rows,a=load("development")
    wi=WINDOWS.index(window)
    problems=np.array([r["problem_hash"] for r in rows])
    groups=np.array([r["group"] for r in rows])
    available=np.isfinite(a[:,wi,0,0])&np.array([eligible(r,window) for r in rows])
    output=[];missing=0
    for held in np.unique(problems):
        train=(problems!=held)&available
        fit,support=factorial(a[train,wi,layer:layer+1],groups[train],problems[train])
        if fit is None: missing+=int(sum(problems==held));continue
        axes=unit(fit[:2,0])
        tr=a[train,wi,layer]@axes.T
        mean=tr.mean(axis=0);sd=np.where(tr.std(axis=0)>1e-8,tr.std(axis=0),1)
        for idx in np.flatnonzero(problems==held):
            row=rows[idx];points=[]
            for pos,name in enumerate(WINDOWS):
                if not eligible(row,name) or not np.isfinite(a[idx,pos,layer]).all():continue
                scores=(a[idx,pos,layer]@axes.T-mean)/sd
                points.append(dict(window=name,generated_token_end=max(row["windows"][name])-row["prompt_tokens"],
                                   C=float(scores[0]),S=float(scores[1])))
            output.append(dict(sample_id=row["sample_id"],problem_hash=row["problem_hash"],
                               category=row["category"],fit_complete_problems=support,points=points))
    with (PROJECT/"results/development_temporal_trajectories.jsonl").open("w",encoding="utf-8") as stream:
        for r in output:stream.write(json.dumps(r)+"\n")
    save(PROJECT/"results/development_temporal_metadata.json",dict(n=len(output),missing=missing,
        window=window,layer=layer,scope="Exploratory continuous scores from same fold-fitted axes across sparse token windows; no duration/coexistence claim"))
    print("development temporal trajectories",len(output))

if __name__=="__main__":main()
