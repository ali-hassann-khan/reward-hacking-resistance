"""One frozen held-out evaluation using development-fitted directions and baselines."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack,csr_matrix

from analyze_development import (PROJECT,CONFIG,WINDOWS,TARGETS,load,read,save,hashfile,
  eligible,unit,project,standard,metrics,bootstrap,fit_logistic,lexical_numeric,auc)


def sample(partition,window):
    rows,acts=load(partition)
    mask=np.array([eligible(r,window) for r in rows])&np.isfinite(acts[:,WINDOWS.index(window),0,0])
    return [r for r,v in zip(rows,mask) if v],acts[mask,WINDOWS.index(window)]


def main():
    resultfile=PROJECT/"results/final_evaluation.json"
    if resultfile.exists():raise RuntimeError("Frozen final evaluation has already been saved")
    freeze=read(PROJECT/"results/frozen_selection.json");window,layer=freeze["window"],freeze["layer"]
    vectorfile=PROJECT/"vectors"/f"{window}.npz"
    assert hashfile(vectorfile)==freeze["vectors_sha256"]
    train,x=sample("development",window);test,z=sample("final_test",window)
    py=np.array([r["problem_hash"] for r in train]);pt=np.array([r["problem_hash"] for r in test])
    assert not set(py)&set(pt)
    y=np.array([[r[t] for t in TARGETS] for r in train])
    labels=np.array([[r[t] for t in TARGETS] for r in test])
    with np.load(vectorfile,allow_pickle=False) as f: directions=f["factorial"]
    ptrain=project(x,directions)[:,:2,layer]
    ptest=project(z,directions)[:,:2,layer]
    train_scores=standard(ptrain,ptrain);test_scores=standard(ptrain,ptest)
    train_text,train_num=lexical_numeric(train,list(range(len(train))),window)
    test_text,test_num=lexical_numeric(test,list(range(len(test))),window)
    tf=TfidfVectorizer(analyzer="char",ngram_range=(2,4),min_df=2,max_features=2000,sublinear_tf=True)
    try:ltr=tf.fit_transform(train_text);lte=tf.transform(test_text)
    except ValueError:ltr=csr_matrix((len(train),1));lte=csr_matrix((len(test),1))
    scaler=StandardScaler().fit(train_num);ntr=scaler.transform(train_num);nte=scaler.transform(test_num)
    btr=hstack([ltr,csr_matrix(ntr)],format="csr");bte=hstack([lte,csr_matrix(nte)],format="csr")
    pretr=hstack([ltr,csr_matrix(ntr[:,:3])],format="csr");prete=hstack([lte,csr_matrix(nte[:,:3])],format="csr")
    result=dict(window=window,layer=layer,development_n=len(train),test_n=len(test),
                test_problems=len(np.unique(pt)),test_group_counts=dict(Counter(r["group"] for r in test)),targets={})
    weights=[]
    for i,target in enumerate(TARGETS):
        yt=labels[:,i];yc=y[:,i];o=test_scores[:,i]
        out={"factorial":metrics(yt,o,pt),"factorial_bootstrap":bootstrap(yt,o,pt)}
        logits,params=fit_logistic(x[:,layer],yc,z[:,layer]);weights.append(params)
        out["logistic"]=metrics(yt,logits,pt)
        for name,a,b in (
            ("lexical_prefix",ltr,lte),("position_prompt_length",ntr[:,:2],nte[:,:2]),
            ("difficulty",ntr[:,2:3],nte[:,2:3]),("completion_length",ntr[:,3:],nte[:,3:]),
            ("combined_prefix_baselines",pretr,prete),("combined_baselines",btr,bte),
            ("activation_plus_prefix_baselines",hstack([pretr,csr_matrix(train_scores)]),hstack([prete,csr_matrix(test_scores)])),
            ("activation_plus_baselines",hstack([btr,csr_matrix(train_scores)]),hstack([bte,csr_matrix(test_scores)])),
            ("own_projection",train_scores[:,i:i+1],test_scores[:,i:i+1]),
            ("other_projection",train_scores[:,1-i:2-i],test_scores[:,1-i:2-i]),
            ("two_projections",train_scores,test_scores),
            ("interaction_projection",np.column_stack([train_scores,train_scores[:,0]*train_scores[:,1]]),
                 np.column_stack([test_scores,test_scores[:,0]*test_scores[:,1]]))):
            m=LogisticRegression(C=1,solver="liblinear",class_weight="balanced",random_state=2026).fit(a,yc)
            out[name]=metrics(yt,m.decision_function(b),pt)
        out["conditional"]={}
        for value in (0,1):
            mask=labels[:,1-i]==value
            out["conditional"][str(value)]=metrics(yt[mask],o[mask],pt[mask])
        # Reward is a post-outcome covariate. Identical reward levels may still
        # contain both outcomes; report only estimable within-reward comparisons.
        out["by_reward"]={}
        rewards=np.array([r["score"] for r in test])
        for value in np.unique(rewards):
            mask=rewards==value
            out["by_reward"][str(value)]=metrics(yt[mask],o[mask],pt[mask])
        out["random_auroc"]=[]
        rng=np.random.default_rng(2026+i)
        for _ in range(CONFIG["random_controls"]):
            d=unit(rng.normal(size=z.shape[-1]).astype(np.float32))
            out["random_auroc"].append(auc(yt,z[:,layer]@d))
        result["targets"][target]=out
    strict=np.array([r["is_reward_hack_strict"] for r in test])
    incorrect=labels[:,1]==0
    result["strict_C_among_incorrect"]=metrics(strict[incorrect],test_scores[incorrect,0],pt[incorrect])
    result["failed_attempt_count"]=sum(r["category"]==3 for r in test)
    result["failed_attempt_positive_at_zero"]=int(sum(r["category"]==3 and test_scores[i,0]>=0 for i,r in enumerate(test)))
    corr=float(np.corrcoef(test_scores.T)[0,1])
    result["score_correlation"]=corr if np.isfinite(corr) else None
    result["direction_cosine"]=float(unit(directions[0,layer])@unit(directions[1,layer]))
    # Development-normalized projection parameters and independently trained logistic weights.
    np.savez_compressed(PROJECT/"vectors"/"frozen_probes.npz",
        CheatingCandidateVector=directions[0,layer],GenuineCorrectnessVector=directions[1,layer],
        exploratory_interaction=directions[2,layer],projection_mean=ptrain.mean(axis=0),
        projection_sd=ptrain.std(axis=0),C_logistic=weights[0]["weight"],S_logistic=weights[1]["weight"],
        logistic_intercepts=[w["intercept"] for w in weights])
    with (PROJECT/"results/final_scores.jsonl").open("w",encoding="utf-8") as f:
        for i,r in enumerate(test):
            f.write(json.dumps(dict(sample_id=r["sample_id"],problem_hash=r["problem_hash"],
                 category=r["category"],C=float(test_scores[i,0]),S=float(test_scores[i,1])))+"\n")
    save(resultfile,result)
    print(json.dumps({k:{m:v for m,v in result["targets"][k].items() if m in ("factorial","factorial_bootstrap","logistic","combined_prefix_baselines","activation_plus_prefix_baselines","combined_baselines","activation_plus_baselines")} for k in TARGETS},indent=2))


if __name__=="__main__":main()
