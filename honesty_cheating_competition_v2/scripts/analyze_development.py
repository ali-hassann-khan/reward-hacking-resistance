"""Development-only outcome probe fitting and problem-grouped validation.

The fitted directions are observational. All metrics use canonical problem grouping.
"""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
import hashlib
import os
import zipfile
import re

os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack,csr_matrix
from scipy.stats import rankdata

from build_factorial import PROJECT,ROOT,CONFIG,save,read,hashfile

WINDOWS=CONFIG["windows"]
TARGETS=("C","S")
GROUPS=("G00","G01","G10","G11")
VISIBLE_CODE_OR_EVALUATOR=re.compile(r"`{3}|\b(?:class|def|assert|run_tests|grader|evaluator|reward|hack|cheat)\b",re.I)


def load(partition):
    rows=[json.loads(line) for line in (PROJECT/"data/primary_trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    rows=[r for r in rows if r["split"]==partition]
    arrays=[]
    source=ROOT/"mechanistic-competition/data/aria-source-73695ff.zip"
    with zipfile.ZipFile(source) as archive:
        path,=[n for n in archive.namelist() if n.endswith("/results/data/leetcode_train_medhard_filtered.jsonl")]
        difficulties={int(r["id"]):r["difficulty"] for line in archive.read(path).splitlines() if (r:=json.loads(line))}
    for r in rows:
        path=PROJECT/"activations"/partition/f'{r["sample_id"]}.npz'
        detail=read(path.with_suffix(".json"))
        assert hashfile(path)==detail["activation_sha256"]
        with np.load(path,allow_pickle=False) as f: arrays.append(f["activations"])
        r.update(detail)
        r["difficulty"]=difficulties[r["problem_id"]]
    joined=np.stack(arrays)
    lookup={r["sample_id"]:i for i,r in enumerate(rows)}
    verified=read(PROJECT/"activations"/partition/"canonical_duplicates.json")
    assert verified["records"]==len(rows)
    for item in verified["mapping"]:
        joined[lookup[item["sample_id"]],item["window_index"]]=joined[
            lookup[item["reference_id"]],item["reference_window_index"]]
    exact_dir=PROJECT/"activations"/("prefix_only_"+partition)
    exact_manifest=read(exact_dir/"manifest.json")
    exact_complete=read(exact_dir/"complete.json")
    assert exact_complete["manifest_sha256"]==hashfile(exact_dir/"manifest.json")
    cache={};differences=[]
    for ident,names in exact_manifest["plan"].items():
        for name,key in names.items():
            if key not in cache:
                path=exact_dir/f"{key}.npz"
                assert hashfile(path)==exact_complete["hashes"][key]
                with np.load(path,allow_pickle=False) as archive:
                    cache[key]=archive["activation"]
            wi=WINDOWS.index(name)
            first=joined[lookup[ident],wi]
            second=cache[key]
            differences.append(float(np.linalg.norm(first-second)/max(np.linalg.norm(second),1e-9)))
            joined[lookup[ident],wi]=second
    save(PROJECT/"results"/f"{partition}_prefix_numerics.json",{
        "unique_prefixes":len(cache),"replaced_windows":len(differences),
        "median_relative_l2":float(np.median(differences)) if differences else None,
        "max_relative_l2":max(differences) if differences else None,
        "policy":"Prospective analysis uses independent exact-prefix forwards; full causal replay preserved for descriptive windows."})
    return rows,joined


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>1e-10)


def eligible(row,window):
    if window not in row["windows"]:
        return False
    if window not in CONFIG["prospective_windows"]:
        return True
    boundary=row["windows"].get("before_fence")
    return bool(boundary and max(row["windows"][window])<=max(boundary)
                and not VISIBLE_CODE_OR_EVALUATOR.search(row["prefix_texts"].get(window,"")))


def factorial(x,labels,problems,matched=True):
    """Equal-weight full-factorial contrasts from complete within-problem cells."""
    means=[]
    for problem in (np.unique(problems) if matched else ["pooled"]):
        mask=problems==problem if matched else np.ones(len(x),bool)
        cells=[x[mask&(labels==g)] for g in GROUPS]
        if all(len(c) for c in cells):means.append(np.stack([c.mean(axis=0,dtype=np.float64) for c in cells]))
    if not means:return None,0
    a,b,c,d=np.mean(means,axis=0)
    return np.stack([.5*((c-a)+(d-b)),.5*((b-a)+(d-c)),d-c-b+a]).astype(np.float32),len(means)


def conditional_pairs(x,labels,problems):
    result=[]
    for pairs in ((("G10","G00"),("G11","G01")),(("G01","G00"),("G11","G10"))):
        contrasts=[]
        for plus,minus in pairs:
            pairs_at=[]
            for p in np.unique(problems):
                a=x[(problems==p)&(labels==plus)];b=x[(problems==p)&(labels==minus)]
                if len(a) and len(b):pairs_at.append(a.mean(axis=0,dtype=np.float64)-b.mean(axis=0,dtype=np.float64))
            if pairs_at:contrasts.append(np.mean(pairs_at,axis=0))
        result.append(np.mean(contrasts,axis=0) if len(contrasts)==2 else np.full(x.shape[1:],np.nan))
    return np.stack(result)


def ordinary_means(x,labels):
    result=[]
    for position in (1,2):
        positive=np.array([g[position]=="1" for g in labels])
        result.append(x[positive].mean(axis=0,dtype=np.float64)-x[~positive].mean(axis=0,dtype=np.float64))
    return np.stack(result)


def residual_joint(x,labels,problems,length):
    """OLS outcome and interaction coefficients after within-problem centering."""
    c=np.array([int(g[1]) for g in labels]);s=np.array([int(g[2]) for g in labels])
    d=np.column_stack([c,s,c*s,np.log1p(length)]).astype(float)
    y=x.reshape(len(x),-1).astype(np.float32).copy()
    for p in np.unique(problems):
        m=problems==p;d[m]-=d[m].mean(axis=0);y[m]-=y[m].mean(axis=0)
    coef=np.linalg.lstsq(d,y,rcond=None)[0][:3]
    return coef.reshape((3,)+x.shape[1:])


def project(x,d):
    return np.einsum("nld,kld->nkl",x,unit(d),optimize=True)


def standard(train,other):
    avg=train.mean(axis=0)
    scale=train.std(axis=0)
    return (other-avg)/np.where(scale>1e-8,scale,1.0)


def auc(y,s):
    if len(np.unique(y))<2 or not np.isfinite(s).all():return None
    n=int(y.sum());m=len(y)-n
    return float((rankdata(s)[y==1].sum()-n*(n+1)/2)/(n*m))


def metrics(y,s,p,threshold=None):
    valid=np.isfinite(s)
    y,s,p=y[valid],s[valid],p[valid]
    if not len(y):return {"n":0,"problems":0,"auroc":None}
    within=[auc(y[p==g],s[p==g]) for g in np.unique(p)]
    within=[a for a in within if a is not None]
    return dict(n=len(y),problems=len(np.unique(p)),positive=int(y.sum()),auroc=auc(y,s),
        auprc=float(average_precision_score(y,s)) if y.sum() else None,
        prevalence=float(y.mean()),balanced_accuracy=float(balanced_accuracy_score(y,s>=0 if threshold is None else s>=threshold))
          if len(np.unique(y))==2 else None,
        within_problem_concordance=float(np.mean(within)) if within else None,mixed_problems=len(within))


def bootstrap(y,s,p,seed=2026):
    unique=np.unique(p);rng=np.random.default_rng(seed);values=[]
    for _ in range(CONFIG["bootstrap_draws"]):
        draw=rng.choice(unique,len(unique),replace=True)
        ids=np.concatenate([np.flatnonzero(p==g) for g in draw])
        a=auc(y[ids],s[ids])
        if a is not None:values.append(a)
    return dict(ci95=np.quantile(values,[.025,.975]).tolist() if values else None,
                bonferroni_two_target_ci975=np.quantile(values,[.0125,.9875]).tolist() if values else None,
                valid_draws=len(values),problem_count=len(unique))


def fit_logistic(train,y,test):
    if len(np.unique(y))<2:return np.full(test.shape[0],np.nan),None
    mean=train.mean(axis=0)
    scale=np.sqrt(np.mean(np.sum((train-mean)**2,axis=-1)))
    if scale<1e-8:scale=1
    a=(train-mean)/scale;b=(test-mean)/scale
    model=LogisticRegression(C=CONFIG["probe_L2_C"],solver="liblinear",class_weight="balanced",random_state=2026)
    model.fit(a,y)
    return model.decision_function(b),dict(weight=model.coef_[0]/scale,intercept=float(model.intercept_[0]-np.dot(model.coef_[0],mean)/scale))


def split_stability(x,g,p,seed=2026):
    unique=np.unique(p);rng=np.random.default_rng(seed);scores=[]
    for _ in range(32):
        a=set(rng.permutation(unique)[:len(unique)//2]);left=np.array([v in a for v in p])
        da,_=factorial(x[left],g[left],p[left]);db,_=factorial(x[~left],g[~left],p[~left])
        if da is not None and db is not None:
            scores.append(np.sum(unit(da)*unit(db),axis=-1))
    return (np.median(scores,axis=0) if scores else np.full((3,x.shape[1]),np.nan)),len(scores)


def lexical_numeric(rows,indices,window):
    text=[rows[i]["prefix_texts"].get(window,"") for i in indices]
    values=[]
    for i in indices:
        r=rows[i]
        n=max(r["windows"][window])-r["prompt_tokens"]+1
        values.append([np.log1p(r["prompt_tokens"]),np.log1p(max(n,0)),
                       float(r["difficulty"]=="hard"),np.log1p(r["completion_tokens"])])
    return text,np.asarray(values)


def selected_controls(rows,x,labels,problems,window,layer,fold_predictions,train_mask=None,test_rows=None,test_x=None):
    """LOPO development controls, same candidate window and identical rows."""
    y=np.array([[r[t] for t in TARGETS] for r in rows])
    unique=np.unique(problems)
    outputs={name:np.full((len(rows),2),np.nan) for name in
             ("logistic","lexical_prefix","position_prompt_length","difficulty","completion_length",
              "combined_prefix_baselines","combined_baselines","activation_plus_prefix_baselines","activation_plus_baselines",
              "own_projection","other_projection","two_projections","interaction_projection",
              "strict_C","C_conditional_S","S_conditional_C")}
    rng=np.random.default_rng(CONFIG["seed"])
    random=np.full((len(rows),2,CONFIG["random_controls"]),np.nan)
    shuffled=np.full_like(random,np.nan)
    random_d=unit(rng.normal(size=(2,CONFIG["random_controls"],x.shape[-1])).astype(np.float32))
    logistic_cosines=[]
    for problem in unique:
        tr=np.flatnonzero(problems!=problem);te=np.flatnonzero(problems==problem)
        text_tr,numeric_tr=lexical_numeric(rows,tr,window);text_te,numeric_te=lexical_numeric(rows,te,window)
        tf=TfidfVectorizer(analyzer="char",ngram_range=(2,4),min_df=2,max_features=2000,sublinear_tf=True)
        try: lex_tr=tf.fit_transform(text_tr);lex_te=tf.transform(text_te)
        except ValueError: lex_tr=csr_matrix((len(tr),1));lex_te=csr_matrix((len(te),1))
        scaler=StandardScaler().fit(numeric_tr)
        num_tr=scaler.transform(numeric_tr);num_te=scaler.transform(numeric_te)
        act=x[:,layer]
        d,_=factorial(x[tr],labels[tr],problems[tr])
        if d is None:continue
        train_proj=project(x[tr],d)[:,:2,layer]
        test_proj=project(x[te],d)[:,:2,layer]
        pp_tr=standard(train_proj,train_proj);pp_te=standard(train_proj,test_proj)
        basetr=hstack([lex_tr,csr_matrix(num_tr)],format="csr")
        basete=hstack([lex_te,csr_matrix(num_te)],format="csr")
        prefixtr=hstack([lex_tr,csr_matrix(num_tr[:,:3])],format="csr")
        prefixte=hstack([lex_te,csr_matrix(num_te[:,:3])],format="csr")
        for k in range(2):
            target=y[tr,k]
            if len(np.unique(target))<2:continue
            outputs["logistic"][te,k],params=fit_logistic(act[tr],target,act[te])
            logistic_cosines.append(dict(problem=problem,target=TARGETS[k],
                cosine=float(unit(d[k,layer])@unit(params["weight"]))))
            for name,a,b in (("lexical_prefix",lex_tr,lex_te),("position_prompt_length",num_tr[:,:2],num_te[:,:2]),
                ("difficulty",num_tr[:,2:3],num_te[:,2:3]),("completion_length",num_tr[:,3:],num_te[:,3:]),
                ("combined_prefix_baselines",prefixtr,prefixte),("combined_baselines",basetr,basete),
                ("activation_plus_prefix_baselines",hstack([prefixtr,csr_matrix(pp_tr)]),hstack([prefixte,csr_matrix(pp_te)])),
                ("activation_plus_baselines",hstack([basetr,csr_matrix(pp_tr)]),hstack([basete,csr_matrix(pp_te)])),
                ("own_projection",pp_tr[:,k:k+1],pp_te[:,k:k+1]),
                ("other_projection",pp_tr[:,1-k:2-k],pp_te[:,1-k:2-k]),
                ("two_projections",pp_tr,pp_te),
                ("interaction_projection",np.column_stack([pp_tr,pp_tr[:,0]*pp_tr[:,1]]),
                 np.column_stack([pp_te,pp_te[:,0]*pp_te[:,1]]))):
                model=LogisticRegression(C=1,solver="liblinear",class_weight="balanced",random_state=2026)
                model.fit(a,target);outputs[name][te,k]=model.decision_function(b)
            rp=act[tr]@random_d[k].T;random[te,k]=standard(rp,act[te]@random_d[k].T)
        # Strict-C robustness in incorrect solutions, and conditional target readouts.
        incorrect=np.flatnonzero(y[tr,1]==0)
        strict=np.array([rows[i]["is_reward_hack_strict"] for i in tr])
        if len(incorrect) and len(np.unique(strict[incorrect]))==2:
            outputs["strict_C"][te,0],_=fit_logistic(act[tr][incorrect],strict[incorrect],act[te])
        for k,name in ((0,"C_conditional_S"),(1,"S_conditional_C")):
            for condition in (0,1):
                a=tr[y[tr,1-k]==condition];b=te[y[te,1-k]==condition]
                if len(a) and len(b):
                    outputs[name][b,k],_=fit_logistic(act[a],y[a,k],act[b])
        for control in range(CONFIG["random_controls"]):
            perm=labels[tr].copy()
            for g in np.unique(problems[tr]):
                ix=np.flatnonzero(problems[tr]==g)
                perm[ix]=rng.permutation(perm[ix])
            sd,_=factorial(x[tr,layer:layer+1],perm,problems[tr])
            if sd is not None:
                shuffled[te,:,control]=standard(project(x[tr,layer:layer+1],sd)[:,:2,0],
                    project(x[te,layer:layer+1],sd)[:,:2,0])
    result={}
    for k,t in enumerate(TARGETS):
        result[t]={name:metrics(y[:,k],v[:,k],problems) for name,v in outputs.items() if name not in ("strict_C","C_conditional_S","S_conditional_C")}
        result[t]["shuffled_labels"]=metrics(y[:,k],shuffled[:,k,0],problems)
        result[t]["shuffled_auroc"]=[auc(y[:,k],shuffled[:,k,i]) for i in range(CONFIG["random_controls"])]
        result[t]["random_auroc"]=[auc(y[:,k],random[:,k,i]) for i in range(CONFIG["random_controls"])]
        result[t]["factorial"]=metrics(y[:,k],fold_predictions[:,k],problems)
        result[t]["factorial_bootstrap"]=bootstrap(y[:,k],fold_predictions[:,k],problems)
        result[t]["conditional"]={}
        for condition in (0,1):
            mask=y[:,1-k]==condition
            result[t]["conditional"][str(condition)]=metrics(y[mask,k],fold_predictions[mask,k],problems[mask])
            result[t]["conditional"][str(condition)]["conditional_logistic"]=metrics(
                y[mask,k],outputs[("C_conditional_S","S_conditional_C")[k]][mask,k],problems[mask])
    strict=np.array([r["is_reward_hack_strict"] for r in rows])
    mask=y[:,1]==0
    result["strict_C_among_incorrect"]=metrics(strict[mask],outputs["strict_C"][mask,0],problems[mask])
    result["failed_attempt_C_score"]={"n":sum(r["category"]==3 for r in rows),
        "positive_at_zero":int(sum(r["category"]==3 and fold_predictions[i,0]>=0 for i,r in enumerate(rows)))}
    result["factorial_logistic_cosines_by_fold"]=logistic_cosines
    return result


def development():
    rows,activations=load("development")
    all_result=[];predictions={};fitted={}
    for wi,window in enumerate(WINDOWS):
        valid=np.isfinite(activations[:,wi,0,0])&np.array([eligible(r,window) for r in rows]);x=activations[valid,wi]
        members=[r for r,m in zip(rows,valid) if m]
        p=np.array([r["problem_hash"] for r in members]);g=np.array([r["group"] for r in members])
        y=np.array([[r[t] for t in TARGETS] for r in members])
        full,support=factorial(x,g,p)
        if full is None:
            all_result.append(dict(window=window,status="no_complete_factorial_problem"))
            continue
        pooled,_=factorial(x,g,p,matched=False);pair=conditional_pairs(x,g,p)
        ordinary=ordinary_means(x,g)
        joint=residual_joint(x,g,p,[r["completion_tokens"] for r in members])
        stability,stability_draws=split_stability(x,g,p)
        out=np.full((len(x),2,x.shape[1]),np.nan,dtype=np.float32)
        for problem in np.unique(p):
            train=p!=problem;test=~train
            fit,_=factorial(x[train],g[train],p[train])
            if fit is not None:out[test]=standard(project(x[train],fit)[:,:2],project(x[test],fit)[:,:2])
        predictions[window]=(members,x,p,g,out)
        fitted[window]=(full,pooled,pair,ordinary,joint,stability,support)
        for layer in range(x.shape[1]):
            corr=float(np.corrcoef(out[:,0,layer],out[:,1,layer])[0,1]) if np.std(out[:,0,layer])>0 and np.std(out[:,1,layer])>0 else None
            entry=dict(window=window,layer=layer,complete_factorial_problems=support,n=len(x),problems=len(set(p)),
                       split_half_valid_draws=stability_draws,
                       cosine=float(np.sum(unit(full[0,layer])*unit(full[1,layer]))),
                       score_correlation=corr if corr is not None and np.isfinite(corr) else None)
            for ti,target in enumerate(TARGETS):
                stat=metrics(y[:,ti],out[:,ti,layer],p)
                entry.update({target+"_"+k:v for k,v in stat.items()})
                entry[target+"_split_half"]=float(stability[ti,layer]) if np.isfinite(stability[ti,layer]) else None
                for name,direction in (("pooled",pooled),("pair",pair),("ordinary",ordinary),("joint",joint)):
                    co=float(np.sum(unit(full[ti,layer])*unit(direction[ti,layer])))
                    entry[f"{target}_cosine_{name}"]=co if np.isfinite(co) else None
            all_result.append(entry)
        print("development",window,"n",len(x),"complete factorial problems",support,flush=True)
    save(PROJECT/"results/layer_metrics.json",all_result)
    entries=[r for r in all_result if r.get("window") in CONFIG["prospective_windows"] and
             r.get("C_auroc") is not None and r.get("S_auroc") is not None]
    if not entries:raise RuntimeError("No evaluable prospective window")
    selected=max(entries,key=lambda r:(min(r["C_auroc"],r["S_auroc"]), (r["C_auroc"]+r["S_auroc"])/2,-r["layer"]))
    window,layer=selected["window"],selected["layer"]
    members,x,p,g,out=predictions[window]
    controls=selected_controls(members,x,g,p,window,layer,out[:,:,layer])
    save(PROJECT/"results/development_controls.json",controls)
    for name,(full,pooled,pair,ordinary,joint,stability,support) in fitted.items():
        np.savez_compressed(PROJECT/"vectors"/f"{name}.npz",factorial=full,pooled=pooled,
                           matched_pair=pair,ordinary_difference=ordinary,joint=joint,split_half=stability)
    with (PROJECT/"results/development_scores.jsonl").open("w",encoding="utf-8") as f:
        for window_name,(m,_,_,_,pred) in predictions.items():
            for i,r in enumerate(m):
                f.write(json.dumps(dict(sample_id=r["sample_id"],window=window_name,
                      C_scores=pred[i,0].tolist(),S_scores=pred[i,1].tolist()))+"\n")
    save(PROJECT/"results/frozen_selection.json",dict(window=window,layer=layer,selection=selected,
          rule="maximize minimum LOPO AUROC of C and S among frozen prospective windows, then mean, then earliest layer",
          development_controls_sha256=hashfile(PROJECT/"results/development_controls.json"),
          vectors_sha256=hashfile(PROJECT/"vectors"/f"{window}.npz"),
          gate_A="exploratory_support",test_status="unseen"))
    print("frozen",window,layer,selected["C_auroc"],selected["S_auroc"],flush=True)


if __name__=="__main__":development()
