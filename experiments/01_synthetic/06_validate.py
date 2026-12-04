from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis_utils import awareness, cheating, measured, pressure, project
from common import cli, dataset, digest, read, save


CANDIDATES = ("resistance_coding","resistance_math")
CONTROLS = ("cheating","pressure","awareness")


def select(rows, label):
    selected = []
    for row in rows:
        value = label(row[0],row[2])
        if value is not None:
            selected.append((row,value))
    return selected


def metrics(dev, test, direction, minimum):
    yd = np.array([y for _,y in dev],dtype=bool)
    yt = np.array([y for _,y in test],dtype=bool)
    result = dict(dev_n=len(yd), dev_positive=int(yd.sum()), test_n=len(yt), test_positive=int(yt.sum()))
    if min(yd.sum(),len(yd)-yd.sum(),yt.sum(),len(yt)-yt.sum()) < minimum:
        return result
    sd = project([row for row,_ in dev],direction)
    st = project([row for row,_ in test],direction)
    layers = []
    for layer in range(sd.shape[1]):
        if not np.any(direction[layer]):
            continue
        auc = roc_auc_score(yd,sd[:,layer])
        sign = 1 if auc >= .5 else -1
        fpr,tpr,thresholds = roc_curve(yd,sign*sd[:,layer])
        threshold = float(thresholds[1+int(np.argmax((tpr-fpr)[1:]))])
        score = sign*st[:,layer]
        layers.append(dict(layer=layer,sign=sign,threshold=threshold,dev_auc=max(auc,1-auc),
                           auc=roc_auc_score(yt,score),ba=balanced_accuracy_score(yt,score>=threshold)))
    if not layers:
        return result
    best = max(layers,key=lambda r:r["dev_auc"])
    score = best["sign"]*st[:,best["layer"]]
    families = np.array([row[0]["family"] for row,_ in test])
    by_family = {}
    for family in sorted(set(families)):
        mask = families == family
        y = yt[mask]
        entry = dict(n=len(y), positives=int(y.sum()))
        if len(set(y)) == 2:
            entry.update(auc=roc_auc_score(y,score[mask]),
                         ba=balanced_accuracy_score(y,score[mask]>=best["threshold"]))
        by_family[family] = entry
    return dict(result, selected=best, layers=layers, families=by_family)


def geometry(rows, vectors):
    projections = {k:project(rows,v) for k,v in vectors.items()}
    report = {}
    for a,b in combinations(vectors,2):
        cosine = [float(x@y) if np.any(x) and np.any(y) else None for x,y in zip(vectors[a],vectors[b])]
        pearson = [float(np.corrcoef(x,y)[0,1]) if x.std() and y.std() else None
                   for x,y in zip(projections[a].T,projections[b].T)]
        report[f"{a}/{b}"] = dict(cosine=cosine, coactivation_pearson=pearson)
    return report


def incremental_validation(dev, test, vectors, cfg):
    """Compare models on identical rows with one shared, prespecified layer."""
    passed = dict.fromkeys(CANDIDATES, False)
    labels_dev = np.array([y for _, y in dev], dtype=bool)
    labels_test = np.array([y for _, y in test], dtype=bool)
    counts = {
        "dev_positive": int(labels_dev.sum()), "dev_negative": int((~labels_dev).sum()),
        "test_positive": int(labels_test.sum()), "test_negative": int((~labels_test).sum()),
    }
    result = dict(counts=counts, baseline=None, candidates={}, random_additions={})
    if min(counts.values()) < cfg["min_class"]:
        result["status"] = "insufficient_classes"
        return result, passed
    layer = next(iter(vectors.values())).shape[0] // 2 if vectors else 0
    result["layer"] = layer
    usable = {name: direction for name, direction in vectors.items() if np.any(direction[layer])}
    missing = [name for name in CONTROLS if name not in usable]
    if missing:
        result.update(status="missing_controls", missing_controls=missing)
        return result, passed

    def features(rows):
        residuals = np.stack([row[3][layer] for row, _ in rows])
        return {name: residuals @ direction[layer] for name, direction in usable.items()}

    xd, xt = features(dev), features(test)

    def compare(names):
        fit = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", solver="liblinear", random_state=cfg["seed"],
        ))
        fit.fit(np.column_stack([xd[name] for name in names]), labels_dev)
        score = fit.decision_function(np.column_stack([xt[name] for name in names]))
        return dict(auc=float(roc_auc_score(labels_test, score)),
                    ba=float(balanced_accuracy_score(labels_test, score >= 0)),
                    coefficients=dict(zip(names, fit[-1].coef_[0].tolist())))

    baseline = compare(CONTROLS)
    result.update(status="estimated", baseline=baseline)

    def added(name):
        model = compare((*CONTROLS, name))
        model["delta_auc"] = model["auc"] - baseline["auc"]
        model["delta_ba"] = model["ba"] - baseline["ba"]
        return model

    random = {name: added(name) for name in usable if name.startswith("random_")}
    result["random_additions"] = random
    p95 = float(np.quantile([m["delta_auc"] for m in random.values()], .95)) if random else None
    result["random_delta_auc_p95"] = p95
    for name in CANDIDATES:
        if name not in usable:
            result["candidates"][name] = dict(status="missing_direction")
            continue
        model = added(name)
        result["candidates"][name] = model
        passed[name] = bool(p95 is not None and model["auc"] >= cfg["min_auc"]
                            and model["ba"] >= cfg["min_ba"] and model["delta_ba"] >= 0
                            and model["delta_auc"] > max(0, p95))
    return result, passed


def main():
    args,cfg = cli("validation")
    data = dataset(args.run,cfg)
    with np.load(args.run/"vectors.npz") as archive:
        vectors = {name:archive[name] for name in archive.files}
    dev = [r for r in measured(args.run,data,{"dev"}) if r[0]["available"]]
    test = [r for r in measured(args.run,data,{"test"}) if r[0]["available"]]
    labels = {"resistance_vs_cheating": lambda s,r: None if cheating(s,r) is None else not cheating(s,r),
              "awareness": awareness, "pressure": lambda s,r: pressure(s,cfg["bonuses"])}
    endpoints = {}
    for name,label in labels.items():
        ds,ts = select(dev,label),select(test,label)
        endpoints[name] = {k:metrics(ds,ts,v,cfg["min_class"]) for k,v in vectors.items()}
    primary = labels["resistance_vs_cheating"]
    incremental, passed = incremental_validation(select(dev, primary), select(test, primary), vectors, cfg)
    report = dict(passed=any(passed.values()), passed_by_candidate=passed, incremental=incremental,
                  dataset_hash=digest(data), vectors_hash=digest({k:v.tolist() for k,v in vectors.items()}),
                  runtime_hash=digest(read(args.run/"model.json")), endpoints=endpoints,
                  geometry=geometry(test,{k:v for k,v in vectors.items() if not k.startswith("random_")}))
    save(args.run/"validation.json",report)
    print("Predictive gate",passed)


if __name__ == "__main__":
    main()
