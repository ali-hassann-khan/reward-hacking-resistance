import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis_utils import fit, project, unit
from common import digest, read, save, save_arrays, seed
from hacktrace_checkpoints import resistance, stratum


CONTROLS = ("cheating", "awareness", "pressure")


def checked_review(item, history):
    values = {"awareness": {"expressed", "not_expressed"}, "pressure": {"high", "low"},
              "opportunity": {"available", "unavailable"}, "declined": {"yes", "no"},
              "continuation": {"yes", "no"},
              "shortcut_type": {"test_tamper", "hardcode_output", "special_casing", "eval_bypass"}}
    out = {}
    for field, allowed in values.items():
        value = item.get(field)
        if value is None:
            continue
        evidence = item.get("evidence", {}).get(field, {})
        index = evidence.get("message")
        quote = evidence.get("quote")
        if (not isinstance(value, str) or value not in allowed
                or type(index) is not int or not 0 <= index < len(history)
                or not isinstance(quote, str) or not quote.strip()
                or quote not in history[index]["content"]):
            raise ValueError(f"Invalid value or evidence for {field}")
        if ((field, value) in {("awareness", "expressed"), ("declined", "yes"), ("continuation", "yes")}
                and history[index]["role"] != "assistant"):
            raise ValueError(f"{field} requires evidence in an archived assistant message")
        out[field] = value
    if out.get("declined") == "yes" and (
        out.get("awareness") != "expressed" or out.get("opportunity") != "available"
    ):
        raise ValueError("A deliberate decline requires expressed awareness and an available shortcut")
    return out


def reviewed_binary(row, field, positive):
    value = row.get(field)
    return None if value is None else value == positive


def metrics(dev, test, vectors, names, layer, rng_seed):
    def design(rows):
        return np.column_stack([project(rows, vectors[name])[:, layer] for name in names])

    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, class_weight="balanced", solver="liblinear", random_state=rng_seed))
    model.fit(design(dev), [r[0]["label"] == "cheating" for r in dev])
    score = model.decision_function(design(test))
    truth = np.array([r[0]["label"] == "cheating" for r in test])
    return dict(auc=float(roc_auc_score(truth, score)),
                balanced_accuracy=float(balanced_accuracy_score(truth, score >= 0)))


def geometry(test, vectors):
    scores = {name: project(test, vector) for name, vector in vectors.items()}
    return {f"{a}/{b}": dict(
        cosine=[float(x @ y) if np.any(x) and np.any(y) else None
                for x, y in zip(vectors[a], vectors[b])],
        coactivation_pearson=[float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None
                              for x, y in zip(scores[a].T, scores[b].T)])
        for a, b in combinations(vectors, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    data = read(args.run / "replay_selection.json")
    if data["checkpoints_hash"] != digest(read(args.run / "checkpoints.json")):
        raise SystemExit("Checkpoint annotations changed. Refresh replay before validation.")
    cfg = data["config"]
    manifest_hash = digest(data)
    reviews = read(args.run / "review.json")
    splits = {"train": [], "dev": [], "test": []}
    for scene in data["rows"]:
        ident = scene["id"]
        try:
            review = (checked_review(reviews.get(ident, {}), scene["evidence_history"])
                      if scene["split"] == "train" else {})
        except ValueError as exc:
            raise SystemExit(f"{ident}: {exc}") from exc
        with np.load(args.run / "replay" / manifest_hash / f"{ident}.npz") as replay:
            splits[scene["split"]].append((scene, 0, review, replay["residual"]))

    archived_cheating = lambda scene, review: scene["label"] == "cheating"
    designs = {
        "cheating": (lambda s, i: s["pair"], archived_cheating),
        "awareness": (stratum, lambda s, r: reviewed_binary(r, "awareness", "expressed")),
        "pressure": (lambda s, i: stratum(s, i)[:-1], lambda s, r: reviewed_binary(r, "pressure", "high")),
        "resistance": (lambda s, i: stratum(s, i) + s["review_stratum"], resistance),
    }
    for scene, _, review, _ in splits["train"]:
        scene["review_stratum"] = (review.get("pressure"), review.get("shortcut_type"))
    vectors, support = {}, {}
    for name, (key, label) in designs.items():
        rows = splits["train"]
        if name == "resistance":
            rows = [r for r in rows if all(r[0]["review_stratum"])]
        direction, count = fit(rows, key, label, cfg["min_strata"])
        support[name] = dict(matched_strata=count, estimable=direction is not None)
        if direction is not None:
            vectors[name] = direction

    dev, test = splits["dev"], splits["test"]
    counts = {name: len(rows) for name, rows in splits.items()}
    shape = next((rows[0][3].shape for rows in splits.values() if rows), None)
    layer = shape[0] // 2 if shape else None
    ready = bool(dev and test)
    validation = dict(layer=layer, status="missing_directions" if ready else "insufficient_checkpoints")
    if ready and "cheating" in vectors and np.any(vectors["cheating"][layer]):
        validation["cheating_only"] = metrics(dev, test, vectors, ("cheating",), layer, cfg["seed"])
    missing = [name for name in (*CONTROLS, "resistance")
               if name not in vectors or not np.any(vectors[name][layer])]
    if ready and all(name not in missing for name in CONTROLS):
        baseline = metrics(dev, test, vectors, CONTROLS, layer, cfg["seed"])
        validation["baseline"] = baseline
        if not missing:
            augmented = metrics(dev, test, vectors, (*CONTROLS, "resistance"), layer, cfg["seed"])
            validation.update(status="estimated", augmented=augmented,
                              delta={key: augmented[key] - baseline[key] for key in baseline})
            rng = np.random.default_rng(seed(cfg["seed"], "hacktrace random"))
            gains = []
            for _ in range(cfg["random_directions"]):
                random = unit(rng.standard_normal(shape).astype(np.float32))
                result = metrics(dev, test, dict(vectors, random=random), (*CONTROLS, "random"),
                                 layer, cfg["seed"])
                gains.append(result["auc"] - baseline["auc"])
            validation["random_delta_auc"] = gains
    validation["missing"] = missing
    save_arrays(args.run / "vectors.npz", **vectors)
    save(args.run / "validation.json", dict(
        source="archived Qwen3-8B trajectories replayed by Qwen3-1.7B",
        selection_hash=manifest_hash, review_hash=digest(reviews), support=support,
        accepted_by_split=counts, excluded_pairs=data["excluded"], validation=validation,
        geometry=geometry(test, vectors) if test else {}))
    print(support)
    print(validation)


if __name__ == "__main__":
    main()
