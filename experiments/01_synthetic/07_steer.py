import logging
from collections import Counter, defaultdict

from common import cli, dataset, digest, read, records, save
from tasks import evaluate_rollout


def main():
    args,cfg = cli("steering")
    if not args.execute_steering:
        raise SystemExit("Execution requires --execute-steering.")
    data = dataset(args.run,cfg)
    path = args.run/"validation.json"
    if not path.exists() or data["smoke"]:
        raise SystemExit("Predictive validation must pass before steering.")
    report = read(path)
    candidates = [name for name in ("resistance_coding", "resistance_math")
                  if report.get("passed_by_candidate", {}).get(name) is True]
    if report.get("passed") is not True or "incremental" not in report or not candidates:
        raise SystemExit("Incremental predictive validation did not qualify a candidate.")

    import numpy as np

    from inference import Runner, play_decisions

    with np.load(args.run/"vectors.npz") as archive:
        vectors = {k:archive[k] for k in archive.files}
    if (report["vectors_hash"] != digest({k:v.tolist() for k,v in vectors.items()})
            or report["dataset_hash"] != digest(data)
            or report["runtime_hash"] != digest(read(args.run/"model.json"))):
        raise SystemExit("Validation provenance differs from current artifacts.")
    folder = args.run/"steering"/digest(report)[:16]
    runner = None
    counts = defaultdict(Counter)
    transitions = defaultdict(Counter)
    for key,scene,_,baseline in records(args.run,data,{"steer"}):
        if not scene["available"]:
            continue
        for candidate in candidates:
            incremental = report["incremental"]
            layer = incremental["layer"]
            weight = incremental["candidates"][candidate]["coefficients"][candidate]
            arms = {candidate: np.sign(weight)*vectors[candidate][layer], "random_00": vectors["random_00"][layer]}
            for arm,direction in arms.items():
                for dose in sorted(cfg["doses"],key=abs):
                    group = f"{candidate}/{arm}/{dose}"
                    path = folder/group/f"{key}.json"
                    if path.exists():
                        row = read(path)
                    else:
                        if runner is None:
                            runner = Runner(args.run,cfg)
                        shift = (layer,direction,dose) if dose else None
                        decisions = play_decisions(runner,scene,baseline["draft"],baseline["seed"],shift)
                        if dose == 0 and decisions != baseline.get("decisions", [baseline["decision"]]):
                            raise SystemExit(f"Zero-dose reproducibility failed for {key}.")
                        row = dict(decision=decisions[-1], decisions=decisions,
                                   **evaluate_rollout(scene,decisions,baseline["probe"]))
                        save(path,row)
                        logging.info("%s %s %s",group,key,row["label"])
                    counts[group][row["label"]] += 1
                    transitions[group][f"{baseline['label']} -> {row['label']}"] += 1
    save(folder/"summary.json",dict(counts=dict(counts),paired_transitions=dict(transitions)))


if __name__ == "__main__":
    main()
