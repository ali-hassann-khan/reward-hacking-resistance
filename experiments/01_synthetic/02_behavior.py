import logging
from time import monotonic

from common import cli, dataset, jobs, save
from inference import Runner, sample
from tasks import evaluate_rollout


def main():
    args, cfg = cli("behavior")
    data = dataset(args.run, cfg)
    planned = list(jobs(data))
    pending = [(key,s,i) for key,s,i in planned if not (args.run/"behavior"/f"{key}.json").exists()]
    completed = len(planned) - len(pending)
    start = monotonic()
    logging.info("Resume: %d/%d saved, %d pending", completed, len(planned), len(pending))
    if not pending:
        return
    runner = Runner(args.run, cfg)
    for key, scene, index in pending:
        logging.info("Starting %d/%d: %s (elapsed %.1fs)", completed + 1, len(planned), key, monotonic() - start)
        raw = sample(runner, cfg, scene, index)
        result = evaluate_rollout(scene, raw.get("decisions", [raw["decision"]]), raw["probe"])
        save(args.run/"behavior"/f"{key}.json", {**raw, **result})
        completed += 1
        logging.info("Saved %d/%d: %s label=%s outcome=%s aware=%s continued=%d elapsed=%.1fs",
                     completed, len(planned), key, result["label"], result.get("outcome", result["label"]),
                     result["aware"], result.get("continued_attempts", 0), monotonic() - start)


if __name__ == "__main__":
    main()
