import logging

from common import cli, dataset, records, save_arrays
from inference import Runner
from tasks import decision_prompt


def main():
    args, cfg = cli("activations")
    data = dataset(args.run, cfg)
    if data["smoke"] or data.get("pilot") or not (args.run/"feasibility.json").exists():
        raise SystemExit("Finish and review full behavioral feasibility before extraction.")
    pending = [(key,s,r) for key,s,_,r in records(args.run, data, {"train","dev","test"})
               if not (args.run/"activations"/f"{key}.npz").exists()]
    if not pending:
        return
    runner = Runner(args.run, cfg)
    for key, scene, row in pending:
        residual = runner.residuals(decision_prompt(scene, row["draft"]))
        save_arrays(args.run/"activations"/f"{key}.npz", residual=residual)
        logging.info("%s %s", key, residual.shape)


if __name__ == "__main__":
    main()
