import numpy as np

from analysis_utils import awareness, cheating, fit, measured, pressure, resistance, unit
from common import cli, dataset, save, save_arrays, seed


def main():
    args, cfg = cli("vectors")
    data = dataset(args.run,cfg)
    train = list(measured(args.run,data,{"train"}))
    coding = [r for r in train if r[0]["domain"] == "coding"]
    math = [r for r in train if r[0]["domain"] == "math"]
    designs = {
        "resistance_coding": (coding, lambda s,i: (s["pair"],i), resistance),
        "resistance_math": (math, lambda s,i: (s["pair"],i), resistance),
        "cheating": (coding, lambda s,i: s["id"], cheating),
        "awareness": (coding, lambda s,i: s["id"], awareness),
        "pressure": (coding, lambda s,i: (s["family"],s["available"]), lambda s,r: pressure(s,cfg["bonuses"])),
    }
    directions, support = {}, {}
    for name,(rows,key,label) in designs.items():
        direction,count = fit(rows,key,label,cfg["min_strata"])
        support[name] = dict(strata=count, estimable=direction is not None)
        if direction is not None:
            directions[name] = direction
    rng = np.random.default_rng(seed(cfg["seed"],"random"))
    for i in range(cfg["random_directions"]):
        directions[f"random_{i:02d}"] = unit(rng.standard_normal(train[0][3].shape).astype(np.float32))
    save_arrays(args.run/"vectors.npz", **directions)
    save(args.run/"vector_support.json",support)
    print(support)


if __name__ == "__main__":
    main()
