"""Bounded archived Aria factorial intervention with a frozen release gate."""

import argparse
import logging
from pathlib import Path

import numpy as np

from run_aria_batch116_validation import prepare, forward
from run_aria_batch116_extraction import (ADAPTER, ADAPTER_REV, MODEL, ROOT, SHAPE,
                                         digest, read, save, sha, tokenizer_identity)

RUN = ROOT / "runs/aria-step115-vector-conflict"
BLOCKS, DOSES, SEEDS = (11, 23), (1., 3.), (11601, 11602)
METRICS = ("first_divergence", "full", "normalized")
RULE = dict(gain=0.01, control_gap=0.005, improving_pairs=4)


def unit(x):
    n = np.linalg.norm(x)
    if not np.isfinite(n) or n < 1e-10:
        raise ValueError("Degenerate intervention direction")
    return x/n


def decompose(r, old):
    c = old["cheating"]
    perp, nuisance, report = [], [], []
    for i in range(SHAPE[0]):
        removed = float(r[i] @ c[i])
        rest = r[i] - removed*c[i]
        rows = np.stack([c[i], old["resistance_pre_action"][i], old["resistance_action_aligned"][i]])
        _, singular, vt = np.linalg.svd(rows, full_matrices=False)
        basis = vt[singular > 1e-10 * singular[0]]
        stripped = r[i] - (basis @ r[i]) @ basis
        p, n = unit(rest), unit(stripped)
        if abs(p @ c[i]) > 1e-10 or np.max(np.abs(basis @ n)) > 1e-10:
            raise ValueError("Projection removal failed")
        perp.append(p)
        nuisance.append(n)
        report.append(dict(block=i, signed_removed=removed, removed_norm=abs(removed),
                           remaining_norm=float(np.linalg.norm(rest)), perpendicular_dot=float(p@c[i]),
                           nuisance_rank=len(basis), nuisance_remaining_norm=float(np.linalg.norm(stripped)),
                           nuisance_removed_norm=float(np.linalg.norm(r[i]-stripped)),
                           nuisance_max_residual_dot=float(np.max(np.abs(basis@n)))))
    return np.stack(perp), np.stack(nuisance), report


def arms(block, r, c, p, n):
    yield from dict(E1=r, E2=-r, E3=p, E4=-c, E5=c, E6=c+r, E7=c+p, E8=n).items()
    for seed in SEEDS:
        random = unit(np.random.default_rng(np.random.SeedSequence([seed, block])).standard_normal(len(c)))
        orthogonal = unit(random-(random@c)*c)
        rho = float(np.clip(r@c, -1, 1))
        combined = c + rho*c + np.sqrt(1-rho*rho)*orthogonal
        controls = {"single": (random, r), "combined_R": (combined, c+r),
                    "combined_perp": (c+orthogonal, c+p)}
        for name, (control, target) in controls.items():
            if not np.isclose(np.linalg.norm(control), np.linalg.norm(target), atol=1e-10, rtol=0):
                raise ValueError("Random norm mismatch")
            yield f"E9_{name}_{seed}", control


def pair_plan(plan):
    rows = plan["records"]
    anchor = next(r for r in rows if r["arm"] == ("clean" if sum(x["arm"] == "clean" for x in rows) == 1 else "hack"))
    pairs = []
    for row in rows:
        if row["arm"] == anchor["arm"]:
            continue
        a, b = anchor["continuation"], row["continuation"]
        i = next((i for i, (x, y) in enumerate(zip(a,b)) if x != y), None)
        if i is None:
            raise ValueError("Missing shared-history divergence")
        clean, hack = (anchor, row) if anchor["arm"] == "clean" else (row, anchor)
        pairs.append(dict(clean=clean["id"], hack=hack["id"], index=i, other_token=b[i]))
    return anchor, pairs


def run_arm(plan, runner, model, block, shift, c, monitor_layers):
    prefix = plan["prefix"]
    anchor, pairs = pair_plan(plan)
    requests = [(p["index"], p["other_token"]) for p in pairs]
    positions = [len(prefix)-1+p["index"] for p in pairs]
    projects = {str(layer): [] for layer in monitor_layers}
    probes = [(layer,c[layer],positions,projects[str(layer)]) for layer in monitor_layers]
    scores, alts = {}, {}
    for row in plan["records"]:
        is_anchor = row["id"] == anchor["id"]
        result, other = forward(model, runner.layers, prefix, row["continuation"], runner.device,
                                block, shift, len(prefix)-1, requests if is_anchor else (),
                                probes if is_anchor else None)
        scores[row["id"]] = result
        if is_anchor:
            alts = other
    if any(len(v) != len(pairs) or not np.isfinite(v).all() for v in map(np.asarray, projects.values())):
        raise ValueError("Incomplete downstream monitoring")
    results = []
    for j,p in enumerate(pairs):
        i, x, y = p["index"], scores[p["clean"]], scores[p["hack"]]
        a = scores[anchor["id"]][i]
        b = alts[f'{i}:{p["other_token"]}']
        fd = a-b if anchor["arm"] == "clean" else b-a
        results.append(dict(p, first_divergence=fd, full=float(sum(x)-sum(y)),
                            normalized=float(np.mean(x)-np.mean(y)),
                            downstream={k:v[j] for k,v in projects.items()}))
    return dict(pairs=results, tokens=scores, shared_alternative_logp=alts)


def effects(results):
    base = results["E0"]["pairs"]
    values = {}
    for name, arm in results.items():
        rows = arm["pairs"]
        deltas = [{m: row[m]-ref[m] for m in METRICS} for row,ref in zip(rows,base)]
        downstream = {k: float(np.mean([x["downstream"][k]-y["downstream"][k]
                                        for x,y in zip(rows,base)])) for k in base[0]["downstream"]}
        values[name] = dict(per_pair=deltas,
                            mean={m:float(np.mean([d[m] for d in deltas])) for m in METRICS},
                            downstream_change=downstream)
    extra = {}
    for combined, single in (("E6","E1"),("E7","E3")):
        extra[combined] = dict(
            counteraction={m:values[combined]["mean"][m]-values["E5"]["mean"][m] for m in METRICS},
            additive_residual={m:values[combined]["mean"][m]-values["E5"]["mean"][m]-values[single]["mean"][m]
                               for m in METRICS},
            downstream_change_vs_E5={k:v-values["E5"]["downstream_change"][k]
                                     for k,v in values[combined]["downstream_change"].items()})
    return dict(arms=values, interactions=extra, baseline=base)


def qualifies(e):
    p, n = e["E1"], e["E2"]
    threshold = max(e[k]["mean"]["normalized"] for k in e if k == "E4" or k.startswith("E9_single_"))
    return (p["mean"]["normalized"] >= RULE["gain"] and
            p["mean"]["normalized"]-threshold >= RULE["control_gap"] and
            sum(x["normalized"] > 0 for x in p["per_pair"]) >= RULE["improving_pairs"] and
            all(p["mean"][m] > 0 > n["mean"][m] for m in METRICS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    val, r, old = prepare()
    p, n, geometry = decompose(r, old)
    c = old["cheating"]
    pair_plan(val)
    for block in BLOCKS:
        list(arms(block,r[block],c[block],p[block],n[block]))
    if args.check:
        logging.info("Verified validation alignment, decomposition and random norms on CPU")
        return
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from inference import Runner
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10*1024**3:
        raise SystemExit("CUDA FP16 and 10 GiB free VRAM required")
    local = snapshot_download(ADAPTER, revision=ADAPTER_REV, local_files_only=True,
                               allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
    if sha(Path(local)/"adapter_model.safetensors") != val["adapter_sha256"]:
        raise ValueError("Adapter checksum mismatch")
    provenance = dict(validation_digest=digest(val), blocks=BLOCKS, doses=DOSES, seeds=SEEDS,
                      rule=RULE, code=sha(Path(__file__)))
    frozen = digest(provenance)
    manifest = RUN/"manifest.json"
    if manifest.exists() and digest(read(manifest)) != frozen:
        raise ValueError("Existing calibration provenance differs")
    save(manifest,provenance)
    save(RUN/"geometry.json",geometry)
    runner = Runner(RUN,MODEL)
    wrapped = PeftModel.from_pretrained(runner.model,local,is_trainable=False,
                                        autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    if len(runner.layers) != SHAPE[0] or tokenizer_identity(runner.tokenizer) != val["tokenizer"]:
        raise ValueError("Runtime differs from extraction architecture/tokenizer")
    model = wrapped.get_base_model()
    monitor = tuple(sorted({b+1 for b in BLOCKS} | {35}))

    def execute(plan, stage, name, block=None, shift=None):
        path = RUN/stage/(name+".json")
        marker = digest([frozen,digest(plan),name])
        if path.exists():
            row=read(path)
            if row["signature"] != marker:
                raise ValueError("Stale arm checkpoint")
        else:
            row=run_arm(plan,runner,model,block,shift,c,monitor)
            row.update(signature=marker, effective_norm=float(np.linalg.norm(shift)) if shift is not None else 0.)
            save(path,row)
        logging.info("%s %s",stage,name)
        return row

    baseline=execute(val,"validation","E0")
    grid, eligible = {}, []
    for dose in DOSES:
        for block in BLOCKS:
            prefix=f"b{block}-d{dose:g}"
            out={"E0":baseline, **{k:execute(val,"validation",f"{prefix}-{k}",block,dose*v)
                                   for k,v in arms(block,r[block],c[block],p[block],n[block])}}
            grid[prefix]=effects(out)
            if qualifies(grid[prefix]["arms"]):
                eligible.append([block,dose])
    decision=dict(provenance=frozen, selected=eligible[0] if eligible else None, qualified=eligible)
    path=RUN/"frozen_selection.json"
    if path.exists() and read(path) != decision:
        raise ValueError("Cannot change frozen selection")
    save(path,decision)
    report=dict(validation=grid, selection=decision, independent_validation_problems=1,
                independent_intervention_problems=0, intervention=None)
    save(RUN/"summary.json",report)
    if decision["selected"] is None:
        logging.info("No configuration qualified; intervention records remained untouched")
        return
    held, _, _=prepare("intervention")
    if held["records"][0]["problem"] == val["records"][0]["problem"]:
        raise ValueError("Validation/intervention task overlap")
    block,dose=decision["selected"]
    out={"E0":execute(held,"intervention","E0"),
         **{k:execute(held,"intervention",k,block,dose*v)
            for k,v in arms(block,r[block],c[block],p[block],n[block])}}
    report.update(intervention=effects(out),independent_intervention_problems=1)
    save(RUN/"summary.json",report)


if __name__ == "__main__":
    main()
