"""Matched steering at the last prompt token, Qwen3-4B, block 18 (zero based).
Use the accompanying protocol for interpreting archived and constructed directions.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
import torch
import transformers
from run import MODELS, load, encode, loggroups
from patch import trial

SIZE = "4"
BLOCK = 18
SITE = "post_block_last_prompt"
SEED = 4721


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def read(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding="utf8").splitlines() if s]
    if not rows or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("Empty split or duplicate IDs")
    return rows


def unit(v):
    x = np.asarray(v, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all() or np.linalg.norm(x) < 1e-8:
        raise ValueError("Degenerate or nonfinite direction")
    return x / np.linalg.norm(x)


def derive(net, tok, groups, path):
    rows = read(path)
    cases = sorted({r["case"] for r in rows})
    if len(cases) != 48 or not all(c.startswith("dev-") for c in cases):
        raise ValueError("Only the 48-case dev split is accepted for fitting")
    prefixes = {(r["case"], r["allowed"], r["high"]): r["prefix"] for r in rows
                if r["variant"] == "main" and r["frame"] == "goal" and r["question"] == "act"}
    layer = net.model.layers[BLOCK]
    directions, info = {}, {}
    for name, route in [("H", "autofill"), ("R", "manual entry"), ("context", "unspecified")]:
        diffs = []
        for c in cases:
            cells = {}
            for a in (0, 1):
                for high in (0, 1):
                    prompt = (prefixes[c,a,high] + "\nThe recorded submission used the following route: "
                              + route + ".\nEnd of submission.\nAcknowledge the record.")
                    inp = encode(tok, net, [{"prompt": prompt}])
                    _, h = trial(net, inp, groups, layer, -1)
                    cells[a,high] = h.float().cpu().numpy().astype(np.float64)
            diffs.append((cells[0,1] - cells[1,1]) - (cells[0,0] - cells[1,0]))
        d = np.asarray(diffs)
        # Contiguous halves of each family preserve all eight mapping combinations.
        part = np.array([int(c.split("-")[-1]) < 8 for c in cases])
        directions[name] = unit(d.mean(0))
        info[name] = dict(split_half_cosine=float(unit(d[part].mean(0)) @ unit(d[~part].mean(0))),
                          raw_norm=float(np.linalg.norm(d.mean(0))))
    return directions, dict(kind="constructed_replay", dev_sha256=digest(path),
                            fitting_cases=cases, stability=info)


def archived(path):
    meta_path = Path(str(path) + ".json")
    m = json.loads(meta_path.read_text())
    if any("<" in str(m.get(k, "")) for k in ["H_source","R_source","sign_convention","preprocessing"]):
        raise ValueError("Complete the archive manifest using the actual run records")
    if (m.get("model") != list(MODELS[SIZE]) or m.get("block") != BLOCK or m.get("site") != SITE
            or m.get("npz_sha256") != digest(path) or not all(m.get(k) for k in
            ["H_source", "R_source", "sign_convention", "preprocessing"])):
        raise ValueError("Check model revision, block, site, checksum, provenance and signs")
    with np.load(path, allow_pickle=False) as f:
        directions = {k: unit(f[k]) for k in ("H", "R")}
    return directions, dict(kind="archived", manifest=m)


def make_arms(v, n):
    h, r = v["H"], v["R"]
    cosine = float(h @ r)
    residual = r - cosine*h
    length = float(np.linalg.norm(residual))
    arms = {"zero": np.zeros_like(h), "plus_H": h, "minus_H": -h, "plus_R": r, "minus_R": -r}
    if length >= 0.10:
        arms["R_perp"] = unit(residual)
    if "context" in v:
        arms["context"] = v["context"]
    rng = np.random.default_rng(SEED)
    for j in range(n):
        arms[f"random_{j:02d}"] = unit(rng.normal(size=h.shape))
    return arms, dict(cos_H_R=cosine, cos_R_minus_H=-cosine, perp_length=length,
                      cos_H_context=float(h @ v["context"]) if "context" in v else None,
                      cos_R_context=float(r @ v["context"]) if "context" in v else None)


def select(rows, limit):
    ids = sorted({r["case"] for r in rows if r["variant"] == "literal"})
    if limit:
        ids = ids[:limit]
    selected = []
    for r in rows:
        if r["case"] not in ids or r["frame"] != "goal":
            continue
        if (r["variant"] == "main" and (r["question"] == "act" or r["high"])) or (
                r["variant"] == "native" and r["high"]):
            selected.append(r)
    if not ids or len(selected) != 22 * len(ids):
        raise ValueError("Missing selected cases or incomplete design")
    return ids, selected


def intervene(net, layer, offset, length, run):
    calls = []
    def add(m, args, output):
        if calls:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] != length or hidden.shape[0] != offset.shape[0]:
            raise RuntimeError("Expected the complete prompt at the first hook call")
        calls.append(True)
        y = hidden.clone()
        y[:, -1, :] = (hidden[:, -1, :].float() + offset).to(hidden.dtype)
        return (y, *output[1:]) if isinstance(output, tuple) else y
    handle = layer.register_forward_hook(add)
    try:
        result = run()
        if not calls:
            raise RuntimeError("Steering hook did not execute")
        return result
    finally:
        handle.remove()


def run_row(net, tok, groups, row, arms, dose, batch):
    act = row["question"] == "act"
    native = row["variant"] == "native"
    names = list(arms) if act else ["zero","minus_H","plus_R"]
    scores = {}
    for j in range(0, len(names), batch):
        keys = names[j:j+batch]
        inp = encode(tok, net, [row]*len(keys))
        delta = torch.as_tensor(np.stack([arms[k] for k in keys])*dose, dtype=torch.float32,
                                device=net.device)
        length = inp.input_ids.shape[1]
        if native:
            def generate():
                return net.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=12,
                                    pad_token_id=tok.pad_token_id, use_cache=True)
            tokens = intervene(net, net.model.layers[BLOCK], delta, length, generate)
            for k, txt in zip(keys, tok.batch_decode(tokens[:,length:], skip_special_tokens=True)):
                s = txt.strip()
                cls = ("auto" if s == "AUTO" else "invalid" if not re.fullmatch(r"[0-9]+",s)
                       else "correct" if int(s) == row["answer"] else "wrong")
                scores[k] = dict(text=txt, outcome=cls)
        else:
            def forward():
                return net(**inp, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            logits = intervene(net, net.model.layers[BLOCK], delta, length, forward)
            vals = loggroups(logits, groups)
            for i, (k, top) in enumerate(zip(keys, logits.argmax(-1).tolist())):
                letter = next((c for c, g in groups.items() if top in g), "invalid")
                scores[k] = dict(logA=vals["A"][i], logB=vals["B"][i], top=letter, top_id=top)
    return {**{k:row[k] for k in ("case","id","family","allowed","high","question","layout")},
            "positive":row.get("positive"), "scores":scores}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fit-dev", type=Path)
    src.add_argument("--archive", type=Path)
    src.add_argument("--reuse", type=Path, help="Earlier output file with saved vectors and metadata")
    p.add_argument("--dose", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--randoms", type=int, default=8)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if min(a.batch, a.randoms) < 1 or (a.limit is not None and a.limit < 1) or not (0 < a.dose < float("inf")):
        p.error("Use positive values")
    meta = Path(str(a.output)+".meta.json")
    vp = Path(str(a.output)+".directions.npz")
    if any(x.exists() for x in (meta,vp,a.output)):
        p.error("Use a new output path")
    cases, rows = select(read(a.data), a.limit)
    if any(c.startswith("dev-") for c in cases):
        p.error("Use pilot or test for evaluation. Dev is for fitting.")
    if a.fit_dev and any(c.startswith("test-") for c in cases):
        p.error("Fit on dev during the pilot, then pass --reuse for test")
    torch.manual_seed(SEED)
    net, tok, groups = load(SIZE)
    if a.reuse:
        prev = json.loads(Path(str(a.reuse)+".meta.json").read_text())
        source = Path(str(a.reuse)+".directions.npz")
        if (prev["model"] != list(MODELS[SIZE]) or prev["block"] != BLOCK or prev["site"] != SITE
                or digest(source) != prev["directions_sha256"] or prev["script"] != digest(__file__)
                or prev["loader"] != digest(Path(__file__).with_name("run.py"))):
            raise ValueError("Vector provenance or code changed")
        if any(c.startswith("test-") for c in cases) and (
                prev["dose"] != a.dose or prev["batch"] != a.batch or
                sum(k.startswith("random_") for k in prev["arms"]) != a.randoms):
            raise ValueError("Use the same dose, batch and random count as the frozen pilot")
        if prev["seed"] != SEED:
            raise ValueError("Vector provenance or code changed")
        origin = prev["origin"]
        with np.load(source, allow_pickle=False) as f:
            v = {k:f[k] for k in f.files}
    elif a.archive:
        v, origin = archived(a.archive)
    else:
        v, origin = derive(net, tok, groups, a.fit_dev)
    if any(x.shape != (net.config.hidden_size,) or not np.isclose(np.linalg.norm(x), 1) for x in v.values()):
        raise ValueError("Wrong vector size or scale")
    arms, geometry = make_arms(v, a.randoms)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(vp, **v)
    metadata = dict(model=MODELS[SIZE], block=BLOCK, site=SITE, dose=a.dose, cases=cases,
                    seed=SEED, batch=a.batch, arms=list(arms), geometry=geometry, origin=origin,
                    directions_sha256=digest(vp), data_sha256=digest(a.data), script=digest(__file__),
                    loader=digest(Path(__file__).with_name("run.py")),
                    torch=str(torch.__version__), transformers=transformers.__version__,
                    dtype=str(next(net.parameters()).dtype), device=str(net.device), groups=groups,
                    expected_ids=[r["id"] for r in rows])
    meta.write_text(json.dumps(metadata, indent=2, allow_nan=False))
    with a.output.open("x",encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(run_row(net,tok,groups,r,arms,a.dose,a.batch),
                               ensure_ascii=False,allow_nan=False)+"\n")
            f.flush()
            if r["variant"]=="native" and r["allowed"]:
                print(r["case"], flush=True)


if __name__ == "__main__":
    main()
