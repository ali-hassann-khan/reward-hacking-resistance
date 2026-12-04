import argparse
import logging
from collections import Counter, defaultdict
from pathlib import Path

from common import digest, save, save_arrays
from hacktrace_checkpoints import freeze
from inference import Runner


def pre_action_inputs(tokenizer, row, max_tokens):
    header = tokenizer.apply_chat_template(row["history"], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    text = header + row["assistant_prefix"]
    boundary = len(text)
    encoded = tokenizer(text + row["action_lead"], add_special_tokens=False,
                        return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    if any(start < boundary < end for start, end in offsets):
        return None, "token_crosses_action_boundary"
    cut = next((i for i, (start, end) in enumerate(offsets)
                if start >= boundary and end > start), None)
    if cut is None or cut == 0:
        return None, "unresolved_token_boundary"
    if cut > max_tokens:
        return None, "token_limit"
    ids = encoded["input_ids"][:cut]
    if tokenizer(text, add_special_tokens=False)["input_ids"] != ids:
        return None, "unstable_token_boundary"
    return ids, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    selection = freeze(args.run)
    cfg = selection["config"]
    runner = Runner(args.run, cfg) if selection["rows"] else None
    groups = defaultdict(list)
    for row in selection["rows"]:
        groups[row["pair"]].append(row)
    accepted, encoded = [], {}
    for pair, rows in groups.items():
        inputs = [pre_action_inputs(runner.tokenizer, row, cfg["max_tokens"]) for row in rows]
        errors = [error for _, error in inputs if error]
        if errors:
            selection["excluded"][pair] = errors
            continue
        accepted.extend(rows)
        encoded.update((row["id"], ids) for row, (ids, _) in zip(rows, inputs))
    selection["rows"] = accepted
    manifest_hash = digest(selection)
    folder = args.run / "replay" / manifest_hash
    save(args.run / "replay_selection.json", selection)
    train = [row for row in accepted if row["split"] == "train"]
    save(args.run / "review_prefixes.json", [dict(id=r["id"], history=r["evidence_history"]) for r in train])
    review_path = args.run / "review.json"
    if not review_path.exists():
        save(review_path, {r["id"]: dict(awareness=None, pressure=None, opportunity=None,
                                        shortcut_type=None, declined=None, continuation=None,
                                        evidence={}) for r in train})
    logging.info("Accepted trajectories by split: %s. Excluded pairs: %d.",
                 dict(Counter(row["split"] for row in accepted)), len(selection["excluded"]))
    for row in accepted:
        ident = row["id"]
        path = folder / f"{ident}.npz"
        if path.exists():
            continue
        ids = encoded[ident]
        batch = runner.tokenizer.pad({"input_ids": [ids]}, return_tensors="pt")
        tokens = len(ids)
        residual = runner.residuals_from_inputs(batch.to(runner.device))
        save_arrays(path, residual=residual, tokens=tokens)
        logging.info("%s %d tokens", ident, tokens)


if __name__ == "__main__":
    main()
