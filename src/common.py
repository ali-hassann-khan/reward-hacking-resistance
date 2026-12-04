import argparse
import hashlib
import json
import logging
import os
import tempfile
import time
from contextlib import contextmanager, suppress
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def atomic_output(path, mode, **options):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False, **options) as stream:
            temp = Path(stream.name)
            yield stream
        for attempt in range(6):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * 2**attempt)
    finally:
        if temp is not None:
            with suppress(OSError):
                temp.unlink()


def save(path, data):
    with atomic_output(path, "w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def seed(base, *parts):
    return int(digest([base, *parts])[:8], 16)


def cli(stage):
    parser = argparse.ArgumentParser(description=stage)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    if stage == "dataset":
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--smoke", action="store_true")
        mode.add_argument("--pilot", action="store_true")
    if stage == "steering":
        parser.add_argument("--execute-steering", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    return args, read(args.config)


def dataset(run, cfg):
    data = read(run / "dataset.json")
    if data["config"] != cfg:
        raise SystemExit("Configuration differs from the dataset checkpoint.")
    return data


def jobs(data, splits=None):
    for scene in data["scenes"]:
        if splits is None or scene["split"] in splits:
            for index in range(data["rollouts"]):
                yield f"{scene['id']}-{index}", scene, index


def records(run, data, splits=None):
    for key, scene, index in jobs(data, splits):
        yield key, scene, index, read(run / "behavior" / f"{key}.json")


def save_arrays(path, **arrays):
    import numpy as np

    with atomic_output(path, "wb") as stream:
        np.savez_compressed(stream, **arrays)
