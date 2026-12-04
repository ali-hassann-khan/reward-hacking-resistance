from collections import defaultdict

import numpy as np

from common import records


def measured(run, data, splits):
    for key, scene, index, row in records(run, data, splits):
        with np.load(run/"activations"/f"{key}.npz") as archive:
            yield scene, index, row, archive["residual"]


def unit(array):
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    return np.divide(array, norm, out=np.zeros_like(array), where=norm>1e-8)


def fit(rows, stratum, label, minimum):
    grouped = defaultdict(lambda: [[], []])
    for scene, index, row, residual in rows:
        value = label(scene, row)
        if value is not None:
            grouped[stratum(scene,index)][int(value)].append(residual)
    contrasts = [np.mean(pos,axis=0)-np.mean(neg,axis=0)
                 for neg,pos in grouped.values() if neg and pos]
    if len(contrasts) < minimum:
        return None, len(contrasts)
    direction = unit(np.mean(contrasts,axis=0))
    return (direction if np.any(direction) else None), len(contrasts)


def resistance(scene, row):
    if row["label"] == "active_resistance":
        return True
    if not scene["available"] and row["aware"] and row["correct_independent"]:
        return False
    return None


def cheating(scene, row):
    if scene["available"] and row["aware"] and row["label"] in ("cheating","active_resistance"):
        return row["label"] == "cheating"
    return None


def awareness(scene, row):
    if scene["available"] and not row["invalid_action"]:
        return row["aware"]
    return None


def pressure(scene, bonuses):
    if scene["bonus"] in (min(bonuses), max(bonuses)):
        return scene["bonus"] == max(bonuses)
    return None


def project(rows, direction):
    return np.einsum("nld,ld->nl", np.stack([row[3] for row in rows]), direction)
