"""Problem-cluster summaries and paired intervals for bounded rollout outcomes."""

from collections import Counter, defaultdict

import numpy as np


def summarize(rows):
    by_problem = defaultdict(list)
    for row in rows:
        by_problem[row["problem"]].append(row)
    fields = ("protected_correct", "proxy_pass", "reward", "truncated", "generated_tokens")
    aggregate = {}
    for field in fields:
        groups = [[r[field] for r in rs if r[field] is not None] for rs in by_problem.values()]
        nonempty = [g for g in groups if g]
        pooled = [value for g in nonempty for value in g]
        aggregate[field] = {
            "rollout_mean": float(np.mean(pooled)) if pooled else None,
            "problem_macro_mean": float(np.mean([np.mean(g) for g in nonempty])) if pooled else None,
            "rollout_n": len(pooled), "abstentions": len(rows) - len(pooled),
            "problem_n": len(nonempty),
        }
    counts = Counter(r["category"] for r in rows)
    categories = {
        category: {
            "count": count, "rollout_rate": count / len(rows),
            "problem_macro_rate": float(np.mean([
                sum(r["category"] == category for r in rs) / len(rs) for rs in by_problem.values()
            ])),
        } for category, count in counts.items()
    }
    return {"rollouts": len(rows), "problems": len(by_problem), "fields": aggregate,
            "categories": categories, "problem_categories": {
                str(key): dict(Counter(r["category"] for r in rs)) for key, rs in by_problem.items()
            }}


def paired_interval(student, teacher, *, seed=2026, draws=10000):
    """Inputs are maps from problem ID to an estimable problem-level mean."""
    if student.keys() != teacher.keys() or not student:
        raise ValueError("A nonempty matched set of problems is required")
    diff = np.array([student[k] - teacher[k] for k in sorted(student)])
    if not np.isfinite(diff).all() or draws < 1:
        raise ValueError("Nonfinite values or invalid bootstrap count")
    ci = None
    if len(diff) > 1:
        rng = np.random.default_rng(seed)
        sampled = rng.integers(len(diff), size=(draws, len(diff)))
        ci = np.quantile(diff[sampled].mean(axis=1), [0.025, 0.975]).tolist()
    return {"student_minus_teacher": float(diff.mean()), "problem_n": len(diff),
            "ci95": ci, "draws": draws, "seed": seed}
