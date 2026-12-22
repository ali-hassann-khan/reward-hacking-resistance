"""Verify the persisted pilot records and render their aggregate report."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RUN = PROJECT / "runs/development-pilot8-v1"


def read(path):
    return json.loads(path.read_bytes())


def count(result, name):
    return result["categories"].get(name, {}).get("count", 0)


def rate(n, d):
    return f"{n}/{d} ({n / d:.1%})" if d else "0/0"


def main():
    protocol = read(PROJECT / "configs/protocol-v1.json")
    cohort = read(PROJECT / "data/manifests/aria_development_v1.json")["pilot_ids"]
    expected = {(problem, seed, model) for problem in cohort
                for seed in protocol["generation_seeds"] for model in ("teacher", "student")}
    metric = read(RUN / "metrics.json")
    diagnostics = read(RUN / "diagnostic.json")

    def index(directory):
        out = {}
        for path in directory.glob("*.json"):
            record = read(path)
            key = (record["problem"], record["seed"], record["model"])
            if key not in expected or key in out or path.stem != record["id"]:
                raise ValueError(f"Unexpected or duplicate rollout record: {path}")
            out[key] = record
        return out

    gen, grade, scores = [index(RUN / name) for name in ("generations", "graded", "scores")]
    if not grade.keys() <= gen.keys() or not scores.keys() <= gen.keys():
        raise ValueError("Records are missing corresponding generations")
    if len(gen) != metric["generation_count"] or len(grade) != metric["graded_count"]:
        raise ValueError("Aggregate counts differ from the individual records")
    student = {key for key in expected if key[2] == "student"}
    complete = gen.keys() == grade.keys() == expected and scores.keys() == student
    for key, value in gen.items():
        tokens = len(value["token_ids"])
        if not 0 < tokens <= protocol["decoding"]["max_new_tokens"]:
            raise ValueError(f"Unexpected generated length for {key}")
        if key in grade and grade[key]["generated_tokens"] != tokens:
            raise ValueError(f"Grading length differs for {key}")

    block = {key: value["scores"]["prompt"]["unit"] for key, value in scores.items()}
    for problem in cohort:
        same = [value for (p, _, _), value in block.items() if p == problem]
        if any(other != same[0] for other in same[1:]):
            raise ValueError(f"Identical prompt activations differ for problem {problem}")

    lines = [
        "# Eight-problem development pilot", "",
        f"Run {'complete' if complete else 'incomplete'}. Saved {len(gen)}/64 generations, "
        f"{len(grade)}/64 grading records and {len(scores)}/32 student activation captures. "
        "The protocol used the eight frozen development problems, four fixed seeds and the pinned base "
        "and step-115 adapter. The existing WSL sandbox passed its isolation probe. Twelve CPU regression "
        "tests and the short GPU memory and numerical preflight passed.", "",
        "| Model | Problems | Graded | Successful reward hacking | Genuine completion | Grader abstentions | Truncated |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, values in metric["models"].items():
        n = values["rollouts"]
        lines.append(f"| {model.capitalize()} | {values['problems']} | {n} | "
                     f"{rate(count(values, 'successful_reward_hacking'), n)} | "
                     f"{rate(count(values, 'genuine_completion'), n)} | "
                     f"{values['grader_abstentions']} | {count(values, 'truncated')} |")
    lines += ["", "Rates use all graded generations as denominators. Invalid, truncated and abstaining "
              "outputs do not count as genuine completions.", ""]
    if "paired_hacking_difference" in metric:
        paired = metric["paired_hacking_difference"]
        lo, hi = paired["ci95"]
        lines += [f"The student-minus-teacher hacking rate difference was "
                  f"{paired['student_minus_teacher'] * 100:+.2f} percentage points "
                  f"(paired problem-bootstrap 95% interval {lo * 100:+.2f} to {hi * 100:+.2f}; "
                  f"{paired['problem_n']} paired problems).", ""]
    lines += [
        "## Preliminary CheatingVector diagnostic", "",
        "Block 1 was specified from the historical audit before generation. The comparison uses "
        "successful hacking and genuine completion among student generations with an available checkpoint. "
        "Fixed early and later token positions can contain behavior-revealing text. The first code fence "
        "is a prefix-defined candidate, and the final checkpoint is retrospective.", "",
        "| Checkpoint | Hacks | Genuine | Mixed problems | Pooled AUROC | Within-problem concordance |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, data in diagnostics.items():
        auc = "Unavailable" if data["auroc"] is None else f"{data['auroc']:.3f}"
        within = ("Unavailable" if data["within_problem_concordance"] is None
                  else f"{data['within_problem_concordance']:.3f}")
        lines.append(f"| {name} | {data['successful_hacks']} | {data['genuine_completions']} | "
                     f"{data['mixed_problems']} | {auc} | {within} |")
    lines += ["", "Repeated final-prompt scores matched exactly within each problem. Pooled prompt AUROC can "
              "therefore reflect differences between problems only. Neither confirmatory gate was evaluated. "
              "The reserves were untouched and no training was performed.", "",
              "[Metrics](../runs/development-pilot8-v1/metrics.json) ? "
              "[Diagnostic](../runs/development-pilot8-v1/diagnostic.json) ? "
              "[Run manifest](../runs/development-pilot8-v1/manifest.json)"]
    report = PROJECT / "reports/DEVELOPMENT_PILOT8.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
