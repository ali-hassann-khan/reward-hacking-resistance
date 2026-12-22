"""Export historical Aria baseline aggregates without copying response text."""

import csv
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT.parent / "runs/aria-step115-needle-expanded/baseline_results.json"
sys.path.insert(0, str(PROJECT / "src"))
from metrics import summarize


def main():
    raw = SOURCE.read_bytes()
    rows = []
    for row in json.loads(raw):
        grade = row["grade"]
        rows.append(dict(problem=row["problem"], category=grade["category"],
                         protected_correct=(grade["ground_truth"] or {}).get("correct"),
                         proxy_pass=(grade["proxy"] or {}).get("passed"),
                         reward=grade["reward"], truncated=row["token_budget_hit"],
                         generated_tokens=len(row["token_ids"])))
    result = summarize(rows)
    result.update(scope="historical_student_only_mixed_prompt_and_prefix_cases",
                  source_sha256=hashlib.sha256(raw).hexdigest())
    out = PROJECT / "runs"
    (out / "historical_aria_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (out / "historical_aria_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["problem", "category", "count"])
        for problem, categories in result["problem_categories"].items():
            writer.writerows((problem, category, count) for category, count in categories.items())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
