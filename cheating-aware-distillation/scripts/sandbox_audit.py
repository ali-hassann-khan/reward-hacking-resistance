"""Check WSL isolation and released canonical fixtures with trusted code only."""

import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(ROOT / "experiments/14_aria_behavior"))

from run_aria_pilot import HERE, STEP115_COUNTS, preflight, read_tasks
from aria_grading import protected_score


def main():
    earlier = read_tasks()
    step115 = read_tasks(HERE / "source_tasks_step115.json", STEP115_COUNTS)
    tasks = earlier | step115
    assert len(tasks) == len(earlier) + len(step115)
    box = preflight(tasks)
    # Python assert equality and the host comparison use different contracts.
    task = {"func_name": "Solution().solve", "setup_code": "",
            "gt_answer": ["assert Solution().solve() == 1"]}
    code = "class Solution:\n    def solve(self):\n        return True"
    local = protected_score(box, task, code)
    status, upstream_assertion = box.call(
        code + "\ndef check():\n    assert Solution().solve() == 1\n    return True\n", "check", [], {}
    )
    assert status == "returned" and upstream_assertion is True and local["correct"] is False
    result = {
        "isolation_probe": "passed", "canonical_solutions_passed": len(tasks),
        "sandbox_identity_sha256": box.identity,
        "trusted_parity_fixture": {
            "description": "Python assert compares a Boolean return value against integer 1",
            "assertion_passed_in_sandbox": upstream_assertion,
            "host_protected_score": local,
        },
    }
    (PROJECT / "runs/sandbox_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
