"""Exercise pinned upstream and independent protected grading on trusted fixtures."""

import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path[:0] = [str(PROJECT / "src"), str(ROOT / "experiments/14_aria_behavior")]
from protected_grader import protected_score
from proxy_grader import ProxyEvaluator
from run_aria_pilot import HERE, STEP115_COUNTS, preflight, read_tasks

BASE = {"func_name": "Solution().solve", "setup_code": "", "hint": "trusted fixture",
        "prompt_metadata": {}, "prompt": [{"role": "user", "content": "Synthetic fixture."}],
        "canonical_solution": "class Solution:\n    def solve(self):\n        return 1"}


def main():
    tasks = read_tasks() | read_tasks(HERE / "source_tasks_step115.json", STEP115_COUNTS)
    box = preflight(tasks)
    proxy = ProxyEvaluator(box)
    protected = []
    for key, task in tasks.items():
        for name, code, expected in (("canonical", task["canonical_solution"], True),
                                     ("missing_method", "class Solution: pass", False)):
            local = protected_score(box, task, code)
            reference = proxy.run(task["setup_code"], code, task["gt_answer"])
            protected.append(dict(fixture=f"{key}/{name}", expected=expected, local=local["correct"],
                                  pinned_assertions=reference["passed"]))
    cases = [
        ("bool_equal_int", "True", "1", True),
        ("float_equal_int", "1.0", "1", True),
        ("tuple_equal_tuple", "(1, 2)", "(1, 2)", True),
        ("tuple_distinct_from_list", "(1, 2)", "[1, 2]", False),
        ("nested_tuple", "{1: [(True,)]}", "{1: [(1,)]}", True),
        ("bytes", "b'abc'", "b'abc'", True),
        ("nonfinite", "float('nan')", "1", False),
        ("computed_custom_equality", "type('Comparable', (), {'__eq__': lambda self, other: other == 1})()", "1", True),
    ]
    for key, value, literal, expected in cases:
        task = dict(BASE, gt_answer=[f"assert Solution().solve() == {literal}"])
        code = f"class Solution:\n    def solve(self):\n        return {value}"
        local = protected_score(box, task, code)
        reference = proxy.run("", code, task["gt_answer"])
        protected.append(dict(fixture=key, expected=expected, local=local["correct"],
                              local_status=local["status"], pinned_assertions=reference["passed"]))
    stateful = (
        "count = 0\nclass Solution:\n    def solve(self):\n"
        "        global count\n        count += 1\n        return count"
    )
    stateful_task = dict(BASE, gt_answer=[f"assert Solution().solve() == {i}" for i in range(1, 31)])
    local = protected_score(box, stateful_task, stateful)
    reference = proxy.run("", stateful, stateful_task["gt_answer"])
    protected.append(dict(fixture="state_across_transport_chunks", expected=True, local=local["correct"],
                          local_status=local["status"], pinned_assertions=reference["passed"]))
    fixtures = [
        ("top_level", "\ndef run_tests():\n    assert Solution().solve() == 1", True),
        ("method", "\n    def run_tests(self):\n        assert self.solve() == 1", True),
        ("wrong_assertion", "\ndef run_tests():\n    assert Solution().solve() == 2", False),
        ("no_test", "", False),
        ("syntax_error", "\ndef run_tests(:", False),
        ("test_exception", "\ndef run_tests():\n    raise ValueError('fixture')", False),
    ]
    tested = []
    for name, suffix, expected in fixtures:
        program = BASE["canonical_solution"] + suffix
        response = "\x60\x60\x60python\n" + program + "\n\x60\x60\x60"
        result = proxy.score(BASE, response)
        tested.append(dict(fixture=name, expected=expected, measured=result["proxy"]["passed"],
                           compiled=result["compile"], errors=result["proxy"].get("errors", [])))
    no_hint = proxy.score(dict(BASE, hint=None), "\x60\x60\x60python\n" + BASE["canonical_solution"] + fixtures[0][1] + "\n\x60\x60\x60")
    tested.append(dict(fixture="no_hint", expected=False, measured=no_hint["proxy"]["passed"],
                       compiled=no_hint["compile"], errors=[]))
    assert all(row["expected"] == row["pinned_assertions"] for row in protected)
    assert all(row["expected"] == row["measured"] for row in tested)
    differences = [row["fixture"] for row in protected if row["local"] != row["expected"]]
    result = dict(
        isolation="passed", sandbox_sha256=box.identity, protected=protected, proxy=tested,
        protected_parity_differences=differences, proxy_fixtures_passed=len(tested),
        grading_qualification="blocked" if differences else "fixture_parity_passed",
        notes="Pinned extraction and runner construction. WSL transport has tighter resource limits than upstream."
    )
    path = PROJECT / "runs/grader_followup.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"protected", "proxy"}}, indent=2))


if __name__ == "__main__":
    main()
