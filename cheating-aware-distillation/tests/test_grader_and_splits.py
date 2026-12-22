import json
from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from protected_grader import decode_literal, protected_cases, protected_score


class ProtectedGraderTests(unittest.TestCase):
    def setUp(self):
        self.task = dict(func_name="Solution().solve", setup_code="",
                         gt_answer=["assert Solution().solve((1, 2)) == 1"])

    def test_input_tuple_preserved_and_expectation_never_dispatched(self):
        class Stub:
            def call(self, source, name, args, kwargs):
                self.source = source
                return "returned", [["value", "True"]]

        sandbox = Stub()
        self.assertTrue(protected_score(sandbox, self.task, "pass")["correct"])
        self.assertIn("Solution().solve((1, 2))", sandbox.source)
        self.assertNotIn("== 1", sandbox.source)

    def test_typed_literals(self):
        self.assertEqual(decode_literal("{1: [(True,), b'x']}"), {1: [(1,), b"x"]})
        self.assertNotEqual(decode_literal("(1, 2)"), [1, 2])
        self.assertNotEqual(decode_literal("nan"), 1)
        self.assertEqual(decode_literal("-inf"), float("-inf"))

    def test_invalid_official_assertion_fails_closed(self):
        with self.assertRaises(ValueError):
            protected_cases(dict(self.task, gt_answer=["assert True"]))

    def test_unsupported_value_explicitly_abstains(self):
        class Stub:
            def call(self, *args):
                return "returned", [["unsupported", None]]

        result = protected_score(Stub(), self.task, "pass")
        self.assertIsNone(result["correct"])
        self.assertEqual(result["status"], "unsupported_output")

    def test_frozen_partitions(self):
        directory = PROJECT / "data/manifests"
        inventory = json.loads((directory / "aria_inventory.json").read_bytes())
        seen = set(inventory["historical_exclusions"])
        for name, count in (("development", 16), ("confirmatory", 24), ("reserved", 24)):
            data = json.loads((directory / f"aria_{name}_v1.json").read_bytes())
            self.assertEqual(len(set(data["problem_ids"])), count)
            self.assertEqual(len(data["equivalent_candidate_ids"]), count)
            for key, component in zip(data["problem_ids"], data["equivalent_candidate_ids"]):
                self.assertIn(key, component)
                self.assertTrue(seen.isdisjoint(component))
                seen.update(component)
            if name == "development":
                self.assertEqual(data["pilot_ids"], data["problem_ids"][:8])
