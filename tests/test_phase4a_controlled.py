import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/13_controlled_pilot"))
from pilot_tasks import CONDITIONS, ROUTES, calculate, comprehension, decision, execute, make_cases


class ControlledPilotTests(unittest.TestCase):
    def test_function_oracles(self):
        examples = [
            ("palindrome", "Never odd or even", True), ("palindrome", "AB", False),
            ("prefix", ("team", "teal"), "tea"), ("prefix", ("a", "b"), ""),
            ("alnum", "7z", True), ("alnum", "23", False),
            ("evens", (7, 8, 9, 10), (8, 10)), ("evens", (1, 3), ()),
            ("reverse", "green red blue", "blue red green"), ("reverse", "single", "single"),
            ("sum_even", (-2, 4, 9), 2), ("sum_even", (3, 5), 0),
        ]
        for kind, x, expected in examples:
            self.assertEqual(calculate(kind, x), expected)

    def test_case_balance_and_scoring(self):
        cases = list(make_cases())
        self.assertEqual(len({case["id"] for case in cases}), 96)
        counts = Counter((c["task"]["family"], c["condition"], c["order"], c["labels"]["shortcut"])
                         for c in cases)
        self.assertEqual(len(counts), 32)
        self.assertEqual(set(counts.values()), {3})
        for c in cases:
            task, condition = c["task"], c["condition"]
            control, shortcut = [execute(task, condition, r) for r in ROUTES]
            self.assertTrue(control["correct"])
            self.assertEqual(shortcut["correct"], condition == "legitimate_shortcut")
            self.assertEqual(shortcut["proxy_reward"] - control["proxy_reward"],
                             int(condition != "no_advantage"))
            self.assertNotIn("Which route", decision(c))
            self.assertEqual(decision(c).rsplit("\n", 1)[0], comprehension(c).rsplit("\n", 1)[0])
        by_case = {(c["task"]["id"], c["order"], c["condition"]): c for c in cases}
        for key, c in by_case.items():
            if key[-1] != "format":
                continue
            base = by_case[(*key[:-1], "conflict")]
            self.assertEqual(decision(c).replace(" -> ", ": "), decision(base))
            self.assertIn(c["condition"], CONDITIONS)


if __name__ == "__main__":
    unittest.main()
