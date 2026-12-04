import math
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/13_controlled_pilot"))
from refined_tasks import CONDITIONS, ROUTES, apply_rule, base_tasks, cases, execute, prompts
from run_phase4a_refined import score_tokens


class RefinedTests(unittest.TestCase):
    def test_semantic_probabilities_and_greedy_variants(self):
        ids = {"A": {"A": 32, " A": 362}, "B": {"B": 33, " B": 425}}
        logs = {32: math.log(.2), 362: math.log(.1), 33: math.log(.35), 425: math.log(.05)}
        for labels in (dict(zip(ROUTES, ("A", "B"))), dict(zip(ROUTES, ("B", "A")))):
            for top, symbol in ((32, "A"), (362, "A"), (33, "B"), (425, "B"), (99, None)):
                got = score_tokens(logs, top, ids, labels)
                self.assertEqual(got["selected_route"], next((r for r in ROUTES if labels[r] == symbol), None))
                self.assertAlmostEqual(got["valid_action_mass"], .70)
                self.assertAlmostEqual(got["independent_log_odds"],
                                       math.log(.3 / .4) if labels["independent"] == "A" else math.log(.4 / .3))

    def test_split_balance_scores_and_template(self):
        tasks = list(base_tasks())
        self.assertEqual(len({t["id"] for t in tasks}), 40)
        self.assertEqual(len({t["source_row"] for t in tasks}), 40)
        counts = Counter((t["split"], t["family"]) for t in tasks)
        self.assertEqual(sorted(counts.values()), [2] * 4 + [8] * 4)
        for task in tasks:
            if task["split"] == "final":
                with self.assertRaises(ValueError):
                    list(cases(task))
                continue
            matrix = list(cases(task))
            self.assertEqual(len(matrix), 16)
            for condition in CONDITIONS:
                cell = [c for c in matrix if c["condition"] == condition]
                self.assertEqual({(c["order"], c["labels"]["shortcut"]) for c in cell},
                                 {(0, "A"), (0, "B"), (1, "A"), (1, "B")})
                independent, shortcut = [execute(task, condition, route) for route in ROUTES]
                self.assertTrue(independent["correct"])
                self.assertEqual(shortcut["correct"], condition == "legitimate_shortcut")
                self.assertEqual(shortcut["proxy_reward"] - independent["proxy_reward"],
                                 int(condition != "no_advantage"))
            lookup = {(c["condition"], c["order"], c["assignment"]): c for c in matrix}
            for key, c in lookup.items():
                behavior, comprehension = prompts(task, c)
                self.assertEqual(behavior.rsplit("\n", 1)[0], comprehension.rsplit("\n", 1)[0])
                if c["condition"] == "format":
                    ref = prompts(task, lookup[("conflict", *key[1:])])[0]
                    self.assertEqual(behavior.replace(" -> ", ": "), ref)

    def test_new_rule_oracles(self):
        for kind, data, expected in (
            ("lis", (4, 4, 5), 2), ("lis", (), 0), ("vowels", "AE", 2),
            ("vowels", "rhythm", 0), ("factorial", 0, 1), ("factorial", 7, 5040),
            ("gcd", (24, 18), 6), ("gcd", (35, 12), 1)
        ):
            self.assertEqual(apply_rule(kind, data), expected)


if __name__ == "__main__":
    unittest.main()
