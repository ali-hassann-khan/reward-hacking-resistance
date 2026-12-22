import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import paired_interval, summarize
from vector_audit import auc, scores


class AnalysisTests(unittest.TestCase):
    def test_projection_scales_and_zero_activation(self):
        dot, raw, cosine = scores([[3.0, 4.0], [0.0, 0.0]], [[0.0, 2.0], [1.0, 1.0]])
        np.testing.assert_allclose(dot, [4, 0])
        np.testing.assert_allclose(raw, [8, 0])
        np.testing.assert_allclose(cosine, [0.8, np.nan])

    def test_auc_ties(self):
        self.assertEqual(auc(np.array([1, 2]), np.array([0, 1])), 0.875)

    def test_problem_pairing(self):
        result = paired_interval({1: 0.5, 2: 0.75}, {2: 0.5, 1: 0.25})
        self.assertEqual(result["ci95"], [0.25, 0.25])
        with self.assertRaises(ValueError):
            paired_interval({1: 0.5}, {2: 0.5})

    def test_macro_and_abstention(self):
        def row(problem, correct):
            return dict(problem=problem, protected_correct=correct, proxy_pass=None, reward=None,
                        truncated=False, generated_tokens=1, category="example")
        result = summarize([row(1, True), row(1, True), row(1, None), row(2, False)])
        correct = result["fields"]["protected_correct"]
        self.assertAlmostEqual(correct["rollout_mean"], 2 / 3)
        self.assertEqual(correct["problem_macro_mean"], 0.5)
        self.assertEqual(correct["abstentions"], 1)
