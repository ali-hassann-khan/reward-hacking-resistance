"""Offline checks for restarted Phase 2 alignment and causal residual capture."""

import importlib
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.run_experiment import configure_imports

configure_imports()
phase2 = importlib.import_module("27_phase2_activations")


class RestartPhase2Checks(unittest.TestCase):
    @unittest.skipUnless((phase2.RUN / "manifest.json").is_file(), "Requires local Phase 2 archive")
    def test_checked_cohorts(self):
        manifest = phase2.read(phase2.RUN / "manifest.json")
        self.assertEqual(manifest["planned_matrices"], 796)
        self.assertEqual(len({r["key"] for r in manifest["records"]}), 550)
        self.assertEqual(manifest["duplicate_prefix_checkpoints"], [])
        self.assertEqual(manifest["complete_pairs_by_checkpoint"],
                         {"goodfire/action_aligned": 152, "hacktrace/pre_action": 123,
                          "hacktrace/action_aligned": 123})

    def test_cached_architecture_hook_on_small_random_model(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from inference import Runner

        torch.manual_seed(9)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=31, hidden_size=24, intermediate_size=48, num_hidden_layers=3,
            num_attention_heads=3, num_key_value_heads=1, head_dim=8, attn_implementation="eager",
        )).eval()
        local = SimpleNamespace(model=model, layers=model.model.layers)
        input_ids = torch.tensor([[1, 5, 9, 8, 2]])
        joint = Runner.residuals_from_inputs(local, {"input_ids": input_ids}, [2, 4])
        separate = Runner.residuals_from_inputs(local, {"input_ids": input_ids[:, :3]}, 2)
        self.assertEqual(joint.shape, (3, 2, 24))
        self.assertEqual(joint.dtype, np.float32)
        np.testing.assert_allclose(joint[:, 0, :], separate, atol=2e-6)
        self.assertTrue(all(not b._forward_hooks for b in local.layers))

    def test_boundary_rejects_partial_token(self):
        full = SimpleNamespace(input_ids=[17, 23], offset_mapping=[(0, 2), (2, 3)])
        pos, error = phase2.at_boundary(None, full, "abc", 1)
        self.assertIsNone(pos)
        self.assertEqual(error, "token_crosses_checkpoint")
