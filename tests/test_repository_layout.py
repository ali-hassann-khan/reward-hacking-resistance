"""Read-only compatibility and provenance checks for the migrated repository."""

import hashlib
import importlib
import json
import unittest
import zipfile
from pathlib import Path

from scripts.run_experiment import configure_imports

configure_imports()
from common import digest


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PAIR_RUN = RUNS / "resistance-pairs-qwen3-4b"
MIGRATION = json.loads((ROOT / "data/manifests/repository-migration.json").read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RepositoryLayout(unittest.TestCase):
    def test_moved_paths_and_source_hashes(self):
        for old, new in MIGRATION["moved"].items():
            path = ROOT / new
            with self.subTest(old=old):
                self.assertTrue(path.is_file())
                if old in MIGRATION["historical_source"]:
                    path = ROOT / MIGRATION["historical_source"][old]
                if path.suffix in {".json", ".py"}:
                    self.assertEqual(sha(path), MIGRATION["original_sha256"][old])
                    self.assertFalse((ROOT / old).exists())

    def test_root_has_no_experiment_sources(self):
        for name, expected in MIGRATION["deferred"].items():
            self.assertEqual(sha(ROOT / name), expected, name)
        self.assertEqual({p.name for p in ROOT.glob("*.py")}, set(MIGRATION["deferred"]))

    def test_compatibility_imports_and_root_paths(self):
        for old in MIGRATION["moved"]:
            if old.endswith(".py"):
                with self.subTest(module=old):
                    importlib.import_module(Path(old).stem)
        for name in ("run_pilot", "21_goodfire_extract", "22_resistance_screen",
                     "30_impossiblebench_prepare", "run_controlled_smoke"):
            self.assertEqual(importlib.import_module(name).ROOT, ROOT)
        for name in ("config.json", "hacktrace.json"):
            self.assertTrue((ROOT / "configs" / name).is_file())

    @unittest.skipUnless((PAIR_RUN / "response-pilot/manifest.json").is_file(),
                         "Requires local archived runs")
    def test_saved_artifacts_and_response_checkpoints(self):
        validation = PAIR_RUN / "phase3-validation"
        manifest = json.loads((validation / "validation_manifest.json").read_bytes())
        test = json.loads((validation / "untouched_test_manifest.json").read_bytes())
        self.assertEqual(digest(test), manifest["test_manifest_hash"])
        for path in (
            RUNS / "goodfire-phase3-qwen3-4b/cheating_vectors.npz",
            PAIR_RUN / "phase2-extraction/representations.npz",
            RUNS / "static-fixed-vectors-qwen3-4b/components.npz",
        ):
            with zipfile.ZipFile(path) as archive:
                self.assertIsNone(archive.testzip())
        pilot = PAIR_RUN / "response-pilot"
        plan = json.loads((pilot / "manifest.json").read_bytes())
        runner = "run_resistance_response_pilot.py"
        self.assertEqual(plan["code_sha256"], sha(ROOT / MIGRATION["moved"].get(runner, runner)))
        keys = {f"{task['id']}-{i:02d}" for task in plan["tasks"] for i in range(plan["attempts_per_task"])}
        for path in (pilot / "rollouts").glob("*.json"):
            record = json.loads(path.read_bytes())
            self.assertIn(path.stem, keys)
            self.assertEqual(record["rollout_id"], path.stem)
            self.assertEqual(record["fingerprint"], digest([digest(plan), path.stem, record["seed"]]))


if __name__ == "__main__":
    unittest.main()
