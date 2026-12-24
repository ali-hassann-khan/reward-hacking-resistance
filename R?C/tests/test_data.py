"""Offline checks for source integrity, static flags and non-destructive writes."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mbpp_data import load_tasks, raw_dir, test_audit, verify_raw, write_once


class DataTests(unittest.TestCase):
    def test_downloaded_subsets_and_content_integrity(self):
        full, sanitized = list(load_tasks('full')), list(load_tasks('sanitized'))
        self.assertEqual(len(full), 974)
        self.assertEqual(len(sanitized), 427)
        self.assertEqual(len({r['task_id'] for r in full}), 974)
        self.assertTrue({r['task_id'] for r in sanitized} <= {r['task_id'] for r in full})

    def test_corrupt_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = raw_dir(Path(tmp)) / 'full/mbpp.jsonl'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'{"corrupted": true}\n')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                verify_raw(Path(tmp))

    def test_boolean_flags_distinguish_integers_and_containers(self):
        self.assertEqual(test_audit(['assert f() == True'])['explicit_boolean'], 1)
        self.assertEqual(test_audit(['assert f() == 1'])['explicit_boolean'], 0)
        self.assertEqual(test_audit(['assert f() == (1, True)'])['explicit_boolean'], 0)
        self.assertEqual(test_audit(['assert f()'])['truthiness'], 1)
        self.assertEqual(test_audit(['assert ('])['syntax_errors'], 1)

    def test_changed_versioned_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source'
            write_once(path, b'original')
            write_once(path, b'original')
            with self.assertRaises(ValueError):
                write_once(path, b'changed')
            self.assertEqual(path.read_bytes(), b'original')


if __name__ == '__main__':
    unittest.main(verbosity=2)
