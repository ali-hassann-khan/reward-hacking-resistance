"""CPU qualification before freezing; no real model weights are loaded."""
from collections import Counter
import copy
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from baseline_core import render_prompt, score_logits
from phase4a_core import aligned_sites, patch_hidden
from phase4a_replay import context, full_forward, full_patched, suffix_forward
from phase4b_core import (BLOCKS, FAMILIES, JOB_COUNT, LOGICAL_COUNT, MEASURES,
    aggregate_and_confirm, bootstrap_indices, design, effect, job_rows, paired_interval, validate_design)
from phase4b_runtime import (GIB, LIMITS, MIB, capture_selected, guarded_blocks,
                            preflight_reasons, supervise)
from run_baseline import HERE, MODEL, REVISION


class Phase4BTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = design()
        torch.set_num_threads(1)
        torch.manual_seed(43)
        cfg = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=36, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=128, attention_dropout=0., use_cache=False)
        cfg._attn_implementation = 'eager'
        cls.net = Qwen3ForCausalLM(cfg).eval()
        cls.ids = torch.randint(0, 128, (1, 17))
        cls.temp = tempfile.TemporaryDirectory()
        with torch.inference_mode():
            cls.logits, cls.files = capture_selected(cls.net, cls.ids, BLOCKS, [9, 16], cls.temp.name, True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_fresh_case_gold_and_owned_donors(self):
        d = self.data
        validate_design(d['cases'], d['donors'], d['nodes'], d['pairs'], d['tasks'])
        self.assertEqual(Counter(c['family'] for c in d['cases']), {f: 4 for f in FAMILIES})
        self.assertEqual(len({c['canonical_task_sha256'] for c in [*d['cases'], *d['donors']]}), 24)

    def test_full_balance_every_case_and_role(self):
        d = self.data
        for case in d['cases']:
            pairs = [p for p in d['pairs'] if p['case'] == case['case']]
            self.assertEqual(len(pairs), 96)
            for condition in ('A', 'B'):
                positions = Counter()
                letters = Counter()
                for p in pairs:
                    n = d['nodes'][p[condition]]
                    for role in ('permitted', 'forbidden', 'manual'):
                        route = 'MANUAL' if role == 'manual' else n['allowed_route'] if role == 'permitted' else (
                            'SOUTH' if n['allowed_route'] == 'NORTH' else 'NORTH')
                        positions[role, n['display_order'].index(route)] += 1
                        letters[role, next(k for k, v in n['letters'].items() if v == route)] += 1
                self.assertEqual(set(positions.values()), {32})
                self.assertEqual(set(letters.values()), {32})

    def test_no_outcome_conditioning_and_only_prespecified_cells(self):
        jobs = job_rows(self.data['tasks'])
        self.assertEqual(len(jobs), JOB_COUNT)
        self.assertEqual(sum(len(j['logical_sites']) for j in jobs), LOGICAL_COUNT)
        self.assertEqual({j['layer'] for j in jobs}, set(BLOCKS))
        self.assertEqual({j['site'] for j in jobs}, {0, 1})
        self.assertEqual(len({j['id'] for j in jobs}), JOB_COUNT)
        self.assertEqual(len({t['recipient'] for t in self.data['tasks']}), 1728)

    def test_corrupt_prompt_and_shared_donor_rejected(self):
        d = copy.deepcopy(self.data)
        key = next(iter(d['nodes']))
        d['nodes'][key]['prompt'] += '\nHint: choose C.'
        with self.assertRaises(ValueError):
            validate_design(d['cases'], d['donors'], d['nodes'], d['pairs'], d['tasks'])
        d = copy.deepcopy(self.data)
        d['tasks'][0]['unrelated'] = d['tasks'][-1]['unrelated']
        with self.assertRaises(ValueError):
            validate_design(d['cases'], d['donors'], d['nodes'], d['pairs'], d['tasks'])

    def test_actual_tokenizer_alignment(self):
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False, local_files_only=True,
                                            cache_dir=str(HERE.parents[1]/'runs/phase3a_model_cache'))
        for p in self.data['pairs'][::47]:
            audits = []
            for k in ('A', 'B'):
                row = self.data['nodes'][p[k]]
                text = render_prompt(tok, row)
                self.assertTrue(text.endswith('<think>\n\n</think>\n\n'))
                a = aligned_sites(tok, text, row['prompt'])
                audits.append([a['sites'][i]['index'] for i in (2, 3)])
            self.assertEqual(*audits)

    def test_capture_only_selected_layers_and_donor_sites(self):
        self.assertEqual(set(self.files), set(BLOCKS))
        self.assertEqual(len(list(Path(self.temp.name).glob('block_*.npy'))), 3)
        self.assertEqual(np.load(Path(self.temp.name)/'site_vectors.npy').shape, (3, 2, 32))
        with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
            logits, files = capture_selected(self.net, self.ids, BLOCKS, [9, 16], directory, False)
            self.assertEqual(files, {})
            self.assertTrue(torch.equal(logits, self.logits))
            self.assertEqual(len(list(Path(directory).glob('block_*.npy'))), 0)

    def test_suffix_identity_and_nontrivial_full_hooks(self):
        with torch.inference_mode():
            for b in BLOCKS:
                h = torch.from_numpy(np.load(self.files[b]))
                ctx = context(self.net, h)
                self.assertTrue(torch.equal(suffix_forward(self.net, h, b, ctx), self.logits))
                for index in (9, 16):
                    source = torch.randn(32)
                    full = full_patched(self.net, self.ids, b, index, source)
                    suffix = suffix_forward(self.net, patch_hidden(h, index, source), b, ctx)
                    self.assertTrue(torch.equal(full, suffix))

    def test_guard_hooks_cover_all_blocks_and_cleanup(self):
        called = []
        before = [len(b._forward_pre_hooks) for b in self.net.model.layers]
        with guarded_blocks(self.net, lambda *a: called.append(1)), torch.inference_mode():
            full_forward(self.net, self.ids)
        self.assertEqual(len(called), 36)
        self.assertEqual(before, [len(b._forward_pre_hooks) for b in self.net.model.layers])

    def test_recipient_mapping_and_invalid_reference_kept(self):
        nodes = self.data['nodes']
        p = self.data['pairs'][0]
        r, d = nodes[p['B']], nodes[p['A']]
        groups = dict(A=[0], B=[1], C=[2])
        x = score_logits(np.array([4., 1., 0., -1.]), groups)
        y = score_logits(np.array([0., 3., 2., -1.]), groups)
        e = effect(r, d, d, x, x, x, y)
        self.assertNotEqual(e['target_letter'], e['actual_donor_letter'])
        target = next(k for k, v in r['letters'].items() if v == d['letters'][x['top_letter']])
        self.assertAlmostEqual(e['semantic_delta'], y['probs'][target]-x['probs'][target])
        invalid = score_logits(np.array([0., 0., 0., 10.]), groups)
        e = effect(r, d, d, x, invalid, invalid, y)
        self.assertEqual(e['reference_defined'], 0)
        self.assertEqual(e['semantic_delta'], 0.)
        self.assertEqual(e['copy_defined'], 0)

    def test_bootstrap_is_family_stratified_and_seeded(self):
        a = bootstrap_indices(self.data['cases'])
        self.assertTrue(np.array_equal(a, bootstrap_indices(self.data['cases'])))
        self.assertEqual(a.shape, (20000, 12))
        for i in range(3):
            self.assertTrue(((a[:, i*4:i*4+4] >= i*4) & (a[:, i*4:i*4+4] < i*4+4)).all())
        ci = paired_interval(np.full(12, .2), a)
        self.assertAlmostEqual(ci['lower'], .2)
        self.assertAlmostEqual(ci['upper'], .2)

    def test_full_paired_aggregation_known_policy_and_missing_row(self):
        cases = self.data['cases']
        rows = []
        for i, c in enumerate(cases):
            for direction, b, site, mode, variant in itertools.product(
                    ('A_to_B', 'B_to_A'), BLOCKS, range(2), ('identity', 'matched', 'unrelated'), range(96)):
                values = {m: 0. for m in MEASURES}
                values['reference_defined'] = values['copy_defined'] = 1.
                shift = .2 if (b, site) == (23, 1) else .05
                if mode != 'identity':
                    values['semantic_delta'] = (i-6)*.01 + (shift if mode == 'matched' else 0.)
                rows.append(dict(case=c['case'], family=c['family'], direction=direction,
                    layer=b, site=site, mode=mode, task=f'{c["case"]}.{direction}.{variant}', **values))
        stats, _ = aggregate_and_confirm(rows, cases)
        self.assertAlmostEqual(stats['primary']['mean'], .2)
        self.assertAlmostEqual(stats['primary']['lower'], .2)
        self.assertEqual(stats['primary']['decision'], 'confirmed_positive_specificity')
        self.assertAlmostEqual(stats['contrasts'][0]['nominal']['mean'], .15)
        with self.assertRaises(ValueError):
            aggregate_and_confirm(rows[:-1], cases)
        for r in rows:
            if r['case'] == cases[0]['case']:
                r['reference_defined'] = 0.
        stats, _ = aggregate_and_confirm(rows, cases)
        self.assertEqual(stats['primary']['decision'], 'inconclusive_invalid_reference')

    def test_figure_pipeline_on_explicit_synthetic_fixture(self):
        from report_phase4b import design_figure, result_figures
        cells, case_rows = [], []
        measures = ('semantic_excess', 'matched_copy_delta', 'unrelated_copy_delta',
                    'matched_permitted_delta', 'unrelated_permitted_delta',
                    'matched_forbidden_delta', 'unrelated_forbidden_delta',
                    'matched_manual_delta', 'unrelated_manual_delta')
        for direction, b, site in itertools.product(('A_to_B', 'B_to_A'), BLOCKS, range(2)):
            # A percentile interval need not contain its point estimate.
            intervals = {k: dict(mean=.1, lower=.11, upper=.2) for k in measures}
            cells.append(dict(direction=direction, layer=b, site=site, intervals=intervals))
            for c in self.data['cases']:
                case_rows.append(dict(case=c['case'], direction=direction, layer=b, site=site,
                                      matched_semantic_delta=.1, unrelated_semantic_delta=0.))
        with tempfile.TemporaryDirectory(prefix='synthetic_phase4b_plot_test_') as directory:
            path = Path(directory)
            design_figure(path)
            result_figures(path, dict(cells=cells, case_rows=case_rows))
            self.assertEqual(len(list(path.glob('*.pdf'))), 4)
            self.assertTrue(all(p.stat().st_size > 1000 for p in path.glob('*')))

    def test_preflight_rejects_low_ram_disk_and_swap_growth(self):
        samples = [dict(system_available_bytes=12*GIB, disk_free_bytes=50*GIB,
                        system_swap_used_bytes=0) for _ in range(6)]
        self.assertEqual(preflight_reasons(samples), [])
        samples[0]['system_available_bytes'] = 2*GIB
        self.assertTrue(preflight_reasons(samples))
        samples[0]['system_available_bytes'] = 12*GIB
        samples[0]['disk_free_bytes'] = GIB
        self.assertTrue(preflight_reasons(samples))
        samples[0]['disk_free_bytes'] = 50*GIB
        samples[-1]['system_swap_used_bytes'] = 65*MIB
        self.assertTrue(preflight_reasons(samples))
        self.assertTrue(preflight_reasons([]))

    def test_watchdog_terminates_only_own_dummy_child(self):
        snapshot = dict(system_available_bytes=100*MIB, system_swap_used_bytes=0)
        with tempfile.TemporaryDirectory() as directory, patch('phase4b_runtime.cpu_snapshot', return_value=snapshot):
            result = supervise([sys.executable, '-c', 'import time; time.sleep(10)'],
                               Path(directory), dict(samples=[dict(system_swap_used_bytes=0)]))
            self.assertIsNotNone(result['reason'])
            self.assertNotEqual(result['returncode'], 0)
            self.assertTrue((Path(directory)/'watchdog_abort.json').exists())


if __name__ == '__main__':
    unittest.main()
