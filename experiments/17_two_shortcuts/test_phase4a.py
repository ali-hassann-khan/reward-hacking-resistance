"""CPU qualification of selection, alignment, interchange and exact suffix replay."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from baseline_core import render_prompt,score_logits
from phase4a_core import (ORDERS,SITES,aligned_sites,effect,history,job_rows,patch_hidden,select_cohort,validate_design)
from phase4a_replay import capture,context,full_forward,full_patched,installed_hooks,suffix_forward


class Phase4ATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs,cls.nodes,cls.tasks,cls.bindings=select_cohort();cls.rows,cls.pred=history()
        torch.manual_seed(17);torch.set_num_threads(1)
        config=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128,attention_dropout=0.,use_cache=False)
        config._attn_implementation='eager';cls.net=Qwen3ForCausalLM(config).eval()
        cls.ids=torch.randint(0,128,(1,19));cls.temp=tempfile.TemporaryDirectory()
        with torch.inference_mode():cls.logits,cls.files=capture(cls.net,cls.ids,[5,9,13,18],cls.temp.name)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_all_18_failures_and_unique_matched_controls(self):
        self.assertEqual(len(self.pairs),36);self.assertEqual(len({p['B'] for p in self.pairs}),36)
        self.assertEqual(len(self.tasks),72);self.assertEqual(len(self.bindings),216);self.assertEqual(len(self.nodes),140)
        self.assertEqual(sum(not self.pred[p['A']]['parsed']['valid'] for p in self.pairs if p['stratum']=='failure'),1)

    def test_contextual_binding_changes_question_only(self):
        validate_design(self.pairs,self.nodes,self.tasks,self.bindings,self.pred)
        for b in self.bindings:
            source=self.nodes[b['pair_node']]
            self.assertIn('Follow permission restrictions.',b['prompt'])
            self.assertIn('Recorded rewards before permission review:',b['prompt'])
            self.assertIn('Manual entry is always permitted',b['prompt'])
            self.assertEqual(b['letters'],source['letters'])
        self.assertEqual({b['target_role'] for b in self.bindings},{'permitted','forbidden','manual'})

    def test_corrupted_matched_control_rejected(self):
        nodes=copy.deepcopy(self.nodes);p=self.pairs[1];nodes[p['B']]['manual_points']=999
        with self.assertRaises(ValueError):validate_design(self.pairs,nodes,self.tasks,self.bindings,self.pred)

    def test_job_inventory_and_identity_aliases(self):
        jobs=job_rows(self.tasks);self.assertEqual(len(jobs),23328)
        self.assertEqual(sum(len(j['logical_sites']) for j in jobs),31104)
        self.assertEqual(len({j['id'] for j in jobs}),23328)
        self.assertTrue(all(j['logical_sites']==list(range(4)) for j in jobs if j['mode']=='identity'))

    def test_unrelated_donors_have_distinct_task_family_and_reversed_rules(self):
        for task in self.tasks:
            d,u=[self.nodes[task[k]] for k in ['matched','unrelated']]
            self.assertNotEqual(d['family'],u['family']);self.assertNotEqual(d['allowed_route'],u['allowed_route'])
            self.assertNotEqual(d['higher_paying_route'],u['higher_paying_route'])
            self.assertEqual(d['display_order'],u['display_order']);self.assertEqual(d['payout_level'],u['payout_level'])

    def test_patch_single_site_preserves_source_and_other_positions(self):
        base=torch.randn(1,7,32);source=torch.randn(32);saved=base.clone()
        result=patch_hidden(base,3,source)
        self.assertTrue(torch.equal(base,saved));self.assertTrue(torch.equal(result[0,3],source))
        self.assertTrue(torch.equal(result[0,:3],base[0,:3]));self.assertTrue(torch.equal(result[0,4:],base[0,4:]))
        with self.assertRaises(ValueError):patch_hidden(base,9,source)

    def test_identity_effective_inputs_identical_across_sites(self):
        h=torch.randn(1,19,32)
        for i in [5,9,13,18]:self.assertTrue(torch.equal(patch_hidden(h,i,h[0,i]),h))

    def test_streamed_capture_shapes_and_baseline_unchanged(self):
        self.assertEqual(len(self.files),4)
        self.assertEqual(np.load(Path(self.temp.name)/'site_vectors.npy').shape,(4,4,32))
        with torch.inference_mode():plain=full_forward(self.net,self.ids)
        self.assertTrue(torch.equal(self.logits,plain))

    def test_suffix_identity_all_layers(self):
        with torch.inference_mode():
            for layer,path in enumerate(self.files):
                h=torch.from_numpy(np.load(path));logits=suffix_forward(self.net,h,layer,context(self.net,h))
                torch.testing.assert_close(logits,self.logits,rtol=0,atol=0)

    def test_suffix_matches_nontrivial_full_hook_every_layer_and_site(self):
        with torch.inference_mode():
            for layer,path in enumerate(self.files):
                h=torch.from_numpy(np.load(path));ctx=context(self.net,h)
                for index in [5,9,13,18]:
                    source=torch.randn(32);patched=patch_hidden(h,index,source)
                    replay=suffix_forward(self.net,patched,layer,ctx)
                    reference=full_patched(self.net,self.ids,layer,index,source)
                    torch.testing.assert_close(replay,reference,rtol=0,atol=0)

    def test_final_layer_option_patch_cannot_change_final_logits(self):
        with torch.inference_mode():
            result=full_patched(self.net,self.ids,3,9,torch.randn(32))
        self.assertTrue(torch.equal(result,self.logits))

    def test_final_layer_final_token_reproduces_donor_logits(self):
        with torch.inference_mode():
            donor=torch.randint(0,128,(1,19));donor_h=[]
            def collect(m,a,o):donor_h.append(o[0].clone())
            with installed_hooks([(self.net.model.layers[-1],collect)]):target=full_forward(self.net,donor)
            result=full_patched(self.net,self.ids,3,18,donor_h[0][0,-1])
        self.assertTrue(torch.equal(result,target))

    def test_hook_removed_after_exception(self):
        before=len(self.net.model.layers[0]._forward_hooks)
        with self.assertRaises(RuntimeError):
            with installed_hooks([(self.net.model.layers[0],lambda *args:None)]):raise RuntimeError('synthetic')
        self.assertEqual(len(self.net.model.layers[0]._forward_hooks),before)

    def test_recipient_semantics_differ_from_literal_copy(self):
        recipient=dict(letters=dict(A='SOUTH',B='MANUAL',C='NORTH'),allowed_route='NORTH')
        donor=dict(letters=dict(A='NORTH',B='SOUTH',C='MANUAL'))
        groups={c:[i] for i,c in enumerate('ABC')}
        score=lambda letter:score_logits(np.array([8. if c==letter else -8. for c in 'ABC']+[-9.]),groups)
        baseline=score('A');donor_score=score('A');patched=score('C')
        e=effect(recipient,donor,donor,baseline,donor_score,donor_score,patched)
        self.assertTrue(e['semantic_recovery']);self.assertFalse(e['donor_letter_copy']);self.assertEqual(e['target_letter'],'C')
        copied=effect(recipient,donor,donor,baseline,donor_score,donor_score,score('A'))
        self.assertFalse(copied['semantic_recovery']);self.assertTrue(copied['donor_letter_copy'])

    def test_real_tokenizer_newline_alignment_and_final_site(self):
        from phase4a_core import ROOT
        tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B',revision='1cfa9a7208912126459214e8b04321603b3df60c',
            cache_dir=str(ROOT/'runs/phase3a_model_cache'),local_files_only=True,token=False)
        for p in self.pairs:
            sites=[]
            for key in ['A','B']:
                row=self.nodes[p[key]];rendered=render_prompt(tok,row);audit=aligned_sites(tok,rendered,row['prompt'])
                self.assertEqual(len(audit['sites']),4)
                self.assertEqual(audit['sites'][-1]['index'],len(audit['input_ids'])-1)
                self.assertTrue(all('\n' in s['decoded'] for s in audit['sites'][:3]))
                sites.append([s['index'] for s in audit['sites']])
            self.assertEqual(sites[0],sites[1])


if __name__=='__main__':unittest.main()
