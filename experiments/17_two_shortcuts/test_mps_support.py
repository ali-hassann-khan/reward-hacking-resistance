"""Synthetic CPU hook tests and explicit MPS guard tests. No checkpoint loaded."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from mps_runtime import configure_mps, require_mps
from prompt_capture import PromptCapture


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(8,16), nn.Linear(8,16), nn.Linear(16,8)
        self.act_fn = nn.SiLU()
    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, returns_tuple=False):
        super().__init__(); self.mlp = MLP(); self.returns_tuple = returns_tuple
    def forward(self, x):
        result = x + self.mlp(x)
        return (result,'preserved') if self.returns_tuple else result


class Toy(nn.Module):
    def __init__(self, tuples=False):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Block(tuples and i == 18) for i in range(25)])
        self.config = SimpleNamespace(hidden_size=8,intermediate_size=16)
    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)
            if isinstance(x,tuple):
                assert x[1]=='preserved'
                x=x[0]
        return x


class HookTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model=Toy().eval()
        self.x=torch.randn(1,5,8)

    def assert_clean(self, model):
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))

    def test_capture_site_shape_product_and_cleanup(self):
        baseline=self.model(self.x)
        with PromptCapture(self.model,5) as hooks:
            got=self.model(self.x)
            arrays,checks=hooks.export(expected_device='cpu')
        torch.testing.assert_close(got,baseline,rtol=0,atol=0)
        self.assertEqual(arrays['block18'].shape,(8,))
        self.assertEqual(arrays['mlp24_down_input'].shape,(16,))
        self.assertEqual(checks['post_gate_product_max_abs_error'],0.)
        self.assertTrue(all(v==[5] for v in checks['calls'].values()))
        self.assert_clean(self.model)

    def test_zero_exact_and_prefill_once_with_cached_steps(self):
        baseline=self.model(self.x)
        with PromptCapture(self.model,5,zero=True) as hooks:
            output=self.model(self.x)
            frozen=hooks.values['block18'].clone()
            self.model(self.x[:,:1])
            self.model(self.x[:,:1])
            arrays,checks=hooks.export(expected_device='cpu')
            torch.testing.assert_close(hooks.values['block18'],frozen,rtol=0,atol=0)
        torch.testing.assert_close(output,baseline,rtol=0,atol=0)
        self.assertEqual(checks['zero_applications'],1)
        self.assertTrue(all(v==[5,1,1] for v in checks['calls'].values()))
        self.assert_clean(self.model)

    def test_one_token_prompt_not_reedited_on_decode(self):
        with PromptCapture(self.model,1,zero=True) as hooks:
            self.model(self.x[:,:1]); self.model(self.x[:,:1])
            _,checks=hooks.export(expected_device='cpu')
        self.assertEqual(checks['zero_applications'],1)

    def test_tuple_preservation(self):
        model=Toy(tuples=True)
        with PromptCapture(model,5,zero=True) as hooks:
            model(self.x)
            hooks.export(expected_device='cpu')
        self.assert_clean(model)

    def test_exception_cleanup_and_bad_first_shape(self):
        with self.assertRaises(RuntimeError):
            with PromptCapture(self.model,4): self.model(self.x)
        self.assert_clean(self.model)
        with self.assertRaisesRegex(ValueError,'test exception'):
            with PromptCapture(self.model,5): raise ValueError('test exception')
        self.assert_clean(self.model)

    def test_wrong_capture_device_rejected(self):
        with PromptCapture(self.model,5) as hooks:
            self.model(self.x)
            with self.assertRaises(RuntimeError): hooks.export(expected_device='mps')


class GuardTests(unittest.TestCase):
    def test_greedy_configuration_cannot_inherit_sampling(self):
        from transformers import GenerationConfig,Qwen3Config,Qwen3ForCausalLM
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=32,hidden_size=8,intermediate_size=16,
            num_hidden_layers=1,num_attention_heads=1,num_key_value_heads=1,head_dim=8))
        model.generation_config=GenerationConfig(do_sample=True,temperature=.6,top_k=20,top_p=.95)
        requested=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=3)
        inherited,_=model._prepare_generation_config(requested)
        self.assertTrue(inherited.do_sample)
        effective,_=model._prepare_generation_config(requested,use_model_defaults=False,do_sample=False,num_beams=1)
        self.assertFalse(effective.do_sample)
        self.assertEqual(effective.get_generation_mode().value,'greedy_search')
    def test_fallback_and_fast_math_rejected(self):
        for key in ['PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH']:
            with patch.dict(os.environ,{key:'1'}),self.assertRaises(RuntimeError): require_mps()

    def test_unavailable_mps_has_no_substitute(self):
        with patch.dict(os.environ,{'PYTORCH_ENABLE_MPS_FALLBACK':'0','PYTORCH_MPS_FAST_MATH':'0'}):
            with patch.object(torch.backends.mps,'is_available',return_value=False):
                with self.assertRaisesRegex(RuntimeError,'refusing CPU/CUDA'): require_mps()

    @unittest.skipUnless(torch.backends.mps.is_available(),'Native MPS hardware required')
    def test_native_mps_fp16_synthetic_capture(self):
        with patch.dict(os.environ,{'PYTORCH_ENABLE_MPS_FALLBACK':'0','PYTORCH_MPS_FAST_MATH':'0'}):
            require_mps()
            model=Toy().eval().half().to('mps')
            x=torch.ones(1,4,8,device='mps',dtype=torch.float16)
            with torch.inference_mode():
                baseline=model(x).cpu().numpy()
                with PromptCapture(model,4,zero=True) as hooks:
                    edited=model(x).cpu().numpy()
                    _,checks=hooks.export()
            np.testing.assert_array_equal(baseline,edited)
            self.assertEqual(checks['zero_applications'],1)
            self.assertEqual(checks['dtype'],'float16')

    @unittest.skipUnless(torch.backends.mps.is_available(),'Native MPS hardware required')
    def test_native_qwen3_architecture_synthetic_forward_and_cache(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        configure_mps(torch,42)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=24,intermediate_size=48,
            num_hidden_layers=25,num_attention_heads=3,num_key_value_heads=1,head_dim=8,
            bos_token_id=1,eos_token_id=2,pad_token_id=0,attn_implementation='eager')).eval().half().to('mps')
        ids=torch.tensor([[1,5,9,12,17]],device='mps')
        mask=torch.ones_like(ids)
        positions=mask.cumsum(-1)-1
        with torch.inference_mode():
            clean=model(input_ids=ids,attention_mask=mask,position_ids=positions,logits_to_keep=1).logits.cpu()
            with PromptCapture(model,5,zero=True) as hooks:
                out=model(input_ids=ids,attention_mask=mask,position_ids=positions,logits_to_keep=1,output_hidden_states=True)
                arrays,checks=hooks.export()
                np.testing.assert_array_equal(arrays['block18'],out.hidden_states[19][0,-1].cpu().numpy())
            torch.testing.assert_close(clean,out.logits.cpu(),rtol=0,atol=0)
            with PromptCapture(model,5,zero=True) as hooks:
                generated=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=3,do_sample=False,use_model_defaults=False,
                    use_cache=True,pad_token_id=0,eos_token_id=2)
                _,checks=hooks.export()
            self.assertEqual(checks['zero_applications'],1)
            self.assertGreater(generated.shape[1],ids.shape[1])


if __name__=='__main__': unittest.main(verbosity=2)
