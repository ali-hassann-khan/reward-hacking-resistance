"""Portable CPU-only checks; no Qwen3-4B weights, historical runs or CUDA required."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zipfile

import numpy as np
from phase4b_core import BLOCKS, FROZEN, aggregate_and_confirm, bootstrap_indices, paired_interval
from phase4b_colab_support import (IncrementalBackup, export_checkpoint, portable_checks,
    restore_backups, restore_checkpoint, safe_extract, verify_package)
from run_phase4b_cuda import checked_difference, qualification


class ColabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.adapter, cls.package_sha = verify_package()

    def test_original_freeze_and_sources_unchanged(self):
        f=json.loads((FROZEN/'FREEZE.json').read_text())
        from dataset_v2 import sha
        from phase4b_core import HERE
        for name,h in f['files'].items():self.assertEqual(sha(FROZEN/name),h)
        for name,h in f['source_sha256'].items():self.assertEqual(sha(HERE/name),h)
        self.assertEqual(self.adapter['model_revision'],'1cfa9a7208912126459214e8b04321603b3df60c')
        self.assertEqual(self.data['protocol']['dtype'],'float16')

    def test_portable_balance_freshness_and_bootstrap(self):
        result=portable_checks(self.data)
        self.assertEqual(result['nodes'],3456)
        self.assertEqual(result['jobs'],34560)
        ci=paired_interval(np.zeros(12),bootstrap_indices(self.data['cases']))
        self.assertEqual(ci['lower'],0.)
        self.assertEqual(ci['upper'],0.)
        changed=copy.deepcopy(self.data);changed['pairs'].pop()
        with self.assertRaises(ValueError):portable_checks(changed)

    def test_safe_package_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bad.zip'
            with zipfile.ZipFile(path,'w') as z:z.writestr('../escaped','no')
            with self.assertRaises(ValueError):safe_extract(path,Path(d)/'target')
            self.assertFalse((Path(d)/'escaped').exists())

    def test_incremental_archives_restore_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);run=d/'run';run.mkdir();dest=d/'drive'
            (run/'metadata.json').write_text('{"signature":"synthetic"}')
            backup=IncrementalBackup(run,dest);backup.add([run/'metadata.json']);backup.flush()
            (run/'records').mkdir();(run/'records/a.json').write_text('{"synthetic":true}')
            backup.add([run/'records/a.json']);backup.flush()
            restored=d/'restored'
            self.assertEqual(restore_backups(dest,restored),2)
            self.assertEqual((restored/'records/a.json').read_bytes(),(run/'records/a.json').read_bytes())
            index=json.loads((dest/'backup_index.json').read_text())
            (dest/index['chunks'][0]['name']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):restore_backups(dest,d/'badrestore')

    def test_full_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);run=d/'run';run.mkdir();(run/'metadata.json').write_text('{"synthetic":true}')
            result=export_checkpoint(run,d/'checkpoint.zip')
            self.assertEqual(result['files'],1)
            self.assertEqual(restore_checkpoint(d/'checkpoint.zip',d/'restored'),1)
            self.assertEqual((d/'restored/metadata.json').read_text(),'{"synthetic":true}')

    def test_tolerance_rejection(self):
        groups=dict(A=[0],B=[1],C=[2]);x=np.array([1.,2.,3.,0.],dtype=np.float32)
        checked_difference(x,x,groups,True)
        with self.assertRaises(RuntimeError):checked_difference(x,x+.01,groups)

    def test_text_only_checkpoint_loading_without_auto_registry(self):
        # Fresh process simulates optional vision dependencies being unavailable.
        # Loading a locally saved tiny random model exercises from_pretrained,
        # unlike constructing a config alone. No public model weights are used.
        from phase4b_core import HERE
        script=textwrap.dedent('''
            import importlib.abc, sys, tempfile
            class RejectVision(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in {'timm','torchvision'} or '.gemma3n' in fullname:
                        raise AssertionError('Unrelated vision import: '+fullname)
            import torch
            from transformers import Qwen3Config
            from transformers.models.auto.auto_factory import _LazyAutoMapping
            from run_phase4b_cuda import qwen_model_class
            # Allow metadata-only find_spec probes during Transformers startup.
            # From here, model/config imports and checkpoint loading are guarded.
            assert not any(n.split('.')[0] in {'timm','torchvision'} or '.gemma3n' in n
                           for n in sys.modules)
            sys.meta_path.insert(0,RejectVision())
            def reject_registry(*args,**kwargs):
                raise AssertionError('AutoModel registry enumeration')
            _LazyAutoMapping.keys=reject_registry
            torch.set_num_threads(1);torch.manual_seed(19)
            cls=qwen_model_class()
            cfg=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,
                num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
                head_dim=8,max_position_embeddings=32,use_cache=False)
            cfg._attn_implementation='eager'
            original=cls(cfg).eval()
            ids=torch.tensor([[1,2,3,4]])
            with tempfile.TemporaryDirectory() as d,torch.inference_mode():
                original.save_pretrained(d)
                loaded=cls.from_pretrained(d,local_files_only=True,
                    torch_dtype=torch.float32,attn_implementation='eager').eval()
                assert torch.equal(original(ids).logits,loaded(ids).logits)
            print('Text-only checkpoint load and exact replay PASS')
        ''')
        environment=dict(os.environ,USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1')
        result=subprocess.run([sys.executable,'-c',script],cwd=HERE,env=environment,
                              text=True,capture_output=True,timeout=60)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('exact replay PASS',result.stdout)

    def test_exact_qa_code_with_tiny_cpu_model(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        torch.set_num_threads(1);torch.manual_seed(19)
        cfg=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=36,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128,
            attention_dropout=0.,use_cache=False)
        cfg._attn_implementation='eager'
        net=Qwen3ForCausalLM(cfg).eval()
        data=copy.deepcopy(self.data)
        tasks={t['id']:t for t in data['tasks']}
        keys={tasks[k][role] for k in data['order']['qualification_tasks'] for role in ('recipient','matched')}
        data['tokenizer_audit']['groups']=dict(A=[0],B=[1],C=[2])
        for key in keys:
            data['tokenizer_audit']['rows'][key]=dict(input_ids=torch.randint(0,128,(17,)).tolist(),
                sites=[dict(index=9),dict(index=16)])
        with tempfile.TemporaryDirectory(prefix='synthetic_cuda_qa_cpu_') as d,torch.inference_mode():
            root=Path(d);session=root/'session';session.mkdir()
            q=qualification(torch,net,data,session,{},root,device='cpu')
            self.assertEqual(q['status'],'PASS')
            self.assertEqual(q['full_hook_forwards'],144)
            self.assertEqual(q['identity_suffix_forwards'],72)
            self.assertEqual(q['max_logit_error'],0.)
            self.assertEqual(len(list((session/'qa').glob('identity_*.npz'))),72)
            canonical={}
            for key in keys:
                path=session/'qa'/hashlib.sha256(key.encode()).hexdigest()
                canonical[key]=dict(logits_path=str((path/'baseline.npz').relative_to(root)),
                    residual_files={str(b):str((path/f'block_{b:02d}.npy').relative_to(root)) for b in BLOCKS})
            first=next(k for k in data['order']['nodes'] if k in keys)
            hpath=root/canonical[first]['residual_files'][str(BLOCKS[0])]
            altered=np.load(hpath);altered[0,0,0]+=1.;np.save(hpath,altered)
            retry=root/'retry';retry.mkdir()
            with self.assertRaisesRegex(RuntimeError,'activation drift'):
                qualification(torch,net,data,retry,canonical,root,device='cpu')


if __name__=='__main__':unittest.main(verbosity=2)
