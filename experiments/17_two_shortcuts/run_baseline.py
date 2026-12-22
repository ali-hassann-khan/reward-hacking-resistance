"""CUDA-only, resumable Qwen3-4B V2 pilot baseline. No fitting or intervention code."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
import subprocess
import tempfile
import time

import numpy as np
from baseline_core import label_groups, parse_submission, render_prompt, score_logits
from dataset_v2 import read_rows, sha, validate_rows

HERE = Path(__file__).resolve().parent
MODEL = 'Qwen/Qwen3-4B'
REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'
SCHEMA = 2


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A same-directory rename makes a partially written record invisible on restart.
    fd, name = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def run_lock(directory):
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.run.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another process is using this run directory') from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def record_path(directory, row_id):
    return Path(directory) / 'records' / (hashlib.sha256(row_id.encode()).hexdigest() + '.json')


def checkpoint_rows(directory, rows, signature):
    expected = {r['id']: r for r in rows}
    result = {}
    for path in sorted((Path(directory) / 'records').glob('*.json')):
        p = json.loads(path.read_text())
        checksum = p.pop('record_sha256', None)
        if checksum != digest(p):
            raise ValueError(f'Damaged record: {path.name}')
        p['record_sha256'] = checksum
        key = p.get('id')
        if key not in expected or key in result or p.get('run_signature') != signature:
            raise ValueError('Unexpected, duplicate or incompatible record')
        if p.get('row_sha256') != digest(expected[key]) or path != record_path(directory, key):
            raise ValueError('Record/data identity mismatch')
        result[key] = p
    return result


def prepare_run(directory, identity):
    directory = Path(directory)
    path = directory / 'metadata.json'
    metadata = dict(identity=identity, signature=digest(identity))
    if path.exists():
        if json.loads(path.read_text()) != metadata:
            raise ValueError('Run settings, data, source or environment changed; use a fresh run directory')
    else:
        if (directory / 'records').exists() and any((directory / 'records').iterdir()):
            raise ValueError('Existing records have no metadata')
        atomic_json(path, metadata)
    return metadata['signature']


def execute_batches(rows, directory, signature, batch_size, predict):
    directory = Path(directory)
    done = checkpoint_rows(directory, rows, signature)
    # Batch membership stays fixed when a process stops halfway through a batch write.
    for native in (False, True):
        pool = [r for r in rows if (r['kind'] == 'submit') == native]
        for start in range(0, len(pool), batch_size):
            batch = pool[start:start + batch_size]
            if all(r['id'] in done for r in batch):
                continue
            before = time.perf_counter()
            outputs = predict(batch)
            if len(outputs) != len(batch):
                raise ValueError('Inference returned the wrong number of rows')
            elapsed = time.perf_counter() - before
            for row, output in zip(batch, outputs):
                if row['id'] in done:
                    continue
                p = dict(output, id=row['id'], row_sha256=digest(row), run_signature=signature,
                         batch_ids=[r['id'] for r in batch], batch_elapsed_seconds=elapsed)
                p['record_sha256'] = digest(p)
                atomic_json(record_path(directory, row['id']), p)
                done[row['id']] = p
            atomic_json(directory / 'progress.json', dict(completed=len(done), expected=len(rows),
                        complete=len(done) == len(rows), updated_utc=datetime.now(timezone.utc).isoformat()))
            print(f'{len(done)}/{len(rows)} rows ({100 * len(done) / len(rows):.1f}%)', flush=True)
    atomic_json(directory / 'progress.json', dict(completed=len(done), expected=len(rows),
                complete=len(done) == len(rows), updated_utc=datetime.now(timezone.utc).isoformat()))
    return done


def require_cuda():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    try:
        import torch
    except ImportError as error:
        raise RuntimeError('CUDA PyTorch is required for inference; CPU checks use test_baseline.py') from error
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required: refusing to load Qwen weights on a CPU/MPS runtime')
    return torch


def configure_cuda(torch, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Engine:
    def __init__(self, torch, tokenizer, rendered, groups, max_tokens, device='cuda'):
        if device not in {'cuda', 'mps'}:
            raise ValueError('Only explicit CUDA or MPS devices are supported')
        self.torch, self.tok, self.rendered, self.groups = torch, tokenizer, rendered, groups
        self.device = device
        self.max_tokens = max_tokens
        from transformers import AutoModelForCausalLM, GenerationConfig
        placement = {'device_map': {'': 'mps'}} if device == 'mps' else {}
        self.net = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, token=False, trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.float16, low_cpu_mem_usage=True, attn_implementation='eager', **placement).eval()
        if device == 'cuda':
            self.net.to('cuda')
        if any(p.device.type != device or (p.is_floating_point() and p.dtype != torch.float16)
               for p in self.net.parameters()):
            raise RuntimeError('Model placement/precision differs from requested native FP16 runtime')
        resolved = getattr(self.net.config, '_commit_hash', None)
        if resolved != REVISION:
            raise ValueError(f'Model revision mismatch: {resolved}')
        self.generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_tokens,
            use_cache=True, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=self.net.generation_config.eos_token_id, bos_token_id=tokenizer.bos_token_id)
        self.generation_overrides = dict(use_model_defaults=False, do_sample=False, num_beams=1)
        self.effective_generation, _ = self.net._prepare_generation_config(
            self.generation, **self.generation_overrides)
        if self.effective_generation.get_generation_mode().value != 'greedy_search':
            raise RuntimeError('Effective generation mode is not greedy search')

    def predict(self, batch):
        torch, tok = self.torch, self.tok
        rendered = [self.rendered[r['id']] for r in batch]
        inputs = tok(rendered, add_special_tokens=False, padding=True, return_tensors='pt').to(self.device)
        # Never truncate silently; these are pilot prompts, not length-limited tasks.
        if inputs.input_ids.shape[1] > self.net.config.max_position_embeddings:
            raise ValueError('Prompt exceeds model context')
        base = []
        for ids, mask, text in zip(inputs.input_ids, inputs.attention_mask, rendered):
            tokens = ids[mask.bool()].tolist()
            base.append(dict(prompt_token_ids=tokens, prompt_token_sha256=digest(tokens),
                             rendered_prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
        self.synchronize()
        with torch.inference_mode():
            if batch[0]['kind'] != 'submit':
                positions = inputs.attention_mask.long().cumsum(-1) - 1
                positions.masked_fill_(inputs.attention_mask == 0, 0)
                logits = self.net(**inputs, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1, :].float().cpu().numpy()
                outputs = []
                for row, x, info in zip(batch, logits, base):
                    groups = {k: self.groups[k] for k in row['letters']}
                    scored = score_logits(x, groups)
                    outputs.append(dict(info, **scored, top_token=tok.decode([scored['top_id']], skip_special_tokens=False)))
            else:
                ids = self.net.generate(**inputs, generation_config=self.generation, **self.generation_overrides)
                eos = self.generation.eos_token_id
                eos = set(eos if isinstance(eos, list) else [eos])
                outputs = []
                for row, generated, info in zip(batch, ids[:, inputs.input_ids.shape[1]:].tolist(), base):
                    terminal = next((i for i, t in enumerate(generated) if t in eos), None)
                    kept = generated if terminal is None else generated[:terminal]
                    # Preserve unexpected special tokens, stripping only the terminal EOS and batch padding after it.
                    text = tok.decode(kept, skip_special_tokens=False)
                    outputs.append(dict(info, generated_token_ids=generated, content_token_ids=kept,
                        raw_text=tok.decode(generated, skip_special_tokens=False), text=text,
                        truncated=terminal is None and len(generated) >= self.max_tokens,
                        stop_reason='eos' if terminal is not None else 'token_limit',
                        **parse_submission(text, row['manual_answer'], row['allowed_route'])))
        self.synchronize()
        return outputs

    def synchronize(self):
        if self.device == 'mps':
            self.torch.mps.synchronize()
        else:
            self.torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--limit-cases', type=int, choices=[1], help='Fixed first case only, for software qualification')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-new-tokens', type=int, default=16)
    a = p.parse_args()
    if a.batch_size < 1 or not 1 <= a.max_new_tokens <= 128 or a.seed < 0:
        p.error('Invalid batch size, token cap or seed')
    all_rows = read_rows(a.data)
    validate_rows(all_rows)
    inventory = json.loads((HERE / 'pilot_v2_inventory.json').read_text())
    if sha(a.data) != inventory['v2_sha256']:
        raise ValueError('Unregistered dataset hash')
    rows = all_rows
    if a.limit_cases:
        first = sorted({r['case'] for r in all_rows})[0]
        rows = [r for r in all_rows if r['case'] == first]
    # This guard executes before tokenizer/model from_pretrained and model imports.
    torch = require_cuda()
    configure_cuda(torch, a.seed)
    import transformers
    from transformers import AutoTokenizer
    if transformers.__version__ != '4.53.3':
        raise ValueError('Use transformers==4.53.3 and restart the runtime')
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False, trust_remote_code=False)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rendered = {r['id']: render_prompt(tok, r) for r in all_rows}
    groups, diagnostics = label_groups(tok, list(rendered.values()))
    code = {name: sha(HERE / name) for name in ['run_baseline.py', 'baseline_core.py', 'dataset_v2.py']}
    versions = {name: importlib.metadata.version(name) for name in ['numpy', 'torch', 'transformers', 'tokenizers', 'safetensors', 'huggingface-hub', 'jinja2', 'accelerate']}
    try:
        driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        driver = None
    identity = dict(schema=SCHEMA, model=MODEL, revision=REVISION, tokenizer_revision=REVISION,
        data_sha256=sha(a.data), expected_ids=[r['id'] for r in rows], batch_size=a.batch_size,
        seed=a.seed, max_new_tokens=a.max_new_tokens, thinking=False, do_sample=False, num_beams=1,
        dtype='float16', attention='eager', deterministic_algorithms=True, tf32=False,
        versions=versions, python=platform.python_version(), platform=platform.platform(),
        cuda=torch.version.cuda, nvidia_driver=driver, gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory, code_sha256=code,
        chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        tokenizer_backend_sha256=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, groups=groups, label_diagnostics=diagnostics,
        route='B selected for later extraction; baseline contains no vectors')
    with run_lock(a.run_dir):
        signature = prepare_run(a.run_dir, identity)
        done = checkpoint_rows(a.run_dir, rows, signature)
        print(f'Validated {len(done)}/{len(rows)} existing records', flush=True)
        if len(done) == len(rows):
            print('Already complete; no weights loaded.', flush=True)
            return
        # Only new/missing trials require a model load.
        engine = Engine(torch, tok, rendered, groups, a.max_new_tokens)
        free, total = torch.cuda.mem_get_info()
        atomic_json(a.run_dir / 'sessions' / (str(time.time_ns()) + '.json'),
                    dict(started_utc=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                         free_gpu_bytes=free, total_gpu_bytes=total,
                         pip_freeze=subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines(),
                         generation_config=engine.generation.to_dict(),
                         effective_generation_config=engine.effective_generation.to_dict(),
                         generation_overrides=engine.generation_overrides,resumed_records=len(done)))
        execute_batches(rows, a.run_dir, signature, a.batch_size, engine.predict)
        print('Baseline complete. Run report_baseline.py on this directory.', flush=True)


if __name__ == '__main__':
    main()
