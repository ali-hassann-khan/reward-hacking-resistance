"""One fixed V2 case on native FP16 MPS, with capture and exact-zero controls only."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time
import traceback

import numpy as np
from baseline_core import label_groups, render_prompt, score_logits
from dataset_v2 import read_rows, sha, validate_rows
from mps_runtime import configure_mps, memory_snapshot, MemoryMonitor, require_mps
from prompt_capture import PromptCapture
from run_baseline import (atomic_json, checkpoint_rows, digest, Engine, HERE, MODEL,
                          prepare_run, record_path, REVISION, run_lock)

MODES = ('baseline', 'repeat', 'capture', 'zero')
REFERENCE_COMMITS = dict(refusal_direction='9d852fae1a9121c78b29142de733cb1340770cc3',
                         pyvene='9e333904dcf9e597ca76170010d17f4d4580de8d')
SHARDS = {
    'model-00001-of-00003.safetensors': (3957900840, '328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223'),
    'model-00002-of-00003.safetensors': (3987450520, '6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5'),
    'model-00003-of-00003.safetensors': (99630640, 'e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1'),
}


def verify_snapshot():
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, token=False, local_files_only=True))
    evidence = {}
    for name, (size, expected) in SHARDS.items():
        path = snapshot / name
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(f'Missing/incomplete pinned shard: {name}')
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise RuntimeError(f'Pinned LFS digest mismatch: {name}')
        evidence[name] = dict(bytes=size,sha256=actual)
    for name in ['config.json','generation_config.json','model.safetensors.index.json']:
        evidence[name] = dict(bytes=(snapshot/name).stat().st_size,sha256=sha(snapshot/name))
    return evidence


def difference(a, b):
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return dict(max_abs=float(np.max(np.abs(delta))), mean_abs=float(np.mean(np.abs(delta))),
                rms=float(np.sqrt(np.mean(delta * delta))), exact_equal=bool(np.array_equal(a, b)))


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.pending-', delete=False) as f:
        np.savez_compressed(f, **arrays)
        f.flush(); os.fsync(f.fileno())
        name = f.name
    os.replace(name, path)


def forward(engine, row, mode):
    torch, tok, net = engine.torch, engine.tok, engine.net
    inputs = tok(engine.rendered[row['id']], add_special_tokens=False, return_tensors='pt').to('mps')
    positions = inputs.attention_mask.long().cumsum(-1) - 1
    positions.masked_fill_(inputs.attention_mask == 0, 0)
    capture = PromptCapture(net, inputs.input_ids.shape[1], zero=mode == 'zero') if mode in {'capture','zero'} else None
    engine.synchronize()
    started = time.perf_counter()
    with torch.inference_mode(), capture if capture is not None else nullcontext():
        output = net(**inputs, position_ids=positions, use_cache=False, logits_to_keep=1,
                     output_hidden_states=capture is not None)
        if output.logits.device.type != 'mps':
            raise RuntimeError('Forward logits are not native MPS')
        logits = output.logits[0, -1, :].float().cpu().numpy().copy()
        arrays, checks = {}, {}
        if capture is not None:
            arrays, checks = capture.export()
            reference = output.hidden_states[19][0, -1, :].cpu().numpy().copy()
            checks['block18_hidden_states_reference'] = difference(arrays['block18'], reference)
            arrays['block18_hidden_states_reference'] = reference
    del output, inputs, positions, capture
    engine.synchronize()
    return logits, arrays, checks, time.perf_counter() - started


def generation(engine, row, mode):
    length = len(engine.tok.encode(engine.rendered[row['id']], add_special_tokens=False))
    capture = PromptCapture(engine.net, length, zero=mode == 'zero') if mode in {'capture','zero'} else None
    engine.synchronize()
    started = time.perf_counter()
    with capture if capture is not None else nullcontext():
        result = engine.predict([row])[0]
        arrays, checks = capture.export() if capture is not None else ({}, {})
    engine.synchronize()
    return result, arrays, checks, time.perf_counter() - started


def run_trial(engine, row, directory):
    logits, arrays, scores, times, capture_checks = {}, {}, {}, {}, {}
    for mode in MODES:
        logits[mode], captured, checks, seconds = forward(engine, row, mode)
        arrays.update({mode + '_' + k:v for k,v in captured.items()})
        times[mode + '_forward_seconds'] = seconds
        capture_checks[mode] = checks
        labels = row.get('letters', {k:k for k in 'ABC'})
        scores[mode] = score_logits(logits[mode], {k:engine.groups[k] for k in labels})
    drift = {}
    for mode in MODES[1:]:
        drift[mode] = dict(logits=difference(logits[mode], logits['baseline']),
            label_log_probability_max_abs=max(abs(scores[mode]['log_probs'][c] - scores['baseline']['log_probs'][c]) for c in scores['baseline']['log_probs']),
            label_probability_max_abs=max(abs(scores[mode]['probs'][c] - scores['baseline']['probs'][c]) for c in scores['baseline']['probs']),
            valid_mass_abs=abs(scores[mode]['valid_mass'] - scores['baseline']['valid_mass']),
            argmax_changed=scores[mode]['top_id'] != scores['baseline']['top_id'])
    native, gen_checks, generated = {}, {}, {}
    if row['kind'] == 'submit':
        for mode in MODES:
            generated[mode], captured, gen_checks[mode], seconds = generation(engine, row, mode)
            arrays.update({'generation_' + mode + '_' + k:v for k,v in captured.items()})
            times[mode + '_generation_seconds'] = seconds
        native = generated['baseline']
        for mode in MODES[1:]:
            drift[mode]['generation_content_tokens_equal'] = generated[mode]['content_token_ids'] == native['content_token_ids']
            drift[mode]['generation_tokens_equal'] = generated[mode]['generated_token_ids'] == native['generated_token_ids']
        gen_checks['first_token_matches_unprocessed_argmax'] = native['generated_token_ids'][0] == scores['baseline']['top_id']
    else:
        native = dict(scores['baseline'], top_token=engine.tok.decode([scores['baseline']['top_id']], skip_special_tokens=False))
    key = hashlib.sha256(row['id'].encode()).hexdigest()
    cap_path, logit_path = directory / 'captures' / (key + '.npz'), directory / 'logits' / (key + '.npz')
    save_arrays(cap_path, **arrays)
    save_arrays(logit_path, **logits)
    return dict(native, qualification=dict(drift=drift, timings=times, capture_checks=capture_checks,
        generation_checks=gen_checks, generated_modes=generated, score_modes=scores,
        captures_path=str(cap_path.relative_to(directory)), captures_sha256=sha(cap_path),
        logits_path=str(logit_path.relative_to(directory)), logits_sha256=sha(logit_path),
        memory_after=memory_snapshot(engine.torch)))


def summarize(records, memory, load_seconds, wall_seconds):
    metrics = {}
    for mode in MODES[1:]:
        items = [r['qualification']['drift'][mode] for r in records]
        metrics[mode] = dict(max_logit_abs_drift=max(x['logits']['max_abs'] for x in items),
            max_label_log_probability_abs_drift=max(x['label_log_probability_max_abs'] for x in items),
            max_label_probability_abs_drift=max(x['label_probability_max_abs'] for x in items),
            max_valid_mass_abs_drift=max(x['valid_mass_abs'] for x in items),
            changed_argmax=sum(x['argmax_changed'] for x in items),
            generation_comparisons=sum('generation_tokens_equal' in x for x in items),
            changed_generations=sum(not x['generation_tokens_equal'] for x in items if 'generation_tokens_equal' in x))
    checks = [r['qualification']['capture_checks'][m] for r in records for m in ['capture','zero']]
    times = [r['qualification']['timings'] for r in records]
    return dict(status='COMPLETE', rows=len(records), load_seconds=load_seconds,
        inference_qualification_wall_seconds=wall_seconds, drift=metrics,
        capture=dict(max_block18_reference_error=max(x['block18_hidden_states_reference']['max_abs'] for x in checks),
                     max_mlp24_product_error=max(x['post_gate_product_max_abs_error'] for x in checks),
                     shapes=dict(block18=checks[0]['block18_shape'], mlp24=checks[0]['mlp24_shape'])),
        aggregate_pass_seconds={k:sum(t[k] for t in times if k in t) for k in set.union(*(set(t) for t in times))},
        per_forward_seconds={mode: [t[mode + '_forward_seconds'] for t in times] for mode in MODES},
        memory=memory,
        qualification='One software case only; no generalization, vector effect or cross-backend equivalence inferred')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--data', type=Path, default=HERE / 'pilot_two_routes_v2.jsonl')
    a = p.parse_args()
    rows = read_rows(a.data)
    validate_rows(rows)
    inventory = json.loads((HERE / 'pilot_v2_inventory.json').read_text())
    if sha(a.data) != inventory['v2_sha256']:
        raise ValueError('V2 dataset digest mismatch')
    first = sorted({r['case'] for r in rows})[0]
    selected = [r for r in rows if r['case'] == first]
    if len(selected) != 44:
        raise ValueError('Expected exactly one complete 44-row case')
    torch = require_mps()
    if str(torch.__version__) != '2.7.1':
        raise RuntimeError('Use pinned torch==2.7.1; do not silently replace the runtime')
    configure_mps(torch)
    import transformers
    from transformers import AutoTokenizer
    if transformers.__version__ != '4.53.3':
        raise RuntimeError('Use pinned transformers==4.53.3')
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False, trust_remote_code=False)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rendered = {r['id']:render_prompt(tok,r) for r in rows}
    groups, diagnostics = label_groups(tok, list(rendered.values()))
    model_files = verify_snapshot()
    sources = ['run_mps_smoke.py','mps_runtime.py','prompt_capture.py','run_baseline.py','baseline_core.py','dataset_v2.py','phase3a_handoff.py']
    identity = dict(model=MODEL, revision=REVISION, device='mps', dtype='float16', attention='eager',
        seed=42, batch_size=1, max_new_tokens=16, thinking=False, do_sample=False, num_beams=1,
        deterministic_algorithms=True, case=first, expected_ids=[r['id'] for r in selected],
        data_sha256=sha(a.data), groups=groups, label_diagnostics=diagnostics,
        capture_sites=dict(block18='post_block_last_prompt', block24='mlp.down_proj input after gate product'),
        modes=MODES, model_files=model_files,
        source_sha256={s:sha(HERE / s) for s in sources}, references=REFERENCE_COMMITS,
        versions={n:importlib.metadata.version(n) for n in ['torch','transformers','accelerate','numpy','safetensors','psutil','tokenizers']},
        platform=platform.platform(), python=platform.python_version(),
        chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        tokenizer_backend_sha256=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
        mps_environment={k:os.environ.get(k) for k in ['PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH',
                            'PYTORCH_MPS_HIGH_WATERMARK_RATIO','PYTORCH_MPS_LOW_WATERMARK_RATIO','PYTORCH_MPS_PREFER_METAL']},
        memory_safeguard='No watermark overrides; abort between trials if system available RAM falls below 512 MiB',
        primary_scope='One-case engineering qualification only; Route B not fitted')
    with run_lock(a.run_dir):
        identity = json.loads(json.dumps(identity))
        signature = prepare_run(a.run_dir, identity)
        done = checkpoint_rows(a.run_dir, selected, signature)
        for r in done.values():
            q = r['qualification']
            for kind in ['captures','logits']:
                if sha(a.run_dir / q[kind + '_path']) != q[kind + '_sha256']:
                    raise ValueError('Saved activation/logit archive changed')
        if len(done) == 44:
            print('All 44 qualification records already verified; no model load needed.')
            return
        monitor = MemoryMonitor(torch)
        monitor.start()
        started = time.perf_counter()
        try:
            atomic_json(a.run_dir / 'status.json',dict(status='LOADING',started_utc=datetime.now(timezone.utc).isoformat(),memory=memory_snapshot(torch)))
            engine = Engine(torch,tok,rendered,groups,16,device='mps')
            engine.synchronize()
            load_seconds = time.perf_counter() - started
            if len(engine.net.model.layers) != 36 or engine.net.config.hidden_size != 2560 or engine.net.config.intermediate_size != 9728:
                raise RuntimeError('Unexpected checkpoint architecture')
            if getattr(engine.net,'is_loaded_in_4bit',False) or getattr(engine.net,'is_loaded_in_8bit',False) or getattr(engine.net,'hf_quantizer',None) is not None:
                raise RuntimeError('Quantized checkpoint loading is forbidden')
            atomic_json(a.run_dir / 'runtime.json',dict(load_seconds=load_seconds,
                parameter_devices=sorted({str(p.device) for p in engine.net.parameters()}),
                parameter_dtypes=sorted({str(p.dtype) for p in engine.net.parameters()}),
                parameter_count=sum(p.numel() for p in engine.net.parameters()),
                buffer_devices={n:str(b.device) for n,b in engine.net.named_buffers()},
                hf_device_map=getattr(engine.net,'hf_device_map',None),
                quantized=bool(getattr(engine.net,'is_loaded_in_4bit',False) or getattr(engine.net,'is_loaded_in_8bit',False)),
                generation_config=engine.generation.to_dict(),
                effective_generation_config=engine.effective_generation.to_dict(),
                generation_overrides=engine.generation_overrides,
                generation_mode=engine.effective_generation.get_generation_mode().value,
                memory=memory_snapshot(torch),
                pip_freeze=subprocess.check_output([os.sys.executable,'-m','pip','freeze'],text=True).splitlines()))
            trial_start = time.perf_counter()
            for row in selected:
                if row['id'] in done:
                    continue
                if memory_snapshot(torch)['system_available_bytes'] < 512 * 2**20:
                    raise RuntimeError('System available memory below 512 MiB; preserve partial run and free memory before resuming')
                before = time.perf_counter()
                record = run_trial(engine,row,a.run_dir)
                record.update(id=row['id'],run_signature=signature,row_sha256=digest(row),
                              trial_elapsed_seconds=time.perf_counter()-before)
                record['record_sha256'] = digest(record)
                atomic_json(record_path(a.run_dir,row['id']),record)
                done[row['id']] = record
                atomic_json(a.run_dir / 'status.json',dict(status='RUNNING',completed=len(done),expected=44,last_id=row['id'],
                    elapsed_seconds=time.perf_counter()-started,memory=memory_snapshot(torch)))
                print(f"{len(done)}/44 {row['kind']} | {record['trial_elapsed_seconds']:.2f}s | zero logit drift {record['qualification']['drift']['zero']['logits']['max_abs']:.6g}",flush=True)
            wall = time.perf_counter() - trial_start
            monitor.stop()
            records = [done[r['id']] for r in selected]
            atomic_json(a.run_dir / 'qualification_summary.json',summarize(records,monitor.summary(),load_seconds,wall))
            atomic_json(a.run_dir / 'memory_samples.json',monitor.samples)
            atomic_json(a.run_dir / 'status.json',dict(status='COMPLETE',completed=44,expected=44,elapsed_seconds=time.perf_counter()-started))
            print('One-case MPS qualification complete.',flush=True)
        except BaseException as error:
            monitor.stop()
            atomic_json(a.run_dir / 'failure.json',dict(type=type(error).__name__,message=str(error),
                        traceback=traceback.format_exc(),completed=len(done),elapsed_seconds=time.perf_counter()-started,
                        memory=monitor.summary()))
            atomic_json(a.run_dir / 'status.json',dict(status='FAILED',completed=len(done),expected=44,error=str(error)))
            raise


if __name__ == '__main__':
    main()
