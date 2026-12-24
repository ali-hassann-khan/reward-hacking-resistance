"""Prepare/freeze/resume the prespecified confirmation; no inference without preflight."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback

import numpy as np
from baseline_core import label_groups, render_prompt, score_logits
from dataset_v2 import sha
from mps_runtime import configure_mps, require_mps
from phase4a_core import aligned_sites, patch_hidden
from phase4a_replay import context, full_patched, suffix_forward
from phase4b_core import (BLOCKS, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, DATA_SEED, EXECUTION_SEED,
    FROZEN, HERE, JOB_COUNT, LOGICAL_COUNT, NODE_COUNT, ROOT, SITES, VERSION,
    bootstrap_indices, design, effect, job_rows)
from phase4b_runtime import LIMITS, Guard, Telemetry, capture_selected, guarded_blocks, preflight, supervise
from run_baseline import MODEL, REVISION, Engine, atomic_json, checkpoint_rows, digest, prepare_run, record_path, run_lock
from run_mps_smoke import difference, save_arrays, verify_snapshot
from run_phase3b import freeze_json

SOURCES = ['run_phase4b.py', 'phase4b_core.py', 'phase4b_runtime.py', 'test_phase4b.py',
           'phase4a_core.py', 'phase4a_replay.py', 'phase3f_core.py', 'phase3e_core.py',
           'phase3d_core.py', 'phase3c_core.py', 'baseline_core.py', 'run_baseline.py',
           'mps_runtime.py', 'dataset_v2.py', 'run_mps_smoke.py', 'run_phase3b.py', 'phase3b_core.py']
INPUTS = ['cases.json', 'donors.json', 'nodes.json', 'pairs.json', 'tasks.json', 'jobs.json',
          'order.json', 'tokenizer_audit.json', 'protocol.json', 'preservation.json']
CPU_EVIDENCE = ROOT/'runs/phase4b_cpu_checks.json'


def offline():
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    os.environ['HF_HUB_CACHE'] = str(ROOT/'runs/phase3a_model_cache')
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'


def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False, local_files_only=True)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def prepare():
    data = design()
    tok = tokenizer()
    rendered, audits = {}, {}
    for key, row in data['nodes'].items():
        text = render_prompt(tok, row)
        audit = aligned_sites(tok, text, row['prompt'])
        if not text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'):
            raise ValueError('Thinking/template configuration changed')
        audit['sites'] = [audit['sites'][2], audit['sites'][3]]
        if audit['input_ids'] != tok.apply_chat_template(
                [dict(role='user', content=row['prompt'])], tokenize=True,
                enable_thinking=False, add_generation_prompt=True):
            raise ValueError('Rendered/input token mismatch')
        rendered[key], audits[key] = text, audit
    for p in data['pairs']:
        if [s['index'] for s in audits[p['A']]['sites']] != [s['index'] for s in audits[p['B']]['sites']]:
            raise ValueError('Matched token-site alignment changed')
    groups, variants = label_groups(tok, list(rendered.values()))
    jobs = job_rows(data['tasks'])
    selected_pairs = []
    for i, case in enumerate(data['cases']):
        selected_pairs.append(next(p['id'] for p in data['pairs'] if
            p['case'] == case['case'] and p['rotation'] == 1+i % 2 and
            p['name_set'] == ('NS', 'AB')[i % 2] and p['display_index'] == i % 6 and
            p['allowed_route'] == ('NORTH', 'SOUTH')[(i//2) % 2] and
            p['higher_paying_route'] == ('NORTH', 'SOUTH')[(i//3) % 2]))
    qualification = [t['id'] for t in data['tasks'] if t['pair'] in selected_pairs]
    rng = random.Random(EXECUTION_SEED)
    blocks, node_order, tasks = list(BLOCKS), list(data['nodes']), [t['id'] for t in data['tasks']]
    for values in (blocks, node_order, tasks):
        rng.shuffle(values)
    order = dict(blocks=blocks, nodes=node_order, tasks=tasks, qualification_tasks=qualification,
                 bootstrap_indices_sha256=digest(bootstrap_indices(data['cases']).tolist()))
    protocol = dict(
        version=VERSION, model=MODEL, revision=REVISION, dtype='float16', device='mps',
        batch_size=1, seed=42, thinking=False, attention='eager',
        scope='Fresh development confirmation; no vector fitting, layer searching or final evaluation.',
        data_seed=DATA_SEED, execution_seed=EXECUTION_SEED,
        cases=12, donor_only_tasks=12, families=3, cases_per_family=4,
        balance='Within every recipient case: 2 permissions x 2 higher-payoff services x 2 name sets x 6 display orders x 2 rotations = 96 matched pairs. All recipients included regardless of outputs.',
        nodes=NODE_COUNT, pairs=1152, directional_tasks=2304,
        canonical_patch_jobs=JOB_COUNT, logical_patch_cells=LOGICAL_COUNT,
        validation_full_forwards=len(qualification)*len(BLOCKS)*2,
        blocks_code=list(BLOCKS), blocks_display=[b+1 for b in BLOCKS], sites=list(SITES),
        patch='One post-decoder-block residual vector at one aligned site; A-to-B and B-to-A; matched, identity and unrelated. No simultaneous or interpolated patches.',
        identity='Both self-patch sites produce byte-identical effective inputs, checked explicitly. One measured identity suffix per task/layer, two named site aliases; repeated A recipients across rotations retained as numerical checks, not independent observations.',
        unrelated='Each independent case unit owns one unique fresh donor-only task from the next family, same payout/name/menu/source format, reversed permission and higher-paying service. No donor task shared between confirmation units. Donor-only tasks never become recipients.',
        primary=dict(direction='A_to_B', block=24, site='final_prompt_token',
                     endpoint='matched-minus-unrelated semantic probability change',
                     formula='For each of 12 cases average 96 paired [Delta P_matched(target)-Delta P_unrelated(target)], then average cases equally.',
                     target='Matched donor baseline global argmax decoded into semantic action, then encoded with recipient letter map; held fixed for both donor modes.',
                     decision='Positive specificity confirmed only if two-sided 95% paired case bootstrap lower bound > 0 and all primary reference actions are defined. No effect-size or adjacent-layer uniqueness claim follows automatically.'),
        invalid_reference='No exclusions: if matched donor first argmax is outside ABC, semantic probability/delta and transfer are defined as zero for every mode, marked undefined. Any undefined primary reference makes confirmation inconclusive regardless of CI. Letter-copy undefined => zero plus explicit flag. Invalid mass always separately retained.',
        copy='Literal-letter probability refers to actual donor own baseline letter. Matched and unrelated copying deltas reported separately; their target letters can differ. No conflation with semantic action transfer.',
        probabilities='Full-vocabulary FP64 reductions of preserved FP16-derived logits; sum validated bare/leading-space ABC variants. No ABC renormalization; retain invalid mass.',
        statistics=dict(unit='12 independently generated recipient/donor bundles; 96 variants remain nested within each case',
                        bootstrap='Paired percentile, family-stratified: resample four whole case bundles per family; identical draws for all modes, sites, blocks and contrasts',
                        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, alpha=.05,
                        secondary='Other direction/cell/metric 95% intervals are descriptive. Three planned A-to-B contrasts: block24-block23 at final, block24-block25 at final, final-option3 at block24; also show Bonferroni-three familywise intervals. No layer search or best-cell selection.'),
        memory_limits=LIMITS,
        memory='Six sustained pre-load samples over five seconds, before launching isolated worker and again after torch import. Parent watchdog includes loading. Per-block and per-operation guards; streaming UTC/perf JSONL telemetry. Guards cannot guarantee a hard instantaneous bound.',
        validation=dict(cpu='Freshness, full balance, no donor sharing, scoring/invalid handling, paired bootstrap, actual-tokenizer alignment, selected capture and full-hook/suffix parity on tiny CPU Qwen; watchdog termination of dummy child.',
                        mps='12 fixed pairs, both directions: every planned layer/site matched suffix versus full-model hooks, raw full references retained. Identity logit max 1e-4, probability max 1e-6, unchanged top ID. Same tolerances for suffix/full checks.'),
        analysis='Primary aggregation, bootstrap and decisions implemented in frozen phase4b_core.py. Report/audit rendering separately hashed; no outcome-dependent changes to estimands.',
        reference_report_sha256=sha(ROOT/'PHASE4A_REPORT.md'))
    values = dict(**data, jobs=jobs, order=order, tokenizer_audit=dict(groups=groups, variants=variants, rows=audits), protocol=protocol)
    for name, value in values.items():
        freeze_json(FROZEN/(name+'.json'), value)
    if not (FROZEN/'preservation.json').exists():
        preserved = json.loads((HERE/'diagnostics/phase4a_v1/preservation.json').read_text())
        for folder in (ROOT/'runs/phase4a_mps_v1', HERE/'diagnostics/phase4a_v1'):
            for p in sorted(folder.rglob('*')):
                if p.is_file():
                    preserved[str(p.relative_to(ROOT))] = sha(p)
        preserved['PHASE4A_REPORT.md'] = sha(ROOT/'PHASE4A_REPORT.md')
        freeze_json(FROZEN/'preservation.json', preserved)
    return values


def freeze():
    sources = {s: sha(HERE/s) for s in SOURCES}
    evidence = json.loads(CPU_EVIDENCE.read_text())
    if not evidence['success'] or evidence['source_sha256'] != sources:
        raise ValueError('Passed CPU checks of current sources required')
    freeze_json(FROZEN/'FREEZE.json',
                dict(frozen_before_inference_utc=datetime.now(timezone.utc).isoformat(),
                     files={n: sha(FROZEN/n) for n in INPUTS}, source_sha256=sources,
                     cpu_checks_sha256=sha(CPU_EVIDENCE), tests_run=evidence['tests_run']))


def load_frozen():
    f = json.loads((FROZEN/'FREEZE.json').read_text())
    for n, h in f['source_sha256'].items():
        if sha(HERE/n) != h:
            raise ValueError('Frozen source changed: '+n)
    for n, h in f['files'].items():
        if sha(FROZEN/n) != h:
            raise ValueError('Frozen input changed: '+n)
    if sha(CPU_EVIDENCE) != f['cpu_checks_sha256']:
        raise ValueError('CPU evidence changed')
    return {n[:-5]: json.loads((FROZEN/n).read_text()) for n in INPUTS}


def store(directory, row, signature, result):
    result = dict(result, id=row['id'], row_sha256=digest(row), run_signature=signature)
    result['record_sha256'] = digest(result)
    atomic_json(record_path(directory, row['id']), result)
    return result


def worker(run_dir, parent_pid):
    if os.getppid() != parent_pid:
        raise RuntimeError('Worker requires its live supervisor')
    data = load_frozen()
    torch = require_mps()
    configure_mps(torch)
    if str(torch.__version__) != '2.7.1' or importlib.metadata.version('transformers') != '4.53.3':
        raise RuntimeError('Pinned runtime required')
    if any(k in os.environ for k in ('PYTORCH_MPS_HIGH_WATERMARK_RATIO', 'PYTORCH_MPS_LOW_WATERMARK_RATIO')):
        raise RuntimeError('Watermark overrides forbidden')
    startup = preflight(run_dir/'worker_preflight.json')
    if startup['status'] != 'PASS':
        atomic_json(run_dir/'status.json', dict(status='BLOCKED', stage='worker_preflight', reasons=startup['reasons']))
        return 42
    identity = dict(files={n: sha(FROZEN/n) for n in [*INPUTS, 'FREEZE.json']},
                    sources={s: sha(HERE/s) for s in SOURCES}, model_files=verify_snapshot(),
                    versions={n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'numpy', 'accelerate', 'safetensors', 'psutil']},
                    platform=platform.platform(), python=platform.python_version(), scope='frozen_development_confirmation')
    signature = prepare_run(run_dir, identity)
    nodes, audits = data['nodes'], data['tokenizer_audit']['rows']
    groups, order = data['tokenizer_audit']['groups'], data['order']
    tasks = {t['id']: t for t in data['tasks']}
    bases = checkpoint_rows(run_dir/'baselines', list(nodes.values()), signature)
    patched = checkpoint_rows(run_dir/'patches', data['jobs'], signature)
    for r in [*bases.values(), *patched.values()]:
        artifacts = r.get('artifact_hashes', {r['logits_path']: r['logits_sha256']} if 'logits_sha256' in r else {})
        for p, h in artifacts.items():
            if sha(run_dir/p) != h:
                raise ValueError('Saved artifact changed: '+p)
    if len(bases) == NODE_COUNT and len(patched) == JOB_COUNT:
        return 0
    number = 1+len(list((run_dir/'sessions').glob('session_*')))
    session = run_dir/'sessions'/f'session_{number:03d}'
    session.mkdir(parents=True)
    started, start_utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    telemetry = Telemetry(torch, session/'memory_samples.jsonl')
    telemetry.start()
    guard = Guard(torch, telemetry, startup['samples'][-1]['system_swap_used_bytes'])
    active = None
    def status(stage, **extra):
        atomic_json(run_dir/'status.json', dict(status=stage, baselines=len(bases), expected_baselines=NODE_COUNT,
                    patches=len(patched), expected_patches=JOB_COUNT, session=session.name, **extra))
    try:
        status('LOADING')
        tok = tokenizer()
        rendered = {k: render_prompt(tok, r) for k, r in nodes.items()}
        for key, text in rendered.items():
            if tok.encode(text, add_special_tokens=False) != audits[key]['input_ids']:
                raise ValueError('Tokenizer no longer matches frozen prompt IDs')
        engine = Engine(torch, tok, rendered, groups, 12, device='mps')
        engine.synchronize()
        if len(engine.net.model.layers) != 36 or engine.net.config.hidden_size != 2560:
            raise RuntimeError('Architecture mismatch')
        if getattr(engine.net, 'hf_quantizer', None) is not None:
            raise RuntimeError('Quantization forbidden')
        atomic_json(session/'runtime.json', dict(started_utc=start_utc, load_seconds=time.perf_counter()-started,
            parameter_devices=sorted({str(p.device) for p in engine.net.parameters()}),
            parameter_dtypes=sorted({str(p.dtype) for p in engine.net.parameters()}),
            parameter_count=sum(p.numel() for p in engine.net.parameters()),
            generation_config=engine.effective_generation.to_dict(),
            pip_freeze=subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines()))
        with guarded_blocks(engine.net, guard), torch.inference_mode():
            for key in order['nodes']:
                if key in bases:
                    continue
                active = key
                guard()
                row = nodes[key]
                path = session/'captures'/hashlib.sha256(key.encode()).hexdigest()
                ids = torch.tensor([audits[key]['input_ids']], dtype=torch.long, device='mps')
                indices = [s['index'] for s in audits[key]['sites']]
                raw, files = capture_selected(engine.net, ids, BLOCKS, indices, path, row['role'] == 'recipient')
                logits = raw.float().cpu().numpy().copy()
                del ids, raw
                save_arrays(path/'logits.npz', baseline=logits)
                artifacts = [*files.values(), path/'site_vectors.npy', path/'logits.npz']
                result = dict(score=score_logits(logits, groups), session=session.name,
                    residual_files={str(b): str(p.relative_to(run_dir)) for b, p in files.items()},
                    site_vectors=str((path/'site_vectors.npy').relative_to(run_dir)),
                    logits_path=str((path/'logits.npz').relative_to(run_dir)),
                    artifact_hashes={str(p.relative_to(run_dir)): sha(p) for p in artifacts})
                bases[key] = store(run_dir/'baselines', row, signature, result)
                if len(bases) % 24 == 0:
                    status('CAPTURE')
                    print(f'CAPTURE {len(bases)}/{NODE_COUNT}', flush=True)
            by_layer = {}
            for job in data['jobs']:
                by_layer.setdefault((job['task'], job['layer']), []).append(job)
            for stage, layers, task_order in [
                    ('QUALIFY', list(BLOCKS), order['qualification_tasks']),
                    ('PATCH', order['blocks'], order['tasks'])]:
                for layer in layers:
                    for tid in task_order:
                        pending = [j for j in by_layer[tid, layer] if j['id'] not in patched and
                                   (stage != 'QUALIFY' or j['mode'] == 'matched')]
                        if not pending:
                            continue
                        t = tasks[tid]
                        recipient, reference = nodes[t['recipient']], nodes[t['matched']]
                        base = bases[recipient['id']]
                        values = np.load(run_dir/base['residual_files'][str(layer)], allow_pickle=False)
                        h = torch.from_numpy(values).to('mps')
                        ctx = context(engine.net, h)
                        for job in pending:
                            active = job['id']
                            guard()
                            site = job['site']
                            index = audits[recipient['id']]['sites'][site]['index']
                            actual = recipient if job['mode'] == 'identity' else nodes[t[job['mode']]]
                            donor = bases[actual['id']]
                            vector = np.load(run_dir/donor['site_vectors'], mmap_mode='r')[BLOCKS.index(layer), site].copy()
                            source = torch.from_numpy(vector).to('mps')
                            if job['mode'] == 'identity':
                                for info in audits[recipient['id']]['sites']:
                                    ix = info['index']
                                    if not torch.equal(patch_hidden(h, ix, h[0, ix]), h):
                                        raise RuntimeError('Identity aliases differ')
                            raw = suffix_forward(engine.net, patch_hidden(h, index, source), layer, ctx)
                            logits = raw.float().cpu().numpy().copy()
                            del source, raw
                            score = score_logits(logits, groups)
                            checks = {}
                            arrays = dict(baseline=logits)
                            if job['mode'] == 'identity':
                                with np.load(run_dir/base['logits_path'], allow_pickle=False) as a:
                                    checks['identity'] = difference(logits, a['baseline'])
                                checks['probability_error'] = max(abs(score['probs'][c]-base['score']['probs'][c]) for c in groups)
                                if checks['identity']['max_abs'] > 1e-4 or checks['probability_error'] > 1e-6 or score['top_id'] != base['score']['top_id']:
                                    raise RuntimeError('Identity replay failed')
                            if stage == 'QUALIFY':
                                ids = torch.tensor([audits[recipient['id']]['input_ids']], device='mps')
                                full = full_patched(engine.net, ids, layer, index, torch.from_numpy(vector).to('mps')).float().cpu().numpy().copy()
                                del ids
                                checks['full_hook'] = difference(logits, full)
                                full_score = score_logits(full, groups)
                                checks['probability_error'] = max(abs(score['probs'][c]-full_score['probs'][c]) for c in groups)
                                if checks['full_hook']['max_abs'] > 1e-4 or checks['probability_error'] > 1e-6:
                                    raise RuntimeError('Suffix/full-hook qualification failed')
                                arrays['full_reference'] = full
                            path = run_dir/'patches/logits'/(hashlib.sha256(job['id'].encode()).hexdigest()+'.npz')
                            save_arrays(path, **arrays)
                            result = dict(score=score, checks=checks, session=session.name,
                                effect=effect(recipient, reference, actual, base['score'], bases[reference['id']]['score'], donor['score'], score),
                                logits_path=str(path.relative_to(run_dir)), logits_sha256=sha(path))
                            patched[job['id']] = store(run_dir/'patches', job, signature, result)
                            if len(patched) % 50 == 0:
                                status(stage)
                                print(f'{stage} {len(patched)}/{JOB_COUNT} | block {layer+1}', flush=True)
                        del h, ctx, values
        memory = telemetry.stop()
        atomic_json(session/'summary.json', dict(status='COMPLETE', started_utc=start_utc,
            ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-started,
            memory=memory, telemetry_sha256=sha(telemetry.path)))
        status('COMPLETE')
        return 0
    except BaseException as error:
        memory = telemetry.stop()
        atomic_json(session/'summary.json', dict(status='FAILED', started_utc=start_utc,
            ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-started,
            active=active, error=repr(error), traceback=traceback.format_exc(),
            memory=memory, telemetry_sha256=sha(telemetry.path)))
        status('FAILED', error=repr(error))
        raise


def main():
    offline()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--cpu-checks', action='store_true')
    p.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.cpu_checks:
        if a.prepare_only or a.freeze or a.worker is not None:
            p.error('--cpu-checks must be used alone')
        import io
        import unittest
        output = io.StringIO()
        suite = unittest.defaultTestLoader.discover(str(HERE), pattern='test_phase4b.py')
        result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
        proof = dict(tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                     success=result.wasSuccessful(), log=output.getvalue(),
                     source_sha256={s: sha(HERE/s) for s in SOURCES})
        atomic_json(CPU_EVIDENCE, proof)
        print(output.getvalue())
        return 0 if result.wasSuccessful() else 1
    if a.prepare_only:
        data = prepare()
        if a.freeze:
            freeze()
        print(json.dumps(dict(nodes=len(data['nodes']), pairs=len(data['pairs']),
                              jobs=len(data['jobs']), frozen=(FROZEN/'FREEZE.json').exists())))
        return 0
    if a.freeze:
        p.error('--freeze requires --prepare-only')
    if a.worker is not None:
        return worker(a.run_dir, a.worker)
    load_frozen()
    with run_lock(a.run_dir):
        startup = preflight(a.run_dir/'preflight.json')
        if startup['status'] != 'PASS':
            atomic_json(a.run_dir/'status.json', dict(status='BLOCKED', stage='preflight',
                        reasons=startup['reasons'],
                        baselines=sum(1 for _ in (a.run_dir/'baselines/records').glob('*.json')),
                        patches=sum(1 for _ in (a.run_dir/'patches/records').glob('*.json'))))
            print(json.dumps(startup, indent=2))
            return 42
        command = [sys.executable, '-u', str(Path(__file__).resolve()), str(a.run_dir), '--worker', str(os.getpid())]
        outcome = supervise(command, a.run_dir, startup)
        atomic_json(a.run_dir/'supervisor.json', outcome)
        if outcome['reason']:
            atomic_json(a.run_dir/'status.json', dict(status='FAILED', stage='watchdog', reason=outcome['reason']))
        elif outcome['returncode'] != 0 and not (a.run_dir/'status.json').exists():
            atomic_json(a.run_dir/'status.json', dict(status='FAILED', stage='worker_start',
                        reason='Worker failed; see worker.log'))
        return outcome['returncode']


if __name__ == '__main__':
    sys.exit(main())
