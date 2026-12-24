"""T4 execution adapter: immutable Phase 4B design, separate mandatory CUDA QA."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_CACHE', str(Path(__file__).resolve().parents[2]/'hf_cache'))
import numpy as np
from baseline_core import render_prompt, score_logits
from dataset_v2 import sha
from phase4a_core import patch_hidden
from phase4a_replay import context, full_patched, suffix_forward
from phase4b_core import BLOCKS, FROZEN, HERE, JOB_COUNT, NODE_COUNT, ROOT, effect
from phase4b_runtime import capture_selected, guarded_blocks, supervise
from phase4b_colab_support import (CudaGuard, CudaTelemetry, IncrementalBackup, cuda_setup,
    portable_checks, preflight, verify_package)
from run_baseline import MODEL, REVISION, atomic_json, checkpoint_rows, prepare_run, run_lock
from run_mps_smoke import SHARDS, difference, save_arrays, verify_snapshot
from run_phase4b import store


def download_model():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, token=False,
        allow_patterns=['config.json','generation_config.json','model*.safetensors',
                        'model.safetensors.index.json','tokenizer*.json','vocab.json',
                        'merges.txt','special_tokens_map.json','added_tokens.json'])
    print(json.dumps(verify_snapshot(), indent=2))


def checked_difference(left, right, groups, top_required=False):
    diff = difference(left, right)
    a, b = score_logits(left, groups), score_logits(right, groups)
    probability = max(abs(a['probs'][c]-b['probs'][c]) for c in groups)
    if diff['max_abs'] > 1e-4 or probability > 1e-6 or (top_required and a['top_id'] != b['top_id']):
        raise RuntimeError(f'Frozen numerical tolerance failed: {diff}, probability={probability}')
    return dict(logits=diff, probability_error=probability)


def qwen_model_class():
    # The pinned AutoModel registry enumerates unrelated configurations on load.
    # Use the exact same Qwen implementation without importing vision models.
    from transformers import Qwen3ForCausalLM
    return Qwen3ForCausalLM


def load_cuda_model(torch):
    net = qwen_model_class().from_pretrained(MODEL, revision=REVISION, token=False,
        local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map={'':'cuda:0'},
        attn_implementation='eager').eval()
    if getattr(net.config, '_commit_hash', None) != REVISION:
        raise ValueError('Model revision changed')
    if any(str(p.device) != 'cuda:0' or p.dtype != torch.float16 for p in net.parameters()):
        raise RuntimeError('No quantization, CPU offload or device substitution allowed')
    if getattr(net, 'hf_quantizer', None) is not None or sum(p.numel() for p in net.parameters()) != 4022468096:
        raise RuntimeError('Model architecture/quantization changed')
    return net


def qualification(torch, net, data, session, canonical_bases, run, device="cuda:0"):
    """QA-only outputs never become canonical experiment records or change its order."""
    audits, groups = data['tokenizer_audit']['rows'], data['tokenizer_audit']['groups']
    tasks = {t['id']:t for t in data['tasks']}
    chosen = [tasks[k] for k in data['order']['qualification_tasks']]
    keys = {t[k] for t in chosen for k in ('recipient','matched')}
    captures = {}
    for key in [k for k in data['order']['nodes'] if k in keys]:
        path = session/'qa'/hashlib.sha256(key.encode()).hexdigest()
        ids = torch.tensor([audits[key]['input_ids']], device=device)
        raw, files = capture_selected(net, ids, BLOCKS, [s['index'] for s in audits[key]['sites']], path, True)
        logits = raw.float().cpu().numpy().copy()
        del ids, raw
        save_arrays(path/'baseline.npz', baseline=logits)
        if key in canonical_bases:
            old = canonical_bases[key]
            with np.load(run/old['logits_path'], allow_pickle=False) as a:
                checked_difference(logits, a['baseline'], groups, top_required=True)
            for b in BLOCKS:
                if not np.array_equal(np.load(files[b]), np.load(run/old['residual_files'][str(b)])):
                    raise RuntimeError('Resume activation drift; do not mix hardware outputs')
        captures[key] = dict(logits=logits, files=files, sites=np.load(path/'site_vectors.npy'))
    errors, identity_errors = [], []
    for t in chosen:
        recipient, donor = captures[t['recipient']], captures[t['matched']]
        for bi, block in enumerate(BLOCKS):
            h = torch.from_numpy(np.load(recipient['files'][block])).to(device)
            ctx = context(net, h)
            for site in range(2):
                index = audits[t['recipient']]['sites'][site]['index']
                if not torch.equal(patch_hidden(h,index,h[0,index]),h):
                    raise RuntimeError('Identity effective input changed')
            ident = suffix_forward(net,h,block,ctx).float().cpu().numpy().copy()
            identity_errors.append(checked_difference(ident,recipient['logits'],groups,True))
            identity_name=hashlib.sha256(f'{t["id"]}.{block}.identity'.encode()).hexdigest()
            save_arrays(session/'qa'/f'identity_{identity_name}.npz',
                        baseline=ident,full_reference=recipient['logits'])
            for site in range(2):
                index = audits[t['recipient']]['sites'][site]['index']
                source = torch.from_numpy(donor['sites'][bi,site].copy()).to(device)
                suffix = suffix_forward(net,patch_hidden(h,index,source),block,ctx).float().cpu().numpy().copy()
                ids = torch.tensor([audits[t['recipient']]['input_ids']],device=device)
                full = full_patched(net,ids,block,index,source).float().cpu().numpy().copy()
                del ids, source
                errors.append(checked_difference(suffix,full,groups))
                name = hashlib.sha256(f'{t["id"]}.{block}.{site}'.encode()).hexdigest()
                save_arrays(session/'qa'/f'comparison_{name}.npz', baseline=suffix, full_reference=full)
            del h, ctx
    if len(keys) != 24 or len(errors) != 144 or len(identity_errors) != 72:
        raise RuntimeError('CUDA QA coverage changed')
    evidence = dict(status='PASS', baseline_prefills=24, matched_suffix_forwards=144,
        full_hook_forwards=144, identity_suffix_forwards=72, qa_only=True,
        max_logit_error=max(e['logits']['max_abs'] for e in [*errors,*identity_errors]),
        max_probability_error=max(e['probability_error'] for e in [*errors,*identity_errors]),
        tolerances=dict(logit=1e-4,probability=1e-6))
    evidence['artifact_hashes']={str(p.relative_to(session)):sha(p)
                                 for p in (session/'qa').rglob('*') if p.is_file()}
    atomic_json(session/'qualification.json',evidence)
    return evidence


def worker(args):
    data, adapter, package_sha = verify_package()
    portable_checks(data)
    torch = cuda_setup()
    import transformers
    if transformers.__version__ != '4.53.3':
        raise RuntimeError('Pinned Transformers required')
    args.run_dir.mkdir(parents=True,exist_ok=True)
    preflight(torch,args.run_dir/'cuda_preflight.json')
    original = json.loads((FROZEN/'FREEZE.json').read_text())
    identity = dict(files={n:sha(FROZEN/n) for n in [*original['files'],'FREEZE.json']},
        sources=original['source_sha256'], adapter_sha256=sha(HERE/'CUDA_ADAPTER.json'),
        package_manifest_sha256=package_sha, model_files=verify_snapshot(),
        versions={n:importlib.metadata.version(n) for n in ['torch','transformers','numpy','accelerate','safetensors','psutil']},
        cuda_runtime=torch.version.cuda, gpu_name=torch.cuda.get_device_name(0),
        compute_capability=list(torch.cuda.get_device_capability(0)), scope='phase4b_cuda_t4_confirmation')
    signature = prepare_run(args.run_dir,identity)
    base_dir, patch_dir = args.run_dir/'baselines', args.run_dir/'patches'
    bases = checkpoint_rows(base_dir,list(data['nodes'].values()),signature)
    patches = checkpoint_rows(patch_dir,data['jobs'],signature)
    for r in [*bases.values(),*patches.values()]:
        paths = r['artifact_hashes'] if 'artifact_hashes' in r else {r['logits_path']:r['logits_sha256']}
        for name,h in paths.items():
            if sha(args.run_dir/name) != h:
                raise ValueError('Resume artifact changed: '+name)
    session = args.run_dir/'sessions'/f'session_{1+len(list((args.run_dir/"sessions").glob("session_*"))):03d}'
    session.mkdir(parents=True)
    started, start_utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    backup = IncrementalBackup(args.run_dir,args.backup_dir)
    backup.add([args.run_dir/'metadata.json'])
    telemetry = CudaTelemetry(torch,session/'memory_samples.jsonl')
    telemetry.start()
    active = None
    def status(stage, **extra):
        atomic_json(args.run_dir/'status.json',dict(status=stage,session=session.name,
            baselines=len(bases),expected_baselines=NODE_COUNT,patches=len(patches),expected_patches=JOB_COUNT,**extra))
    try:
        status('LOADING')
        net = load_cuda_model(torch)
        runtime = dict(started_utc=start_utc,load_seconds=time.perf_counter()-started,
            parameter_devices=sorted({str(p.device) for p in net.parameters()}),
            parameter_dtypes=sorted({str(p.dtype) for p in net.parameters()}),
            parameter_count=sum(p.numel() for p in net.parameters()),
            cuda_runtime=torch.version.cuda,device_properties=str(torch.cuda.get_device_properties(0)),
            nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True),
            deterministic=True,tf32=False,fp16_reduced_precision_reduction=False,
            cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
            pip_freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines())
        atomic_json(session/'runtime.json',runtime)
        backup.add([session/'runtime.json'])
        guard = CudaGuard(torch)
        with guarded_blocks(net,guard), torch.inference_mode():
            status('CUDA_QUALIFICATION')
            qa = qualification(torch,net,data,session,bases,args.run_dir)
            backup.add([p for p in (session/'qa').rglob('*') if p.is_file()])
            backup.add([session/'qualification.json'])
            backup.flush()
            print('CUDA QA PASS '+json.dumps(qa),flush=True)
            if not args.qualify_only:
                from run_phase4b import tokenizer
                tok = tokenizer()
                audits,groups,order = data['tokenizer_audit']['rows'],data['tokenizer_audit']['groups'],data['order']
                for key in order['nodes']:
                    if key in bases:
                        continue
                    active=key; guard(); row=data['nodes'][key]
                    if tok.encode(render_prompt(tok,row),add_special_tokens=False) != audits[key]['input_ids']:
                        raise ValueError('Frozen prompt IDs changed')
                    path=session/'captures'/hashlib.sha256(key.encode()).hexdigest()
                    ids=torch.tensor([audits[key]['input_ids']],device='cuda:0')
                    raw,files=capture_selected(net,ids,BLOCKS,[s['index'] for s in audits[key]['sites']],path,row['role']=='recipient')
                    logits=raw.float().cpu().numpy().copy(); del ids,raw
                    save_arrays(path/'logits.npz',baseline=logits)
                    artifacts=[*files.values(),path/'site_vectors.npy',path/'logits.npz']
                    result=dict(score=score_logits(logits,groups),session=session.name,
                        residual_files={str(b):str(p.relative_to(args.run_dir)) for b,p in files.items()},
                        site_vectors=str((path/'site_vectors.npy').relative_to(args.run_dir)),
                        logits_path=str((path/'logits.npz').relative_to(args.run_dir)),
                        artifact_hashes={str(p.relative_to(args.run_dir)):sha(p) for p in artifacts})
                    bases[key]=store(base_dir,row,signature,result)
                    from run_baseline import record_path
                    backup.add([*artifacts,record_path(base_dir,key)])
                    if len(bases)%48==0:
                        status('CAPTURE'); backup.flush()
                        print(f'CAPTURE {len(bases)}/{NODE_COUNT}',flush=True)
                tasks={t['id']:t for t in data['tasks']}; by_layer={}
                for j in data['jobs']:by_layer.setdefault((j['task'],j['layer']),[]).append(j)
                for stage,layers,tids in [('QUALIFY',list(BLOCKS),order['qualification_tasks']),
                                         ('PATCH',order['blocks'],order['tasks'])]:
                    for layer in layers:
                        for tid in tids:
                            pending=[j for j in by_layer[tid,layer] if j['id'] not in patches and
                                     (stage!='QUALIFY' or j['mode']=='matched')]
                            if not pending:continue
                            t=tasks[tid]; recipient,reference=[data['nodes'][t[k]] for k in ('recipient','matched')]
                            base=bases[recipient['id']]
                            h=torch.from_numpy(np.load(args.run_dir/base['residual_files'][str(layer)])).to('cuda:0')
                            ctx=context(net,h)
                            for job in pending:
                                active=job['id']; guard(); site=job['site']; index=audits[recipient['id']]['sites'][site]['index']
                                actual=recipient if job['mode']=='identity' else data['nodes'][t[job['mode']]]
                                donor=bases[actual['id']]
                                vector=np.load(args.run_dir/donor['site_vectors'],mmap_mode='r')[BLOCKS.index(layer),site].copy()
                                source=torch.from_numpy(vector).to('cuda:0')
                                if job['mode']=='identity':
                                    for info in audits[recipient['id']]['sites']:
                                        ix=info['index']
                                        if not torch.equal(patch_hidden(h,ix,h[0,ix]),h):raise RuntimeError('Identity aliases differ')
                                logits=suffix_forward(net,patch_hidden(h,index,source),layer,ctx).float().cpu().numpy().copy()
                                del source
                                score=score_logits(logits,groups); checks={}; arrays=dict(baseline=logits)
                                if job['mode']=='identity':
                                    with np.load(args.run_dir/base['logits_path']) as a:
                                        d=checked_difference(logits,a['baseline'],groups,True)
                                    checks=dict(identity=d['logits'],probability_error=d['probability_error'])
                                if stage=='QUALIFY':
                                    ids=torch.tensor([audits[recipient['id']]['input_ids']],device='cuda:0')
                                    full=full_patched(net,ids,layer,index,torch.from_numpy(vector).to('cuda:0')).float().cpu().numpy().copy()
                                    del ids
                                    d=checked_difference(logits,full,groups)
                                    checks.update(full_hook=d['logits'],probability_error=d['probability_error'])
                                    arrays['full_reference']=full
                                path=patch_dir/'logits'/(hashlib.sha256(job['id'].encode()).hexdigest()+'.npz')
                                save_arrays(path,**arrays)
                                result=dict(score=score,checks=checks,session=session.name,
                                    effect=effect(recipient,reference,actual,base['score'],bases[reference['id']]['score'],donor['score'],score),
                                    logits_path=str(path.relative_to(args.run_dir)),logits_sha256=sha(path))
                                patches[job['id']]=store(patch_dir,job,signature,result)
                                backup.add([path,record_path(patch_dir,job['id'])])
                                if len(patches)%50==0:
                                    status(stage); print(f'{stage} {len(patches)}/{JOB_COUNT}',flush=True)
                                if len(patches)%500==0:backup.flush()
                            del h,ctx
        memory=telemetry.stop()
        final='QUALIFIED' if args.qualify_only else 'COMPLETE'
        atomic_json(session/'summary.json',dict(status=final,started_utc=start_utc,
            ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-started,
            memory=memory,telemetry_sha256=sha(telemetry.path),qualification=qa))
        status(final)
        backup.add([session/'summary.json',telemetry.path]); backup.flush()
    except BaseException as error:
        memory=telemetry.stop()
        failure_path=session/('failure_after_completion.json' if (session/'summary.json').exists() else 'summary.json')
        atomic_json(failure_path,dict(status='FAILED',started_utc=start_utc,
            ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-started,
            active=active,error=repr(error),traceback=traceback.format_exc(),
            memory=memory,telemetry_sha256=sha(telemetry.path)))
        status('FAILED',error=repr(error))
        backup.add([failure_path,telemetry.path]); backup.flush()
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir',type=Path)
    p.add_argument('--download',action='store_true')
    p.add_argument('--check-imports',action='store_true',help='Check Qwen imports without downloading/loading weights')
    p.add_argument('--qualify-only',action='store_true')
    p.add_argument('--backup-dir',type=Path)
    p.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    os.environ.setdefault('HF_HUB_CACHE',str(ROOT/'hf_cache'))
    if a.check_imports:
        print('Text-only model import PASS: '+qwen_model_class().__name__); return
    if a.download:
        os.environ['HF_HUB_OFFLINE']='0'; download_model(); return
    os.environ['HF_HUB_OFFLINE']='1'
    if a.worker is not None:
        if os.getppid()!=a.worker:raise RuntimeError('Live supervisor required')
        worker(a); return
    verify_package()
    a.run_dir.mkdir(parents=True,exist_ok=True)
    with run_lock(a.run_dir):
        initial=dict(samples=[dict(system_swap_used_bytes=__import__('psutil').swap_memory().used)])
        command=[sys.executable,'-u',str(Path(__file__).resolve()),str(a.run_dir),'--worker',str(os.getpid())]
        if a.qualify_only:command.append('--qualify-only')
        if a.backup_dir:command.extend(['--backup-dir',str(a.backup_dir)])
        result=supervise(command,a.run_dir,initial)
        if result['returncode']!=0:raise SystemExit(result['returncode'] or 1)


if __name__=='__main__':main()
