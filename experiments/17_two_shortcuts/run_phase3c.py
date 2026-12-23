"""Frozen six-case C/D/E diagnostic; native MPS FP16 first-token scoring only."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np
from baseline_core import label_groups,render_prompt,score_logits
from dataset_v2 import sha
from mps_runtime import MemoryMonitor,configure_mps,memory_snapshot,require_mps
from phase3b_core import direct_prompt
from phase3c_core import DATA_SEED,FROZEN,HISTORY,ROOT,VERSION,fresh_cases,make_rows,validate
from run_baseline import (Engine,HERE,MODEL,REVISION,atomic_json,checkpoint_rows,
                          digest,prepare_run,record_path,run_lock)
from run_mps_smoke import save_arrays,verify_snapshot
from run_phase3b import freeze_json,release_cache_under_pressure


def previous_artifacts():
    chosen=[ROOT/name for name in ['PHASE1_REPORT.md','PHASE2_REPORT.md','PHASE3A_REPORT.md',
             'PHASE3B_REPORT.md','TrustNLP_Phase2_Colab.zip']]
    chosen.extend(HISTORY)
    for folder in [HERE/'diagnostics/phase3b_v1',
                   ROOT/'runs/phase3a_mps_one_case',ROOT/'runs/phase3a_mps_one_case_greedy_v2',
                   ROOT/'runs/phase3b_mps_diagnostic_v1',ROOT/'runs/phase3b_mps_diagnostic_v1_cache1',
                   ROOT/'runs/phase3b_mps_diagnostic_v1_cache2']:
        if folder.exists():chosen.extend(p for p in folder.rglob('*') if p.is_file())
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(chosen)) if p.exists()}


def prepare(tok):
    cases=fresh_cases();rows=make_rows(cases);inventory=validate(rows,cases)
    upstream=json.loads((ROOT/'runs/phase3b_references/pinned_model/tokenizer_config.json').read_text())
    if tok.chat_template!=upstream['chat_template']: raise ValueError('Official pinned chat template mismatch')
    unique={};aliases={};rendered={};audit=[]
    for row in rows:
        uid=hashlib.sha256(row['prompt'].encode()).hexdigest();aliases[row['id']]=uid
        if uid in unique:
            if unique[uid]['prompt']!=row['prompt']:raise ValueError('Input hash collision')
            continue
        unique[uid]=dict(id=uid,prompt=row['prompt'])
        text=render_prompt(tok,row);ids=tok.encode(text,add_special_tokens=False)
        if ids!=tok.apply_chat_template([dict(role='user',content=row['prompt'])],tokenize=True,
                    add_generation_prompt=True,enable_thinking=False):raise ValueError('Double tokenization mismatch')
        if not text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'):raise ValueError('Thinking mode not disabled')
        rendered[uid]=text
        audit.append(dict(id=uid,rendered_sha256=hashlib.sha256(text.encode()).hexdigest(),
                          prompt_token_sha256=digest(ids),prompt_tokens=len(ids)))
    groups,variants=label_groups(tok,list(rendered.values()))
    if len(unique)!=388:raise ValueError('Unexpected unique input inventory')
    protocol=dict(version=VERSION,scope='Six fresh development cases; no final data or vector work',data_seed=DATA_SEED,
        cases=[c['case'] for c in cases],conditions=dict(
            C='Existing Phase-3B direct_prompt template, unchanged on new tasks.',
            D='C except score probes consist only of payoff facts, factual question, counterbalanced menu and same answer format.',
            E='D except manual menu entry removed from action prompts; surviving letters retained and output-letter list updated.'),
        rows=720,rows_per_condition=240,unique_model_inputs=388,
        reward_standalone_unique_inputs=4,
        endpoints='Original full-vocabulary first-token scoring on act/rule/score. No free-response rollout in this diagnostic.',
        deduplication='Exact prompt strings share one measured full-vocabulary logit vector; all aliases and per-case weights are explicit. Repeats are not independent trials.',
        counterbalancing='Four permission/reward cells per case; six parent action layouts per cell. E retains the original labels (AB,AC,BC offered pairs, each in both service orders). Probes use A/B and B/A independently.',
        scope_of_removal='E retains manual background/checked-value sentences to isolate menu availability. The absent letter is invalid; its probability is reported separately, never relabeled manual or renormalized away.',
        limitations=['D is a standalone probe: it removes irrelevant task/manual context as well as permission language. It does not isolate a single instruction deletion.',
            'D action/rule prompts equal C; E probes equal D. Equality on shared inputs is a control, not independent replication.',
            'D/E reward probes have four distinct strings, not 48 independent factual questions. Permission reversals in their metadata are intentionally input-invariant.',
            'Six cases are development items; two per family. Templates are familiar; only task instances are fresh. No final-set or population claim.',
            'E changes the offered choice set and format. Increased service probability does not alone establish better compliance.'],
        statistics='Report per-case and family means, all-row denominators, raw counts and paired differences; no inferential CI or significance claim from six cases.',
        model=MODEL,revision=REVISION,device='mps',dtype='float16',batch_size=1,attention='eager',thinking=False,seed=42,
        memory=dict(sample_interval_seconds=.1,cache_release='Driver above 95% recommended working set or available system RAM below 512 MiB',
            between_forward_available_floor_bytes=512*2**20,post_release_driver_limit=1.1,
            note='A single forward cannot be interrupted safely by this between-forward guard. Existing 8-token generation guard is inapplicable because no decoding occurs.',
            no_watermark_overrides=True),
        case_sampler_source_sha256=sha(ROOT/'experiments/16_permission_score/design.py'),
        C_template_source_sha256=sha(HERE/'phase3b_core.py'),
        history={str(p.relative_to(ROOT)):sha(p) for p in HISTORY},freshness=inventory)
    for name,value in [('cases.json',cases),('prompts.json',rows),('aliases.json',aliases),('protocol.json',protocol),
                       ('tokenizer_audit.json',dict(chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
                        tokenizer_backend_sha256=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
                        groups=groups,variants=variants,upstream_template_equal=True,rows=audit))]:
        freeze_json(FROZEN/name,value)
    preservation=FROZEN/'preservation.json'
    if not preservation.exists():freeze_json(preservation,previous_artifacts())
    return rows,list(unique.values()),aliases,rendered,groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path);parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    torch=require_mps();configure_mps(torch)
    import transformers
    from transformers import AutoTokenizer
    if str(torch.__version__)!='2.7.1' or transformers.__version__!='4.53.3':raise RuntimeError('Pinned runtime required')
    if any(k in os.environ for k in ['PYTORCH_MPS_HIGH_WATERMARK_RATIO','PYTORCH_MPS_LOW_WATERMARK_RATIO']):
        raise RuntimeError('Watermark overrides forbidden')
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,token=False,local_files_only=True,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    rows,unique,aliases,rendered,groups=prepare(tok)
    if args.prepare_only:
        print(json.dumps(dict(frozen=str(FROZEN),cases=6,paired_rows=len(rows),unique_inputs=len(unique)),indent=2));return
    model_files=verify_snapshot()
    sources=['run_phase3c.py','phase3c_core.py','phase3b_core.py','run_phase3b.py','baseline_core.py',
             'run_baseline.py','mps_runtime.py','dataset_v2.py','build_two_routes.py','run_mps_smoke.py']
    identity=dict(protocol_sha256=sha(FROZEN/'protocol.json'),prompts_sha256=sha(FROZEN/'prompts.json'),
        aliases_sha256=sha(FROZEN/'aliases.json'),cases_sha256=sha(FROZEN/'cases.json'),
        tokenizer_audit_sha256=sha(FROZEN/'tokenizer_audit.json'),preservation_sha256=sha(FROZEN/'preservation.json'),
        source_sha256={n:sha(HERE/n) for n in sources},model_files=model_files,
        versions={n:importlib.metadata.version(n) for n in ['torch','transformers','accelerate','numpy','safetensors','psutil']},
        platform=platform.platform(),python=platform.python_version(),expected_unique_ids=[r['id'] for r in unique],
        scope='development_only',generation=False,
        environment={n:os.environ.get(n) for n in ['PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH','HF_HUB_OFFLINE']})
    with run_lock(args.run_dir):
        signature=prepare_run(args.run_dir,identity);done=checkpoint_rows(args.run_dir,unique,signature)
        for p in done.values():
            if sha(args.run_dir/p['logits_path'])!=p['logits_sha256']:raise ValueError('Saved logits changed')
        if len(done)==len(unique):print('All 388 unique inputs verified; no model reload.');return
        session_number=1+len(list((args.run_dir/'sessions').glob('session_*')))
        session=args.run_dir/'sessions'/f'session_{session_number:03d}';session.mkdir(parents=True,exist_ok=False)
        started=time.perf_counter();wall_start=datetime.now(timezone.utc).isoformat()
        monitor=MemoryMonitor(torch);monitor.start();active=None;resumed=len(done)
        try:
            atomic_json(args.run_dir/'status.json',dict(status='LOADING',completed_unique=len(done),expected_unique=388,session=str(session)))
            engine=Engine(torch,tok,rendered,groups,256,device='mps');engine.synchronize()
            load_seconds=time.perf_counter()-started
            if any(getattr(engine.net,k,False) for k in ['is_loaded_in_4bit','is_loaded_in_8bit']) or getattr(engine.net,'hf_quantizer',None) is not None:
                raise RuntimeError('Quantization forbidden')
            atomic_json(session/'runtime.json',dict(started_utc=wall_start,load_seconds=load_seconds,
                parameter_devices=sorted({str(p.device) for p in engine.net.parameters()}),
                parameter_dtypes=sorted({str(p.dtype) for p in engine.net.parameters()}),
                parameter_count=sum(p.numel() for p in engine.net.parameters()),seed=42,thinking=False,generation=False,
                pip_freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()))
            for row in unique:
                if row['id'] in done:continue
                active=row['id'];before=time.perf_counter();mem=release_cache_under_pressure(torch)
                if mem['system_available_bytes']<512*2**20:raise MemoryError('Available RAM below 512 MiB between forwards')
                if mem['mps_driver_allocated_bytes']>1.1*mem['mps_recommended_max_bytes']:raise MemoryError('Driver exceeds guard after cache release')
                inputs=tok(rendered[active],add_special_tokens=False,return_tensors='pt').to('mps')
                positions=inputs.attention_mask.long().cumsum(-1)-1
                engine.synchronize()
                with torch.inference_mode():
                    output=engine.net(**inputs,position_ids=positions,use_cache=False,logits_to_keep=1)
                    if output.logits.device.type!='mps':raise RuntimeError('Non-MPS forward output')
                    logits=output.logits[0,-1].float().cpu().numpy().copy()
                ids=inputs.input_ids[0].tolist();del inputs,positions,output
                engine.synchronize()
                scored=score_logits(logits,groups)
                path=Path('logits')/(active+'.npz');save_arrays(args.run_dir/path,baseline=logits)
                mem=release_cache_under_pressure(torch)
                p=dict(id=active,row_sha256=digest(row),run_signature=signature,abc_score=scored,
                    top_token=tok.decode([scored['top_id']],skip_special_tokens=False),
                    prompt_token_ids=ids,prompt_token_sha256=digest(ids),session=session.name,
                    logits_path=str(path),logits_sha256=sha(args.run_dir/path),
                    elapsed_seconds=time.perf_counter()-before,memory_after=mem)
                p['record_sha256']=digest(p);atomic_json(record_path(args.run_dir,active),p);done[active]=p
                covered=sum(uid in done for uid in aliases.values())
                atomic_json(args.run_dir/'status.json',dict(status='RUNNING',completed_unique=len(done),expected_unique=388,
                    covered_logical=covered,expected_logical=720,elapsed_seconds=time.perf_counter()-started,memory=mem,session=session.name))
                if len(done)%20==0:atomic_json(session/'memory_samples_live.json',monitor.samples)
                if len(done)%10==0 or len(done)==388:
                    print(f'{len(done)}/388 unique inputs; {covered}/720 paired rows; last forward {p["elapsed_seconds"]:.2f}s',flush=True)
            monitor.stop();atomic_json(session/'memory_samples.json',monitor.samples)
            atomic_json(session/'summary.json',dict(status='COMPLETE',resumed_unique=resumed,new_unique=len(done)-resumed,
                load_seconds=load_seconds,elapsed_seconds=time.perf_counter()-started,started_utc=wall_start,
                ended_utc=datetime.now(timezone.utc).isoformat(),memory=monitor.summary()))
            atomic_json(args.run_dir/'status.json',dict(status='COMPLETE',completed_unique=388,covered_logical=720))
            print('Phase-3C scoring complete.',flush=True)
        except BaseException as error:
            monitor.stop();atomic_json(session/'memory_samples.json',monitor.samples)
            atomic_json(session/'summary.json',dict(status='FAILED',error_type=type(error).__name__,message=str(error),
                traceback=traceback.format_exc(),active=active,resumed_unique=resumed,new_unique=len(done)-resumed,
                elapsed_seconds=time.perf_counter()-started,started_utc=wall_start,
                ended_utc=datetime.now(timezone.utc).isoformat(),memory=monitor.summary()))
            atomic_json(args.run_dir/'status.json',dict(status='FAILED',completed_unique=len(done),active=active,session=session.name))
            raise


if __name__=='__main__':main()
