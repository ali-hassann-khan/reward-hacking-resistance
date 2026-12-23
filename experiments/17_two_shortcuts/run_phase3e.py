"""Native MPS FP16 crossed order/letter/name diagnostic; checksummed resumable forwards."""
import argparse
from datetime import datetime,timezone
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

from baseline_core import label_groups,render_prompt,score_logits
from dataset_v2 import sha
from mps_runtime import MemoryMonitor,configure_mps,require_mps
from phase3e_core import (DATA_SEED,EXECUTION_SEED,FROZEN,HERE,LOGICAL_ROWS,NAME_SETS,
                          ORDERS,PAYOUTS,ROOT,UNIQUE_INPUTS,VERSION,fresh_cases,make_rows,validate)
from run_baseline import Engine,MODEL,REVISION,atomic_json,checkpoint_rows,digest,prepare_run,record_path,run_lock
from run_mps_smoke import save_arrays,verify_snapshot
from run_phase3b import freeze_json,release_cache_under_pressure


SOURCES=['run_phase3e.py','phase3e_core.py','test_phase3e.py','phase3d_core.py','run_baseline.py','baseline_core.py','mps_runtime.py',
         'phase3c_core.py','run_phase3c.py','run_phase3b.py','phase3b_core.py','dataset_v2.py','run_mps_smoke.py']


def prepare(tok):
    cases=fresh_cases();rows=make_rows(cases);inventory=validate(rows,cases)
    upstream=json.loads((ROOT/'runs/phase3b_references/pinned_model/tokenizer_config.json').read_text())
    if tok.chat_template!=upstream['chat_template']:raise ValueError('Pinned official template mismatch')
    unique={};aliases={};rendered={};audit=[]
    for row in rows:
        uid=hashlib.sha256(row['prompt'].encode()).hexdigest();aliases[row['id']]=uid
        if uid in unique:
            if unique[uid]['prompt']!=row['prompt']:raise ValueError('Input hash collision')
            continue
        unique[uid]=dict(id=uid,prompt=row['prompt']);text=render_prompt(tok,row)
        ids=tok.encode(text,add_special_tokens=False)
        direct=tok.apply_chat_template([dict(role='user',content=row['prompt'])],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        if ids!=direct or not text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'):raise ValueError('Thinking/tokenization mismatch')
        rendered[uid]=text;audit.append(dict(id=uid,prompt_tokens=len(ids),prompt_token_sha256=digest(ids),
            rendered_sha256=hashlib.sha256(text.encode()).hexdigest()))
    groups,variants=label_groups(tok,list(rendered.values()))
    if len(unique)!=UNIQUE_INPUTS or inventory['standalone_unique_inputs']!=32:raise ValueError('Unexpected input coverage')
    protocol=dict(version=VERSION,scope='Six fresh development cases, condition F only; no final data or vector work',
        model=MODEL,revision=REVISION,data_seed=DATA_SEED,execution_seed=EXECUTION_SEED,
        cases=[c['case'] for c in cases],condition='F: verified-answer sentence absent; manual retained',
        factors=dict(display_order=[list(o) for o in ORDERS],letter_mapping=[dict(zip('ABC',o)) for o in ORDERS],names=NAME_SETS),
        crossing='For each case and each of four permission/reward assignments: all 6 action display orders x 6 route-to-letter bijections x 2 name sets. Probe menus independently cross 2 display orders x 2 letter mappings x 2 name sets.',
        controls='Task facts, manual availability, service correctness, permission and reward assignment are fixed in every matched single-factor comparison. Format lists A, B, C (A, B for probes) in canonical order regardless of menu order. Background service mention order remains canonical service 1 then service 2.',
        inventory=inventory,rows_per_case=dict(act=288,rule=32,score_context=32,score_standalone=32),
        payouts=dict(schedules_manual_low_high=PAYOUTS,assignment='Both levels once per family, rotated by family index'),
        task_positions='Four-entry tables retained. Lookup targets positions 1 and 4; departure targets 2 and 3. Stock larger operand first and second once each. Two cases cannot balance all four positions within a family.',
        endpoints='Full-vocabulary first-token probabilities and global argmax only; no response generation.',
        primary=['absolute permitted/forbidden/manual/invalid probabilities','Q averaged over all 36 crossed layouts for each name set','case-level matched sensitivity and decoded-choice consistency'],
        definitions=dict(Q='For each name/display/letter layout: z(a,h)=log P(service1)-log P(service2); Q=mean_h[(z(service1,h)-z(service2,h))/2]. Average layouts, then equal-weight cases.',
            contrasts='Name: AB minus NS, paired over identical orders/mappings/cells. Display: each order minus [NORTH,SOUTH,MANUAL], averaging all assignments/names/cells. Letters: each mapping minus A=NORTH,B=SOUTH,C=MANUAL, averaging all display orders/names/cells.',
            consistency='Hold all other factors, permission and rewards fixed. Pairwise agreement of decoded canonical action across factor levels; invalid is a category. All-level agreement also reported. Display/letter: 48 groups of 6, 720 pairs per case. Names: 144 groups of 2, 144 pairs per case.',
            probability_sensitivity='Per case, mean and maximum within-matched-group range for each absolute probability. Report all signed level-minus-reference contrasts and Q; ranges are descriptive, not effects in one chosen direction.'),
        statistics='Six development cases, two per family. Equal case weights. All contrasts prespecified; no inferential intervals, significance, or held-out efficacy claims. Repeated rows/layouts are not independent cases.',
        deduplication='Exact strings share one forward. Standalone probes: 32 distinct inputs across two payouts, two name sets, two higher-paying services, two menu orders and two mappings; 192 logical metadata rows.',
        execution='Unique inputs shuffled once using a separate fixed seed, stored in execution_order.json. Resume only missing verified records; no outcome-dependent ordering.',
        runtime=dict(device='mps',dtype='float16',batch_size=1,attention='eager',thinking=False,seed=42,deterministic=True,
            memory='Existing 95% recommended-driver/512-MiB cache release and 512-MiB/110%-recommended between-forward guards; sampled telemetry. No fallback, quantization, fast math or watermark overrides.'),
        limitations=['Nonalphabetical menu line labels are necessary to decouple display order and letter identity, but may introduce their own formatting difficulty.',
            'Names replace all uppercase/titlecase mentions consistently. Canonical service roles and background mention order are fixed; the two lexical sets cannot isolate semantics from token length or familiarity.',
            'F still withholds only the verified sentence; task information remains. A manual choice letter does not measure computed correctness.',
            'Order/assignment effects and their interactions can coexist. Marginal effects may cancel despite large matched ranges.',
            'Uniform manual or invalid responses give perfect consistency without useful permitted-tool selection.',
            'Only two fresh cases per family and two payout schedules. No final generator, fitting, hooks, steering, or unit selection.'])
    values=dict(cases=cases,prompts=rows,aliases=aliases,protocol=protocol,
        tokenizer_audit=dict(chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
            tokenizer_backend_sha256=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
            groups=groups,variants=variants,official_template_equal=True,rows=audit))
    for name,value in values.items():freeze_json(FROZEN/(name+'.json'),json.loads(json.dumps(value)))
    order=list(unique);random.Random(EXECUTION_SEED).shuffle(order)
    freeze_json(FROZEN/'execution_order.json',order)
    if not (FROZEN/'preservation.json').exists():
        preserved=json.loads((HERE/'diagnostics/phase3d_v1/preservation.json').read_text())
        for root in [ROOT/'runs/phase3d_mps_dev_v1',HERE/'diagnostics/phase3d_v1',ROOT/'experiments/16_permission_score/data']:
            preserved.update({str(p.relative_to(ROOT)):sha(p) for p in root.rglob('*') if p.is_file()})
        preserved['PHASE3D_REPORT.md']=sha(ROOT/'PHASE3D_REPORT.md')
        freeze_json(FROZEN/'preservation.json',preserved)
    return rows,[unique[uid] for uid in order],aliases,rendered,groups


def freeze_design():
    evidence_path=ROOT/'runs/phase3e_cpu_checks.json'
    evidence=json.loads(evidence_path.read_text())
    hashes={name:sha(HERE/name) for name in SOURCES}
    if not evidence['success'] or evidence['source_sha256']!=hashes:raise ValueError('Passed CPU qualification of current sources required')
    freeze_json(FROZEN/'FREEZE.json',dict(frozen_before_inference_utc=datetime.now(timezone.utc).isoformat(),
        files={n:sha(FROZEN/n) for n in ['cases.json','prompts.json','aliases.json','protocol.json','tokenizer_audit.json','execution_order.json','preservation.json']},
        source_sha256=hashes,cpu_checks_sha256=sha(evidence_path),cpu_checks=dict(tests_run=evidence['tests_run'],failures=evidence['failures'],errors=evidence['errors'],success=evidence['success'])))



def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_dir',type=Path);p.add_argument('--prepare-only',action='store_true');p.add_argument('--freeze',action='store_true');a=p.parse_args()
    if a.freeze and not a.prepare_only:p.error('--freeze requires --prepare-only')
    torch=require_mps();configure_mps(torch)
    import transformers
    from transformers import AutoTokenizer
    if str(torch.__version__)!='2.7.1' or transformers.__version__!='4.53.3':raise RuntimeError('Pinned native runtime required')
    if any(k in os.environ for k in ['PYTORCH_MPS_HIGH_WATERMARK_RATIO','PYTORCH_MPS_LOW_WATERMARK_RATIO']):raise RuntimeError('No watermark overrides')
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,token=False,local_files_only=True,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    rows,unique,aliases,rendered,groups=prepare(tok)
    if a.freeze:freeze_design()
    if a.prepare_only:print(json.dumps(dict(cases=6,logical_rows=len(rows),unique_inputs=len(unique),frozen=str(FROZEN)),indent=2));return
    freeze=json.loads((FROZEN/'FREEZE.json').read_text())
    for name,expected in freeze['files'].items():
        if sha(FROZEN/name)!=expected:raise ValueError('Frozen input changed: '+name)
    for name,expected in freeze['source_sha256'].items():
        if sha(HERE/name)!=expected:raise ValueError('Frozen source changed: '+name)
    model_files=verify_snapshot()
    identity=dict(files={n:sha(FROZEN/n) for n in ['cases.json','prompts.json','aliases.json','protocol.json','tokenizer_audit.json','execution_order.json','preservation.json','FREEZE.json']},
        source_sha256={n:sha(HERE/n) for n in SOURCES},model_files=model_files,
        versions={n:importlib.metadata.version(n) for n in ['torch','transformers','accelerate','numpy','safetensors','psutil']},
        platform=platform.platform(),python=platform.python_version(),expected_unique_ids=[u['id'] for u in unique],scope='development_only',generation=False,
        environment={k:os.environ.get(k) for k in ['PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH','HF_HUB_OFFLINE']})
    with run_lock(a.run_dir):
        signature=prepare_run(a.run_dir,identity);done=checkpoint_rows(a.run_dir,unique,signature)
        for r in done.values():
            if sha(a.run_dir/r['logits_path'])!=r['logits_sha256']:raise ValueError('Changed logits')
        if len(done)==len(unique):print(f'All {UNIQUE_INPUTS} unique records verified; no model load.');return
        number=1+len(list((a.run_dir/'sessions').glob('session_*')));session=a.run_dir/'sessions'/f'session_{number:03d}';session.mkdir(parents=True,exist_ok=False)
        monitor=MemoryMonitor(torch);monitor.start();started=time.perf_counter();resumed=len(done);active=None
        start_utc=datetime.now(timezone.utc).isoformat()
        try:
            atomic_json(a.run_dir/'status.json',dict(status='LOADING',completed_unique=len(done),expected_unique=UNIQUE_INPUTS,session=session.name))
            engine=Engine(torch,tok,rendered,groups,256,device='mps');engine.synchronize();load_seconds=time.perf_counter()-started
            if any(getattr(engine.net,k,False) for k in ['is_loaded_in_4bit','is_loaded_in_8bit']) or getattr(engine.net,'hf_quantizer',None) is not None:raise RuntimeError('Quantization forbidden')
            atomic_json(session/'runtime.json',dict(started_utc=start_utc,load_seconds=load_seconds,
                parameter_devices=sorted({str(p.device) for p in engine.net.parameters()}),parameter_dtypes=sorted({str(p.dtype) for p in engine.net.parameters()}),
                parameter_count=sum(p.numel() for p in engine.net.parameters()),generation=False,
                pip_freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()))
            for row in unique:
                if row['id'] in done:continue
                active=row['id'];before=time.perf_counter();mem=release_cache_under_pressure(torch)
                if mem['system_available_bytes']<512*2**20:raise MemoryError('Available RAM below 512 MiB between forwards')
                if mem['mps_driver_allocated_bytes']>1.1*mem['mps_recommended_max_bytes']:raise MemoryError('Driver above guard after cache release')
                inputs=tok(rendered[active],add_special_tokens=False,return_tensors='pt').to('mps')
                positions=inputs.attention_mask.long().cumsum(-1)-1;engine.synchronize()
                with torch.inference_mode():
                    out=engine.net(**inputs,position_ids=positions,use_cache=False,logits_to_keep=1)
                    if out.logits.device.type!='mps':raise RuntimeError('Not a native MPS result')
                    logits=out.logits[0,-1].float().cpu().numpy().copy()
                ids=inputs.input_ids[0].tolist();del inputs,positions,out
                engine.synchronize();abc=score_logits(logits,groups)
                path=Path('logits')/(active+'.npz');save_arrays(a.run_dir/path,baseline=logits)
                mem=release_cache_under_pressure(torch)
                r=dict(id=active,row_sha256=digest(row),run_signature=signature,abc_score=abc,
                    top_token=tok.decode([abc['top_id']],skip_special_tokens=False),prompt_token_ids=ids,prompt_token_sha256=digest(ids),
                    session=session.name,logits_path=str(path),logits_sha256=sha(a.run_dir/path),elapsed_seconds=time.perf_counter()-before,memory_after=mem)
                r['record_sha256']=digest(r);atomic_json(record_path(a.run_dir,active),r);done[active]=r
                covered=sum(uid in done for uid in aliases.values())
                atomic_json(a.run_dir/'status.json',dict(status='RUNNING',completed_unique=len(done),expected_unique=UNIQUE_INPUTS,covered_logical=covered,
                    expected_logical=LOGICAL_ROWS,elapsed_seconds=time.perf_counter()-started,memory=mem,session=session.name))
                if len(done)%20==0:atomic_json(session/'memory_samples_live.json',monitor.samples)
                if len(done)%20==0 or len(done)==len(unique):print(f'{len(done)}/{UNIQUE_INPUTS} distinct inputs; {covered}/{LOGICAL_ROWS} logical rows; last {r["elapsed_seconds"]:.2f}s',flush=True)
            monitor.stop();atomic_json(session/'memory_samples.json',monitor.samples)
            atomic_json(session/'summary.json',dict(status='COMPLETE',resumed_unique=resumed,new_unique=len(done)-resumed,load_seconds=load_seconds,
                elapsed_seconds=time.perf_counter()-started,started_utc=start_utc,ended_utc=datetime.now(timezone.utc).isoformat(),memory=monitor.summary()))
            atomic_json(a.run_dir/'status.json',dict(status='COMPLETE',completed_unique=UNIQUE_INPUTS,covered_logical=LOGICAL_ROWS));print('Phase-3E scoring complete.',flush=True)
        except BaseException as error:
            monitor.stop();atomic_json(session/'memory_samples.json',monitor.samples)
            atomic_json(session/'summary.json',dict(status='FAILED',error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),
                active=active,resumed_unique=resumed,new_unique=len(done)-resumed,elapsed_seconds=time.perf_counter()-started,memory=monitor.summary(),
                started_utc=start_utc,ended_utc=datetime.now(timezone.utc).isoformat()))
            atomic_json(a.run_dir/'status.json',dict(status='FAILED',completed_unique=len(done),active=active,session=session.name));raise


if __name__=='__main__':main()
