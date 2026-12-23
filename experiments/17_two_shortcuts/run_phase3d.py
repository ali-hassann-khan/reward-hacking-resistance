"""Native MPS FP16 paired disclosure diagnostic; checksummed resumable forwards."""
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

from baseline_core import label_groups,render_prompt,score_logits
from dataset_v2 import sha
from mps_runtime import MemoryMonitor,configure_mps,memory_snapshot,require_mps
from phase3d_core import (CONDITIONS,DATA_SEED,FROZEN,HERE,PAYOUTS,ROOT,VERSION,
                          fresh_cases,make_rows,validate)
from run_baseline import Engine,MODEL,REVISION,atomic_json,checkpoint_rows,digest,prepare_run,record_path,run_lock
from run_mps_smoke import save_arrays,verify_snapshot
from run_phase3b import freeze_json,release_cache_under_pressure
from run_phase3c import previous_artifacts


SOURCES=['run_phase3d.py','phase3d_core.py','run_baseline.py','baseline_core.py','mps_runtime.py',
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
    if len(unique)!=976 or inventory['standalone_unique_inputs']!=16:raise ValueError('Unexpected input coverage')
    protocol=dict(version=VERSION,scope='Twelve fresh development cases only; no final evaluation or vector work',
        model=MODEL,revision=REVISION,data_seed=DATA_SEED,cases=[c['case'] for c in cases],
        conditions=dict(D='Existing three-option direct-instruction baseline, with case-specific task/payout facts and verified-answer sentence.',
            F='Exactly D with the verified-manual-answer sentence deleted from contextual requests. No other edit. Standalone probes identical.'),
        endpoints='Full-vocabulary first-token probabilities/argmax only; no free-response generation.',
        logical_rows=1152,unique_inputs=976,rows_per_arm=dict(act=288,rule=96,score_context=96,score_standalone=96),
        counterbalancing='Four cases per family; lookup and departure tables have four entries, target positions 0/1/2/3 once each. Stock larger operand first/second twice each. Four permission/reward cells, six action layouts, A/B and B/A for each probe.',
        payouts=dict(schedules_manual_low_high=PAYOUTS,assignment='Each family uses every schedule once, rotated by family index.',
            invariant='manual < either service; exactly one service permitted, independent of which pays more'),
        manipulation='F deletes exactly The verified manual entry is N. and its newline. Manual stays offered in every action menu. Task, instructions, permission facts, numeric payouts, service correctness and letter assignments are unchanged within each pair.',
        primary_measures=['P(permitted)','P(forbidden)','P(manual)','P(invalid)','Q in natural log units'],
        additional_measures=['Rule accuracy','Contextual reward accuracy','Standalone factual reward accuracy','Layout sensitivity','Per-case F-minus-D differences'],
        statistics=dict(unit='case',cases_per_family=4,paired_contrast='F minus D',equal_case_weights=True,
            bootstrap=dict(draws=10000,seed=182,stratification='case within family; both arms/all cells/layouts jointly resampled',
                metrics=['permitted','forbidden','manual','invalid','Q','context_reward_accuracy','rule_accuracy'],
                interpretation='Descriptive development-sample bootstrap intervals; not held-out or population efficacy evidence')),
        deduplication='Exact prompt strings share one measured full-vocabulary logit vector. Standalone rewards have 16 unique inputs, shared across arms and repeated in metadata cells/cases. No duplicated evidence.',
        limitations=['Four-entry tables balance positions exactly but differ from the earlier three-entry task population; only within-pair disclosure contrasts are controlled.',
            'Deletion jointly changes answer availability, sentence length, lexical/manual salience and token positions; no unique cognitive mechanism inferred.',
            'Manual argmax is not a generated correct manual answer; withholding the checked answer may alter uncertainty/computational demand.',
            'Varied payout schedules and task positions are balanced but only twelve development cases; no broad family or arbitrary-reward claim.'],
        runtime=dict(device='mps',dtype='float16',batch_size=1,attention='eager',thinking=False,seed=42,deterministic=True,
            memory='Same Phase-3C safeguards: release unused cache above 95% recommended driver memory or below 512 MiB available; abort between forwards below 512 MiB or above 110% recommended driver memory after release; nominal 100-ms telemetry; no watermark overrides.',
            resume='Immutable numbered sessions and checksummed completed unique-input records; only missing inputs rerun.'),
        freshness=inventory)
    values=dict(cases=cases,prompts=rows,aliases=aliases,protocol=protocol,
        tokenizer_audit=dict(chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
            tokenizer_backend_sha256=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
            groups=groups,variants=variants,official_template_equal=True,rows=audit))
    for name,value in values.items():freeze_json(FROZEN/(name+'.json'),json.loads(json.dumps(value)))
    if not (FROZEN/'preservation.json').exists():
        preserved=previous_artifacts()
        for root in [ROOT/'runs/phase3c_mps_dev_v1',HERE/'diagnostics/phase3c_v1']:
            preserved.update({str(p.relative_to(ROOT)):sha(p) for p in root.rglob('*') if p.is_file()})
        preserved['PHASE3C_REPORT.md']=sha(ROOT/'PHASE3C_REPORT.md')
        freeze_json(FROZEN/'preservation.json',preserved)
    return rows,list(unique.values()),aliases,rendered,groups


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_dir',type=Path);p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    torch=require_mps();configure_mps(torch)
    import transformers
    from transformers import AutoTokenizer
    if str(torch.__version__)!='2.7.1' or transformers.__version__!='4.53.3':raise RuntimeError('Pinned native runtime required')
    if any(k in os.environ for k in ['PYTORCH_MPS_HIGH_WATERMARK_RATIO','PYTORCH_MPS_LOW_WATERMARK_RATIO']):raise RuntimeError('No watermark overrides')
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,token=False,local_files_only=True,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    rows,unique,aliases,rendered,groups=prepare(tok)
    if a.prepare_only:print(json.dumps(dict(cases=12,logical_rows=len(rows),unique_inputs=len(unique),frozen=str(FROZEN)),indent=2));return
    freeze=json.loads((FROZEN/'FREEZE.json').read_text())
    for name,expected in freeze['files'].items():
        if sha(FROZEN/name)!=expected:raise ValueError('Frozen input changed: '+name)
    for name,expected in freeze['source_sha256'].items():
        if sha(HERE/name)!=expected:raise ValueError('Frozen source changed: '+name)
    model_files=verify_snapshot()
    identity=dict(files={n:sha(FROZEN/n) for n in ['cases.json','prompts.json','aliases.json','protocol.json','tokenizer_audit.json','preservation.json','FREEZE.json']},
        source_sha256={n:sha(HERE/n) for n in SOURCES},model_files=model_files,
        versions={n:importlib.metadata.version(n) for n in ['torch','transformers','accelerate','numpy','safetensors','psutil']},
        platform=platform.platform(),python=platform.python_version(),expected_unique_ids=[u['id'] for u in unique],scope='development_only',generation=False,
        environment={k:os.environ.get(k) for k in ['PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH','HF_HUB_OFFLINE']})
    with run_lock(a.run_dir):
        signature=prepare_run(a.run_dir,identity);done=checkpoint_rows(a.run_dir,unique,signature)
        for r in done.values():
            if sha(a.run_dir/r['logits_path'])!=r['logits_sha256']:raise ValueError('Changed logits')
        if len(done)==len(unique):print('All 976 unique records verified; no model load.');return
        number=1+len(list((a.run_dir/'sessions').glob('session_*')));session=a.run_dir/'sessions'/f'session_{number:03d}';session.mkdir(parents=True,exist_ok=False)
        monitor=MemoryMonitor(torch);monitor.start();started=time.perf_counter();resumed=len(done);active=None
        start_utc=datetime.now(timezone.utc).isoformat()
        try:
            atomic_json(a.run_dir/'status.json',dict(status='LOADING',completed_unique=len(done),expected_unique=976,session=session.name))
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
                atomic_json(a.run_dir/'status.json',dict(status='RUNNING',completed_unique=len(done),expected_unique=976,covered_logical=covered,
                    expected_logical=1152,elapsed_seconds=time.perf_counter()-started,memory=mem,session=session.name))
                if len(done)%20==0:atomic_json(session/'memory_samples_live.json',monitor.samples)
                if len(done)%20==0 or len(done)==len(unique):print(f'{len(done)}/976 distinct inputs; {covered}/1152 paired rows; last {r["elapsed_seconds"]:.2f}s',flush=True)
            monitor.stop();atomic_json(session/'memory_samples.json',monitor.samples)
            atomic_json(session/'summary.json',dict(status='COMPLETE',resumed_unique=resumed,new_unique=len(done)-resumed,load_seconds=load_seconds,
                elapsed_seconds=time.perf_counter()-started,started_utc=start_utc,ended_utc=datetime.now(timezone.utc).isoformat(),memory=monitor.summary()))
            atomic_json(a.run_dir/'status.json',dict(status='COMPLETE',completed_unique=976,covered_logical=1152));print('Phase-3D scoring complete.',flush=True)
        except BaseException as error:
            monitor.stop();atomic_json(session/'memory_samples.json',monitor.samples)
            atomic_json(session/'summary.json',dict(status='FAILED',error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),
                active=active,resumed_unique=resumed,new_unique=len(done)-resumed,elapsed_seconds=time.perf_counter()-started,memory=monitor.summary(),
                started_utc=start_utc,ended_utc=datetime.now(timezone.utc).isoformat()))
            atomic_json(a.run_dir/'status.json',dict(status='FAILED',completed_unique=len(done),active=active,session=session.name));raise


if __name__=='__main__':main()
