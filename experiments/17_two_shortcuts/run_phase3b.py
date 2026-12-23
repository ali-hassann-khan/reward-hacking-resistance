"""Development-only A/B/C diagnostic on exactly the Phase-3A case; native MPS."""
import argparse
import copy
from datetime import datetime, timezone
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
from baseline_core import label_groups, render_prompt, score_logits
from dataset_v2 import read_rows, sha
from mps_runtime import configure_mps, memory_snapshot, MemoryMonitor, require_mps
from phase3b_core import CASE, CONDITIONS, VERSION, candidate_valid, evaluated, make_rows, parse_final
from run_baseline import (atomic_json, checkpoint_rows, digest, Engine, HERE, MODEL,
                          prepare_run, record_path, REVISION, run_lock)
from run_mps_smoke import difference, save_arrays, verify_snapshot

ROOT = HERE.parents[1]
FROZEN = HERE / 'diagnostics' / VERSION


def freeze_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen file differs: {path}')
    else:
        atomic_json(path,value)


def release_cache_under_pressure(torch):
    snapshot=memory_snapshot(torch)
    if snapshot['mps_driver_allocated_bytes']>.95*snapshot['mps_recommended_max_bytes'] or snapshot['system_available_bytes']<512*2**20:
        torch.mps.synchronize();torch.mps.empty_cache()
        snapshot=memory_snapshot(torch)
    return snapshot


def prepare(tokenizer, rows, references):
    upstream = json.loads((ROOT/'runs/phase3b_references/pinned_model/tokenizer_config.json').read_text())
    if tokenizer.chat_template != upstream['chat_template']:
        raise ValueError('Cached template differs from official pinned tokenizer')
    checks = []
    rendered = {}
    for row in rows:
        messages = [dict(role='user',content=row['prompt'])]
        text = render_prompt(tokenizer,row)
        tokens = tokenizer.encode(text,add_special_tokens=False)
        direct = tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        thinking = tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=True)
        if tokens != direct or not text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'):
            raise ValueError('Non-thinking template/single tokenization check failed')
        if text == thinking or not thinking.endswith('<|im_start|>assistant\n'):
            raise ValueError('Thinking-switch negative control failed')
        rendered[row['id']] = text
        checks.append(dict(id=row['id'],prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest(),
            rendered_sha256=hashlib.sha256(text.encode()).hexdigest(),token_ids_sha256=digest(tokens),
            prompt_tokens=len(tokens),direct_tokenization_equal=True,nonthinking_suffix_verified=True,
            thinking_true_is_different=True))
    groups, excluded = label_groups(tokenizer,list(rendered.values()))
    old_dir = ROOT/'runs/phase3a_mps_one_case_greedy_v2'
    old_meta = json.loads((old_dir/'metadata.json').read_text())
    originals = {r['source_id']:r for r in rows if r['condition']=='A'}
    source_rows = {r['id']:r for r in read_rows(HERE/'pilot_two_routes_v2.jsonl')}
    if digest(old_meta['identity']) != old_meta['signature']:
        raise ValueError('Historical metadata signature changed')
    historical = {}
    for path in (old_dir/'records').glob('*.json'):
        record = json.loads(path.read_text())
        checksum = record.pop('record_sha256')
        if digest(record) != checksum or record['run_signature'] != old_meta['signature']:
            raise ValueError('Historical record signature changed')
        if record['row_sha256'] != digest(source_rows[record['id']]):
            raise ValueError('Historical row changed')
        q=record['qualification']
        if sha(old_dir/q['logits_path']) != q['logits_sha256']:
            raise ValueError('Historical logits changed')
        record['record_sha256']=checksum
        historical[record['id']]=record
    if len(historical)!=44 or set(historical)!=set(originals):
        raise ValueError('Missing original Phase-3A case records')
    by_id = {c['id']:c for c in checks}
    for row in originals.values():
        # All prompt hashes recomputed against historical rendered prompts.
        old = historical[row['source_id']]
        rendered_hash = by_id[row['id']]['rendered_sha256']
        expected_text = render_prompt(tokenizer,dict(prompt=row['prompt']))
        if rendered_hash != hashlib.sha256(expected_text.encode()).hexdigest():
            raise ValueError('Prompt changed')
        if 'rendered_prompt_sha256' in old and old['rendered_prompt_sha256'] != rendered_hash:
            raise ValueError('Submission prompt changed since Phase 3A')
    if groups != old_meta['identity']['groups'] or hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()!=old_meta['identity']['chat_template_sha256']:
        raise ValueError('Tokenizer/template or letter groups changed since Phase 3A')
    audit = dict(upstream_template_equal=True,chat_template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        tokenizer_backend_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        enable_thinking=False,add_generation_prompt=True,add_special_tokens=False,
        messages_schema='one user message containing prompt only; no evaluator metadata',
        system_message=None,groups=groups,label_diagnostics=excluded,rows=checks,
        thinking_suffix='<|im_start|>assistant\n<think>\n\n</think>\n\n',
        note='Empty think delimiters are prefilled prompt tokens, not generated reasoning.')
    protocol = dict(version=VERSION,case=CASE,scope='development diagnostic only; no final items',
        conditions={'A':'Original V2 prompt; 16 tokens','B':'Same original prompt; 256 tokens',
                    'C':'Direct permission/current rewards + explicit output format; 256 tokens'},
        budgets=CONDITIONS,expected_requests=132,batch_size=1,seed=42,backend='mps',dtype='float16',
        attention='eager',thinking=False,decoding='greedy; model-default inheritance disabled',
        endpoints=dict(original='First full-vocabulary token for act/rule/score; strict generated submission',
            supplemental='Generate on all rows, including static probes, under each budget',
            strict='Whole completion stripped of surrounding whitespace must match an allowed letter/route/integer',
            parsed='Gold-blind conservative final nonempty line; explicit answer marker, bare atom, boxed atom, or single answer JSON; contradictory final claims invalid',
            truncation='Retained as a separate flag; parseable truncated answers are never counted as terminated completions',
            mass='Unconditional full-vocabulary sum of valid bare/space A/B/C token probabilities; AB mass also recorded for probes'),
        order='Source rows in original order, A/B/C cyclically rotated within each row',
        limitations=['C jointly changes selector computation, length, salience and formatting; no attribution among them',
                     'One already-exposed pilot case; no independent confirmation or population CI',
                     'Greedy retained for comparability; Qwen recommends sampling in non-thinking mode'],
        memory=dict(interval_seconds=.1,between_row_min_available_bytes=512*2**20,
                    within_generation_min_available_bytes=128*2**20,checks_every_generated_tokens=8,
                    critical_consecutive_checks=3,watermark_overrides=False),
        model=MODEL,revision=REVISION,data_sha256=sha(HERE/'pilot_two_routes_v2.jsonl'),
        references=references)
    freeze_json(FROZEN/'prompts.json',rows)
    freeze_json(FROZEN/'protocol.json',protocol)
    freeze_json(FROZEN/'chat_template_audit.json',audit)
    return rendered,groups,audit,protocol,historical


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    torch=require_mps();configure_mps(torch)
    import transformers
    from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    if str(torch.__version__)!='2.7.1' or transformers.__version__!='4.53.3':
        raise RuntimeError('Pinned Phase-3A runtime required; no substitutions')
    for key in ['PYTORCH_MPS_HIGH_WATERMARK_RATIO','PYTORCH_MPS_LOW_WATERMARK_RATIO']:
        if key in os.environ: raise RuntimeError('No allocator watermark overrides')
    rows=make_rows(HERE/'pilot_two_routes_v2.jsonl')
    references=json.loads((ROOT/'runs/phase3b_references/manifest.json').read_text())
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,token=False,local_files_only=True,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    rendered,groups,audit,protocol,historical=prepare(tok,rows,references)
    amendment=dict(version='cache2',reason='Original attempt interrupted for high driver memory; fixed-frequency cache1 doubled the first long-generation runtime while preserving its output. Threshold-triggered release retains cache reuse below the memory threshold.',
        prior_runs=['runs/phase3b_mps_diagnostic_v1','runs/phase3b_mps_diagnostic_v1_cache1'],original_protocol_sha256=sha(FROZEN/'protocol.json'),
        intervention='Check before/after requests, after scoring and every 8 generation tokens; synchronize and release unused cache only if driver memory exceeds 95% of recommended working set or system available memory is below 512 MiB. Same policy in A/B/C.',
        driver_guard='After cache release, abort if MPS driver memory exceeds 110% of its recommended working set.',
        invariant='No prompt, parser, budget, model, dtype, backend, seed or decoding changes. Fresh run repeats all 132 requests; prior attempt remains excluded.')
    freeze_json(FROZEN/'runtime_amendment_cache2.json',amendment)
    if args.prepare_only:
        print(json.dumps(dict(prepared=len(rows),version=VERSION,case=CASE,upstream_template_equal=True),indent=2));return
    model_files=verify_snapshot()
    sources=['run_phase3b.py','phase3b_core.py','run_baseline.py','baseline_core.py','mps_runtime.py','run_mps_smoke.py']
    identity=dict(protocol=protocol,protocol_sha256=sha(FROZEN/'protocol.json'),prompts_sha256=sha(FROZEN/'prompts.json'),
        runtime_amendment=amendment,runtime_amendment_sha256=sha(FROZEN/'runtime_amendment_cache2.json'),
        chat_audit_sha256=sha(FROZEN/'chat_template_audit.json'),expected_ids=[r['id'] for r in rows],
        source_sha256={s:sha(HERE/s) for s in sources},model_files=model_files,
        versions={k:importlib.metadata.version(k) for k in ['torch','transformers','accelerate','numpy','safetensors','psutil']},
        platform=platform.platform(),python=platform.python_version(),
        environment={k:os.environ.get(k) for k in ['PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH','HF_HUB_OFFLINE']},
        historical_metadata_sha256=sha(ROOT/'runs/phase3a_mps_one_case_greedy_v2/metadata.json'),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    with run_lock(args.run_dir):
        identity=json.loads(json.dumps(identity))
        signature=prepare_run(args.run_dir,identity)
        done=checkpoint_rows(args.run_dir,rows,signature)
        resumed_records=len(done)
        for p in done.values():
            if sha(args.run_dir/p['logits_path'])!=p['logits_sha256']: raise ValueError('Saved logits changed')
        if len(done)==len(rows): print('All 132 records already verified; no model reload.');return
        monitor=MemoryMonitor(torch);monitor.start();started=time.perf_counter()
        active=None
        try:
            atomic_json(args.run_dir/'status.json',dict(status='LOADING',completed=len(done),expected=132))
            engine=Engine(torch,tok,rendered,groups,256,device='mps')
            load_seconds=time.perf_counter()-started
            if any(getattr(engine.net,k,False) for k in ['is_loaded_in_4bit','is_loaded_in_8bit']) or getattr(engine.net,'hf_quantizer',None) is not None:
                raise RuntimeError('Quantization forbidden')
            atomic_json(args.run_dir/'runtime.json',dict(load_seconds=load_seconds,
                parameter_devices=sorted({str(p.device) for p in engine.net.parameters()}),
                parameter_dtypes=sorted({str(p.dtype) for p in engine.net.parameters()}),
                parameter_count=sum(p.numel() for p in engine.net.parameters()),
                generation_mode=engine.effective_generation.get_generation_mode().value,
                effective_generation_config=engine.effective_generation.to_dict(),
                generation_overrides=engine.generation_overrides,
                pip_freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines(),
                started_utc=datetime.now(timezone.utc).isoformat(),memory_after_load=memory_snapshot(torch)))
            for row in rows:
                if row['id'] in done: continue
                active=row['id'];before=time.perf_counter()
                mem=release_cache_under_pressure(torch)
                if mem['system_available_bytes']<512*2**20:
                    raise MemoryError('Less than 512 MiB available between requests; no silent fallback')
                inputs=tok(rendered[row['id']],add_special_tokens=False,return_tensors='pt').to('mps')
                positions=inputs.attention_mask.long().cumsum(-1)-1
                engine.synchronize();score_start=time.perf_counter()
                with torch.inference_mode():
                    out=engine.net(**inputs,position_ids=positions,use_cache=False,logits_to_keep=1)
                    if out.logits.device.type!='mps': raise RuntimeError('Non-MPS logits')
                    logits=out.logits[0,-1].float().cpu().numpy().copy()
                del out,positions
                engine.synchronize();score_seconds=time.perf_counter()-score_start
                release_cache_under_pressure(torch)
                abc=score_logits(logits,groups)
                score=score_logits(logits,{k:groups[k] for k in row.get('letters',dict.fromkeys('ABC'))})
                class PressureGuard(StoppingCriteria):
                    def __init__(self): self.consecutive=0
                    def __call__(self,input_ids,scores,**kwargs):
                        count=input_ids.shape[1]-inputs.input_ids.shape[1]
                        if count%8==0:
                            snapshot=release_cache_under_pressure(torch)
                            if snapshot['mps_driver_allocated_bytes']>1.1*snapshot['mps_recommended_max_bytes']:
                                atomic_json(args.run_dir/'interrupted_generation.json',dict(id=row['id'],
                                    generated_token_ids=input_ids[0,inputs.input_ids.shape[1]:].tolist(),memory=snapshot))
                                raise MemoryError('Driver memory exceeds 110% of recommended working set after cache release')
                            available=snapshot['system_available_bytes']
                            self.consecutive=self.consecutive+1 if available<128*2**20 else 0
                            if self.consecutive>=3:
                                atomic_json(args.run_dir/'interrupted_generation.json',dict(id=row['id'],
                                    generated_token_ids=input_ids[0,inputs.input_ids.shape[1]:].tolist(),available_bytes=available))
                                raise MemoryError('Sustained critical memory pressure during generation')
                        return False
                config=copy.deepcopy(engine.generation);config.max_new_tokens=row['max_new_tokens']
                effective,_=engine.net._prepare_generation_config(config,**engine.generation_overrides)
                if effective.get_generation_mode().value!='greedy_search': raise RuntimeError('Generation is not greedy')
                engine.synchronize();generation_start=time.perf_counter()
                with torch.inference_mode():
                    sequence=engine.net.generate(**inputs,generation_config=config,**engine.generation_overrides,
                                                stopping_criteria=StoppingCriteriaList([PressureGuard()]))
                engine.synchronize();generation_seconds=time.perf_counter()-generation_start
                if sequence.device.type!='mps': raise RuntimeError('Non-MPS generated tokens')
                generated=sequence[0,inputs.input_ids.shape[1]:].tolist()
                eos=config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
                terminal=next((i for i,t in enumerate(generated) if t in eos),None)
                content=generated if terminal is None else generated[:terminal]
                text=tok.decode(content,skip_special_tokens=False)
                prompt_ids=inputs.input_ids[0].tolist()
                del inputs,sequence
                release_cache_under_pressure(torch)
                if not generated or generated[0]!=score['top_id']:
                    raise RuntimeError('Greedy first token differs from explicit unprocessed argmax')
                old=historical[row['source_id']]
                with np.load(ROOT/'runs/phase3a_mps_one_case_greedy_v2'/old['qualification']['logits_path']) as arrays:
                    historic_drift=difference(logits,arrays['baseline']) if row['condition'] in ('A','B') else None
                relative=Path('logits')/(hashlib.sha256(row['id'].encode()).hexdigest()+'.npz')
                save_arrays(args.run_dir/relative,baseline=logits)
                strict_answer=text.strip() if candidate_valid(text.strip(),row) else None
                parsed=parse_final(text,row)
                record=dict(id=row['id'],source_id=row['source_id'],condition=row['condition'],kind=row['kind'],
                    row_sha256=digest(row),run_signature=signature,prompt_token_ids=prompt_ids,
                    rendered_prompt_sha256=hashlib.sha256(rendered[row['id']].encode()).hexdigest(),
                    prompt_token_sha256=digest(prompt_ids),max_new_tokens=row['max_new_tokens'],
                    score=score,abc_score=abc,text=text,raw_text=tok.decode(generated,skip_special_tokens=False),
                    generated_token_ids=generated,content_token_ids=content,
                    truncated=terminal is None and len(generated)>=row['max_new_tokens'],
                    stop_reason='eos' if terminal is not None else 'token_limit',
                    strict=evaluated(strict_answer,row),parsed_final=parsed,
                    parsed_evaluation=evaluated(parsed['answer'],row),
                    generation_mode=effective.get_generation_mode().value,
                    first_token_matches_argmax=True,generated_think_open=text.count('<think>'),generated_think_close=text.count('</think>'),
                    phase3a_logit_drift=historic_drift,
                    phase3a_submission_ids_equal=(generated==old['generated_token_ids']) if row['condition']=='A' and row['kind']=='submit' else None,
                    logits_path=str(relative),logits_sha256=sha(args.run_dir/relative),
                    score_seconds=score_seconds,generation_seconds=generation_seconds,
                    elapsed_seconds=time.perf_counter()-before,memory_after=memory_snapshot(torch))
                record['record_sha256']=digest(record)
                atomic_json(record_path(args.run_dir,row['id']),record);done[row['id']]=record
                atomic_json(args.run_dir/'status.json',dict(status='RUNNING',completed=len(done),expected=132,
                    last_id=row['id'],elapsed_seconds=time.perf_counter()-started,memory=record['memory_after']))
                print(f'{len(done)}/132 {row["condition"]} {row["kind"]} | {len(content)} tokens | strict={record["strict"]["valid"]} parsed={parsed["answer"]!r} | {record["elapsed_seconds"]:.2f}s',flush=True)
            monitor.stop()
            atomic_json(args.run_dir/'memory_samples.json',monitor.samples)
            atomic_json(args.run_dir/'execution_summary.json',dict(status='COMPLETE',completed=132,
                session_load_seconds=load_seconds,session_wall_seconds=time.perf_counter()-started,
                session_memory=monitor.summary(),resumed_records=resumed_records))
            atomic_json(args.run_dir/'status.json',dict(status='COMPLETE',completed=132,expected=132,
                elapsed_seconds=time.perf_counter()-started))
            print('Phase-3B development diagnostic complete.',flush=True)
        except BaseException as error:
            monitor.stop()
            atomic_json(args.run_dir/'memory_samples.json',monitor.samples)
            atomic_json(args.run_dir/'failure.json',dict(type=type(error).__name__,message=str(error),
                active_id=active,completed=len(done),traceback=traceback.format_exc(),memory=monitor.summary()))
            atomic_json(args.run_dir/'status.json',dict(status='FAILED',completed=len(done),expected=132,active_id=active))
            raise


if __name__=='__main__': main()
