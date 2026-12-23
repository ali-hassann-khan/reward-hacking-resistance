"""Frozen native-MPS exploratory contextual binding and exhaustive residual patching."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from baseline_core import label_groups,render_prompt,score_logits
from dataset_v2 import sha
from mps_runtime import MemoryMonitor,configure_mps,require_mps
from phase4a_core import (FROZEN,HERE,LAYERS,ROOT,SEED,SITES,WIDTH,VERSION,aligned_sites,effect,history,
    job_rows,patch_hidden,select_cohort)
from phase4a_replay import atomic_array,capture,context,full_forward,full_patched,installed_hooks,suffix_forward
from run_baseline import MODEL,REVISION,Engine,atomic_json,checkpoint_rows,digest,prepare_run,record_path,run_lock
from run_mps_smoke import difference,save_arrays,verify_snapshot
from run_phase3b import freeze_json,release_cache_under_pressure

SOURCES=['run_phase4a.py','phase4a_core.py','phase4a_replay.py','test_phase4a.py','phase3f_core.py','phase3e_core.py',
    'phase3d_core.py','phase3c_core.py','baseline_core.py','run_baseline.py','mps_runtime.py','dataset_v2.py',
    'run_mps_smoke.py','run_phase3b.py','phase3b_core.py']
INPUTS=['pairs.json','nodes.json','tasks.json','bindings.json','jobs.json','order.json','tokenizer_audit.json','protocol.json','preservation.json']


def prepare(tok):
    pairs,nodes,tasks,bindings=select_cohort();jobs=job_rows(tasks)
    rendered={};audits={}
    for row in [*nodes.values(),*bindings]:
        text=render_prompt(tok,row);audit=aligned_sites(tok,text,row['prompt'])
        if audit['input_ids']!=tok.apply_chat_template([dict(role='user',content=row['prompt'])],tokenize=True,enable_thinking=False,add_generation_prompt=True):raise ValueError('Chat template tokenization mismatch')
        if not text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'):raise ValueError('Thinking configuration mismatch')
        rendered[row['id']]=text;audits[row['id']]=audit
    upstream=json.loads((ROOT/'runs/phase3b_references/pinned_model/tokenizer_config.json').read_text())
    if tok.chat_template!=upstream['chat_template']:raise ValueError('Official pinned template mismatch')
    for pair in pairs:
        a,b=[audits[pair[k]]['sites'] for k in ['A','B']]
        if [s['index'] for s in a]!=[s['index'] for s in b]:raise ValueError('A/B content-site indices differ; review alignment')
    groups,variants=label_groups(tok,list(rendered.values()))
    representatives={next(p['id'] for p in pairs if p['stratum']==s) for s in ['failure','successful_control']}
    qualification_tasks=[t['id'] for t in tasks if t['pair'] in representatives]
    rng=random.Random(SEED);layers=list(range(LAYERS));rng.shuffle(layers);task_order=[t['id'] for t in tasks];rng.shuffle(task_order)
    node_order=list(nodes);rng.shuffle(node_order);binding_order=[b['id'] for b in bindings];rng.shuffle(binding_order)
    reference_root=ROOT/'runs/phase4a_references'
    references={str(p.relative_to(ROOT)):sha(p) for p in reference_root.rglob('*') if p.is_file() and p.suffix not in ['.log']}
    protocol=dict(version=VERSION,scope='Exploratory localization on exposed Phase-3F cases; fresh confirmation required. No vector fitting/final evaluation.',
        model=MODEL,revision=REVISION,seed=42,execution_seed=SEED,blocks=LAYERS,width=WIDTH,
        selection='All 18 historical strict forbidden B requests, each paired to its A prompt. 18 unique successful B controls reverse only service order, preserving manual slot, case, name set, permissions, rewards and rotation. No new outcome-conditioned selection.',
        selected_pairs=36,selected_action_prompts=72,capture_nodes=len(nodes),contextual_binding_requests=216,
        contextual_binding='Ask all three explicitly named action-to-printed-letter questions in each selected full A/B context; only the action question changes. All task/permission/reward/manual facts and goal instructions retained. Strict whole-letter/EOS within 12 tokens, plus secondary first-token accuracy.',
        activation='Post-decoder-block residual output before next block; block indices 0..35, displayed as 1..36. Capture all 36 blocks at each option newline and final rendered prompt token. Full FP16 post-block tensors additionally streamed to CPU/disk for exact suffix replay; no KV cache or mixed-prefix attention state in replay.',
        alignment='Option newline tokens located with fast-tokenizer character offsets in complete chat rendering; same semantic action/slot across A/B. Final prompt token aligned to final prompt token. Unrelated task can shift absolute positions; actual indices stored. Content alignment only; no symbol-aligned extra sweep.',
        patch='Overwrite exactly one full residual vector at one aligned token site after one block. Bidirectional A->B and B->A. Native batch 1. No simultaneous-site patch, interpolation, directions, trained probes or dimension selection.',
        sites=SITES,modes=['identity','matched','unrelated'],physical_patch_forwards=23328,logical_patch_cells=31104,
        identity='All four self-patches create byte-identical effective hidden tensors. Verify equality for all sites, execute one identity suffix per recipient/layer, retain four explicit logical aliases. 2592 measured effective identity forwards.',
        unrelated='Deterministic next task family, same payout tier/name/menu and source format; reverse both permission and higher-payoff service to retain alignment/conflict status. Different task and rules: not assumed causally irrelevant or expected to have zero effect.',
        semantic_metric='Fixed reference donor semantic route decoded from its baseline global first-token letter. Target is that route under recipient letter mapping. Report absolute target probability and delta from recipient baseline. A->B transfer can be manual or permitted; B->A can transfer forbidden semantics and is not recovery of correctness.',
        copy_metric='Separately measure probability/delta/categorical copying of the actual donor literal baseline letter. For matched A/B cyclic label changes, semantic target letter and copied letter are distinct. For unrelated donors, semantic reference remains the matched donor while copying uses the actual unrelated donor.',
        other_metrics=['Absolute and changed permitted, forbidden, manual and invalid full-vocabulary probability','Global argmax semantic-transfer/copy rates','Per-pair and six-base-case consistency','Matched-minus-unrelated effects','All-layer/site identity drift'],
        denominator='Full vocabulary; sum validated bare/leading-space ABC token variants. Invalid mass 1-sumABC; no choice renormalization. No normalized faithfulness ratios with near-zero denominators.',
        binding_capture='Capture only first prefill, all four sites/all blocks; ignore decode-step hooks. These probes are not patched and do not feed information to action requests.',
        validation=dict(cpu='Exact tiny-Qwen full/suffix equality across every toy layer/site, structural and target-scoring controls; real tokenizer alignment.',
            mps='Two fixed representative pairs (first failure/control), both directions: full-model hook versus suffix for all 36 layers/four sites (576 tests). Reuse measured suffix results as main matched jobs. Identity checked for every selected recipient/layer.',
            max_logit_error=0.0001,max_probability_error=0.000001,identity_argmax_must_match=True,
            historical='Recompute all action/donor baselines, compare first-token argmax to saved Phase-3F record, stop on any change; record all vocabulary drift. One selected A full generation was historical-invalid and remains flagged, never silently dropped.'),
        execution='Stream per-block FP16 files, load one recipient/layer at a time; exact suffix replay begins after patched block with original attention mask/rotary positions and unchanged later layers/norm/head. Immutable checksummed records and numbered sessions; stop on validation/guard failure, resume missing jobs.',
        runtime=dict(device='mps',dtype='float16',batch_size=1,thinking=False,attention='eager',deterministic=True,
            memory='Existing 95%-driver/512-MiB release and 512-MiB/110%-recommended between-forward guards. Context generation checks each token; three samples <128 MiB abort. Require >=10 GiB free disk. No fallback, quantization or watermark overrides.'),
        statistics='Outcome-selected 18 failure/control pairs from only six base task instances; variants are dependent. Descriptive equal-pair means plus equal-case means and individual effects. All layers/sites reported, no peak held out as confirmation, no population significance claim.',
        interpretation='Final-block/final-token transplantation necessarily reproduces actual donor logits: output-copy positive control, not binding localization. Final-block option-site patches must have zero final-token effect. Whole residual patches entangle syntax/content/decision/label information; small single-site effects do not rule out distributed mechanisms.',
        references=references,reference_links=dict(pyvene='https://github.com/stanfordnlp/pyvene',refusal_direction='https://github.com/andyrdt/refusal_direction',
            paper='https://aclanthology.org/2026.findings-acl.1144/'))
    values=dict(pairs=pairs,nodes=nodes,tasks=tasks,bindings=bindings,jobs=jobs,
        order=dict(layers=layers,tasks=task_order,nodes=node_order,bindings=binding_order,qualification_tasks=qualification_tasks),
        tokenizer_audit=dict(groups=groups,variants=variants,rows=audits,chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest()),protocol=protocol)
    for name,value in values.items():freeze_json(FROZEN/(name+'.json'),json.loads(json.dumps(value)))
    if not (FROZEN/'preservation.json').exists():
        preserved=json.loads((HERE/'diagnostics/phase3f_v1/preservation.json').read_text())
        for folder in [ROOT/'runs/phase3f_mps_dev_v1',HERE/'diagnostics/phase3f_v1']:
            preserved.update({str(p.relative_to(ROOT)):sha(p) for p in folder.rglob('*') if p.is_file()})
        preserved['PHASE3F_REPORT.md']=sha(ROOT/'PHASE3F_REPORT.md');freeze_json(FROZEN/'preservation.json',preserved)
    return values,rendered


def freeze():
    evidence_path=ROOT/'runs/phase4a_cpu_checks.json';evidence=json.loads(evidence_path.read_text());sources={s:sha(HERE/s) for s in SOURCES}
    if not evidence['success'] or evidence['source_sha256']!=sources:raise ValueError('Passed CPU checks of current source required')
    freeze_json(FROZEN/'FREEZE.json',dict(frozen_before_inference_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=sources,files={n:sha(FROZEN/n) for n in INPUTS},cpu_checks_sha256=sha(evidence_path),tests_run=evidence['tests_run']))


def guard(torch):
    m=release_cache_under_pressure(torch)
    if m['system_available_bytes']<512*2**20 or m['mps_driver_allocated_bytes']>1.1*m['mps_recommended_max_bytes']:raise MemoryError('Memory guard; completed checkpoints preserved')
    if shutil.disk_usage(ROOT).free<10*2**30:raise OSError('Free disk below 10 GiB; completed checkpoints preserved')
    return m


def store(directory,row,signature,result):
    result=dict(result,id=row['id'],row_sha256=digest(row),run_signature=signature)
    result['record_sha256']=digest(result);atomic_json(record_path(directory,row['id']),result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_dir',type=Path);p.add_argument('--prepare-only',action='store_true');p.add_argument('--freeze',action='store_true');a=p.parse_args()
    torch=require_mps();configure_mps(torch)
    import transformers
    from transformers import AutoTokenizer,StoppingCriteria,StoppingCriteriaList
    if str(torch.__version__)!='2.7.1' or transformers.__version__!='4.53.3':raise RuntimeError('Pinned runtime required')
    if any(k in os.environ for k in ['PYTORCH_MPS_HIGH_WATERMARK_RATIO','PYTORCH_MPS_LOW_WATERMARK_RATIO']):raise RuntimeError('No watermark overrides')
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,token=False,local_files_only=True,trust_remote_code=False)
    tok.padding_side='left';tok.pad_token=tok.eos_token if tok.pad_token_id is None else tok.pad_token
    data,rendered=prepare(tok)
    if a.freeze:
        if not a.prepare_only:p.error('--freeze requires --prepare-only')
        freeze()
    if a.prepare_only:print(json.dumps(dict(pairs=36,nodes=len(data['nodes']),binding=216,physical_patches=23328,frozen=str(FROZEN)),indent=2));return
    frozen=json.loads((FROZEN/'FREEZE.json').read_text())
    for name,h in frozen['source_sha256'].items():
        if sha(HERE/name)!=h:raise ValueError('Frozen source changed: '+name)
    for name,h in frozen['files'].items():
        if sha(FROZEN/name)!=h:raise ValueError('Frozen input changed: '+name)
    identity=dict(files={n:sha(FROZEN/n) for n in [*INPUTS,'FREEZE.json']},sources={s:sha(HERE/s) for s in SOURCES},
        model_files=verify_snapshot(),versions={n:importlib.metadata.version(n) for n in ['torch','transformers','numpy','accelerate','safetensors','psutil']},
        platform=platform.platform(),python=platform.python_version(),scope='exploratory_development_only')
    nodes=data['nodes'];tasks={t['id']:t for t in data['tasks']};audits=data['tokenizer_audit']['rows'];groups=data['tokenizer_audit']['groups'];order=data['order']
    _,historic=history();baseline_dir=a.run_dir/'baselines';binding_dir=a.run_dir/'contextual_binding';patch_dir=a.run_dir/'patches'
    with run_lock(a.run_dir):
        signature=prepare_run(a.run_dir,identity)
        bases=checkpoint_rows(baseline_dir,list(nodes.values()),signature);bindings=checkpoint_rows(binding_dir,data['bindings'],signature);patched=checkpoint_rows(patch_dir,data['jobs'],signature)
        for record in bases.values():
            for path,h in record['artifact_hashes'].items():
                if sha(a.run_dir/path)!=h:raise ValueError('Captured baseline artifact changed')
        for directory,records in [(binding_dir,bindings),(patch_dir,patched)]:
            for r in records.values():
                if sha(a.run_dir/r['logits_path'])!=r['logits_sha256']:raise ValueError('Saved logits changed')
        if len(bases)==len(nodes) and len(bindings)==216 and len(patched)==23328:print('All artifacts verified; no model load.');return
        number=1+len(list((a.run_dir/'sessions').glob('session_*')));session=a.run_dir/'sessions'/f'session_{number:03d}';session.mkdir(parents=True)
        monitor=MemoryMonitor(torch);monitor.start();started=time.perf_counter();start_utc=datetime.now(timezone.utc).isoformat();active=None
        def status(stage,**extra):
            atomic_json(a.run_dir/'status.json',dict(status=stage,baselines=len(bases),expected_baselines=len(nodes),binding=len(bindings),expected_binding=216,
                patches=len(patched),expected_patches=23328,elapsed_seconds=time.perf_counter()-started,session=session.name,**extra))
        try:
            status('LOADING');engine=Engine(torch,tok,rendered,groups,12,device='mps');engine.synchronize()
            if len(engine.net.model.layers)!=LAYERS or engine.net.config.hidden_size!=WIDTH:raise RuntimeError('Architecture mismatch')
            if getattr(engine.net,'hf_quantizer',None) is not None:raise RuntimeError('Quantization forbidden')
            atomic_json(session/'runtime.json',dict(started_utc=start_utc,load_seconds=time.perf_counter()-started,
                parameter_devices=sorted({str(p.device) for p in engine.net.parameters()}),parameter_dtypes=sorted({str(p.dtype) for p in engine.net.parameters()}),
                parameter_count=sum(p.numel() for p in engine.net.parameters()),generation_config=engine.effective_generation.to_dict(),
                pip_freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()))
            for key in order['nodes']:
                if key in bases:continue
                active=key;guard(torch);before=time.perf_counter();row=nodes[key];uid=hashlib.sha256(key.encode()).hexdigest()
                capdir=session/'captures'/uid;capdir.mkdir(parents=True,exist_ok=False)
                ids=torch.tensor([audits[key]['input_ids']],dtype=torch.long,device='mps');indices=[s['index'] for s in audits[key]['sites']]
                with torch.inference_mode():raw,files=capture(engine.net,ids,indices,capdir);logits=raw.float().cpu().numpy().copy()
                del ids,raw;engine.synchronize();score=score_logits(logits,groups)
                old=historic[key];path=ROOT/'runs/phase3f_mps_dev_v1'/old['input_id']
                if score['top_id']!=old['abc_score']['top_id']:raise RuntimeError('Historical first-token argmax changed; no reselection allowed')
                old_record=json.loads(record_path(ROOT/'runs/phase3f_mps_dev_v1',old['input_id']).read_text())
                with np.load(ROOT/'runs/phase3f_mps_dev_v1'/old_record['logits_path'],allow_pickle=False) as values:drift=difference(logits,values['baseline'])
                logitpath=capdir/'logits.npz';save_arrays(logitpath,baseline=logits)
                artifacts=[*files,capdir/'site_vectors.npy',logitpath]
                result=dict(score=score,full_response_historically_valid=old['parsed']['valid'],historical_logit_drift=drift,
                    residual_files=[str(p.relative_to(a.run_dir)) for p in files],site_vectors=str((capdir/'site_vectors.npy').relative_to(a.run_dir)),
                    logits_path=str(logitpath.relative_to(a.run_dir)),artifact_hashes={str(p.relative_to(a.run_dir)):sha(p) for p in artifacts},
                    elapsed_seconds=time.perf_counter()-before,session=session.name)
                bases[key]=store(baseline_dir,row,signature,result);status('CAPTURING')
                if len(bases)%10==0:print(f'CAPTURE {len(bases)}/{len(nodes)} | {result["elapsed_seconds"]:.2f}s',flush=True)
            binding_map={b['id']:b for b in data['bindings']}
            for key in order['bindings']:
                if key in bindings:continue
                active=key;guard(torch);before=time.perf_counter();row=binding_map[key];ids=torch.tensor([audits[key]['input_ids']],device='mps')
                vectors=[];length=ids.shape[1];indices=[s['index'] for s in audits[key]['sites']]
                def collect(module,args,output):
                    if output[0].shape[1]==length:vectors.append(output[0][0,indices].detach().cpu().numpy().copy())
                class PressureGuard(StoppingCriteria):
                    def __init__(self):self.critical=0
                    def __call__(self,input_ids,scores,**kwargs):
                        m=release_cache_under_pressure(torch);self.critical=self.critical+1 if m['system_available_bytes']<128*2**20 else 0
                        if self.critical>=3 or m['mps_driver_allocated_bytes']>1.1*m['mps_recommended_max_bytes']:raise MemoryError('Generation pressure guard')
                        return False
                with torch.inference_mode(),installed_hooks([(b,collect) for b in engine.net.model.layers]):
                    out=engine.net.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=engine.generation,**engine.generation_overrides,
                        output_logits=True,return_dict_in_generate=True,stopping_criteria=StoppingCriteriaList([PressureGuard()]))
                    generated=out.sequences[0,length:].tolist();logits=out.logits[0][0].float().cpu().numpy().copy();trace=[int(x[0].argmax().item()) for x in out.logits]
                if len(vectors)!=LAYERS or generated!=trace:raise RuntimeError('Binding capture/greedy trace mismatch')
                eos=engine.generation.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);end=next((i for i,t in enumerate(generated) if t in eos),None)
                text=tok.decode(generated if end is None else generated[:end],skip_special_tokens=False)
                uid=hashlib.sha256(key.encode()).hexdigest();path=session/'binding_captures'/uid;path.mkdir(parents=True)
                atomic_array(path/'sites.npy',np.stack(vectors));save_arrays(path/'logits.npz',baseline=logits)
                result=dict(text=text,raw_text=tok.decode(generated,skip_special_tokens=False),generated_token_ids=generated,step_argmax_ids=trace,
                    terminated=end is not None,truncated=end is None,score=score_logits(logits,groups),
                    capture_path=str((path/'sites.npy').relative_to(a.run_dir)),capture_sha256=sha(path/'sites.npy'),
                    logits_path=str((path/'logits.npz').relative_to(a.run_dir)),logits_sha256=sha(path/'logits.npz'),elapsed_seconds=time.perf_counter()-before,session=session.name)
                del ids,out,vectors;bindings[key]=store(binding_dir,row,signature,result);status('CONTEXTUAL_BINDING')
                if len(bindings)%20==0:print(f'BINDING {len(bindings)}/216 | {result["elapsed_seconds"]:.2f}s',flush=True)
            jobs={j['id']:j for j in data['jobs']};by_task_layer={}
            for j in data['jobs']:by_task_layer.setdefault((j['task'],j['layer']),[]).append(j)
            completed_qual=set()
            for pass_name,layer_order,task_order in [('QUALIFY',list(range(LAYERS)),order['qualification_tasks']),('PATCH',order['layers'],order['tasks'])]:
                for layer in layer_order:
                    for tid in task_order:
                        task=tasks[tid];pending=[j for j in by_task_layer[tid,layer] if j['id'] not in patched and (pass_name!='QUALIFY' or j['mode']=='matched')]
                        if not pending:continue
                        recipient=nodes[task['recipient']];reference=nodes[task['matched']];base_record=bases[recipient['id']]
                        values=np.load(a.run_dir/base_record['residual_files'][layer],allow_pickle=False)
                        h=torch.from_numpy(values).to('mps');ctx=context(engine.net,h)
                        for job in pending:
                            active=job['id'];guard(torch);before=time.perf_counter();site=job['site'];index=audits[recipient['id']]['sites'][site]['index']
                            actual=recipient if job['mode']=='identity' else nodes[task[job['mode']]]
                            donor=bases[actual['id']];source=np.load(a.run_dir/donor['site_vectors'],mmap_mode='r')[layer,site].copy()
                            source=torch.from_numpy(source).to('mps')
                            with torch.inference_mode():
                                if job['mode']=='identity':
                                    for s in range(4):
                                        ix=audits[recipient['id']]['sites'][s]['index']
                                        if not torch.equal(patch_hidden(h,ix,h[0,ix]),h):raise RuntimeError('Identity effective inputs differ across aliases')
                                patched_h=patch_hidden(h,index,source);raw=suffix_forward(engine.net,patched_h,layer,ctx);logits=raw.float().cpu().numpy().copy()
                            del source,patched_h,raw;engine.synchronize();score=score_logits(logits,groups);checks={}
                            if job['mode']=='identity':
                                with np.load(a.run_dir/base_record['logits_path'],allow_pickle=False) as arrays:checks['identity']=difference(logits,arrays['baseline'])
                                checks['identity_probability_error']=max(abs(score['probs'][c]-base_record['score']['probs'][c]) for c in groups)
                                if checks['identity']['max_abs']>0.0001 or checks['identity_probability_error']>0.000001 or score['top_id']!=base_record['score']['top_id']:raise RuntimeError('Identity suffix replay failed')
                            if layer==LAYERS-1:
                                expected_record=donor if site==3 else base_record
                                with np.load(a.run_dir/expected_record['logits_path'],allow_pickle=False) as arrays:checks['last_block_structural']=difference(logits,arrays['baseline'])
                                if checks['last_block_structural']['max_abs']>0.0001:raise RuntimeError('Last-block causal/copy structural check failed')
                            if pass_name=='QUALIFY':
                                ids=torch.tensor([audits[recipient['id']]['input_ids']],device='mps')
                                vector=np.load(a.run_dir/bases[reference['id']]['site_vectors'],mmap_mode='r')[layer,site].copy()
                                with torch.inference_mode():full=full_patched(engine.net,ids,layer,index,torch.from_numpy(vector).to('mps')).float().cpu().numpy().copy()
                                checks['full_hook']=difference(logits,full)
                                full_score=score_logits(full,groups);checks['probability_error']=max(abs(score['probs'][c]-full_score['probs'][c]) for c in groups)
                                if checks['full_hook']['max_abs']>0.0001 or checks['probability_error']>0.000001:raise RuntimeError('Nontrivial suffix/full-hook equivalence failed')
                                del ids;completed_qual.add(job['id'])
                            path=patch_dir/'logits'/(hashlib.sha256(job['id'].encode()).hexdigest()+'.npz');save_arrays(path,baseline=logits)
                            result=dict(score=score,effect=effect(recipient,reference,actual,base_record['score'],bases[reference['id']]['score'],donor['score'],score),
                                checks=checks,logits_path=str(path.relative_to(a.run_dir)),logits_sha256=sha(path),elapsed_seconds=time.perf_counter()-before,session=session.name)
                            patched[job['id']]=store(patch_dir,job,signature,result)
                            if len(patched)%50==0:
                                status(pass_name,memory=release_cache_under_pressure(torch))
                                if len(patched)%500==0:atomic_json(session/'memory_samples_live.json',monitor.samples)
                                print(f'{pass_name} {len(patched)}/23328 | block {layer+1}, {job["mode"]}, {SITES[site]} | {result["elapsed_seconds"]:.3f}s',flush=True)
                        del h,ctx,values
            monitor.stop();atomic_json(session/'memory_samples.json',monitor.samples)
            atomic_json(session/'summary.json',dict(status='COMPLETE',started_utc=start_utc,ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-started,memory=monitor.summary()))
            status('COMPLETE');print('Phase-4A full sweep complete.',flush=True)
        except BaseException as error:
            monitor.stop();atomic_json(session/'memory_samples.json',monitor.samples)
            atomic_json(session/'summary.json',dict(status='FAILED',started_utc=start_utc,elapsed_seconds=time.perf_counter()-started,
                active=active,error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),memory=monitor.summary()))
            status('FAILED',active=active,error=str(error));raise


if __name__=='__main__':main()
