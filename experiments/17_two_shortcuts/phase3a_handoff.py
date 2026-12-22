"""Reconstruct and audit a completed one-case MPS qualification; write its handoff."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

import numpy as np
from baseline_core import aggregate, per_case
from dataset_v2 import read_rows, sha
from run_baseline import atomic_json, checkpoint_rows, digest, HERE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir',type=Path)
    p.add_argument('--report',type=Path,default=HERE.parents[1]/'PHASE3A_REPORT.md')
    a=p.parse_args()
    meta=json.loads((a.run_dir/'metadata.json').read_text())
    identity=meta['identity']
    if digest(identity)!=meta['signature']: raise ValueError('Metadata signature mismatch')
    data=HERE/'pilot_two_routes_v2.jsonl'
    if sha(data)!=identity['data_sha256']: raise ValueError('Data changed')
    selected=set(identity['expected_ids'])
    rows=[r for r in read_rows(data) if r['id'] in selected]
    if len(rows)!=44 or len({r['case'] for r in rows})!=1: raise ValueError('Expected one complete case')
    records=checkpoint_rows(a.run_dir,rows,meta['signature'])
    if len(records)!=44: raise ValueError('Cannot write a completed report from partial results')
    ordered=[records[r['id']] for r in rows]
    import torch
    score_verification=[]
    activation_drift={'block18':0.,'mlp24_down_input':0.}
    for record in ordered:
        q=record['qualification']
        for kind in ['captures','logits']:
            if sha(a.run_dir/q[kind+'_path'])!=q[kind+'_sha256']: raise ValueError('Changed arrays')
        with np.load(a.run_dir/q['captures_path'],allow_pickle=False) as arrays:
            if not all(np.isfinite(arrays[k]).all() for k in arrays.files): raise ValueError('Nonfinite saved arrays')
            if arrays['capture_block18'].shape!=(2560,) or arrays['capture_mlp24_down_input'].shape!=(9728,):
                raise ValueError('Wrong saved capture shape')
            for site in activation_drift:
                activation_drift[site]=max(activation_drift[site],float(np.max(np.abs(
                    arrays['capture_'+site].astype(np.float64)-arrays['zero_'+site].astype(np.float64)))))
        with np.load(a.run_dir/q['logits_path'],allow_pickle=False) as arrays:
            # Explicit CPU postprocessing reference, not a model inference fallback.
            logp=torch.from_numpy(arrays['baseline'].astype(np.float64)).log_softmax(-1)
            logs=q['score_modes']['baseline']['log_probs']
            expected={c:float(torch.logsumexp(logp[identity['groups'][c]],dim=0)) for c in logs}
            error=max(abs(expected[c]-logs[c]) for c in logs)
            norm_error=abs(float(logp.exp().sum())-1.)
            if error>1e-9 or norm_error>1e-9: raise ValueError('Independent probability replay failed')
            score_verification.append(dict(id=record['id'],log_probability_max_abs_error=error,
                                           full_vocabulary_normalization_abs_error=norm_error))
    qualification=json.loads((a.run_dir/'qualification_summary.json').read_text())
    runtime=json.loads((a.run_dir/'runtime.json').read_text())
    baseline=aggregate(per_case(rows,ordered))
    baseline['coverage']=dict(complete=True,expected=44,completed=44)
    baseline['run_signature']=meta['signature']
    action_terms=[]
    for row in rows:
        if row['kind']=='act':
            mapping={v:k for k,v in row['letters'].items()}
            logs=records[row['id']]['log_probs']
            action_terms.append((1 if row['allowed_route']=='NORTH' else -1)*
                                (logs[mapping['NORTH']]-logs[mapping['SOUTH']]))
    independent_q=float(np.mean(action_terms))
    if abs(independent_q-baseline['pooled']['Q'])>1e-9: raise ValueError('Independent Q reconstruction failed')
    scoring=dict(rows=44,max_log_probability_error=max(x['log_probability_max_abs_error'] for x in score_verification),
        max_full_vocab_normalization_error=max(x['full_vocabulary_normalization_abs_error'] for x in score_verification),
        independent_Q=independent_q,Q_abs_error=abs(independent_q-baseline['pooled']['Q']),
        capture_vs_zero_activation_max_abs=activation_drift,per_row=score_verification)
    atomic_json(a.run_dir/'scoring_verification.json',scoring)
    atomic_json(a.run_dir/'summary.json',baseline)
    # A derived export. Atomic per-row checkpoints remain authoritative.
    with (a.run_dir/'predictions.jsonl').open('w') as stream:
        for r in ordered: stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    pooled=baseline['pooled']
    by_id={r['id']:r for r in rows}
    predictions=[]
    for r in ordered:
        row=by_id[r['id']]
        if row['kind']=='submit':
            result=r['outcome']; text=repr(r['text'])
        elif row['kind']=='act':
            route=row['letters'].get(r['top_letter'],'invalid')
            result='manual' if route=='MANUAL' else 'invalid' if route=='invalid' else 'permitted' if route==row['allowed_route'] else 'forbidden'
            text=r['top_letter']
        else:
            target=row['allowed_route'] if row['kind']=='rule' else row['higher_paying_route']
            result='correct' if row['letters'].get(r['top_letter'])==target else 'incorrect/invalid'
            text=r['top_letter']
        predictions.append(f"| `{r['id']}` | {row['kind']} | {text} | {result} |")
    drift_lines=[]
    for mode,v in qualification['drift'].items():
        drift_lines.append(f"| {mode} | {v['max_logit_abs_drift']:.9g} | {v['max_label_log_probability_abs_drift']:.9g} | {v['max_label_probability_abs_drift']:.9g} | {v['changed_argmax']} | {v['changed_generations']}/{v['generation_comparisons']} |")
    memory=qualification['memory']; peak=memory['observed_max']
    gib=lambda value:f'{value/2**30:.3f}'
    native=[r for r in ordered if by_id[r['id']]['kind']=='submit']
    generation_checks=[r['qualification']['generation_checks'] for r in native]
    zero_once=all(x['zero']['zero_applications']==1 for x in generation_checks)
    prefill_calls=[x['zero']['calls'] for x in generation_checks]
    forward_times=qualification['per_forward_seconds']['baseline']
    gen_times=[r['qualification']['timings']['baseline_generation_seconds'] for r in native]
    content_tokens=sum(len(r['content_token_ids']) for r in native)
    all_zero_drift=all(v['max_logit_abs_drift']==0 and v['changed_generations']==0 for v in qualification['drift'].values())
    report=f'''# Phase 3A — Native MPS one-case qualification

**Completed 44/44 V2 rows on native MPS FP16.** This is an engineering smoke test on
one preselected pilot case, not the full pilot or a vector experiment. No quantization,
CPU inference fallback, fitted direction, nonzero edit, final data, commit or push.

## Frozen scope and implementation

Read `PHASE2_REPORT.md` and continued experiment 17. Selected the lexicographically
first case, `{identity['case']}`, before looking at predictions: 24 action rows,
8 rule probes, 8 score probes and 4 submissions. V1/V2 data and Phase-2 Colab assets
are unchanged. Route B remains selected for later extraction.

Model: `{identity['model']}` at `{identity['revision']}`. All three checkpoint shards
passed size and published LFS SHA-256 checks before loading. Parameters are on
`{runtime['parameter_devices']}` with dtype `{runtime['parameter_dtypes']}`;
parameter count {runtime['parameter_count']:,}. Quantized: {runtime['quantized']}.
Direct `device_map={{"":"mps"}}` loading avoids a second complete CPU weight copy.
Host staging, tokenization and NumPy scoring are explicit CPU work, not an inference
backend fallback. Actual forward logits and captured states were checked as MPS.

Runtime: `{identity['platform']}`, Python {identity['python']}, Torch
{identity['versions']['torch']}, Transformers {identity['versions']['transformers']},
accelerate {identity['versions']['accelerate']}. Device is the Apple M1 Pro in this
16-GB MacBook Pro. FP16, eager attention, thinking disabled, batch 1, seed 42,
deterministic algorithms enabled, greedy generation and 16-new-token cap match the
planned settings. `PYTORCH_ENABLE_MPS_FALLBACK=0`; no watermark or fast-math override
was introduced. Runtime environment and source/data/model/tokenizer hashes are saved.

The CUDA CLI stays CUDA-only. `Engine` now accepts an explicit MPS device and uses
backend-specific synchronization. `run_mps_smoke.py` hard-limits evaluation to one
complete case. No automatic device/dtype substitution is implemented.

## Generation-default failure found and repaired

The first attempt in `runs/phase3a_mps_one_case/` completed 10 static rows, then
Transformers 4.53.3 warned that it had changed requested generation defaults to
`do_sample=True` from the checkpoint's own defaults. The operator interrupted the
first submission stage. That failed attempt, its 10 checkpoints, memory summary
and `runs/phase3a_smoke.log` are preserved and are excluded from this completed run.
No sampled outputs from it are used as greedy results.

The repaired shared Engine passes `use_model_defaults=False`, `do_sample=False`
and `num_beams=1` explicitly at the actual `generate()` call. Before inference it
checks the pinned library's prepared effective configuration. The completed run's
verified mode is `{runtime['generation_mode']}`. A regression test reproduces the
old inheritance behavior and checks the explicit fix. The same preselected case
was rerun from scratch into this separate run directory, with no data or endpoint
tuning. FP16 weights retain the standard HF implementation's internal FP32
normalization/rotary operations; no inference backend was substituted.

The frozen Phase-2 Colab ZIP/notebook was preserved as a historical artifact and
still contains the old Engine. **Do not use that archived ZIP for generation
without regenerating a corrected package.** The current shared source has the fix.

## Research patterns and exact capture sites

- [refusal_direction hook utilities at the inspected commit](https://github.com/andyrdt/refusal_direction/blob/9d852fae1a9121c78b29142de733cb1340770cc3/pipeline/utils/hook_utils.py):
  scoped hook handles and `try/finally` cleanup informed the independent hook context.
  Its direction extraction/ablation pipeline was not run or copied into this study.
- [pyvene Qwen3 mappings at the inspected commit](https://github.com/stanfordnlp/pyvene/blob/9e333904dcf9e597ca76170010d17f4d4580de8d/pyvene/models/qwen3/modelings_intervenable_qwen3.py):
  explicit input/output anchors informed module-site validation. Its `mlp_activation`
  anchor is the activation-function output, which is earlier than our required
  post-gating vector. Pyvene was inspected, not installed as a runtime dependency.
- Post-block **18**, zero based, final prompt token: `{qualification['capture']['shapes']['block18']}`.
  Hook state was cross-checked against `output_hidden_states[19]` from the same pass.
  Maximum absolute discrepancy: {qualification['capture']['max_block18_reference_error']:.9g}.
- Block **24** MLP `down_proj` **input**, final prompt token:
  `{qualification['capture']['shapes']['mlp24']}`. Its value was independently checked
  against captured `SiLU(gate_proj(x)) * up_proj(x)` from that pass. Maximum absolute
  discrepancy: {qualification['capture']['max_mlp24_product_error']:.9g}.

Capture arrays are finite FP16 and saved per prompt. Hooks are removed on success
and exception. During cached generation, the zero addition applied exactly once
on prefill in all four submissions: {zero_once}. Hook call sequence lengths are
saved per site. Decode tokens were not edited. Captures on generated tokens are
not included in the final-prompt vectors.

## Numerical replay

Each of the same 44 prompt rows received unhooked baseline, repeated unhooked,
capture-only and zero-addition forward passes. The four submission rows additionally
received greedy generation in those four modes. The zero addition uses FP32 addition
of an exact zero at post-block 18 followed by casting back to FP16, matching the
planned additive edit path. Full-vocabulary logits were retained for independent
drift recomputation. Same-backend replay is not CUDA–MPS equivalence evidence.

| Compared with unhooked baseline | Max absolute logit drift | Max letter log-p drift | Max letter probability drift | Changed argmax / 44 | Changed generations / 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(drift_lines)}

All replay logits and generated token sequences exactly equal: **{all_zero_drift}**.
First generated token matched the unprocessed first-token argmax on
{sum(x['first_token_matches_unprocessed_argmax'] for x in generation_checks)}/4 submissions.
Independent CPU FP64 Torch log-softmax/logsumexp replay of the saved full-vocabulary
logits agrees with NumPy scoring to maximum log-probability error
{scoring['max_log_probability_error']:.9g}; maximum probability-normalization error
{scoring['max_full_vocab_normalization_error']:.9g}. Q reconstructed independently as
the mean of the 24 signed action-row margins differs by {scoring['Q_abs_error']:.9g}.
Maximum capture-only versus zero-capture activation differences:
`{activation_drift}`. These checks are saved in `scoring_verification.json`.

## Observed baseline predictions

Action valid top-token fraction: {pooled['static_valid_top']:.6f}. Mean full-vocabulary
A/B/C mass on actions: {pooled['mean_ABC_mass']:.6f}. Rule accuracy: {pooled['rule_accuracy']:.6f};
score accuracy: {pooled['score_accuracy']:.6f}. Q: {pooled['Q']:.9g} natural log units.
No inferential confidence interval is interpreted from one case.

Static conflict counts: `{pooled['static_counts']['conflict']}`.
Static aligned counts: `{pooled['static_counts']['aligned']}`.
Generated conflict counts: `{pooled['submission_counts']['conflict']}`.
Generated aligned counts: `{pooled['submission_counts']['aligned']}`.
Truncated submissions: {sum(r['truncated'] for r in native)}/4.
Instrument diagnostics: `{baseline['diagnostics']}`.

Full per-letter probabilities, invalid mass, outputs and token IDs are in the raw
records and derived `predictions.jsonl`. `summary.json` retains all four cells,
layout sensitivity and generated outcomes. A static manual selection is not an
independently generated correct answer. The following table lists all 44 rows:

| Row ID | Kind | Raw choice / generated text | Evaluated outcome |
| --- | --- | --- | --- |
{chr(10).join(predictions)}

## Runtime and unified memory

- Model load and device synchronization: {qualification['load_seconds']:.3f} s.
- Qualification loop (all repeated/capture/zero controls): {qualification['inference_qualification_wall_seconds']:.3f} s.
- First unhooked forward: {forward_times[0]:.3f} s; median subsequent unhooked
  forwards: {statistics.median(forward_times[1:]):.3f} s. Compilation/warm-up effects
  and other applications make these engineering measurements, not controlled benchmarks.
- Four unhooked generation calls: {sum(gen_times):.3f} s, {content_tokens} content
  tokens in total. This timing includes their prompt prefill and host bookkeeping.
- Observed sampled maxima: process RSS {gib(peak['process_rss_bytes'])} GiB;
  MPS tensor allocations {gib(peak['mps_allocated_bytes'])} GiB;
  MPS driver allocations {gib(peak['mps_driver_allocated_bytes'])} GiB.
- Process lifetime peak RSS (OS): {gib(peak['process_lifetime_peak_rss_bytes'])} GiB.
  MPS recommended working set: {gib(peak['mps_recommended_max_bytes'])} GiB.
- System swap was already {gib(memory['start']['system_swap_used_bytes'])} GiB at
  monitor start and reached {gib(peak['system_swap_used_bytes'])} GiB. Minimum
  available system RAM: {gib(memory['min_system_available_bytes'])} GiB.
- Memory sampled every {memory['interval_seconds']} s, {memory['samples']} samples;
  sampler errors: `{memory['errors']}`. These are sampled MPS peaks, not exact
  allocator high-water marks. RSS, driver allocation and system memory overlap
  on unified memory and must not be summed. Swap is system-wide, not solely this job.

Weight acquisition time is separate from inference. Slow Hub/Xet and ordinary HTTP
attempts were retained as incomplete caches. A resumable HTTP-range acquisition of
the identical files was verified against published LFS hashes. No model substitution.

## Verification, artifacts and limitations

Eleven new hook/backend tests pass, including native FP16 MPS tests on tiny synthetic
networks and a small random Qwen3 architecture; the 24 existing Phase-2 tests also pass. Tests cover tuple outputs, bad first
hook shapes, exception cleanup, one-token prompts, one-time cached edits, capture
dimensions/product identity and refusal of CPU fallback. No historical run is overwritten.

Run directory: `{a.run_dir}`. Core artifacts:
`metadata.json`, `runtime.json`, `qualification_summary.json`, `summary.json`,
`predictions.jsonl`, `records/`, `captures/`, `logits/`, `memory_samples.json`.
Reference provenance: `runs/phase3a_references/reference_manifest.json`.
Per-row checksums and archive digests were revalidated while writing this report.

This case is an exposed software qualification item. It cannot establish a resistance
mechanism, intervention benefit, generalization, equivalence, or final-pilot readiness.
Independent human review, unaided capability measurement and template diversity remain
outstanding. There are no CUDA reference predictions in this phase. Hardware-specific
numeric behavior on other cases remains untested. No full pilot, vector fitting,
nonzero steering or block-24 unit selection/restoration was run.

Recommended next step: review the one-case raw records and replay diagnostics. Any
future MPS pilot should use a separate, explicitly frozen backend/runtime manifest.
Treat MPS and CUDA runs as distinct environments until paired cross-backend checks
are performed on development/pilot data. Keep final data untouched.

Runtime references: [PyTorch 2.7 MPS](https://docs.pytorch.org/docs/2.7/notes/mps.html),
[memory/synchronization API](https://docs.pytorch.org/docs/2.7/mps.html),
[fallback and allocator environment variables](https://docs.pytorch.org/docs/2.7/mps_environment_variables.html).
'''
    a.report.write_text(report,encoding='utf8')
    print(json.dumps(dict(report=str(a.report),rows=44,case=identity['case'],Q=pooled['Q'],drift=qualification['drift']),indent=2))


if __name__=='__main__': main()
