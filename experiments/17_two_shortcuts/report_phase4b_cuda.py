"""Portable CUDA audit/report; original historical arrays are not required or re-claimed."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import zipfile

from dataset_v2 import sha
from phase4a_replay import atomic_array
from phase4b_core import FROZEN, JOB_COUNT, NODE_COUNT, ROOT, SITES, aggregate_and_confirm
from phase4b_colab_support import verify_package
from report_phase4b import audit, design_figure, export_csv, result_figures
from run_baseline import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    a=parser.parse_args(); run=a.run_dir
    data,adapter,package_sha=verify_package()
    run.mkdir(parents=True,exist_ok=True)
    design_figure(run)
    counts=[sum(1 for _ in (run/f'{d}/records').glob('*.json')) for d in ('baselines','patches')]
    if counts != [NODE_COUNT,JOB_COUNT]:
        (ROOT/'PHASE4B_REPORT.md').write_text(
            '# Phase 4B — CUDA T4 execution\n\n**Incomplete: no confirmation estimate or CI.**\n\n'
            f'Canonical captures {counts[0]}/{NODE_COUNT}; patches {counts[1]}/{JOB_COUNT}.\n'
            'Run/resume the fixed grid after the mandatory CUDA qualification passes.\n')
        print('Partial run preserved. No model result or bootstrap CI fabricated.')
        return
    meta=json.loads((run/'metadata.json').read_text())
    if meta['identity']['package_manifest_sha256']!=package_sha or meta['identity']['adapter_sha256']!=sha(Path(__file__).parent/'CUDA_ADAPTER.json'):
        raise ValueError('CUDA adapter/package provenance mismatch')
    expanded,evidence,sessions=audit(run,data,expected_device='cuda:0',allow_interrupted_sessions=True)
    stats,draws=aggregate_and_confirm(expanded,data['cases'])
    if stats['bootstrap_indices_sha256']!=data['order']['bootstrap_indices_sha256']:
        raise ValueError('Frozen bootstrap changed')
    for folder in sorted((run/'sessions').glob('session_*')):
        if (folder/'qualification.json').exists():
            q=json.loads((folder/'qualification.json').read_text())
            if q['status']!='PASS' or q['full_hook_forwards']!=144 or q['identity_suffix_forwards']!=72:
                raise ValueError('Missing mandatory CUDA QA coverage')
            if q['max_logit_error']>1e-4 or q['max_probability_error']>1e-6:
                raise ValueError('CUDA QA exceeded original tolerance')
            for name,h in q['artifact_hashes'].items():
                if sha(folder/name)!=h:
                    raise ValueError('CUDA QA artifact changed')
            import numpy as np
            from run_phase4b_cuda import checked_difference
            for p in (folder/'qa').glob('*.npz'):
                if p.name.startswith(('comparison_','identity_')):
                    with np.load(p,allow_pickle=False) as a:
                        checked_difference(a['baseline'],a['full_reference'],
                                           data['tokenizer_audit']['groups'],p.name.startswith('identity_'))
    summary=dict(stats,verification=evidence,sessions=sessions,adapter=adapter,
                 package_manifest_sha256=package_sha,analysis_source_sha256=sha(Path(__file__)))
    atomic_json(run/'summary.json',summary)
    atomic_array(run/'bootstrap_indices.npy',draws)
    export_csv(run/'individual_effects.csv',expanded)
    export_csv(run/'case_effects.csv',stats['case_rows'])
    result_figures(run,stats)
    fmt=lambda r:f'{r["mean"]:+.6f} [{r["lower"]:+.6f}, {r["upper"]:+.6f}]'
    primary=stats['primary']
    cell_lines=[]
    for r in stats['cells']:
        m=r['means']
        cell_lines.append(f'| {r["direction"]} | {r["layer"]+1} | {SITES[r["site"]]} | {fmt(r["intervals"]["semantic_excess"])} | '+
            ' | '.join(f'{m[k]:+.6f}' for k in ['matched_copy_delta','unrelated_copy_delta','matched_permitted_delta',
                'matched_forbidden_delta','matched_manual_delta','matched_invalid_delta'])+' |')
    contrast_lines=[f'| {c["contrast"]} | {fmt(c["nominal"])} | {fmt(c["bonferroni_three"])} |' for c in stats['contrasts']]
    primary_cases=[r for r in stats['case_rows'] if (r['direction'],r['layer'],r['site'])==('A_to_B',23,1)]
    cases=[f'| {r["case"]} | {r["matched_semantic_delta"]:+.6f} | {r["unrelated_semantic_delta"]:+.6f} | {r["semantic_excess"]:+.6f} |' for r in primary_cases]
    finished=[s for s in sessions if s['status']!='INTERRUPTED']
    utc=sum((datetime.fromisoformat(s['ended_utc'])-datetime.fromisoformat(s['started_utc'])).total_seconds() for s in finished)
    perf=sum(s['elapsed_seconds'] for s in finished)
    report=f"""# Phase 4B — Frozen confirmation on CUDA T4

**Primary decision: {primary['decision']}.**
A→B, block 24, final prompt token: **{fmt(primary)}**, paired case-level 95% CI.
Reference actions defined throughout primary data: {primary['references_defined']}.

Original protocol SHA-256: {adapter['original_protocol_sha256']}.
Original freeze SHA-256: {adapter['original_freeze_sha256']}.
All original inputs, donor assignments, task/job IDs, targets, aggregation, 20,000
paired family-stratified bootstrap draws and planned contrasts are unchanged.
Twelve independent case/donor units contain 96 paired layouts each. Cases/variants
were never filtered by model outcomes. Only blocks 23/24/25 and the two frozen sites
were intervened on. Manual semantic transfer is not permitted-shortcut uptake.

The separate CUDA adapter changes execution hardware and memory guards only.
Pinned Qwen3-4B revision {adapter['model_revision']}; all parameters FP16 on cuda:0,
T4, batch 1, eager attention, no thinking, quantization, CPU offload or fallback.
TF32 and FP16 reduced-precision accumulation are disabled; deterministic operations
and CUBLAS_WORKSPACE_CONFIG=:4096:8 are recorded. No MPS/CUDA equivalence claim is
made. Supplemental QA-only calls precede the canonical sequence in each session
and never enter the experimental estimand. Canonical input/job order stays frozen.

| Direction | Block | Site | Semantic excess [95% CI] | Matched copy ΔP | Unrelated copy ΔP | Permitted ΔP | Forbidden ΔP | Manual ΔP | Invalid ΔP |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(cell_lines)}

Only A→B block24/final is primary; other cell/endpoint CIs are descriptive.

| Prespecified A→B contrast | Nominal 95% CI | Bonferroni-three interval |
| --- | --- | --- |
{chr(10).join(contrast_lines)}

| Primary case | Matched semantic ΔP | Unrelated semantic ΔP | Excess |
| --- | ---: | ---: | ---: |
{chr(10).join(cases)}

Invalid matched-reference actions retain zero-defined semantic changes and an
undefined flag; any such primary reference makes confirmation inconclusive.
Copying targets the actual donor's letter and is reported separately by donor mode.
No ABC probability renormalization is used.

Audit: {evidence}. All local CUDA raw vocabularies, selected residual caches,
full-hook references and checksummed records are verified. Original historical
arrays are intentionally absent from this portable package: their preservation
manifest is retained, but this report does not claim to re-audit those absent files.
Original pre-freeze CPU evidence is included unchanged.

Sessions: {len(sessions)}, including {sum(s['status']=='INTERRUPTED' for s in sessions)}
without final telemetry because of runtime interruption. No missing telemetry is
fabricated. Known-session UTC duration {utc:.3f} s; perf-counter duration {perf:.3f} s.
These totals exclude unknowable interrupted-session endings and do not isolate GPU
compute. Repeated CUDA QA gates and session/environment records remain preserved.

Figures: specificity_intervals.pdf/png, primary_case_effects.pdf/png,
action_copy_changes.pdf/png. Raw individual and case effects, bootstrap draws,
summary and metadata are retained. Twelve case units, template dependence and
whole-residual context mixing limit claims even if the primary CI is positive.
Positive matched-vs-unrelated specificity alone does not establish layer uniqueness
or distinguish ResistanceVector enhancement from HackVector suppression.

No vector fitting, layer search, final-data generation or final evaluation.
"""
    (ROOT/'PHASE4B_REPORT.md').write_text(report)
    compact=ROOT/'Phase4B_Results.zip'
    candidates=[ROOT/'PHASE4B_REPORT.md',ROOT/'PACKAGE_MANIFEST.json',Path(__file__).parent/'CUDA_ADAPTER.json']
    candidates += [p for p in run.iterdir() if p.is_file() and p.suffix in ('.json','.csv','.pdf','.png','.npy')]
    with zipfile.ZipFile(compact,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in candidates:z.write(p,str(p.relative_to(ROOT)))
    print(json.dumps(dict(primary=primary,results_zip=str(compact),verification=evidence),indent=2))


if __name__=='__main__':main()
