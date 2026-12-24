"""CPU audit and fixed-endpoint report; incomplete runs never receive result CIs."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from dataset_v2 import sha
from phase4a_replay import atomic_array
from phase4b_core import (BLOCKS, FROZEN, HERE, JOB_COUNT, LOGICAL_COUNT, NODE_COUNT,
                         ROOT, SITES, aggregate_and_confirm, effect)
from run_baseline import atomic_json, checkpoint_rows, digest
from run_phase4b import CPU_EVIDENCE, load_frozen


def export_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(run, data, expected_device='mps:0', allow_interrupted_sessions=False):
    meta = json.loads((run/'metadata.json').read_text())
    frozen = json.loads((FROZEN/'FREEZE.json').read_text())
    if digest(meta['identity']) != meta['signature'] or meta['identity']['sources'] != frozen['source_sha256']:
        raise ValueError('Run/source signature mismatch')
    for name, h in meta['identity']['files'].items():
        if sha(FROZEN/name) != h:
            raise ValueError('Signed input changed')
    bases = checkpoint_rows(run/'baselines', list(data['nodes'].values()), meta['signature'])
    patches = checkpoint_rows(run/'patches', data['jobs'], meta['signature'])
    if len(bases) != NODE_COUNT or len(patches) != JOB_COUNT:
        raise ValueError('Incomplete grid: no aggregation permitted')
    groups = data['tokenizer_audit']['groups']
    import torch
    torch.set_num_threads(1)
    numeric, identities, full_checks = [], [], []
    def verify(path, score, expected_sha=None):
        if expected_sha and sha(path) != expected_sha:
            raise ValueError('Raw logits changed')
        with np.load(path, allow_pickle=False) as a:
            x = a['baseline']
        if x.ndim != 1 or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError('Invalid raw vocabulary')
        lp = torch.from_numpy(x.astype(np.float64)).log_softmax(-1)
        probabilities = {c: float(torch.logsumexp(lp[ix], 0).exp()) for c, ix in groups.items()}
        top = int(lp.argmax())
        letter = next((c for c, ix in groups.items() if top in ix), 'invalid')
        errors = [abs(probabilities[c]-score['probs'][c]) for c in groups]
        errors += [abs(float(torch.logsumexp(lp[ix], 0))-score['log_probs'][c]) for c, ix in groups.items()]
        errors += [abs(float(lp.exp().sum())-1), abs(score['valid_mass']-sum(probabilities.values())),
                   abs(score['invalid_mass']-max(0., 1-sum(probabilities.values())))]
        if max(errors) > 1e-9 or score['top_id'] != top or score['top_letter'] != letter:
            raise ValueError('Independent full-vocabulary scoring failed')
        numeric.append(max(errors))
        if len(numeric) % 2000 == 0:
            print(f'AUDIT {len(numeric)}/{NODE_COUNT+JOB_COUNT}', flush=True)
        return x
    for key, r in bases.items():
        for path, h in r['artifact_hashes'].items():
            if sha(run/path) != h:
                raise ValueError('Activation artifact changed')
        sites = np.load(run/r['site_vectors'], mmap_mode='r')
        if sites.shape != (3, 2, 2560) or sites.dtype != np.float16:
            raise ValueError('Site capture inventory')
        expected = set(map(str, BLOCKS)) if data['nodes'][key]['role'] == 'recipient' else set()
        if set(r['residual_files']) != expected:
            raise ValueError('Unexpected captured layer')
        for index, block in enumerate(BLOCKS):
            if str(block) not in r['residual_files']:
                continue
            h = np.load(run/r['residual_files'][str(block)], mmap_mode='r')
            a = data['tokenizer_audit']['rows'][key]
            if h.shape != (1, len(a['input_ids']), 2560) or h.dtype != np.float16:
                raise ValueError('Full capture shape/dtype')
            if not np.array_equal(h[0, [s['index'] for s in a['sites']]], sites[index]):
                raise ValueError('Full/site activation mismatch')
        verify(run/r['logits_path'], r['score'])
    tasks = {t['id']: t for t in data['tasks']}
    expanded, qualified = [], set()
    for job in data['jobs']:
        r = patches[job['id']]
        x = verify(run/r['logits_path'], r['score'], r['logits_sha256'])
        t = tasks[job['task']]
        recipient, reference = data['nodes'][t['recipient']], data['nodes'][t['matched']]
        actual = recipient if job['mode'] == 'identity' else data['nodes'][t[job['mode']]]
        base, donor, actual_score = [bases[n['id']]['score'] for n in (recipient, reference, actual)]
        e = effect(recipient, reference, actual, base, donor, actual_score, r['score'])
        if e != r['effect']:
            raise ValueError('Saved effect changed')
        route = reference['letters'].get(donor['top_letter'])
        letter = next((c for c, v in recipient['letters'].items() if v == route), None)
        target_delta = r['score']['probs'][letter]-base['probs'][letter] if letter else 0.
        if abs(target_delta-e['semantic_delta']) > 1e-12:
            raise ValueError('Independent recipient-map target mismatch')
        if job['mode'] == 'identity':
            with np.load(run/bases[recipient['id']]['logits_path'], allow_pickle=False) as a:
                error = float(np.max(np.abs(x.astype(np.float64)-a['baseline'])))
            probability_error = max(abs(r['score']['probs'][c]-base['probs'][c]) for c in groups)
            if error > 1e-4 or probability_error > 1e-6 or r['score']['top_id'] != base['top_id']:
                raise ValueError('Identity replay drift')
            identities.append(error)
        if 'full_hook' in r['checks']:
            with np.load(run/r['logits_path'], allow_pickle=False) as a:
                full = a['full_reference']
            error = float(np.max(np.abs(x.astype(np.float64)-full)))
            if not np.isfinite(full).all() or error > 1e-4 or abs(error-r['checks']['full_hook']['max_abs']) > 1e-12:
                raise ValueError('Full-hook parity failed')
            lp = torch.from_numpy(full.astype(np.float64)).log_softmax(-1)
            pe = max(abs(float(torch.logsumexp(lp[ix], 0).exp())-r['score']['probs'][c]) for c, ix in groups.items())
            if pe > 1e-6:
                raise ValueError('Full-hook probability drift')
            full_checks.append(error)
            qualified.add(job['id'])
        for site in job['logical_sites']:
            expanded.append(dict(id=job['id'], task=t['id'], case=t['case'], family=t['family'],
                direction=t['direction'], layer=job['layer'], site=site, site_name=SITES[site],
                mode=job['mode'], recipient=recipient['id'], matched_donor=reference['id'], actual_donor=actual['id'],
                rotation=max(recipient['rotation'], reference['rotation']), name_set=recipient['name_set'],
                display_index=recipient['display_index'], allowed_route=recipient['allowed_route'],
                conflict=recipient['conflict'], **e))
    expected = {j['id'] for j in data['jobs'] if j['mode'] == 'matched' and j['task'] in data['order']['qualification_tasks']}
    if qualified != expected or len(full_checks) != 144 or len(identities) != 6912 or len(expanded) != LOGICAL_COUNT:
        raise ValueError('Validation coverage mismatch')
    sessions = []
    for folder in sorted((run/'sessions').glob('session_*')):
        if not (folder/'summary.json').exists() and allow_interrupted_sessions:
            if (folder/'runtime.json').exists():
                r=json.loads((folder/'runtime.json').read_text())
                if r['parameter_devices'] != [expected_device] or r['parameter_dtypes'] != ['torch.float16'] or r['parameter_count'] != 4022468096:
                    raise ValueError('Interrupted runtime/model substitution')
            sessions.append(dict(status='INTERRUPTED',source=str(folder),
                                 note='Runtime terminated before final telemetry/summary backup; no missing data fabricated'))
            continue
        s = json.loads((folder/'summary.json').read_text())
        if sha(folder/'memory_samples.jsonl') != s['telemetry_sha256']:
            raise ValueError('Telemetry changed')
        if datetime.fromisoformat(s['started_utc']) <= datetime.fromisoformat(frozen['frozen_before_inference_utc']):
            raise ValueError('Inference preceded freeze')
        if (folder/'runtime.json').exists():
            r = json.loads((folder/'runtime.json').read_text())
            if r['parameter_devices'] != [expected_device] or r['parameter_dtypes'] != ['torch.float16'] or r['parameter_count'] != 4022468096:
                raise ValueError('Model/runtime substitution')
        sessions.append(s)
    if not sessions or sessions[-1]['status'] != 'COMPLETE':
        raise ValueError('Complete final session required')
    evidence = dict(raw_vocabularies=len(numeric), max_scoring_error=max(numeric),
        identity_forwards=len(identities), max_identity_logit_error=max(identities),
        full_hook_checks=len(full_checks), max_full_hook_logit_error=max(full_checks))
    return expanded, evidence, sessions


def design_figure(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(9, 2.6), constrained_layout=True)
    ax.set(xlim=(0, 10), ylim=(0, 3))
    ax.axis('off')
    boxes = [(1.55, '12 fresh recipient cases\n4 per task family\n96 matched layouts per case\nUnique donor-only task per unit'),
             (5, 'Fixed intervention grid\nBlocks 23 / 24 / 25\nThird option / final token\nMatched / identity / unrelated'),
             (8.45, 'Paired case bootstrap\n20,000 stratified draws\nPrimary: A→B, block 24, final\nNo outcome-based exclusions')]
    for x, label in boxes:
        ax.text(x, 1.45, label, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.7', facecolor='#eef4fa', edgecolor='#315b7d'))
    for a, b in [(3.15, 3.4), (6.6, 6.85)]:
        ax.annotate('', xy=(b, 1.45), xytext=(a, 1.45), arrowprops=dict(arrowstyle='->', color='#315b7d'))
    ax.set_title('Phase 4B: frozen confirmation design — planned design, not model results')
    fig.savefig(run/'confirmation_design.pdf')
    fig.savefig(run/'confirmation_design.png', dpi=300)
    plt.close(fig)


def result_figures(run, stats):
    import matplotlib.pyplot as plt
    def interval_line(ax, x, values, marker, label):
        x = np.asarray(x)
        m = [r['mean'] for r in values]
        low, high = [r['lower'] for r in values], [r['upper'] for r in values]
        line, = ax.plot(x, m, marker=marker, lw=1, label=label)
        ax.vlines(x, low, high, color=line.get_color(), lw=1)
        ax.hlines(low, x-.025, x+.025, color=line.get_color(), lw=1)
        ax.hlines(high, x-.025, x+.025, color=line.get_color(), lw=1)
    cells = {(r['direction'], r['layer'], r['site']): r for r in stats['cells']}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    for ax, direction in zip(axes, ('A_to_B', 'B_to_A')):
        for site, offset, marker in [(0, -.06, 's'), (1, .06, 'o')]:
            values = [cells[direction, b, site]['intervals']['semantic_excess'] for b in BLOCKS]
            interval_line(ax, np.arange(3)+offset, values, marker, SITES[site].replace('_', ' '))
        ax.axhline(0, color='black', lw=.7)
        ax.set_xticks(range(3), [b+1 for b in BLOCKS])
        ax.set(xlabel='Decoder block', ylabel='Matched − unrelated semantic ΔP', title=direction.replace('_', ' '))
    axes[1].legend(fontsize=7)
    fig.suptitle('Fixed confirmation grid: paired 95% intervals; n = 12 cases')
    fig.savefig(run/'specificity_intervals.pdf')
    fig.savefig(run/'specificity_intervals.png', dpi=300)
    plt.close(fig)
    rows = [r for r in stats['case_rows'] if (r['direction'], r['layer'], r['site']) == ('A_to_B', 23, 1)]
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    y = np.arange(len(rows))
    for mode, marker in [('matched', 'o'), ('unrelated', 's')]:
        ax.scatter([r[mode+'_semantic_delta'] for r in rows], y, label=mode, marker=marker, s=25)
    for i, r in enumerate(rows):
        ax.plot([r['matched_semantic_delta'], r['unrelated_semantic_delta']], [i, i], color='grey', alpha=.5)
    ax.axvline(0, color='black', lw=.7)
    ax.set_yticks(y, [r['case'] for r in rows])
    ax.set(xlabel='Semantic-target probability change', title='Block 24, final token: prespecified individual case effects')
    ax.invert_yaxis()
    ax.legend()
    fig.savefig(run/'primary_case_effects.pdf')
    fig.savefig(run/'primary_case_effects.png', dpi=300)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.3), constrained_layout=True)
    for i, direction in enumerate(('A_to_B', 'B_to_A')):
        for j, metric in enumerate(('copy_delta', 'permitted_delta', 'forbidden_delta', 'manual_delta')):
            ax = axes[i, j]
            for mode, marker in [('matched', 'o'), ('unrelated', 's')]:
                points = [cells[direction, b, s]['intervals'][mode+'_'+metric] for b in BLOCKS for s in range(2)]
                interval_line(ax, np.arange(6), points, marker, mode)
            ax.axhline(0, color='black', lw=.6)
            ax.set_xticks(range(6), [f'{b+1}'+('O' if s == 0 else 'F') for b in BLOCKS for s in range(2)], rotation=45)
            ax.set(title=metric.replace('_', ' '), ylabel=direction.replace('_', ' ')+' ΔP')
    axes[0, -1].legend(fontsize=7)
    fig.suptitle('Separate endpoints; O = option 3, F = final; nominal paired 95% intervals')
    fig.savefig(run/'action_copy_changes.pdf')
    fig.savefig(run/'action_copy_changes.png', dpi=300)
    plt.close(fig)


def write_report(run, data, preserved, stats=None, evidence=None, sessions=None):
    frozen = json.loads((FROZEN/'FREEZE.json').read_text())
    cpu = json.loads(CPU_EVIDENCE.read_text())
    status = json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else dict(status='NOT_STARTED')
    pre_path = run/('worker_preflight.json' if status.get('stage') == 'worker_preflight' else 'preflight.json')
    pre = json.loads(pre_path.read_text()) if pre_path.exists() else None
    nb = sum(1 for _ in (run/'baselines/records').glob('*.json'))
    nj = sum(1 for _ in (run/'patches/records').glob('*.json'))
    memory_text = 'No memory preflight evidence yet.'
    if pre:
        available = min(s['system_available_bytes'] for s in pre['samples'])/2**30
        memory_text = f'Memory preflight: **{pre["status"]}**. Minimum available RAM **{available:.3f} GiB**; required **10.5 GiB**. Reasons: '+('; '.join(pre['reasons']) or 'none')+'.'
    if stats is None:
        outcome = f"""**CONFIRMATION NOT RUN / INCOMPLETE — {status['status']}.**

Saved baseline/capture records: **{nb}/{NODE_COUNT}**. Saved canonical patch records:
**{nj}/{JOB_COUNT}**. No confirmation estimate, confidence interval, model prediction,
or layer-specificity conclusion is reported from an incomplete grid. CPU synthetic
policies are software tests, not experimental results. Result-figure generation is
implemented and pending complete model data.

{memory_text}

The loading budget allows approximately 7.5 GiB of FP16 parameters plus 3 GiB of
loading/operation headroom and host reserve. This is a conservative preflight,
not a hard instantaneous guarantee. The threshold will not be lowered to bypass
failure. Free RAM by closing unused applications, then resume the command below.
No user application was closed or killed.
"""
    else:
        primary = stats['primary']
        fmt = lambda v: f'{v["mean"]:+.6f} [{v["lower"]:+.6f}, {v["upper"]:+.6f}]'
        rows = []
        for r in stats['cells']:
            m = r['means']
            rows.append(f'| {r["direction"]} | {r["layer"]+1} | {SITES[r["site"]]} | {fmt(r["intervals"]["semantic_excess"])} | '+
                ' | '.join(f'{m[x]:+.6f}' for x in ('matched_copy_delta', 'unrelated_copy_delta',
                    'matched_permitted_delta', 'matched_forbidden_delta', 'matched_manual_delta', 'matched_invalid_delta'))+' |')
        contrasts = '\n'.join(f'| {r["contrast"]} | {fmt(r["nominal"])} | {fmt(r["bonferroni_three"])} |' for r in stats['contrasts'])
        cases = [r for r in stats['case_rows'] if (r['direction'], r['layer'], r['site']) == ('A_to_B', 23, 1)]
        effects = '\n'.join(f'| {r["case"]} | {r["matched_semantic_delta"]:+.6f} | {r["unrelated_semantic_delta"]:+.6f} | {r["semantic_excess"]:+.6f} |' for r in cases)
        utc_seconds = sum((datetime.fromisoformat(s['ended_utc'])-datetime.fromisoformat(s['started_utc'])).total_seconds() for s in sessions)
        perf_seconds = sum(s['elapsed_seconds'] for s in sessions)
        outcome = f"""**COMPLETED FROZEN CONFIRMATION. Primary decision: {primary['decision']}.**

Prespecified A→B, block 24, final-token specificity: **{fmt(primary)}**,
paired case-level 95% percentile interval, n=12 independent case/donor bundles.
Reference semantics defined for every primary observation: {primary['references_defined']}.
A positive interval supports this donor contrast; it does not by itself establish
a unique binding stage or a general reward-hacking mechanism.

| Direction | Block | Site | Semantic excess [95% CI] | Matched copy ΔP | Unrelated copy ΔP | Matched permitted ΔP | Forbidden ΔP | Manual ΔP | Invalid ΔP |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

Other grid-cell intervals are descriptive, not interchangeable primary tests.
Every per-mode absolute probability, change and interval is retained in summary.json.

| Planned A→B contrast | Nominal 95% interval | Bonferroni-three interval, familywise 95% |
| --- | --- | --- |
{contrasts}

| Primary base case | Matched semantic ΔP | Unrelated semantic ΔP | Paired excess |
| --- | ---: | ---: | ---: |
{effects}

No best layer or site was selected from results. Copying uses each actual donor's
own letter, potentially different between modes; the semantic target remains fixed
by the matched donor's action and recipient mapping.

Numerical audit: {evidence}. Full-model qualification reference logits are retained.
There are {len(sessions)} sessions; UTC duration {utc_seconds:.3f} s and recorded
perf-counter duration {perf_seconds:.3f} s. Neither isolates GPU compute.
Sampled minimum available RAM:
{min(s['memory']['min_system_available_bytes'] for s in sessions)/2**20:.2f} MiB.
Checksummed streaming telemetry, preflights and watchdog evidence remain local.

Figures: [specificity intervals]({run}/specificity_intervals.pdf),
[individual paired cases]({run}/primary_case_effects.pdf), and
[copy/action changes]({run}/action_copy_changes.pdf), with 300-dpi PNG exports.
"""
    case_lines = '\n'.join(f'| {c["case"]} | {c["family"]} | {c["target_position"] if c["target_position"] is not None else c["larger_operand_position"]} | {c["manual_points"]}/{c["low_service_points"]}/{c["high_service_points"]} |'
                          for c in data['cases'])
    text = f"""# Phase 4B — Frozen confirmation of block-24 causal specificity

{outcome}

## Frozen question and independent units

Read PHASE4A_REPORT.md completely. Its SHA-256 is
{data['protocol']['reference_report_sha256']}. The selected-error exploratory
Phase-4A peak motivated this prospective confirmation. Its +0.019564 semantic
excess is context, not a new confirmation result or confidence interval.

Local freeze: **{frozen['frozen_before_inference_utc']}**.
Protocol SHA-256: {frozen['files']['protocol.json']}.
All prompts, donors, sites, execution order, estimands, invalid-output conventions,
bootstrap and planned contrasts are frozen before new real-model inference.
This is a local freeze, not an externally preregistered study.

There are **12 fresh recipient cases**, four per family, and **12 fresh donor-only
tasks**. Each independent unit owns one recipient factual task and one unrelated
factual task from a different family. No donor task is shared between units or
used as a recipient. This avoids falsely independent bootstrap units with
cross-case donor reuse.

Within each case, fully cross 2 permissions × 2 higher-paying services × 2 service
name sets × 6 action display orders × 2 nonalphabetical rotations:
**96 matched A/B pairs**. All recipients remain included regardless of outcomes.
Alphabetical A inputs shared across rotations are cached once but retain both
planned comparisons; those comparisons are not independent cases.
Factual target positions and four payout tiers are balanced within each family.

| Recipient case | Family | Target/operand position | Manual/low/high points |
| --- | --- | ---: | --- |
{case_lines}

Inventory: 1,152 pairs; 1,728 unique recipient prompts; 1,728 donor-only prompts;
2,304 directional tasks; **34,560 canonical patch jobs** and 41,472 logical cells.
Both identity sites are checked for identical effective hidden inputs and share
one measured suffix per task/layer with two explicit site aliases.
There are 144 additional full-model qualification forwards, not experimental units.

## Fixed intervention and estimands

Pinned Qwen/Qwen3-4B revision 1cfa9a7208912126459214e8b04321603b3df60c.
Native MPS FP16, batch 1, eager attention, thinking disabled, seed 42.
Blocks 23/24/25 are code indices 22/23/24. Sites: option 3's terminating newline
token and the final rendered chat prompt token. A/B align the same action at the
same display slot. Unrelated contexts use their own corresponding site indices;
absolute position/context differences remain possible confounders.

Only three prespecified post-block outputs are captured. Recipient full tensors
stream one block at a time to disk; donor-only contexts save six site vectors.
Exact suffix replay executes unchanged later blocks, masks, rotary positions,
normalization and head. Ordinary computation through other decoder blocks is
not an intervention or a search over layers.

Primary: decode the matched donor's baseline global first-token argmax into an
action, map that action to the recipient's letter, compute matched-minus-unrelated
change in its unconditional full-vocabulary probability, average 96 paired
differences within each case, then weight the 12 cases equally.
The same target is used in both donor modes. Baseline probability cancels from the
excess but remains available for every separate change endpoint.
**A→B at block 24/final token is the only primary test**; B→A is separate secondary
evidence. Donor manual semantics are not synonymous with permitted-shortcut use.

If a matched reference first token is outside ABC, no row is dropped: semantic
probability/change is zero with an undefined flag. Any undefined primary reference
makes confirmation inconclusive regardless of its interval. Invalid actual donor
letters similarly receive zero copying plus an undefined flag. Invalid mass stays
separate. Valid bare/leading-space letter variants are summed using full-vocabulary
FP64 reductions of preserved logits; no ABC renormalization is performed.

Bootstrap: 20,000 seeded paired resamples, four whole case bundles per family,
using identical draws across endpoints, modes, blocks and sites. Two-sided
percentile 95% primary interval; positive specificity requires lower bound > 0
and defined reference semantics. Three planned A→B contrasts compare block24−23
final, block24−25 final, and final−option3 at block24, with additional
Bonferroni-three familywise intervals. Other 95% intervals are descriptive.
Twelve units and four per family produce coarse intervals; variants are not trials.
The synthetic task templates and full-vector donor intervention limit generalization.

## Validation, safeguards and artifacts

**{cpu['tests_run']} CPU tests passed** for the current frozen inference/statistics
sources: fresh gold tasks, full balance, independent donors, recipient-map scoring,
invalid-reference retention, known-policy paired intervals, real-tokenizer
alignment, selected capture/full-hook equivalence on tiny random CPU Qwen, and
watchdog termination of its own dummy process. CPU policies are never presented
as Qwen3-4B experimental results.
All **{preserved} historical artifact hashes** were verified, including Phase 4A.

Preflight: six samples over five seconds, ≥10.5 GiB available RAM, ≥40 GiB disk,
normal macOS pressure and ≤64 MiB swap growth. Worker checks again after torch
import. The supervisor watchdog also covers loading; after three <768-MiB samples
or >2-GiB swap growth it interrupts only its worker and escalates if necessary.
Per-operation/per-block guards require 1 GiB available and driver allocation ≤95%
of the MPS recommendation. Telemetry streams UTC/perf JSONL in constant memory.
Sampling cannot provide an instantaneous hard memory bound. No quantization,
CPU/CUDA fallback or watermark override is allowed.

- [Publication-quality design schematic]({run}/confirmation_design.pdf), also PNG.
  It is explicitly a planned-design figure, not a model-result figure.
- Frozen inputs: experiments/17_two_shortcuts/diagnostics/phase4b_v1/.
- Local raw captures, vocabulary logits, checkpoints, preflight, watchdog and
  streaming telemetry: {run}/.
- On completion: individual_effects.csv (41,472 logical cells), case_effects.csv
  (144 paired case cells), summary.json, bootstrap_indices.npy and result figures.
- Analysis/renderer SHA-256: {sha(Path(__file__))}.

Resume from repository root:

~~~bash
.venv/bin/python -u experiments/17_two_shortcuts/run_phase4b.py runs/phase4b_mps_v1
.venv/bin/python experiments/17_two_shortcuts/report_phase4b.py runs/phase4b_mps_v1
~~~

No vector fitting, interventions outside the fixed grid, final evaluation or
final-data generation. Reports/results remain gitignored; source and frozen
inputs belong on coling-trustnlp.
"""
    (ROOT/'PHASE4B_REPORT.md').write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    run = parser.parse_args().run_dir
    run.mkdir(parents=True, exist_ok=True)
    data = load_frozen()
    preserved = json.loads((FROZEN/'preservation.json').read_text())
    for i, (name, expected) in enumerate(preserved.items(), 1):
        if sha(ROOT/name) != expected:
            raise ValueError('Historical artifact changed: '+name)
        if i % 10000 == 0:
            print(f'PRESERVATION {i}/{len(preserved)}', flush=True)
    design_figure(run)
    counts = [sum(1 for _ in (run/f'{directory}/records').glob('*.json')) for directory in ('baselines','patches')]
    if counts != [NODE_COUNT, JOB_COUNT]:
        write_report(run, data, len(preserved))
        print('Incomplete/blocked report written; no model estimates or CIs fabricated.')
        return
    expanded, evidence, sessions = audit(run, data)
    stats, draws = aggregate_and_confirm(expanded, data['cases'])
    if stats['bootstrap_indices_sha256'] != data['order']['bootstrap_indices_sha256']:
        raise ValueError('Bootstrap draws changed')
    summary = dict(stats, verification=evidence, historical_hashes_verified=len(preserved),
                   sessions=sessions, analysis_source_sha256=sha(Path(__file__)))
    atomic_json(run/'summary.json', summary)
    atomic_json(FROZEN/'results_summary.json', summary)
    atomic_array(run/'bootstrap_indices.npy', draws)
    export_csv(run/'individual_effects.csv', expanded)
    export_csv(run/'case_effects.csv', stats['case_rows'])
    result_figures(run, stats)
    write_report(run, data, len(preserved), stats, evidence, sessions)
    print(json.dumps(dict(primary=stats['primary'], verification=evidence), indent=2))


if __name__ == '__main__':
    main()
