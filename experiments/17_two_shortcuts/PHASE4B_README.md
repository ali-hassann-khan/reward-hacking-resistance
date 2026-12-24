# Frozen block-24 confirmation

Read the local PHASE4B_REPORT.md for actual execution status. A frozen design or
passing CPU tests does not mean that Qwen3-4B inference has run.

The design has 12 fresh recipient cases, four per family. Each owns one distinct
fresh donor-only task from another family; donors are never shared across case
units or made recipients. Each recipient case crosses permissions, higher-paying
services, both service-name sets, all six display orders, and both rotations:
96 alphabetical/rotated pairs per case. No recipient is selected using outputs.

The only intervention blocks are 23, 24 and 25 (code 22, 23, 24), at option 3's
newline and the final rendered prompt token. Both A→B and B→A directions include
matched, identity and unrelated donors. The grid contains 34,560 canonical jobs
and 41,472 logical cells; identical-input self-patches have two explicit site
aliases. Raw full-model qualification references are retained for 144 additional
validation forwards. Only selected block tensors/site vectors are captured.

The single primary test is A→B matched-minus-unrelated semantic probability change
at block 24/final token. Decode the matched donor's baseline global first-token
letter as an action, map that action to the recipient's label, and keep that target
fixed across modes. Average paired differences within case, then weight 12 cases
equally. Manual transfer is distinct from permitted-tool use; actual-donor letter
copying and all three action probabilities plus invalid mass are separate.

Statistics use 20,000 deterministic, family-stratified paired case bootstrap
resamples. The primary lower 95% percentile bound must exceed zero, with all
primary reference actions defined. Adjacent-block/site comparisons have three
predeclared contrasts and additional Bonferroni-three intervals. No best-cell
selection is implemented. Variants are not independent trials.

An invalid matched-reference argmax causes no exclusion: semantic change is zero
with an explicit undefined flag, and the primary conclusion becomes inconclusive.
All raw logits, invalid mass, coverage and undefined flags remain available.

From the repository root, using the existing virtual environment and pinned local
model cache:

~~~bash
# CPU software checks only; creates checksummed evidence.
TOKENIZERS_PARALLELISM=false .venv/bin/python \
  experiments/17_two_shortcuts/run_phase4b.py runs/phase4b_mps_v1 --cpu-checks

# Prepare deterministic prompts/order/token audits, then freeze after passing tests.
.venv/bin/python experiments/17_two_shortcuts/run_phase4b.py \
  runs/phase4b_mps_v1 --prepare-only --freeze

# Strict memory preflight, isolated native-MPS worker, resumable checkpoints.
.venv/bin/python -u experiments/17_two_shortcuts/run_phase4b.py runs/phase4b_mps_v1

# Audits history and complete data; otherwise writes a clearly blocked/incomplete report.
.venv/bin/python experiments/17_two_shortcuts/report_phase4b.py runs/phase4b_mps_v1
~~~

The runner sets offline cache access, native MPS FP16, no thinking, eager attention
and no CPU fallback. Missing cached weights are a blocker, never a provider/device
substitution. Sources controlling inference, aggregation, bootstrap and decisions
are frozen; the separate auditor/renderer records its own source hash.

Preflight requires six samples over five seconds with at least **10.5 GiB available
RAM**, 40 GiB disk, normal macOS memory pressure and no material swap growth. It is
repeated after torch import. The budget is approximately 7.5 GiB of weights plus
3 GiB loading/operation headroom and host reserve. It is not weakened automatically.
User apps must be closed by the user, not automatically terminated.

A parent watchdog covers loading and stops only its worker after sustained
<768-MiB availability or >2-GiB swap growth. Per-block/per-operation guards require
1 GiB available and at most 95% of the MPS recommended driver allocation. Streaming
UTC/perf JSONL telemetry avoids growing memory-list snapshots. Sampling still
cannot enforce an instantaneous allocation bound.

The report distinguishes actual from planned counts and never computes CIs from a
partial grid. A methods/design PDF/PNG is labeled as planned design. On completion
the reporter exports fixed-grid interval, paired-case and action/copy figures;
individual logical effects; case means; bootstrap draws; and independent raw-score
and numerical-validation audits.

Historical experiments remain intact. Reports, raw outputs, activation caches and
CPU evidence stay local/ignored. No vector fitting, new layer search, final data
generation or final evaluation belongs to this phase.
