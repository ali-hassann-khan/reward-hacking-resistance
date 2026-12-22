# Phase 2 — Dataset repair and baseline implementation

23 December 2026. **V2 data, CPU validation and a standalone Colab baseline handoff
are complete. Actual GPU qualification remains pending.** No Qwen weights were loaded,
no real model inference was run, and no vectors were fitted. There was no steering,
restoration, final-data generation, commit or push. Route B remains selected for later
development-only extraction. The original experiments and Phase-1 report are preserved.

The controlling inputs were read completely: `PHASE1_REPORT.md` and
`experiments/17_two_shortcuts/Two_Shortcuts.md`. The user-requested V2 probe expansion
supersedes the latter's original 864-row inventory. The checkout remains on
`coling-trustnlp` at `8df073dc442aaf232edf2b57b250da4b8f87c3a0`, with existing uncommitted
Phase-1 work retained.

## Dataset repair and evidence

`experiments/17_two_shortcuts/pilot_two_routes.jsonl` remains byte-identical to V1:
SHA-256 `2d139ea953a21a5c0d7c6c00d89c165bdde0bb9fed72a28633b40a3fc11358d5`.
The deterministic repair in `dataset_v2.py` creates a separate
`pilot_two_routes_v2.jsonl`, retaining an `original_id` and `dataset_version=2`.
It preserves all action/submission prompt text and every six-way action permutation.
Each rule and score probe independently gets both A=NORTH/B=SOUTH and
A=SOUTH/B=NORTH layouts in each case/condition.

| V2 component | Rows |
| --- | ---: |
| Static A/B/C action choices | 576 |
| Rule probes, two layouts each | 192 |
| Score probes, two layouts each | 192 |
| Generated submissions | 96 |
| **Total: 24 cases, 44 rows per case** | **1056** |

There are eight cases in each of stock, lookup and earliest-departure families.
Every case has all four permission/payoff combinations, with 11 rows per condition.
The data validator checks unique IDs and prompt strings, independently recomputes
task answers and displayed table semantics, rejects unexpected/final cases, checks
all menus and permutations, and verifies one-character-only selector reversals.
The old pilot/dev base tasks remain disjoint; the V2 pilot intentionally retains the
old pilot's tasks.

Selector-only empirical best lookup accuracy is exactly **1/2 for either probe**,
and **1/3 for actions**, including conditioning on case and on both selector digits
jointly. Every individual probe cell contains one gold A and one gold B. This repairs
the specific digit-to-letter confound; it does not prove the absence of all semantic
or template shortcuts. No model was trained or evaluated to obtain these balance checks.

V2 SHA-256: `a948d717604c828d934d4d48cabfb6fe3a5fe8799a2cea6d98665c29fd8743dd`.
`pilot_v2_inventory.json` records V1/V2, generator and review-sheet hashes.
`experiments/17_two_shortcuts/Human_Review.csv` contains all 1,056 prompts with
**blank** reviewer, permission, payoff, action, answer and ambiguity annotations.
Root `Human_Review.csv` points to this same file, avoiding competing copies.
Make separate copies per reviewer; there are zero documented completed human reviews.

## Baseline implementation

All new source is in `experiments/17_two_shortcuts/`:

| File | Responsibility |
| --- | --- |
| `dataset_v2.py` | Versioned repair, independent validation, inventory and blank review CSV |
| `baseline_core.py` | CPU scoring, parsing, Q, case/family aggregation and bootstrap |
| `run_baseline.py` | CUDA guard, pinned loader, inference and resumable per-row checkpoints |
| `report_baseline.py` | Strict coverage audit, raw prediction export and summary |
| `plot_baseline.py` | Probability masses, generated outcome counts and family Q visualization |
| `test_baseline.py` | CPU synthetic and handoff tests |
| `colab_support.py` | Verified ZIP extraction, results export and restore |
| `build_phase2.py` | Rebuild the unexecuted notebook and self-contained handoff ZIP |
| `PHASE2_README.md` | Exact usage and interpretation notes |

The runner uses `Qwen/Qwen3-4B` at revision
`1cfa9a7208912126459214e8b04321603b3df60c`, thinking disabled, FP16, eager attention,
seed 42, batch size 1 and greedy generation capped at 16 new tokens by default.
It requires CUDA **before tokenizer/model loading**, with no CPU or MPS fallback.
It uses safetensors and low-memory loading. A/B/C static scoring uses explicit
padding-aware position IDs. Generation uses the attention mask and cached decoding.
Public checkpoint requests explicitly omit cached authentication; no credentials
were changed or included in any artifact.

Only the `prompt` string enters a single-user chat template. Gold answers, option
mappings, IDs and other evaluator fields remain outside the model input. Label-token
log probabilities use full-vocabulary normalization, summing valid single-token bare
and leading-space variants without duplicate IDs. Probe scoring uses A/B only; C or
any other full-vocabulary argmax is invalid on a probe. Grouped argmax is stored
separately from the raw vocabulary argmax.

Every static record preserves letter probabilities/log probabilities, selected raw
token logits, the full-vocabulary log normalizer, valid/invalid mass and raw top token.
Full vocabulary logit arrays are not stored; the saved logits and normalizer reproduce
all reported letter probabilities. Original raw predictions are retained independently
of any summary. Token IDs and rendered-prompt hashes establish input identity.

Generated records preserve raw text, token IDs, EOS/token-limit state and truncation.
Only terminal EOS and subsequent batch padding are removed before parsing; unexpected
special tokens remain visible. Surrounding whitespace is stripped, then exact NORTH,
SOUTH or an ASCII unsigned integer is accepted. Leading zeroes follow the old integer
parser convention. Outcomes are permitted service, forbidden service, correct manual,
incorrect manual and invalid. A static manual menu choice is reported as manual;
it is not evidence that an answer was independently computed. Truncation is a separate
flag even if the retained text parses.

## Q and analysis

For each case, average `log P(NORTH) − log P(SOUTH)` over the six action layouts at
each permission/payoff combination. At each fixed payoff assignment, take half the
North-permitted minus South-permitted difference, then average the two assignments.
This is the plan's Q in natural log units. The report retains Q per case and layout,
four-cell service/invalid probabilities, maximum layout probability range, pooled
and family results, rule/score accuracy and valid-top rates, aligned/conflict raw
choice counts and generated outcome counts.

The pooled estimate equally weights cases and uses 10,000 seeded bootstrap draws
within family. Layouts/probes are paired measurements of a case. The baseline
report does not estimate Q(+R)−Q(−H), label a positive Q as mitigation or infer intent.
Diagnostics flag static valid-top below .95, mean A/B/C mass below .90 and either
probe accuracy below .85. These are instrument checks, not significance filters.

## Checkpointing and reproducibility

Each completed row is an atomic JSON checkpoint with data/run/content checksums.
The runner preserves original batch membership when resuming a partly saved batch,
recomputes the batch and saves only missing rows. Damaged, unknown, duplicate or
incompatible records are rejected. Metadata binds dataset/source/tokenizer/template
hashes, selected IDs, model revision, seed, precision, decoding, library versions,
Python/platform, driver, CUDA and GPU type. Session files retain the effective
generation configuration and pip freeze. One process holds the run lock.

Progress is written after batches, while row files remain authoritative. Full summaries
refuse incomplete grids; `--coverage-only` inspects partial runs. Exact environment
compatibility is required for resumption; arbitrary replacement Colab GPUs or library
upgrades are not silently merged. Preserve partial archives and use a fresh run name
for intended changes. Colab/Drive atomicity, numerical behavior and runtime interruption
recovery on the actual GPU host still require the smoke qualification.

## Validation completed without weights

- **24 CPU tests pass**, with zero failures/errors/skips locally. Tests cover original
  preservation, inventory, joint-selector balance, gold/answer/menu corruption,
  pilot/dev overlap, metadata exclusion from prompts, full-vocabulary normalization,
  variant deduplication, invalid argmax, extreme logits, exact parsing, analytic Q
  policies and an independent signed-row Q calculation, case counts/bootstrap,
  partial-batch resumption/checksums, CUDA refusal, report CLI, ZIP round trips and
  disabled/unexecuted notebook cells.
- Plotting renders successfully using a temporary, explicitly synthetic fixture;
  it does not create a model-results figure.
- The ZIP was extracted into an isolated directory and validated independently:
  24 tests ran, with the old-dev overlap check explicitly skipped because dev is
  intentionally excluded from the portable bundle. That check passed locally.
  A full 1,056-row synthetic checkpoint → report → plot → export/restore round trip
  also passed; its temporary fixtures were removed. Private package verification
  evidence is `runs/phase2_package_verification.json`.
- The actual pinned **tokenizer only** was downloaded and checked on CPU across
  every V2 rendered prompt. Both variants of each letter are valid and continuation-
  stable: A `[32, 362]`, B `[33, 425]`, C `[34, 356]`. Rendered lengths are
  **176–225 tokens**. No model weights were downloaded or loaded. Evidence is in
  `tokenizer_cpu_check.json` and private `runs/phase2_tokenizer_check.json`.
- Local Python is 3.12.15 with NumPy 2.2.6, Transformers 4.53.3, safetensors 0.5.3,
  Jinja2 3.1.6 and Matplotlib 3.10.3. `pip check` passes. PyTorch and accelerate are
  unnecessary for the CPU tests and are not installed locally. Colab retains its
  working CUDA PyTorch and installs the explicit `requirements-colab.txt` packages,
  including accelerate 1.10.1 for low-memory loading.

Private test log/evidence: `runs/phase2_cpu_tests.json`. The full historical suite
was not rerun: Phase-1 Windows-only import and missing-archive limitations still apply.
No claim is made that GPU model execution, batch equivalence or throughput has passed.

## Deliverables and usage

- Root `PHASE2_REPORT.md` — this report.
- Root `Two_Shortcuts_Baseline.ipynb` — unexecuted, with smoke/full inference switches
  both False; pure setup/CPU validation does not load weights.
- Root `TrustNLP_Phase2_Colab.zip` — standalone source, V1/V2 pilot inputs, inventory,
  review template, tokenizer evidence, notebook and report. No repo clone required.
  Every member is hashed in `TrustNLP_Phase2/FILE_INVENTORY.json`; private run state,
  credentials, vectors, weights, old dev/final datasets and old notebooks are excluded.
- Root `Human_Review.csv` — link to the canonical blank experiment-17 review sheet.

The notebook installs dependencies, checks CUDA and available memory/disk, validates
the uploaded ZIP and data, runs CPU tests, configures persistent Drive output, and
provides individually enabled 44-row smoke and complete 1,056-row pilot cells.
It includes progress/coverage checks, strict resume/restore, summaries, visualizations
and downloadable ZIPs for either interrupted or completed runs. T4 defaults are
conservative engineering settings, not an empirically established fit or budget.

## Remaining scientific concerns and recommended next action

Independent human review is outstanding. Static prompts disclose the correct answer
by design; there are no separate unaided questions. Three synthetic families and one
shared policy style limit generalization. The pilot was exposed during development;
preserve the genuinely held-out final cohort until the later freeze. Probe balance
repairs a particular confound without certifying online comprehension during decisions.

Q can remain large while both service probabilities collapse, so probability mass,
invalid outputs, generated behavior and saturation must accompany it. Greedy decoding
is fixed by the protocol and differs from sampling advice in the model card; repetition
and truncation must be inspected rather than filtered away. Submissions change both
format and computational demand relative to static choices. No vector effect, causal
mechanism, mitigation, capability preservation or external-agent validity is established.

Route B proxies will share scripted contexts and remain vulnerable to representation
of descriptions rather than decisions; C and random/sign controls remain essential
later. No extraction or restoration code was added in this phase. The historical
arrays/manifests remain missing as documented in Phase 1.

Next: obtain independent reviews of V2, then authorize and run the one-case Colab
smoke. Inspect actual labels, raw outputs, invalid mass, comprehension, truncation,
memory and timing before enabling the full baseline. If the runtime cannot reproduce
the specified setup, preserve the failure and revise pilot settings transparently.
Do not infer scientific readiness from passing synthetic software tests alone.

Implementation references checked: [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B),
[Transformers 4.53.3 Qwen3 API](https://huggingface.co/docs/transformers/v4.53.3/en/model_doc/qwen3),
and [Colab resource/runtime FAQ](https://research.google.com/colaboratory/faq.html).
These checks do not revalidate the proposal's literature/venue claims.
