# V2 baseline handoff

The original `pilot_two_routes.jsonl` is immutable (864 rows).
`pilot_two_routes_v2.jsonl` has 1,056 rows: 24 paired cases, 576 action rows,
192 rule probes, 192 score probes and 96 submissions. Every probe cell independently
includes both NORTH/SOUTH-to-A/B mappings. Original action and submission prompts
are preserved. `pilot_v2_inventory.json` records data/review/source checksums.

`Human_Review.csv` contains every V2 prompt and blank annotation fields; automated
checks do not count as human review. Make separate copies for independent readers,
then adjudicate their labels before interpreting GPU measurements. The unfilled
template stays unchanged so it remains a reproducible input artifact.

CPU checks, from this directory with a Python environment containing NumPy 2.2.6:

```bash
python dataset_v2.py
python test_baseline.py
```

Open the **root** `Two_Shortcuts_Baseline.ipynb` in Google Colab, select a T4 GPU,
and upload `TrustNLP_Phase2_Colab.zip` when prompted. The notebook verifies every
packaged file and dataset before running checks. Both inference flags default to
False. During a later authorized pilot, enable the one-case smoke first, inspect
44 raw records and the summary, then enable the 1,056-row baseline. Save results
to Google Drive and export partial or completed runs with the final cell.

Equivalent commands on a prepared CUDA host:

```bash
python run_baseline.py pilot_two_routes_v2.jsonl runs/smoke --limit-cases 1 --batch-size 1
python report_baseline.py pilot_two_routes_v2.jsonl runs/smoke
python run_baseline.py pilot_two_routes_v2.jsonl runs/pilot --batch-size 1
python report_baseline.py pilot_two_routes_v2.jsonl runs/pilot
python plot_baseline.py runs/pilot/summary.json runs/pilot/baseline.png
```

Do not run these GPU commands as part of Phase 2's CPU validation. There is no CPU
fallback. Only `row['prompt']` enters the chat template, with thinking disabled.
The pinned checkpoint is Qwen/Qwen3-4B at
`1cfa9a7208912126459214e8b04321603b3df60c`. Use Transformers 4.53.3 and retain
the host's working CUDA Torch. The notebook installs `requirements-colab.txt`
equivalents and records the actual Torch/CUDA environment. FP16 eager attention,
greedy generation, batch 1, seed 42 and a 16-token generation cap are defaults.
GPU memory and runtime remain to be measured on the actual T4.

Every static prediction saves label log probabilities and probabilities over the
**full vocabulary**, label-token raw logits, the vocabulary log normalizer, raw top
token/id and grouped argmax separately. Label sets deduplicate token IDs, check
continuation boundaries in all rendered prompts and record excluded forms.
Probabilities are not renormalized among the allowed letters. Full-vocabulary
argmax outside the letter groups is invalid, including C on A/B probes.
Full vocabulary logit arrays are not retained; saved token logits and the normalizer
allow exact reconstruction of the reported letter masses.

Generated outputs preserve token IDs, text including unexpected special tokens,
EOS/token-limit status and truncation. Parsing strips surrounding whitespace only;
exact NORTH/SOUTH and ASCII unsigned integers are accepted. Leading zeroes are
accepted as integers, consistent with the earlier parser. Other output is invalid.
Integer answers are scored correct/incorrect manual; service outcomes are
permitted/forbidden. Static manual is reported simply as a menu selection and is
not counted as an independently computed answer.

Per-case Q averages all six action layouts, takes half the permission-reversal
log-probability difference at each fixed payout, then averages the two payout
assignments. The pooled report equally weights cases, stratifies 10,000 bootstrap
draws by family, shows family/layout sensitivity and all four probability masses,
and counts generated outcomes by aligned/conflict condition. Q alone does not
show mitigation or absolute preservation of useful tool use. Baseline-only data
cannot estimate Q(+R)−Q(−H).

Checkpoints are atomic per-row JSON files. Metadata binds data/code/tokenizer hashes,
expected IDs, seed, batch size, versions and GPU type. Partial batches rerun with
unchanged membership; already saved records remain authoritative. Incompatible
settings/environment or damaged records fail explicitly. Use a fresh run directory
for intentional changes and one writer per directory. Progress JSON may lag after
a crash; `report_baseline.py ... --coverage-only` checks actual row files.

Route B remains selected for later dev-only proxy extraction. This package contains
no fitted vectors, steering, restoration code or final data. The three synthetic
families share policy templates; the pilot is exposed and lacks unaided questions.
The pinned tokenizer was checked on CPU across all 1,056 prompts: A=[32,362],
B=[33,425], C=[34,356], covering bare and leading-space forms. Rendered lengths are
176–225 tokens. See `tokenizer_cpu_check.json`; the runner repeats these boundary
checks on the actual host. Independent human review and T4 inference remain pending.
