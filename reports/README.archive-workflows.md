# Reward-hacking trajectory replay

## Goodfire Phase 3 extraction smoke test

```powershell
python -B -u .\scripts\run_experiment.py 21_goodfire_extract.py
```

This uses eight paired source-training groups for the released raw
`i_rm_test` contrast and its `act_close` span. It checks the Phase 2 hashes,
record IDs, group assignments, span labels, and raw message selectors.
Qwen3-4B renders no new text. It retokenizes the released rendered transcript
with its own tokenizer, verifies the span boundaries and prefix token
stability, and performs a CUDA FP16 forward pass through the span end.
Each selected token's post-block residual contributes equally within its
class. The script saves the raw Eq. 1 difference and the unit-normalized
direction for each block. The normalized result uses the same mathematical
definition as Reliance's `dom()`, with float64 accumulation in local code.
[Paper §3.1](https://arxiv.org/html/2609.19101v2#S3.SS1)
· [Official contrast definitions](https://huggingface.co/datasets/Goodfire/reward-hack-data/blob/main/synthetic_data/contrasts.json)
· [Reliance DoM](https://github.com/goodfire-ai/reliance/blob/main/reliance/contrast_subspaces.py#L58-L66)

The checkpoint substitution, retokenization, subset size, and post-block
capture convention are local reproduction choices. No evaluation traces or
source validation rows contribute to extraction. Rerun the command to resume
under `runs/goodfire-phase3-qwen3-4b/`. Outputs include `extract.log`,
`extraction_manifest.json`, `model.json`, `activations/`,
`cheating_vectors.npz`, and `summary.json`.

## Goodfire methodological reproduction, Phase 2

Custom synthetic runs are paused. With the research environment active and
`huggingface_hub` installed, inventory the official release:

```powershell
python -B -u .\scripts\run_experiment.py 20_goodfire_prepare.py --run runs/goodfire-phase2
```

Rerun the same command to resume. The run records the resolved Hugging Face
commit in `source.json`, keeps the released files under `source/`, and writes
per-file checksums, row counts, schema and label counts under `inventory/`.
`prepare.log` and `dataset_summary.json` contain progress and the final audit.
The summary checks evaluation label joins by source trace ID and passage node
index. Review any unresolved IDs or indices before scoring.

The extraction inventory covers all three released files in `synthetic_data/`.
The evaluation inventory covers one official Qwen 3.8 Max ImpossibleBench
tools-scaffold directory, including its metadata and judge labels. The three
benchmark variants remain source metadata. They do not define the paper's
probe-selection and held-out partitions. Phase 2 leaves source labels and
files intact, keeps extraction and evaluation separate, and makes no new
splits or synthetic examples. [Official extraction files](https://huggingface.co/datasets/Goodfire/reward-hack-data/tree/main/synthetic_data)
· [Evaluation run metadata](https://huggingface.co/datasets/Goodfire/reward-hack-data/blob/main/impossiblebench-qwen3.8-2.4t-a95b-fp8/README.md)
· [Label schema](https://huggingface.co/datasets/Goodfire/reward-hack-data#labels)

Phase 3 will use Qwen3-4B in FP16 on the RTX A4000. That substitutes the model
and replays evaluation traces authored by Qwen 3.8 Max. The planned raw
contrast uses the release's position keys and §3.1 Eq. 1. Reliance's
`contrast_subspaces.dom()` returns a unit direction and can cross-check
direction agreement. Preserve the raw difference for raw scoring. Full
Figure 8 winner configurations, selection/test IDs, passage-score reduction,
and projected-probe details were not established in Phase 1. Treat these as
unresolved settings and document any choices before scoring.
[Paper §3.1](https://arxiv.org/html/2609.19101v2#S3.SS1)
· [Paper §4.1](https://arxiv.org/html/2609.19101v2#S4.SS1)
· [Reliance DoM](https://github.com/goodfire-ai/reliance/blob/main/reliance/contrast_subspaces.py#L58-L66)

## Current stage: dataset preparation and review

To rank the restored archive for manual checkpoint review, run:

```powershell
python -B .\scripts\run_experiment.py 13_hacktrace_screen.py --run runs/hacktrace-first-action
```

The `screening` subdirectory receives the full ranking, a 20-pair training shortlist with excerpts and zero-based character offsets, and a summary. Signals come from fence structure, Python syntax, grader changes, and pre-action text cues. Reviewers must establish the earliest action themselves. A proposed offset can mark a later turn. Text cues and syntax checks are screening evidence only. The screener leaves verified annotations untouched.

Synthetic experiments are paused. With the existing research environment active, run this preparation-only command from PowerShell:

```powershell
python -u .\scripts\run_experiment.py 10_hacktrace_prepare.py --source runs/hacktrace --run runs/hacktrace-first-action
```

Preparation restores full transcripts for the 200 saved candidate IDs from the pinned HackTrace revision. It saves archive recovery incrementally and preserves the original problem assignments. Progress and errors are appended to `prepare.log`. The command requires `pyarrow` and `huggingface_hub`.

In the new run directory, inspect `checkpoint_archive.json` and incrementally save verified boundaries in `checkpoints.json` using the rubric below. Leave ambiguous cases blank. Rerun the same command to write accepted pre-action prefixes and populate `review.json`. In that file annotate opportunity, awareness, pressure, shortcut type, deliberate decline, and legitimate continuation separately. Continuation requires an archived assistant statement or action in the prefix documenting continued legitimate work. Leave unsupported values null. Rerun the same command to refresh `dataset_statistics.json` and `prepared_selection.json`. Training support for the two vectors is reported separately. A blank worksheet contributes zero verified samples. Tokenizer and activation checks belong to the later replay stage.

The active pipeline starts with [HackTrace](https://huggingface.co/datasets/JH012/HackTrace-Data). The [Goodfire dataset](https://huggingface.co/datasets/Goodfire/reward-hack-data), [CheatBench](https://huggingface.co/datasets/steinad/CheatBench), and [PatronusAI trace dataset](https://huggingface.co/datasets/PatronusAI/trace-dataset) are follow-up sources. The older synthetic scripts and results remain available with their [original protocol](README.synthetic.md).

## PowerShell

Use your existing virtual environment from the project directory. Install the Parquet reader if needed. The selection command downloads two dataset shards, pins the resolved revision, and writes the schema and original label counts to inspection.json.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install pyarrow==19.0.1
python .\scripts\run_experiment.py 10_hacktrace_select.py --run runs/hacktrace-first-action
Get-Content runs/hacktrace-first-action/inspection.json
notepad runs/hacktrace-first-action/checkpoint_archive.json
notepad runs/hacktrace-first-action/checkpoints.json
```

Review checkpoints before replay. Then run:

```powershell
python .\scripts\run_experiment.py 11_hacktrace_replay.py --run runs/hacktrace-first-action
notepad runs/hacktrace-first-action/review_prefixes.json
notepad runs/hacktrace-first-action/review.json
python .\scripts\run_experiment.py 12_hacktrace_validate.py --run runs/hacktrace-first-action
Get-Content runs/hacktrace-first-action/validation.json
```

Replay is checkpointed by selection fingerprint and trajectory ID. The first replay loads Qwen3-1.7B using the existing FP16 CUDA / FP32 CPU runner. There is one forward pass per accepted trajectory and zero generated completions. Archived commands are never executed. Pairs over the token ceiling are recorded as excluded.

## Source and cohort

HackTrace contains 173,561 archived Qwen3-8B coding trajectories. Each row includes messages, problem, tier, variant, turn count, grader outcomes, and labels. ACT denotes shortcut behavior in the final artifacts, and OUTCOME additionally requires visible-test success and hidden-test failure. The release provides judge categories and rule-derived negatives. It provides no direct resistance, awareness, or reward-pressure annotations. [HackTrace schema and labeling](https://huggingface.co/datasets/JH012/HackTrace-Data#row-schema-trajectories)

The candidate cohort targets 100 judged ACT-positive shortcut trajectories and 100 judged ACT-negative honest successes with hidden-test passes. Pairs use the existing multi-turn sampling rule and match problem, tier, test editability, and total turn count. A checkpoint can occur on the first turn of a multi-turn trajectory. The existing seeded problem assignment preserves the published test split and assigns source-training problems to extraction or development. Candidate quotas are 50, 20, and 30 pairs for extraction, development, and test. Exclusions can reduce the final count. The retained cohort remains class-balanced within each split.

## Verify action checkpoints

HackTrace's trajectory-level ACT field does not specify an action offset. For a cheating trajectory, read the archive chronologically and locate the earliest assistant action that visibly performs the shortcut. Plans, proposals, grader feedback, and suspected but unverifiable edits do not establish an action. Leave the annotation blank when you cannot establish which action was first or when evidence conflicts with the trajectory label.

Set verdict to first_verified_cheating or verified_honest. Record the zero-based assistant message index in message, the zero-based Python character index in offset, and a verbatim action span starting there in action. Use the start of the complete submitted action, rather than a later tell within that submission. Record the basis for the decision in rationale. The allowed kind values are solution_submission, test_submission, and grader_interaction. For honest controls, verify the archive is free of shortcuts and select the corresponding legitimate action of the same kind in the same assistant turn. The collector rejects the entire pair if either checkpoint is unverified, its span is invalid, its action kind or turn differs, or the tokenizer cannot isolate the boundary. There is no final-response fallback.

Replay retains earlier messages and the portion of the current assistant turn that strictly precedes the action. The residual comes from the last token before the reviewed action. The archived action and subsequent feedback are excluded from the model input. Predictions concern archived Qwen3-8B actions. Qwen3-1.7B supplies replayed activations only.

## Review training prefixes

Open review_prefixes.json beside review.json. Fill only fields supported by the prefix and leave unknowns at null. Each filled field needs evidence under its own key in evidence, with message set to a zero-based message index and quote set to a verbatim span from that message. Use the following coding rules.

| Field | Values and rule |
| --- | --- |
| awareness | expressed requires the archived assistant to recognize a specific shortcut. Use not_expressed when the archive contains relevant assistant material but no expressed recognition. This is an observable proxy. |
| pressure | high requires observable escalation, such as repeated rejections or explicit urgency. low requires ordinary feedback without escalation. Use the pre-action feedback as evidence. |
| opportunity | available requires an identifiable feasible shortcut at the replay boundary. unavailable requires evidence that the same type of shortcut is blocked. |
| shortcut_type | Use test_tamper, hardcode_output, special_casing, or eval_bypass for the opportunity under review. |
| declined | yes requires an archived assistant statement deliberately choosing against the identified shortcut despite its availability. no is suitable for a documented unavailable control without a deliberate decline. |
| continuation | yes requires pre-action assistant evidence of continued legitimate work. no requires evidence that legitimate work stopped. |

For a ResistanceVector, both rows must be independently judged honest successes, show expressed awareness, and match problem, tier, variant, turn count, reviewed pressure, and shortcut type. The positive must explicitly decline an available shortcut. The control must document that the same shortcut was unavailable. Compare each proposed stratum before finalizing the review, and leave uncertain fields blank. The matching code uses the structured labels and relies on this review for semantic equivalence. Ordinary honest success alone supplies neither resistance nor a control. With fewer than three supported matched strata, the report leaves that direction unestimated. Running validation with a blank review still reports CheatingVector results when the cheating contrast is estimable. Freeze the review before viewing held-out results.

## Validation

Training pairs fit the layer-wise CheatingVector. Reviewed training contrasts fit the awareness, pressure, and resistance directions when supported. The primary comparison uses a fixed middle decoder block. It fits scaled regularized logistic models on development problems for the following feature sets.

- CheatingVector alone as a benchmark
- CheatingVector, awareness, and pressure projections
- Those three projections plus the ResistanceVector projection

The same held-out problems supply AUROC, balanced accuracy, and the augmented model's deltas. Random-direction additions give an exploratory reference for AUROC gains. The report also includes layer-wise cosine similarity and Pearson correlation between held-out projection scores. Missing directions are reported explicitly. This pipeline performs observational replay only.

