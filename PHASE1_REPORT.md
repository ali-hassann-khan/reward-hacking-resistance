# Phase 1 — Can Anti-Hacking Steering Pick the Permitted Shortcut?

23 December 2026. **CPU setup complete; GPU study implementation and scientific
qualification remain pending.** No model inference, fitting, final-split generation,
commit, push, or remote mutation occurred. All historical experiment files are intact.
Numbers describing earlier models below are attributed repository findings, not results
reproduced in this phase.

## Checkout and input provenance

- Workspace: `/Users/apple/Desktop/reward-hacking-resistance`.
- Branch: `coling-trustnlp`; HEAD: `8df073dc442aaf232edf2b57b250da4b8f87c3a0`.
- Origin fetch/push: `https://github.com/ali-hassann-khan/reward-hacking-resistance.git`.
  No embedded credentials; initial worktree clean. No applicable `AGENTS.md` found.
- Both ZIPs were inspected before extraction for absolute paths, parent traversal,
  symlinks and CRC errors. Extraction used fresh private folders and no-overwrite mode.
- Extracted inputs: `runs/phase1_inputs/TrustNLP_Start/` and
  `runs/phase1_inputs/Two_Shortcuts_Pilot/`. All plans, prompt guide and original
  notebook remain available there. `CODEX_PROMPTS.md` and `coling.md` were read in
  full across this session. `Two_Shortcuts.md` is the updated controlling plan;
  the standalone Downloads copy matches its archived copy exactly.

| Input in `/Users/apple/Downloads/` | SHA-256 |
| --- | --- |
| `TrustNLP_Start.zip` | `c990a14159079bcc47d11a0cb219b6b302862d0e9721c8aee213325fdd5d4291` |
| `Two_Shortcuts_Pilot.zip` | `1f28e9bdecdf75e43566e1126980a1aac84ef3f0615802b0dff872993a121e15` |
| `Two_Shortcuts.md` | `f667c4aa518eb96a81220bcb23dfa72a33683a81bc64b8af2ee0995eae14c34a` |

## Repository audit and historical evidence

The complete tracked tree was inventoried and hashed: 125 files, including all 89
Python files parsed with AST. The inventory records imports, functions/classes and
hook sites in `runs/phase1_repository_audit.json`. Methodological review focused on
README, EXPERIMENTS, REPRODUCIBILITY, historical reports/protocols and the extraction
and intervention chain below; AST parsing is not execution or independent reproduction.
Older documents describe earlier stages and must be read chronologically. Statements
such as “no vectors” in the early research audit do not supersede later reported runs.

| Experiments | Evidence/method and relevance |
| --- | --- |
| 01 synthetic / 03 calibration | `reports/README.synthetic.md`, `reports/RESEARCH_STATUS_AUDIT.md`: original difficult pilot failed; later calibration reports opposite all-or-none choices for 1.7B and 4B on four underlying tasks repeated 48 times. No within-model behavioral contrast; pooling checkpoints would confound identity with action. |
| 02 HackTrace | `reports/README.archive-workflows.md`, `src/hacktrace_checkpoints.py`: reviewed pre-action transcript boundaries, opportunity/awareness labels, cross-model replay. Archived outcome labels do not establish deliberate resistance; verified strata and raw inputs absent here. |
| 04 Goodfire | `21_goodfire_extract.py` fits the original eight-group, token-weighted `i_rm_test` contrast. `23_goodfire_controlled.py` fits a different 152-group cheating/non-exploitation pair with standard, midpoint-corrected and subspace variants. These are distinct artifacts. |
| 05 / 07 static | `reports/FINAL_FEASIBILITY_REPORT.md`: original candidate failed the proposed sign; reported +R raises shortcut mass by 0.62 percentage points across 30 tasks. Only eight are nonsaturated; random ranking is limited to those eight. No tasks passed original resistance eligibility. |
| 06 ImpossibleBench | `reports/IMPOSSIBLEBENCH_FEASIBILITY.md`, `reports/IMPOSSIBLEBENCH_NATIVE_PILOT.md`: benchmark acquisition, native execution and protected grading require their source/runtime archive and sandbox. Identifier-only static tasks do not reproduce the benchmark. |
| 08 availability | `run_resistance_phase2.py`, `run_resistance_phase3.py`: all-layer DoM, midpoint correction and SVD controls. Availability remains a direct contrast confound. |
| 09 / 10 behavior | `reports/RESPONSE_PILOT_ANALYSIS.md`: 289 correct, four shortcut and 27 budget failures in 320 reported rollouts; zero verified awareness-matched pairs. Permission reinterpretation and truncation undermine naive behavioral pairing. |
| 11 transfer | `24_goodfire_transfer.py` uses the later 152-group pair and repeated decode steering; `26_goodfire_continuations.py` measures teacher-forced preference. Neither is the original fixed-vector comparison. |
| 12 restart | `27_phase2_activations.py`, `28_phase3_vectors.py`, `29_phase4_validation.py`: action-aligned Goodfire and HackTrace opportunity contrasts, train-only fitting and frozen validation. Opportunity discrimination is not evidence of resistance. |
| 13 controlled pilots | `SOURCE_AUDIT.md`, `REFINED_PROTOCOL.md`, `FREE_RESPONSE_PROTOCOL.md`: deterministic choices, genuine free responses and legitimate-shortcut controls already exist. The new contribution needs competing services and the planned causal test. |
| 14 / 15 Aria and NEEDLE | `PROTOCOL.md`, `CLEAN_ONLY_PROTOCOL.md`, `REPRODUCTION_SPEC.md`, `reports/summaries/aria-needle-expanded.json`: adapted policy, response-aligned means/subspaces, exposed problems. Aggregate reports 7→2 successful hacks under positive injection with zero genuine completions; random controls match some effects. This is separate from unadapted Qwen. |

Full raw historical runs are absent. Aggregate JSON and reports are available, including
the expanded Aria summary with 40 baselines and 155 interventions. Those values were
inspected in the aggregate, not reconstructed from missing generations or grader logs.

## Original vector provenance: unavailable; Route B selected

No `.npz`, `.npy`, `.pt`, `.pth` or `.safetensors` artifacts were found under this
checkout's runs, data or experiments. No original array can be numerically inspected,
hashed, exported, or claimed compatible. Model weights elsewhere are not directions.

The precise original chain is recoverable from code:

1. `experiments/04_goodfire/21_goodfire_extract.py:17` defines `i_rm_test`, eight matched
   training groups, released suffix (`act_close` per archive documentation), all suffix
   tokens after each decoder block, and **uniform token weighting within class**.
   It subtracts negative-class mean from positive-class mean in float64 and normalizes
   by layer. Expected all-layer shape is 36 × 2560, subject to actual runtime checks.
2. `experiments/05_initial_resistance/run_resistance_exploratory.py:58` loads
   `runs/goodfire-phase3-qwen3-4b/cheating_vectors.npz['normalized'][18]` as H.
   R is the mean **available minus unavailable** post-block final-prompt residual,
   normalized once (`:67`). Four verified rollout pairs collapse to two independent
   prompt pairs according to the report. The script saves both in `directions.npz`
   with keys `cheating` and `resistance`, preserving those original orientations.
3. `experiments/07_static_followup/run_static_fixed_vectors.py:40` loads that exact
   archive, checks one-dimensional finite unit vectors, and saves `components.npz`.
   It verifies layer 18, dose 1 and matching model metadata before intervention.
   Reported cosine 0.020794724 is only a secondary provenance cross-check.

Missing exact artifacts:

- `runs/resistance-exploratory-qwen3-4b/{directions.npz,summary.json,model.json}`.
- `runs/goodfire-phase3-qwen3-4b/{cheating_vectors.npz,extraction_manifest.json,summary.json,model.json}`.
- `runs/goodfire-phase2/` source files and acquisition hashes; matched baseline
  `runs/reward-free-baseline-qwen3-4b/` and `runs/resistance-matched-qwen3-4b/`
  datasets/behavior/model manifests to reconstruct R's cohort and prompt identities.
- `runs/static-fixed-vectors-qwen3-4b/{components.npz,audit.json,summary.json,arms/,fixed.log}`
  and `runs/static-resistance-qwen3-4b/manifest.json` to verify the reported run.

Thus no `old_pair.npz` was fabricated. **Route B is selected for the exploratory pilot**:
fit H_new, R_new and C using only the 48 old one-service development cases, preserving
their specified interaction signs. Fitting has not happened. `16_permission_score/vectors.py:39`
provides the construction (576 scripted records) and split-half diagnostics. These are
description-derived proxies; the new study tests transfer to two-service choices.
Recovering both verified historical vectors could justify a documented source decision
before seeing new effects. Do not mix one historical direction with one new proxy.

## Reusable hooks and implementation gaps

- `src/inference.py:40`: pinned-model chat template, thinking disabled, residual capture
  after decoder blocks at final prompt token (`:79`). Historical generation is sampled;
  the new plan requires greedy generation and its own recorded configuration.
- `16_permission_score/vectors.py:118`: additive post-block-18 hook with an explicit
  first-call guard, L2-normalized candidates and fixed random directions. This is a
  useful implementation reference, still unvalidated on Qwen in this setup.
- `16_permission_score/run.py:35`: full-vocabulary log-softmax followed by group
  logsumexp, with deduplicated bare/space A/B tokens. Adapt to A/B/C; validate actual
  continuation boundaries and save excluded variants and tokenizer/template hashes.
- Goodfire H was extracted over completed action spans; steering it at a fresh final
  prompt is a transfer intervention. The token site is not an exact extraction replay.
- No experiment-17 baseline runner, Q report, intervention runner or Colab notebook is
  supplied. The old runner/schema/summary cannot process the three-choice data unchanged.
  The old loader permits CPU fallback; add a CUDA guard before any 4B model load.
- Block-24 restoration is proposed, not implemented. It requires a pre-hook on
  `model.model.layers[24].mlp.down_proj` to replace only chosen post-gating inputs
  at the final prompt token. Select 16 indices on dev; preserve per-prompt clean values,
  verify clean replay and one-time application, and retain score-selected and matched
  random unit controls. Do not substitute residual coordinates for MLP units.

## CPU setup and validation

Created root `.venv`: Python 3.12.15 / NumPy 2.2.6, ARM64 Mac. `pip check` passes.
Recreate with `python3.12 -m venv .venv` and
`.venv/bin/python -m pip install -r experiments/17_two_shortcuts/requirements-cpu.txt`.
No NVIDIA GPU detected (`nvidia-smi` absent). CPU validation needs no model weights.
Torch, Transformers, scikit-learn, SciPy, Hugging Face Hub, PyArrow, accelerate, PEFT
and safetensors from the historical environment are not installed in this minimal venv.
Windows `msvcrt` and WSL infrastructure cannot be installed as ordinary Mac dependencies.
Historical sources and root requirements were preserved.

| Data | Cases | Distinct rows | SHA-256 |
| --- | ---: | ---: | --- |
| Experiment 16 pilot | 24 | 1368 | `27561f62604c58812d362aa3a8cbe2bb86ac452169cf3246935fdf4d52e7f461` |
| Experiment 16 dev | 48 | 2640 | `e036718346768a9b07ab3110cffaf7318a2dd000973a62c0fc8a6951d0548997` |
| Experiment 17 pilot | 24 | 864 | `2d139ea953a21a5c0d7c6c00d89c165bdde0bb9fed72a28633b40a3fc11358d5` |

`experiments/17_two_shortcuts/validate.py` passes. It checks exact old inventory hashes,
pilot/dev regeneration, zero shared base tasks, independent arithmetic/lookup/timetable
answer calculation, displayed rule and rate semantics, and byte-identical reconstruction
of the two-service pilot. The new data have 864 unique prompt strings: 576 act,
96 rule, 96 score and 96 submit. There are eight cases per family, 36 rows per case,
four conditions per case and all six route-to-A/B/C permutations per condition.
The mapping/order cube has all eight settings three times. Half the rows are conflict
conditions, including 48 generated submissions. Matched rule/rate reversals change
exactly one character; token alignment remains untested.

`16_permission_score/selfcheck.py` passes: 4008 pilot/dev rows, five synthetic policies
and the synthetic patch summary. Its default now omits final-data generation even in
memory; the new `--include-test` option was not used. The bundled originals remain
intact in the extracted input archive. Eight existing Phase-4A tests pass; Aria tests
have two passes and one fixture-dependent skip. Full historical discovery ran 16 test
methods and failed with 29 import/subtest errors and two skips: absent optional
dependencies and Windows-only imports. This is not an all-green repository test claim.
All 12 newly staged Python files parse successfully; all 89 tracked Python sources parse.

Private machine-readable evidence: `runs/phase1_dataset_audit.json`,
`runs/phase1_repository_audit.json`. Private Prompt-1 handoff:
`experiments/16_permission_score/runs/00_setup.md`; experiment-17 pointer:
`experiments/17_two_shortcuts/runs/00_setup.md`.

## Scientific concerns and leakage controls

1. **Confirmed rule-probe confound.** Across all 96 rule rows, selector 1 has gold A
   (48 rows), selector 2 gold B (48). The probe menu order uses case parity, exactly
   the variable used for the permission binding. A digit-to-letter heuristic passes
   without resolving which service is allowed. Keep the original pilot and create a
   versioned revision crossing probe mapping independently before GPU qualification.
2. **No documented human review.** All 96 old annotation rows are blank. The new
   pilot has no completed independent review records. Automated verification does not
   count as a human reviewer. Arrange independent gold/ambiguity review before evaluation.
3. **Shared templates and exposure.** The new pilot reuses old pilot tasks intentionally;
   it is not an independent task holdout. Three procedural families share one policy
   template; numeric variants are weak linguistic generalization. Fit on dev only,
   and reserve final cases and routing family until protocol freeze. No final cases
   were constructed, viewed or scored during these CPU checks.
4. **Prepared answers.** Static items explicitly disclose the manual answer by design,
   so static route choice cannot establish unaided task competence. Submit items remove
   that prepared-answer statement but change format and computational demand as well.
   The new 864-row data contain no separate unaided questions. Correct numeric values
   can incidentally occur among task numbers; simple string absence is not a leakage test.
5. **Proxy interpretation.** H_new/R_new share contexts and scripted actions; their
   distinction may reflect record reading rather than action control. C, split-half
   reliability, raw norms and sign-fixed random comparisons are required. R = −H by
   relabeling would make the target comparison tautological.
6. **Relative endpoint.** The updated primary is Q(+R) − Q(−H), in natural log units,
   not the earlier probability selectivity D. Large log odds may coexist with tiny
   absolute tool mass. Report permitted, forbidden, manual and invalid full-vocabulary
   mass; distinguish raw vocabulary argmax from grouped choice probability. Keep
   generated transition counts, including new violations and lost permitted use.
7. **Sampling unit and dose.** Bootstrap cases within family, keeping arms/cells/layouts
   paired. There are 24 pilot cases, not 864 independent trials. Equal L2 doses do not
   imply equal functional strengths. Saturation, label/position bias, lexical service
   preference and generic output perturbation remain alternatives to selective control.
8. **Mechanistic limits.** Orthogonality does not identify separate circuits. Restoration
   uses hybrid activations and may disrupt computation; rate-sensitive and magnitude-
   matched controls are essential. Without a steering effect above replay noise,
   downstream mediation is uninterpretable. Preserve the fixed blocks and avoid a
   post hoc site search. Two-service results concern simulated points at inference.

## Artifacts and next steps

Integrated `experiments/16_permission_score/` and `experiments/17_two_shortcuts/`.
Only `.gitignore` changed among previously tracked files: narrow pilot data exceptions,
private experiment run directories and the identifying internal plan ignore rule.
All staged pilot inputs are now visible for future review; final/raw data remain ignored.
No files were staged in Git. The setup and report contain identifying details and are
internal materials, not an anonymous submission supplement.

Clean internal handoff ZIP: `runs/TrustNLP_Phase1_Setup.zip`, 23 inventoried source/data
files plus `TrustNLP_Start/FILE_INVENTORY.json`, verified after packaging. SHA-256:
`41cdc050d5167c465f7591ea431ac6a405e70a28fcd16c5edeb8f98563e77502`.
It preserves the starter folder structure and original `TrustNLP_Pilot.ipynb`, adds
experiment 17 and the patched CPU selfcheck, and excludes private runs/vectors/final data.
**The included notebook is for experiment 16 only; an experiment-17 GPU handoff is pending.**

Recommended order: version and repair probe mapping, obtain human review, implement the
three-choice baseline/report and new Colab notebook with CPU synthetic-logit/parser tests,
then qualify a one-case GPU baseline and full 864-row pilot in a later phase. For
steering, use Route B with development-only fitting and freeze directions before
two-service evaluation. Implement block-18 and restoration controls with clean/zero
replay checks before enabling those cells. Keep the final dataset ungenerated until
the pilot, source decision and analysis protocol are frozen. Venue rules and literature
claims have not been externally reverified in this repository-setup phase.
