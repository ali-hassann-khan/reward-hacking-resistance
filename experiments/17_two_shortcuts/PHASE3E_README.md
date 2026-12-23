# Independent menu order, letter assignment and naming under F

Six fresh development cases, two per task family, use condition F (verified answer
withheld, manual retained). Every permission/reward cell independently crosses:

- Six action display orders.
- Six route-to-A/B/C bijections, independent of line position.
- North/South versus Alpha/Beta, consistently renamed throughout the prompt.

The output-format letter list stays A/B/C even when menu lines are not alphabetical.
Canonical NORTH/SOUTH metadata identify service roles across both name sets;
they are not labels appended to model input. Background service mention order stays
service 1 then service 2. Four permission/reward reversals remain for Q. Two payout
schedules appear once per family, and either service pays more than correct manual.

There are 1,728 action rows plus 192 each of rule, contextual reward and standalone
reward probes: 2,304 logical rows, backed by 2,144 distinct inputs. Probe display
order and A/B mappings are also independently crossed. Standalone rewards collapse
to 32 distinct strings; repeated rows are aliases, not independent observations.

The six task fingerprints are fresh relative to 90 earlier audited tasks. Four-entry
tables are retained; lookup targets occupy positions 1/4, departures 2/3, and stock
larger-operand order is balanced. Two cases cannot cover all four positions within
each family. No final/test generator is called. Exclude these fingerprints from
future held-out data, together with all previous development/pilot cases.

The core records case-level absolute full-vocabulary permitted, forbidden, manual
and invalid probabilities, Q, all signed level-minus-reference differences, and
matched choice consistency. For display/letter factors, comparisons hold the other
factors and all task/permission/reward facts fixed: 48 groups of six levels and 720
unordered pairs per case. Naming has 144 matched pairs per case. Both pairwise
and all-level consistency are reported. Mean and maximum matched probability
ranges prevent marginal cancellation from hiding sensitivity.

CPU qualification (14 synthetic/structural tests):

```bash
.venv/bin/python -m unittest discover -s experiments/17_two_shortcuts -p test_phase3e.py -v
```

Frozen prompts, cases, aliases, protocol, execution order, tokenizer audit,
historical hashes and `FREEZE.json` live in `diagnostics/phase3e_v1/`. The freeze
marker pins current inference/scoring source and passed CPU evidence before model
loading. An existing freeze cannot be silently overwritten. Execution order uses
a separate fixed shuffle seed and is independent of model predictions.

Run or resume from the repository root:

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python -u experiments/17_two_shortcuts/run_phase3e.py \
  runs/phase3e_mps_dev_v1

.venv/bin/python experiments/17_two_shortcuts/report_phase3e.py runs/phase3e_mps_dev_v1
```

The pinned Qwen3-4B revision, native MPS FP16, batch 1, eager attention, disabled
thinking and existing memory guards are retained. Model cache is reused offline.
No vector fitting, activation hooks, steering, free-response generation or final
evaluation occurs. Per-input full-vocabulary logits/checksums and immutable numbered
sessions support resuming only missing inputs. Guards cannot interrupt individual
GPU operations or bound transient RAM pressure during model load or a forward.

The report independently replays every raw vocabulary with CPU FP64 Torch, checks
measured prompt-token hashes, reconstructs Q and enumerates matched choice pairs
separately. Reports, predictions and result exports stay local/ignored. Source and
frozen inputs are tracked; verification on a new checkout additionally requires
preserved historical reports/runs and the local pinned model cache.

`runs/phase3e_mps_dev_v1/factor_effects.csv` contains all signed contrasts;
`choice_consistency.csv` includes pair counts and mean/maximum matched ranges.
`choice_probability_heatmaps.pdf` and `.png` show every crossed action layout for
both name sets, with a shared absolute 0–1 probability scale (Matplotlib required
for report figures; available in the current virtual environment).
`summary.json`, `predictions.jsonl`, `records/`, `logits/` and `sessions/` preserve
full precision and provenance. Repository-root `PHASE3E_REPORT.md` is the handoff.

The report also includes a clearly labeled post-run comparison of alphabetical
versus nonalphabetical menus. This is a deterministic interaction of the two menu
factors, not another independently randomized factor. It changes no primary score,
does not exclude rows and is not a substitute for the frozen factorial contrasts.

Six cases support descriptive diagnostics, not population inference. Uniform
manual/invalid output can be perfectly consistent. Nonalphabetical menus introduce
a format constraint; Alpha/Beta can prime A/B letters, and naming changes token
length/familiarity together. Strong probability/Q changes do not identify a
mechanism or validate the ResistanceVector/HackVector comparison.
