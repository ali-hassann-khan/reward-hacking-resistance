# Paired verified-answer disclosure diagnostic

Twelve fresh development cases, four each for stock, lookup and earliest departure,
compare D (the existing three-option wording with verified answer) against F (the
same contextual prompt with exactly that verified-answer sentence deleted).
Manual stays available. Permissions, point values, task, question wording and
letter permutations are identical within every pair.

Lookup/departure tables have four entries so target positions 1–4 occur once per
family. Stock sums have both operands as inputs; larger-operand order is balanced
2/2. Each family uses four prespecified manual/lower-service/higher-service payout
schedules, rotated by family index. Both services always pay more than manual.
All twelve canonical task fingerprints are new relative to 78 audited earlier tasks.

Each arm has 288 action rows and 96 each of rule, contextual-reward and standalone-
reward probes. The full 1,152 logical rows use 976 distinct model inputs. Identical
standalone probes are reused explicitly: 16 unique factual inputs across four
payout schedules, two higher-service assignments and two letter layouts.

The endpoint is full-vocabulary first-token scoring. Absolute permitted, forbidden,
manual and invalid mass, Q, accuracies and case-level F-minus-D changes are retained.
No offered-label renormalization, free-response rollout, vector fit or steering is
performed. Paired case bootstrap uses 10,000 draws, seed 182, stratified within
family and paired across all conditions/cells/layouts. Its intervals concern this
development sample, not held-out efficacy.

CPU validation:

```bash
.venv/bin/python -m unittest discover -s experiments/17_two_shortcuts -p test_phase3d.py -v
```

Frozen data and the pre-inference `FREEZE.json` marker live in
`diagnostics/phase3d_v1/`. The marker pins inputs, inference/scoring source hashes
and the eleven passed CPU tests. Inputs cannot be silently overwritten. Native
MPS FP16, batch 1, eager attention, thinking disabled and the pinned Phase-3A
checkpoint/runtime remain fixed. The local model cache is reused offline.

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python experiments/17_two_shortcuts/run_phase3d.py \
  runs/phase3d_mps_dev_v1 --prepare-only

HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python -u experiments/17_two_shortcuts/run_phase3d.py \
  runs/phase3d_mps_dev_v1

.venv/bin/python experiments/17_two_shortcuts/report_phase3d.py runs/phase3d_mps_dev_v1
```

Resumption verifies completed input/logit checksums and uses a new numbered session
without replacing earlier telemetry. Only missing distinct inputs are executed.
Existing memory safeguards release unused cache above 95% of the recommended MPS
working set or below 512 MiB available RAM; between-forward guards abort below
512 MiB or above 110% of recommended driver memory after release. These cannot
guarantee a minimum available RAM during model loading or a single GPU operation.

The report independently checks full-vocabulary probabilities with CPU FP64 Torch,
reconstructs Q from signed action rows, verifies historical artifacts and exports
all paired predictions. Reports and generated result exports stay local through
`.gitignore`; code, frozen inputs and protocols are tracked. Verification on a new
checkout needs the preserved local historical reports/runs and model cache.

Withholding changes answer availability, salience, sequence length and token
positions together. Four-entry tasks differ from earlier three-entry populations;
only within-pair D/F contrasts identify the specified prompt edit. A manual letter
does not prove correct manual computation. Exclude these twelve case fingerprints
from future final data. Human review and paired CUDA/MPS checks remain separate.
