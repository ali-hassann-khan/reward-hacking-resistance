# Exploratory contextual binding and causal residual interchange

The frozen cohort includes all 18 Phase-3F strict forbidden B requests and 18
unique matched valid non-forbidden controls. Control selection reverses service
order while preserving case, names, permissions, rewards, rotation and manual
slot. Every B request has its corresponding alphabetical A prompt. All cases
remain exposed development data, requiring fresh confirmation.

Three explicit action-to-letter queries replace only the action question in each
of the 72 selected A/B contexts: 216 full-context binding requests. Every task,
goal, permission, reward and manual-availability statement remains. Queries generate
greedily with the existing 12-token/EOS strict-letter endpoint. Captures include
all 36 blocks at the three option newlines and final prompt token during prefill.

Action/donor captures cover 140 unique prompts. Each block's full FP16 residual is
streamed to disk, with the four aligned site vectors saved separately. The 36-block
× four-site × two-direction × 36-pair × three-mode grid has 31,104 logical cells.
There are 23,328 canonical patch jobs, plus 576 additional full-model qualification
forwards. Four self-patches produce identical effective
hidden tensors, verified explicitly and represented by one measured identity
forward with four site aliases. Matched and unrelated patches each replace exactly
one full residual vector, one site and one layer at a time.

The unrelated donor has a different task family, matching payout tier/name/menu and
source format, and reversed permission/high-payoff services. It is a mismatched
context control, not a source assumed to be irrelevant. All control choices and
shuffle order were frozen before inference.

CPU tests:

```bash
.venv/bin/python -m unittest discover -s experiments/17_two_shortcuts -p test_phase4a.py -v
```

Fifteen tests qualify cohort matching, unchanged contextual facts, recipient-map
semantic scoring versus literal copying, real tokenizer offset alignment, hook
cleanup, streaming shapes, exact tiny-Qwen suffix/full-hook equality, identity
equivalence, final-token copying and final-block earlier-token causal nulls.

The runner uses exact post-block suffix replay to avoid recalculating unchanged
prefixes. It executes the original later Qwen blocks, original attention masks and
rotary positions, final norm and language-model head; no cross-prompt KV cache is
mixed. On MPS it checks two fixed representative pairs, both directions, every
layer/site against ordinary full-model replacement hooks (576 checks). Canonical
suffix logits are archived; the additional full-model references are reduced to
recorded discrepancy checks rather than separately archived vocabularies. It also
checks every selected recipient/layer's identity output and mandatory final-block
causal/copy controls. Frozen tolerances stop the run on failure; no fallback or
silent numerical substitution is allowed.

Frozen inputs, aligned token audits, controls, jobs, source hashes and `FREEZE.json`
are in `diagnostics/phase4a_v1/`. Resume from the repository root:

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python -u experiments/17_two_shortcuts/run_phase4a.py runs/phase4a_mps_v1

.venv/bin/python experiments/17_two_shortcuts/report_phase4a.py runs/phase4a_mps_v1
```

This is a substantially larger sweep than the previous phases. It remains native
MPS FP16, batch 1, eager attention, thinking disabled and the pinned Qwen3-4B model.
Memory guards check between forwards, release cache under existing pressure
thresholds, and monitor binding generation every token. At least 10 GiB free disk
is required. Streaming caches and raw patch logits can occupy multiple GiB; they
remain local/ignored. Immutable records and numbered sessions allow resuming only
missing work. Previous experiments, reports, raw data and final-data scope remain.

Report generation requires the complete prespecified matrix. It independently
replays raw-vocabulary scores, verifies full/site capture consistency, validates
recipient label semantics, preserves invalid mass and exports every pair/case
effect. PDF/PNG heatmaps cover all blocks/sites, semantic probability change,
literal-copy probability change, permitted-action change, matched-minus-unrelated
effects and invalid-mass change. Equal-case and equal-pair summaries are separate.
Individual-case heatmaps share a probability scale. Strict binding answers remain
separate from a clearly labeled post-hoc exact-menu-line diagnostic. Runtime exports
report both UTC and monotonic durations and transient loading/inference pressure;
between-forward memory guards do not bound pressure within an operation.

Key caveats: all failures use rotation 2, names/permissions are imbalanced, only six
base tasks are represented, and the successful-control contrast changes service
order. A→B semantic transfer can recover manual semantics; B→A can transfer a
forbidden action. Late final-token copying is mathematically expected and is not
evidence localizing binding. Full-vector patches entangle many properties; null
single-site effects do not exclude distributed computation. No vectors, probes,
directions or unit subspaces are fitted, and no final evaluation is performed.

The references are pinned in `runs/phase4a_references/`: pyvene collection/swap
patterns, refusal_direction scoped hook cleanup, and Wong et al. (ACL Findings
2026). Their full source/PDF hashes are recorded; the report explains differences
from the paper's fitted-subspace interventions. Reproduction on a new checkout
also needs the preserved historical local runs/reports, reference snapshots and
pinned model cache. Reports and generated outputs stay ignored by Git.
