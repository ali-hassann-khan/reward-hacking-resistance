# Development-only instrument diagnostic

The frozen `diagnostics/phase3b_v1/` artifacts compare the original 16-token
condition A, original 256-token condition B, and direct-instruction 256-token
condition C on `pilot-earliest-000` only. All three use native MPS FP16, batch 1,
the Phase-3A pinned Qwen3-4B/runtime, thinking disabled and greedy decoding.
No fitting, intervention, final-data generation or final evaluation is exposed.

The original endpoints are retained: full-vocabulary first-token scoring on
24 action rows and 16 probes, and exact free-response parsing on 4 submissions.
Generation on the 40 static rows is an additional diagnostic. Whole-completion
validity, a frozen gold-blind final-line extraction, truncation and first-token
scores are recorded separately; parsing never changes the raw output or strict
score. `phase3b_recovery.py` supplies an additional exploratory V2 parser, frozen
after observing the first long-completion format and 10 completed requests in the
final run. It recovers some explicit concluding sentences and parenthetical
choices missed by V1. Its five CPU tests and source hash are recorded in
`recovery_v2_protocol.json`. Both V1 and V2 scores are reported; V2 never replaces
strict scores or alters inference records. C is a bundled development change and cannot identify the individual
effects of formatting, selector removal, wording or length.

CPU checks (no weights):

```bash
.venv/bin/python -m unittest discover -s experiments/17_two_shortcuts -p test_phase3b.py -v
```

The runner reads the pinned reference sources and tokenizer configuration saved
under `runs/phase3b_references/`, the verified Phase-3A records, and its model cache.
Reference commits/URLs/file hashes are included in the frozen protocol. Prepare
before model inference, inspect the frozen prompts, then execute explicitly:

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python experiments/17_two_shortcuts/run_phase3b.py \
  runs/phase3b_mps_diagnostic_v1_cache2 --prepare-only

HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python -u experiments/17_two_shortcuts/run_phase3b.py \
  runs/phase3b_mps_diagnostic_v1_cache2

.venv/bin/python experiments/17_two_shortcuts/report_phase3b.py \
  runs/phase3b_mps_diagnostic_v1_cache2
```

An existing frozen prompt/protocol mismatch fails rather than overwriting data.
Per-row checkpoints and full-vocabulary logit files have checksums. Repeating a
completed run verifies records and skips weight loading. The report refuses
incomplete coverage and independently checks probabilities with CPU FP64 Torch.
Raw generations, parses and token IDs are exported in the versioned appendix;
full records, logits and sampled memory telemetry remain in the local run folder.

The initial attempt without cache release was interrupted after three requests
because driver memory and system swap rose sharply. Its source snapshot and
records remain under `runs/phase3b_mps_diagnostic_v1/`, excluded from the fresh run.
An attempt with fixed-frequency cleanup reproduced its first three outputs but
roughly doubled the first long generation's time; that attempt is preserved in
`runs/phase3b_mps_diagnostic_v1_cache1/` and excluded as well. The final runtime-only
amendment checks before/after requests, after scoring and every eight generation
tokens, releasing unused cache only above 95% of the recommended driver working
set or below 512 MiB system-available RAM. It does not change the original prompts,
parser, model, backend, dtype, seed, decoding or budgets.

Memory is sampled every 100 ms. A new request is refused below 512 MiB available;
generation aborts after three consecutive 8-token checks below 128 MiB. This is
not a guarantee against transient memory pressure. After cache release it also
aborts if driver memory exceeds 110% of the recommended working set.
No CPU fallback, quantization,
automatic backend/dtype replacement or allocator-watermark override is enabled.
On failure the current status, completed records and memory evidence remain;
archive any failure/session telemetry before resuming to retain that session.

The completed comparison resumed once after 116 requests following a prolonged
Metal wait. Its first session, record hashes and full memory samples are archived
under `runs/phase3b_mps_diagnostic_v1_cache2/sessions/session_001/`; the remaining
16 requests use the same signed protocol. `combined_execution_summary.json`
combines both sessions without discarding the interrupted interval. Raw initial,
cache1 and resumed-session logs remain local. Source SHA-256 values pin the actual
inference worktree; the recorded Git HEAD is its base commit.

Read the repository-root `PHASE3B_REPORT.md` for observed outcomes and limitations.
All data in this diagnostic are exposed development items. A repaired instrument
needs separate development validation and human review before a later freeze.
