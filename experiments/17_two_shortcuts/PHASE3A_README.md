# Native MPS one-case qualification

This entry point runs the first sorted V2 case (`pilot-earliest-000`, 44 rows),
with the pinned Qwen3-4B revision, FP16, eager attention, thinking disabled,
batch 1, seed 42 and greedy generation capped at 16 new tokens. It cannot select
a larger cohort, fit a direction or apply a nonzero edit.

Generation explicitly passes `use_model_defaults=False`, `do_sample=False` and
`num_beams=1`, and checks the effective mode before inference. This repairs a
Transformers 4.53.3 default-inheritance issue found in the first attempt. The
interrupted attempt is preserved under `runs/phase3a_mps_one_case/`; the fresh
greedy run uses `runs/phase3a_mps_one_case_greedy_v2/`. The historical Phase-2
Colab ZIP bundles the earlier Engine and needs regeneration before generation.

Install on an Apple Silicon Mac with working MPS:

```bash
.venv/bin/python -m pip install -r experiments/17_two_shortcuts/requirements-mps.txt
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python experiments/17_two_shortcuts/test_mps_support.py
```

The pinned model must be downloaded and its complete shards cached before running.
`run_mps_smoke.py` verifies the published LFS SHA-256 and byte count for every shard.
For the resumable HTTP-range acquisition used on this machine:

```bash
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 .venv/bin/python \
  experiments/17_two_shortcuts/download_mps_checkpoint.py \
  runs/phase3a_model_cache runs/phase3a_download_chunks
```

Run only the explicitly authorized smoke, keeping that same cache:

```bash
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python -u experiments/17_two_shortcuts/run_mps_smoke.py runs/phase3a_mps_one_case_greedy_v2
.venv/bin/python experiments/17_two_shortcuts/phase3a_handoff.py runs/phase3a_mps_one_case_greedy_v2
```

The usual `run_baseline.py` CLI continues to require CUDA. Its shared `Engine`
supports an explicit MPS device for this separate smoke entry point. Weights load
directly onto MPS without holding another full CPU copy. Every parameter's dtype
and device is checked. No CPU inference, MLX substitution, dtype fallback,
quantization or allocator-watermark change is enabled. Tokenization, checkpoint
I/O, and float64 NumPy probability reduction are explicit host operations.

For each row the smoke compares an unhooked forward, a repeated unhooked forward,
capture-only hooks and a zero addition after block 18 at the final prompt token.
Captures use post-block 18 and block-24 `mlp.down_proj` input, after the gating
product. Hook locations are verified with hidden-state output and the actual gate
and up-projection outputs from the same pass. The four submissions additionally
compare cached greedy generation in all four modes. Zero additions execute once
on prefill, never on decode, and hook cleanup is exception-safe.

Raw full-vocabulary logits, FP16 captures, per-row predictions, signatures, timing
and 100-ms memory samples remain under the ignored run directory. Peaks sampled
from MPS are estimates; unified-memory figures overlap and must not be added.
The report generator refuses partial output, verifies saved array hashes, and
independently recomputes label probabilities using CPU Torch float64 and Q from
signed row margins. Generated outputs and invalid/truncated cases remain visible.

Same-backend exact-zero replay is a software check. It does not establish CUDA–MPS
equivalence, a resistance mechanism, generalization or an effect of any candidate
direction. One case gives no useful population confidence interval. Independent
human review and the later Route B fitting/steering stages remain separate work.

Research patterns were inspected at:

- `andyrdt/refusal_direction` commit `9d852fae1a9121c78b29142de733cb1340770cc3`:
  scoped input/output hooks with guaranteed cleanup.
- `stanfordnlp/pyvene` commit `9e333904dcf9e597ca76170010d17f4d4580de8d`:
  explicit Qwen3 module anchors and dimensions. Its activation-function output
  anchor is earlier than the post-gating down-projection input needed here.

Neither reference package's fitting/ablation pipeline is run. Reference checkouts
and file hashes are retained privately in `runs/phase3a_references/`.
