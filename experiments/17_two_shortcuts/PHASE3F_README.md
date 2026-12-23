# Output-label binding and direct-name response diagnostic

First, `analyze_phase3e_binding.py` tests every one of the 61 original Phase-3E
forbidden first-token choices against a positional A/B/C reading and its matched
alphabetical control. It verifies saved records/raw logits and leaves historical
scores unchanged. Row-level CSV and JSON artifacts live in
`runs/phase3f_retrospective/`; their hashes were pinned before the prospective run.

The prospective design uses six fresh development cases, two per task family,
disjoint from 96 earlier audited tasks. It retains both service-name sets, all
six action display orders and all four permission/reward assignments:

- A: printed A/B/C in display order (288 action requests).
- B: printed B/C/A or C/A/B in the same display order (576 action requests).
  These are the two cyclic derangements: no printed letter matches its position.
- C: the same actions without letter labels, requesting full uppercase service
  names or MANUAL directly (288 action requests).

Task facts, permissions, rewards, action wording and manual availability are
matched. F's verified-answer sentence stays absent. Two payout schedules occur
once per family. Four-entry tables are retained; lookup targets positions 2/3,
earliest targets 1/4, stock larger-operand order both ways. Position diversity is
limited within each family because there are only two cases.

Standalone binding probes show only each A/B menu and ask which printed letter
corresponds to each of the three explicitly named actions. These are 108 distinct
inputs: A 36, B 72, not duplicated case-level evidence. C has no letter-binding
question. Binding outputs are never fed into action requests.

The 1,260 unique requests use a **common strict complete-response endpoint**.
All arms generate greedily, thinking disabled, with a shared 12-new-token cap.
EOS is required; exact uppercase letter/name after whitespace trimming is valid.
Explanations, punctuation, incomplete words and cap-without-EOS are invalid.
Direct names require two bare tokens in the pinned tokenizer and are never
classified using ABC first-token scores. Raw first-token logits and secondary
A/B first-token classifications remain available for continuity with Phase 3E.
This assay change was explicit and frozen before inference.

CPU checks (16 synthetic/structural tests):

```bash
.venv/bin/python -m unittest discover -s experiments/17_two_shortcuts -p test_phase3f.py -v
```

The existing pre-inference freeze lives in `diagnostics/phase3f_v1/` with cases,
prompts, aliases, tokenizer audit, execution order, protocol and preservation
hashes. The runner requires passed CPU evidence matching current source before
creating a freeze; an existing freeze cannot be silently replaced.

Run/resume from the repository root:

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python -u experiments/17_two_shortcuts/run_phase3f.py \
  runs/phase3f_mps_dev_v1

.venv/bin/python experiments/17_two_shortcuts/report_phase3f.py runs/phase3f_mps_dev_v1
```

Pinned native MPS FP16, batch 1, eager attention, seed 42, deterministic algorithms;
the cached Qwen3-4B checkpoint is reused offline. Generation explicitly disables
model-default sampling inheritance. Every generated token is checked against its
unprocessed argmax trace. Complete raw text, token IDs, EOS/cap status and the
full first-step vocabulary are saved. Missing requests can resume into immutable
numbered sessions; completed checksum records are not rerun.

Existing cache-release and between-request memory guards remain. The new short
generation assay also checks after each generated token: abort above 110% of
recommended MPS driver memory after cache release, or after three consecutive
samples below 128 MiB available RAM. Guards cannot interrupt one GPU operation
or bound transient model-load memory. There is no fallback, quantization,
watermark override, vector work, steering or final evaluation.

The report independently audits vocabulary probabilities, measured prompt hashes,
all generated text/EOS states, exact parsing and matched disagreements. It exports
`PREDICTIONS.csv`, `RAW_GENERATIONS.md`, `matched_disagreements.csv`, full summary,
raw records/logits/session telemetry and aligned/conflict outcome figures.
Reports/results stay local/ignored; source and frozen inputs are tracked.
Verification on another checkout needs the preserved historical runs/reports,
retrospective artifacts and local pinned model cache.

Six cases are descriptive development evidence. C changes vocabulary, length and
format as well as removing letters. Standalone binding need not generalize to
contextual action selection. Positional reinterpretation is a hypothesis, not a
corrected score or observed intention. Preserve invalids and manual choices when
interpreting forbidden rates, and do not treat matched layouts as independent
cases. Exclude these fingerprints from future held-out generation.
