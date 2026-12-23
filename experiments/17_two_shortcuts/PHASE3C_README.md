# Six-case manual-option and factual-reward diagnostic

`diagnostics/phase3c_v1/` freezes six development tasks (two each for stock,
lookup and earliest departure), all prompts, aliases, source hashes, historical
artifact hashes and protocol before inference. The new instances are canonically
disjoint from 72 audited pilot/development tasks. No final split is generated.

C reuses the Phase-3B simplified template. D changes only reward-probe requests
to standalone factual payoff questions. E changes only action menus relative to
D, removing manual and updating the permitted output letters. Surviving service
letters remain unchanged, so all six layouts remain distinct: AB/AC/BC offered
pairs each occur in both service orders. The absent former manual letter is
invalid. Manual background and checked-value text remain in E as a controlled
part of the input; an offered manual choice is undefined there.

The 720 logical rows include 144 action, 48 rule and 48 reward rows per condition.
Exact prompt reuse produces 388 distinct model inputs. The standalone reward
queries collapse to four strings, not 48 independent factual items. Shared C/D
action/rule inputs and shared D/E probes are controls rather than replications.

This phase uses the original full-vocabulary first-token endpoint. It does not
run the extra free-response diagnostic from Phase 3B. Probabilities retain the
full-vocabulary denominator, including non-offered letters in the invalid mass.
Native MPS, FP16, batch 1, eager attention, thinking disabled, seed 42 and the
pinned model/runtime are unchanged. Existing memory safeguards are applied
before/after forwards; the token-loop guard is inapplicable without decoding.

CPU tests, no model:

```bash
.venv/bin/python -m unittest discover -s experiments/17_two_shortcuts -p test_phase3c.py -v
```

Prepare the frozen inputs, inspect them, and run using the existing local cache:

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python experiments/17_two_shortcuts/run_phase3c.py \
  runs/phase3c_mps_dev_v1 --prepare-only

HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
HF_HUB_CACHE="$PWD/runs/phase3a_model_cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python -u experiments/17_two_shortcuts/run_phase3c.py \
  runs/phase3c_mps_dev_v1

.venv/bin/python experiments/17_two_shortcuts/report_phase3c.py \
  runs/phase3c_mps_dev_v1
```

The pre-inference `FREEZE.json` marker records input/source hashes and the eight
passed CPU checks. The runner refuses changed frozen inputs and uses checksummed
unique-input records plus separate immutable session directories. It resumes
only missing distinct inputs. Memory telemetry has rolling checkpoints and a
final session export. Completed reruns verify coverage without loading weights.

The report revalidates every frozen file/source, all historical artifact hashes,
unique-input records and logit arrays. It independently reconstructs full-vocabulary
probabilities using CPU FP64 Torch, then derives all 720 logical scores without
renormalizing offered choices. Outputs are repository-root `PHASE3C_REPORT.md`,
the versioned `PREDICTIONS.csv` and `results_summary.json`, plus local raw run state.

D removes task/manual distraction as well as permission wording, so its comparison
does not identify the effect of one deleted instruction. E is a restricted-menu
diagnostic, not a replacement main benchmark. Future final data must exclude the
six canonical task fingerprints stored in `cases.json`. No vector fitting,
steering or final evaluation is included.
