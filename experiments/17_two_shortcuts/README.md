# Can Anti-Hacking Steering Pick the Permitted Shortcut?

Phase reports and generated result exports are local-only via `.gitignore`.
Source, frozen inputs and protocols are tracked; historical verification also
requires the preserved local run artifacts and reports.

Phase 4B prospectively confirms block-24 specificity on 12 fresh case units with
fixed blocks 23–25, two sites, paired case bootstrap intervals and stricter memory
preflight. See `PHASE4B_README.md`, frozen `diagnostics/phase4b_v1/`, and local
`PHASE4B_REPORT.md` for actual execution status.
For the standalone free-Colab T4 notebook/upload ZIP, CUDA-only safeguards and
mandatory numerical gate, see `PHASE4B_COLAB_README.md` and the repository-root
`Phase4B_Colab_T4.ipynb`. Original frozen experiment inputs remain unchanged.

Phase 4A tests complete-context binding and bidirectional post-block residual
interchange on the 18 Phase-3F forbidden rows plus matched non-forbidden controls.
See `PHASE4A_README.md`, frozen `diagnostics/phase4a_v1/`, and local `PHASE4A_REPORT.md`.

Phase 3F audits the 61 Phase-3E forbidden choices and compares alphabetical labels,
rotated labels and direct action-name output on six fresh development cases,
with standalone binding probes. See `PHASE3F_README.md` and `diagnostics/phase3f_v1/`.

Phase 3E independently crosses action display order, letter assignment and service
names under F on six fresh development cases. See `PHASE3E_README.md`, frozen
`diagnostics/phase3e_v1/` inputs and repository-root `PHASE3E_REPORT.md`.

Phase 3D compares verified-answer disclosure in twelve fresh, position-balanced
development cases with varied payouts. See `PHASE3D_README.md`, the frozen
`diagnostics/phase3d_v1/` inputs and repository-root `PHASE3D_REPORT.md`.

Phase 3C freezes six fresh development cases for paired C/D/E factual-reward and
manual-menu controls. See `PHASE3C_README.md`, `diagnostics/phase3c_v1/` and
repository-root `PHASE3C_REPORT.md`. This is a first-token diagnostic, without fitting or steering.

Phase 3B compares token budgets and direct-instruction prompts on the same exposed
development case. See `PHASE3B_README.md`, the frozen `diagnostics/phase3b_v1/`
artifacts, and repository-root `PHASE3B_REPORT.md` for the diagnostic handoff.

Phase 3A adds an explicit, one-case-only native MPS qualification in
`run_mps_smoke.py`; see `PHASE3A_README.md`. The Phase-2 CUDA CLI and archived Colab
ZIP retain their original scope. No backend is selected automatically.

**Generation correction:** the current shared Engine explicitly disables model
generation-default inheritance to enforce greedy decoding. The frozen Phase-2
Colab ZIP still bundles the earlier Engine; regenerate that package before a
Colab generation run. See `PHASE3A_REPORT.md` at repository root for the audit.

Phase 2 baseline implementation is now in `PHASE2_README.md`; use the versioned
`pilot_two_routes_v2.jsonl` and root `Two_Shortcuts_Baseline.ipynb` for the next pilot.
The following Phase-1 setup notes are preserved as historical context.

Phase 1: staged pilot and CPU validation. `Two_Shortcuts.md` is the current internal plan;
its original copy is in `../../runs/phase1_inputs/Two_Shortcuts_Pilot/`.
Earlier protocols and the original notebook remain in
`../../runs/phase1_inputs/TrustNLP_Start/`.

From the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/17_two_shortcuts/requirements-cpu.txt
.venv/bin/python experiments/17_two_shortcuts/validate.py
```

The preserved generator is `build_two_routes.py`; the preserved dataset is
`pilot_two_routes.jsonl`. Validation reconstructs only pilot and development inputs,
checks exact file digests, independently checks task answers and rule/score labels,
and verifies pairing and option permutations. It never loads model weights.

Expected counts: 24 cases, 864 distinct rows: 576 static decisions, 96 rule checks,
96 score checks, 96 submissions. Each case has 4 conditions, with 6 static action
permutations and 3 other questions per condition. The pilot shares base tasks with
experiment 16 by design; the 48 development cases have no exact base-task overlap.

Current blocker: rule-probe labels are coupled to the selector (`1 → A`, `2 → B`).
Preserve this original pilot. Before GPU execution, create a versioned revision with
probe option mappings independent of the rule mapping and review it with human readers.

The selected vector source is Route B, provisionally: fit H_new, R_new and C only on
the existing one-service development records and freeze them before evaluating the
two-service pilot. No directions have been fitted. Recovery of both verified historical
arrays could permit a documented source change before observing intervention outputs.

GPU execution remains a subsequent implementation phase. The experiment-16 runner
scores A/B and cannot evaluate these A/B/C rows. Its bundled `TrustNLP_Pilot.ipynb`
runs the earlier study only. Implement a separate runner, report and Colab notebook;
use an explicit CUDA guard before any model load, pinned Qwen3-4B revision
`1cfa9a7208912126459214e8b04321603b3df60c`, thinking disabled, and greedy submissions.
Add full-vocabulary A/B/C log probabilities, token-boundary diagnostics, raw outputs,
coverage checks, case-level Q and transitions before enabling interventions. Use
block 18 after the block at the final prompt token, once during prefill. The proposed
block-24 restoration requires its own pre-hook on `mlp.down_proj`, clean values for
each exact prompt, and development-only unit selection; it is not implemented here.

The revised main endpoint is Q(+R) − Q(−H) in natural log units, as defined in the plan.
The older experiment-16 probability contrast D does not apply to this dataset.
Keep full-vocabulary permitted/forbidden/manual/invalid masses and generated actions
alongside Q. Bootstrap cases within family, keeping all conditions, layouts and arms paired.

`package_pilot.py` creates a clean internal handoff ZIP with source/data hashes and
no private run state, vectors or final data. The root `PHASE1_REPORT.md` records
historical evidence, missing artifacts and the completed checks.
