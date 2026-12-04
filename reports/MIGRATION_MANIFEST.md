# Repository migration manifest

**Publication cleanup.** The response-level pilot finished and its runner moved byte for byte to `experiments/10_response_behavior/`. Its SHA-256 remains `97c28ca10b2f6d12be047ba5277e8c9f72720c11b2ae980750c270d56e7401ca`. The CPU parity log moved to `experiments/15_needle_replication/provenance/cpu_parity.txt`. There are no deferred root source files. The sections below record the original migration and its historical state.

Inactive files are physically organized. The root Python wrappers and config aliases were removed. The [machine-readable manifest](../data/manifests/repository-migration.json) records the original file hashes, exact paths, and actual before/after root listings. The original archive README is now [README.archive-workflows.md](README.archive-workflows.md).

Run organized experiments through `scripts/run_experiment.py`. It resolves historical import names and supplies relocated CLI config defaults. The Goodfire runner and other path-sensitive tools retain byte-identical originals in their provenance directories. Historical datasets, vectors, and checkpoints remain at their recorded paths. Only the running response pilot entry file remains at root while its lock is held. Its already-loaded dependencies have moved. Resume through the shared launcher, which resolves the relocated imports. The controlled smoke and 1.7B calibration now read the relocated configuration.

## Target paths and experiment inventory

The runners listed for each destination keep their current basenames. Use the shared launcher for relocated runners. The numbers index the experimental sequence, with stage numbers retained within each group.

| Current root files | Target directory |
| --- | --- |
| `common.py`, `inference.py`, `tasks.py`, `analysis_utils.py`, `hacktrace_checkpoints.py` | `src/` |
| `01_dataset.py` through `07_steer.py` | `experiments/01_synthetic/` |
| `10_hacktrace_prepare.py`, `10_hacktrace_select.py`, `11_hacktrace_replay.py`, `12_hacktrace_validate.py`, `13_hacktrace_screen.py` | `experiments/02_hacktrace/` |
| `run_controlled_smoke.py`, `run_reward_calibration.py`, `run_reward_replication.py` | `experiments/03_controlled_calibration/` |
| `20_goodfire_prepare.py`, `21_goodfire_extract.py` | `experiments/04_goodfire/` |
| `22_resistance_screen.py`, `run_reward_free_baseline.py`, `run_resistance_matched.py`, `run_resistance_exploratory.py`, `run_resistance_robustness.py` | `experiments/05_initial_resistance/` |
| `30_impossiblebench_prepare.py`, `31_impossiblebench_preflight.py`, `32_impossiblebench_grade.py` | `experiments/06_impossiblebench/` |
| `run_static_resistance.py`, `run_static_fixed_vectors.py`, `run_resistance_prompt_sensitivity.py` | `experiments/07_static_followup/` |
| `run_resistance_pair_collection.py`, `extend_resistance_pairs.py`, `run_resistance_phase2.py`, `run_resistance_phase3.py` | `experiments/08_availability_contrast/` |
| `run_resistance_behavior_pilot.py`, `run_resistance_behavior_refined.py` | `experiments/09_pre_action_behavior/` |
| `run_resistance_response_pilot.py` | `experiments/10_response_behavior/` |
| `run_pilot.py` | `scripts/run_pilot.py` |
| `config.json`, `hacktrace.json` | `configs/`  |
| `FINAL_FEASIBILITY_REPORT.md`, `IMPOSSIBLEBENCH_FEASIBILITY.md`, `RESEARCH_STATUS_AUDIT.md`, `STATIC_RESISTANCE_PROTOCOL.md`, `README.synthetic.md` | `reports/`  |
| `README.md`, `requirements.txt`, `.gitignore` | Stay at root |
| `runs/**` | Stay in place, including raw dataset snapshots, prepared data, vectors, failures, locks and checkpoints |

Create `data/raw/`, `data/processed/`, and `data/manifests/` for future datasets and durable indexes. Index historical Goodfire and ImpossibleBench source snapshots and HackTrace selections at their existing paths. Keep the validation and final test manifests beside the jobs that verify them. Create `tests/` for path, import, artifact integrity, checkpoint resume, and compatibility checks. Keep runner-specific extraction, steering, and evaluation logic in its historical runner during migration. Move shared logic only where equivalence can be verified.

## Compatibility and migration order

1. Record a stable inventory of artifact paths, sizes, and hashes after the pilot exits. Preserve byte-identical source snapshots for all provenance-bound runs. In particular, the response pilot hashes its own source and the reserved test manifest, Goodfire extraction hashes multiple source files, and the extension verifies the original collector's hash.
2. Add organized entry points and test them against the original path contracts before relocating logic. Initially dispatch provenance-bound runs to the original source with the repository root as the working directory. Preserve the root source and transitive imports where rewriting would invalidate a manifest. Document any files retained for this reason. Keep CLI arguments and import names while routing commands through the shared launcher.
3. Audit `Path(__file__)` roots, numbered dynamic imports, relative config defaults, subprocess working directories, and code-hash lookups before switching any entry point. Keep historical manifests unchanged. Review archived README links separately from code paths.
4. Update the README with the structure, inventory, current evidence and commands for both the organized and legacy entry points. Document observed dependency versions separately from the existing pins. Local runtime uses PyTorch 2.7.1+cu126, Transformers 4.53.3, NumPy 2.2.6 and scikit-learn 1.6.1. Some scripts also import SciPy, Hugging Face Hub and PyArrow, currently 1.18.1, 0.36.2 and 19.0.1. Windows locking uses `msvcrt`. The paused live ImpossibleBench tools rely on WSL.
5. Keep `runs/` ignored. Add local environments, Python caches, tool caches, and downloaded or generated data to the ignore rules while allowing curated data manifests, configs, reports, and source to be tracked. Verify imports and command dispatch without loading a model. Compare post-migration artifact paths and hashes to the starting inventory and dry-run checkpoint checks against copied fixtures.

## Read-only baseline

- 41 Python source files and 19 run directories. The workspace has no Git metadata, so treat the filesystem inventory as the migration baseline.
- 144 of 320 response checkpoints existed during inspection. All 144 parsed and matched planned rollout IDs. The saved manifest's source checksum matched the current response runner. The task-level summary can lag the rollout files.
- The validation and reserved final test manifests contain 100 tasks each, have no exact stimulus overlap, and pass the stored test digest check.
- ZIP integrity checks passed for the Goodfire CheatingVectors, exploratory direction, Phase 2 representations, rule-sensitive representations, validation random controls, and fixed-vector components.
- Research status at inspection. The initial Group-02 effect did not establish generalization in fixed-vector testing. Availability-contrast vectors and validation interventions did not establish a distinct resistance mechanism. The forced pre-action collection was paused, and the response-level development pilot is in progress. The reserved final test split remains untouched.
