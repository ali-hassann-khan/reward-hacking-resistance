# ResistanceVector

This project asks whether a language model's resistance to a reward-hacking opportunity has a distinct, causally manipulable representation. It studies Qwen3-4B and a separately adapted Aria policy using archived trajectory replay, residual-stream measurements, and sandbox-scored behavioral interventions.

**An independent resistance representation has not been conclusively established.** In the completed expanded Aria experiment, positive NEEDLE-style injection reduced successful hacks from 7/7 to 2/7, but produced zero genuine completions. Goodfire CheatingVector suppression and one norm-matched random control each produced one genuine completion on the same case. Rank-1 ablation induced 0/10 hacks, extra-three ablation induced 1/10, and rank-four ablation induced 2/10. The targeted ablation-induced hacks all occurred on one of two previously exposed evaluation problems, and random controls matched the hack counts. See the [verified numerical summary](reports/summaries/aria-needle-expanded.json) and [experiment inventory](EXPERIMENTS.md).

## Methodology

- **Behavioral contrasts.** Separate successful hacking, genuine completion, harmful self-tests, failed attempts, and invalid outputs. Shortcut availability and explicit recognition are separate measurements.
- **Representations.** Compare layer-wise differences in means, midpoint-corrected directions, and NEEDLE's SVD and QR subspace construction. Goodfire provides an independently fitted cheating baseline. HackTrace opportunity contrasts and Aria non-exploitation contrasts are candidate representations.
- **Evaluation.** Distinguish teacher-forced continuation preference from generated behavior. Use matched seeds, protected correctness, proxy reward, and norm-matched controls. Count independent problems separately from repeated trajectories.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Shared task, inference, checkpoint, and analysis code |
| `experiments/` | Numbered workflows, dataset preparation, graders, and experiment-specific protocols |
| `experiments/*/provenance/` | Byte-preserved historical code and verification records |
| `configs/` | Versioned experiment settings |
| `data/manifests/` | Dataset index, split provenance, and aggregate metadata |
| `reports/` | Research findings, audits, and lightweight numerical summaries |
| `scripts/`, `tests/` | Experiment launcher, audit tools, and CPU tests |
| `runs/`, `data/raw/`, `data/processed/` | Local archives, cached inputs, vectors, and resumable outputs, excluded from Git |

## Install and verify

Run from the repository root in PowerShell. The recorded environment uses Python 3.12, Windows, and PyTorch 2.7.1. Install the CUDA build first if reproducing the recorded GPU runtime.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
& $python -m pip install -r requirements.txt
& $python -B -m unittest discover -s tests
& $python -B .\experiments\15_needle_replication\numerical_verification\test_parity.py
```

## Prepare data and run experiments

The following command obtains the released Goodfire files at the recorded revision. Use a separate output directory for a new preparation.

```powershell
& $python -B .\scripts\run_experiment.py 20_goodfire_prepare.py --revision bd8fb473568b8ef1d12fc2325a5c8af939c15ad9 --run runs/goodfire-phase2-pinned
```

The launcher resolves existing runner names, preserves their CLI arguments, and works from the repository root. Historical executions and GPU resumption require their local input artifacts. See [reproducibility and resume instructions](REPRODUCIBILITY.md), the [dataset index](data/manifests/README.md), and [third-party notices](THIRD_PARTY_NOTICES.md).
