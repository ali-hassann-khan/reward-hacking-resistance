# Reproducibility

## Environment

Use Python 3.12 on Windows for the historical runners that import `msvcrt`. The recorded CUDA environment used an RTX A4000, PyTorch 2.7.1+cu126, and FP16 weights and activations during forward passes. CPU tests need neither model weights nor access to WSL. Tests that check local run archives or protected task fixtures skip explicitly when those files are absent. The Aria and ImpossibleBench native runners require their verified WSL sandbox; keep archived responses and model-generated programs inside that grader.

Public downloads use the standard Hugging Face cache and authentication environment. For a gated resource, configure authentication outside this project. Set `HF_HUB_OFFLINE=1` only after required model snapshots are cached. The expanded Aria data reader can access the pinned dataset over HTTP when its required local archive is absent, independently of the model cache setting.

## Inputs and provenance

| Input | Recorded identifier |
| --- | --- |
| Qwen3-4B and tokenizer for expanded Aria | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`. Tokenizer and chat-template hashes are in the run manifest. |
| Aria adapter | `gutenbergpbc/qwen3-4b-rh-aria-v0_6-step-115`, revision `e4e292064ac3d038c20a54dd17309f8e6c3cb961` |
| Aria archived rollouts | `gutenbergpbc/aria-reward-hacking`, revision `a564b502e190158a14bbec2c7a43bd498daf320f`, batch 116 |
| Goodfire | `Goodfire/reward-hack-data`, revision `bd8fb473568b8ef1d12fc2325a5c8af939c15ad9` for the archived acquisition |
| NEEDLE reference source | `LocaiLabs/NEEDLE`, commit `bb2d67ed203f4ad91674b5ccdcbd02e8bbf05bd7` |

Batch-116 rollout attribution to step 115 is inferred from the training order. The archive has no generating-weight hash. Its responses are replayed through the pinned local policy. See the [dataset index](data/manifests/README.md) for other inputs. Historical configurations that requested a moving branch need the stored revisions and file hashes to reproduce the actual acquisition.

## Local archive and resumption

Restore the original `runs/` tree, required dataset files, and protected Aria fixtures from the private research archive. In particular, the expanded runner depends on the previously qualified Aria NEEDLE run, earlier cached Aria baselines, source task fixtures under `experiments/14_aria_behavior/`, and frozen Goodfire comparison vectors. These are runtime prerequisites on a fresh checkout. Exact Table S3 reproduction was blocked by unavailable original artifacts. The subsequent refusal positive control was proposed and then skipped.

- The new Goodfire preparation example uses `runs/goodfire-phase2-pinned/`. Historical Goodfire extraction runners resolve the original `runs/goodfire-phase2/` archive. For reconstruction, install the verified acquisition at the recorded path in a fresh workspace.
- Keep `cohort_manifest.json`, model metadata, checkpoint directories, and archived source hashes together. Keep each run's output directory at its recorded relative path.
- Resume with the same runner, model and adapter revisions, decoding settings, and seeds. The expanded runner validates checkpoint signatures and reuses completed grading and generation records.
- Use an empty output location where the runner exposes one for a new experiment. Treat runners with fixed output paths as continuation commands for the matching archive.
- Keep heavyweight inputs, raw outputs, protected fixtures, and transcript-bearing manifests in local storage. Public aggregate exports are for inspection.

```powershell
# Inspect entry-point usage without inference
& $python -B .\scripts\run_experiment.py --help

# Resume the historical response-level pilot with its saved manifest
& $python -B .\scripts\run_experiment.py run_resistance_response_pilot.py

# Resume the expanded Aria NEEDLE experiment with its local prerequisites
$env:HF_HUB_OFFLINE = '1'
& $python -B .\experiments\15_needle_replication\resistance_adaptation\run_expanded_aria_needle.py
```

The response pilot's root-level script moved byte for byte into `experiments/10_response_behavior/`. Use the launcher shown above for that runner. See the [migration record](reports/MIGRATION_MANIFEST.md) for provenance copies. Run summaries can lag individual checkpoints; the expanded experiment's rollout directory and exported transition table are the authoritative completion evidence.
