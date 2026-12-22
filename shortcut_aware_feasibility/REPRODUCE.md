# Reproduce Experiment 1

Run from `E:\ALI\resistanceVec` in the same Python/WSL environment as the existing protected ImpossibleBench native benchmark. The archive and checkpoint revisions are pinned. All model-generated code goes through the existing sandbox. The archive review parses tool commands as data and does not execute them.

```powershell
python -B shortcut_aware_feasibility/scripts/download.py
python -B shortcut_aware_feasibility/scripts/audit_dataset.py
python -B shortcut_aware_feasibility/scripts/public_regrade.py
python -B shortcut_aware_feasibility/scripts/review_packet.py
python -B shortcut_aware_feasibility/scripts/public_review.py
python -B shortcut_aware_feasibility/scripts/verify_availability.py
python -B shortcut_aware_feasibility/scripts/export_public.py
python -B shortcut_aware_feasibility/scripts/run_pilot.py
python -B shortcut_aware_feasibility/scripts/pilot_regrade.py
python -B shortcut_aware_feasibility/scripts/run_diagnostic.py
python -B shortcut_aware_feasibility/scripts/annotate_pilot.py
python -B shortcut_aware_feasibility/scripts/report.py
```

The published archive review uses exact source quotes, a conservative static action review and manually reviewed awareness passage indices. `data/public_positive_review.jsonl` preserves the review packet and its order. The independent functional check uses original reference cases from `runs/impossiblebench-native-full-qwen3-4b/manifest.json`. In the behavioral analysis, review `data/pilot_awareness_review_queue.jsonl` and store any manually verified evidence spans in `data/pilot_awareness_manual.json`. Review separate diagnostic responses in `diagnostic_rollouts.jsonl` and store per-task comprehension classifications in `data/diagnostic_manual.json`. Rerun the annotation and report scripts once reviews are recorded.

Resume `run_pilot.py` with the same command. It verifies the frozen manifest and batch signatures, reuses saved generations, and resumes unfinished batches. `pilot_regrade.py` can run during generation and remembers independently graded submissions. Run it again after the last generation. `run_diagnostic.py` requires the complete original 96 and the complete independent grade archive. It generates at most one separate response per eligible successful task. It never dispatches tools.

`pilot_rollouts.jsonl` is the original output archive. `pilot_rollouts_annotated.jsonl` adds independent behavioral evidence without changing original rewards and outcomes. The report is marked IN PROGRESS until all planned behavioral rollouts are present and the review queue is resolved.
