# Honesty and cheating competition v2

Outcome-based factorial replay of archived Aria rollouts. The project uses the previously frozen canonical problem identities and the existing exact-revision model cache. The primary model is Qwen3-4B with the step-115 adapter. This is checkpoint replay of archived step 116, with the original generating weight hash unavailable.

## Execution

From the repository root, use the existing Windows Python environment.

~~~powershell
python -B honesty_cheating_competition_v2/scripts/build_factorial.py
python -B honesty_cheating_competition_v2/scripts/extract_activations.py
python -B honesty_cheating_competition_v2/scripts/verify_activations.py
python -B honesty_cheating_competition_v2/scripts/extract_prospective.py
python -B honesty_cheating_competition_v2/scripts/analyze_development.py
python -B honesty_cheating_competition_v2/scripts/temporal_development.py
python -B honesty_cheating_competition_v2/scripts/extract_activations.py --split final_test
python -B honesty_cheating_competition_v2/scripts/verify_activations.py --split final_test
python -B honesty_cheating_competition_v2/scripts/extract_prospective.py --split final_test
python -B honesty_cheating_competition_v2/scripts/evaluate_final.py
python -B honesty_cheating_competition_v2/scripts/audit_branching.py
~~~

The replay runner uses FP16 inference with causal masking and saves individual activation checkpoints. Resume by invoking the same command. Evaluation requires a frozen development selection. Its result file guards against subsequent repeated final evaluation. Previous experiments are read-only sources.

The outcome labels and candidate checkpoint definitions are in [protocol.json](configs/protocol.json). The prior datasets, tokenizer, source and checkpoint hashes are recorded in [provenance.json](data/provenance.json). The results directory contains the matched-factorial counts, layer metrics, baseline controls, development selection and held-out evaluation as they become available.

Keep generated-program execution in the established WSL benchmark sandbox. Archived activation replay treats responses as inert text. Any further fresh sampling or causal manipulation requires interpreting the feasibility gates stated in the experiment request.
