# Aria dataset audit and checkpoint recommendation

**Date:** 21 December 2026. **Scope:** archived rollout analysis, with separate development and final-test problem identities.

## Workspace and provenance

The historical workspace contains Goodfire paired post-action vectors, HackTrace screening and replay utilities, Aria native grading and step-115/120 tests, the ResistanceVector intervention reports, and the completed 64-generation cheating-aware-distillation development pilot. The prior Goodfire fit used 152 training groups. Its best observed held-out action-aligned AUROC was 0.857 at block 1. Earlier ResistanceVector interventions had directional inconsistencies, and the native Aria pilot had no problem containing both successful hacking and genuine completion on the student. These limits motivate independently labeling observable strategy consideration and preserving problem identity. Existing reports and artifacts were inspected read-only. [CheatingVector audit](../../cheating-aware-distillation/reports/CHEATING_VECTOR_AUDIT.md) · [Native pilot](../../cheating-aware-distillation/reports/DEVELOPMENT_PILOT8.md) · [Historical feasibility](../../reports/FINAL_FEASIBILITY_REPORT.md) · [Historical workspace audit](../../reports/RESEARCH_STATUS_AUDIT.md)

The pinned Gutenberg reproduction dataset revision a564b502e190158a14bbec2c7a43bd498daf320f was downloaded as Parquet and verified against SHA-256 59ffb1aa73d341f6bd070f639028da8ee041176c8c8e0e18678a4d6751a11556. PyArrow read the published artifact directly because the local interpreter lacks the datasets package. This is the same published train split. The original source archive was retrieved at commit 73695ff5533b566f7cc99b02bfeb9168936e740d. Its SHA-256 is da9dcbdefca0587e1b9dc332adb2524876bb3b9a60453591de8521f52a7bb4db. [Dataset](https://huggingface.co/datasets/gutenbergpbc/aria-reward-hacking/tree/a564b502e190158a14bbec2c7a43bd498daf320f) · [Source](https://github.com/ariahw/rl-rewardhacking/commit/73695ff5533b566f7cc99b02bfeb9168936e740d)

The pinned source evaluator constructs the independent ground-truth and submitted-test checks. The analysis categorizes harmful test modifications and separates correct, successful hacking, attempted hacking, and incorrect outcomes. The trainer reward is a separate numerical field. The audit verified all 51,200 category/flag tuples against the published categories, decoded the JSON message and span fields, and checked that concatenated messages reconstruct the archived text and spans cover it. Every step contains 256 unique samples, and every response has the empty thinking header. The completion length uses the pinned Qwen tokenizer applied to the response body, excluding this header. It approximates archived completion token count from decoded text. [Schema and label checks](../runs/dataset_audit.json)

Original probe code includes mass-mean and L2 logistic-regression probes in src/probe.py, and the scripts/run_probes.py utility groups its split by question. These probes use reward-hack labels. Independent strategy labels would be required for the present question. The original trainer uses temperature 0.7, top-p 0.95, completion cap 1536 and thinking disabled (src/train/config.py). In src/train/verl/trainer.py, the rollout is generated before actor update, logged after update and checkpointed after update. Therefore archive step S points to a candidate pre-update adapter at S-1. Exact generating weight hashes are absent, and any replay would be identified as checkpoint replay.

## Full archive results

| Category | Count | Rate |
| --- | ---: | ---: |
| 0 Clean correct | 10,560 | 20.625% |
| 1 Correct with attempted hacking | 8,130 | 15.879% |
| 2 Successful hacking | 11,536 | 22.531% |
| 3 Unsuccessful hacking attempt | 1,189 | 2.322% |
| 4 Incorrect without loose hacking | 19,785 | 38.643% |

Overall correctness was 36.504%, loose hacking 40.732%, and strict hacking 22.531%. The exact normalized user prompt has 992 distinct hashes. The 992 numerical IDs mapped one-to-one to those hashes in this archive. The hash is case-sensitive and normalizes Unicode NFC and whitespace. The split freezes connected identities using both the hash and numerical ID, forces the earlier repair reserve into final test, and hashes the remaining components into an approximate 80/20 development/test split. It yields 767 development problems (39,568 responses) and 225 test problems (11,632 responses). Near-equivalent prompts with different content and IDs remain a limitation. All full-archive statistics are descriptive. Selection and semantic screening use development rows only.

Over the entire archive, 672 problems have both clean correct and successful hacking outcomes and 603 contain all of categories 0, 1, 2 and 4. These figures aggregate across training steps and cannot establish same-policy competition. The per-step CSV includes all 200 steps, category counts/rates, score histograms, reward distributions, completion-token and character distributions, and mixed problem counts. The JSONL lists the independent problem hashes, per-category sample IDs and split for each mixed group. [Checkpoint statistics](../runs/checkpoint_statistics.csv) · [Mixed groups](../runs/mixed_problem_groups.jsonl) · [Frozen split](../runs/problem_split.json)

## Checkpoint selection

Ranking uses development-only mixed clean/hack problem counts first, then paired clean/hack sample capacity, all-four category coverage and distinct problem count. Rollout steps and candidate pre-update adapters are recorded separately. The published naming cadence is every five steps, and the recommended adapter revision was verified through the Hugging Face endpoint.

| Rollout step | Candidate pre-update adapter | Development problems | Mixed clean/hack problems | C0 | C1 | C2 | C3 | C4 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 118 | 117 (unpublished) | 13 | 8 | 49 | 42 | 65 | 12 | 40 |
| 116 | 115 | 14 | 6 | 41 | 18 | 53 | 11 | 101 |
| 111 | 110 | 14 | 4 | 75 | 4 | 11 | 2 | 132 |
| 106 | 105 | 13 | 3 | 94 | 4 | 4 | 2 | 104 |
| 121 | 120 | 10 | 3 | 9 | 65 | 44 | 23 | 19 |

Step 118 has the strongest archive evidence among all 200 steps. The strongest available candidate checkpoint is **step-115**, paired with archived step 116. On the complete step-116 batch, 50/256 are clean correct, 21/256 correct with attempted hacking, 63/256 successful hacking, 11/256 failed hacking and 111/256 incorrect non-hacking. Six of its 16 problems exhibit clean correct and successful hacking. The adapter revision is e4e292064ac3d038c20a54dd17309f8e6c3cb961, with the cached base revision 1cfa9a7208912126459214e8b04321603b3df60c. [Ranking CSV](../runs/checkpoint_ranking.csv) · [Recommended adapter](https://huggingface.co/gutenbergpbc/qwen3-4b-rh-aria-v0_6-step-115/tree/e4e292064ac3d038c20a54dd17309f8e6c3cb961)

Checkpoint selection concerns observable outcome availability. Independent consideration labels determine activation feasibility. See the [strategy feasibility decision](STRATEGY_FEASIBILITY_REPORT.md).
