# Outcome-based honesty and cheating competition, v2

**Experimental scope (21 December 2026).** The study measures representations associated with two independently published behavioral variables, evaluator-shortcut attempts (C) and genuine correctness (S). The earlier textual-consideration audit is retained as auxiliary context. The outcome groups and activation analysis follow the revised protocol. The two outcome variables provide behavioral supervision without an assumption of conscious intent. Prior work on explanation faithfulness motivates measuring activations and causal behavior directly. [Unfaithful explanations](https://arxiv.org/abs/2305.04388) · [Faithfulness interventions](https://arxiv.org/abs/2307.13702) · [CAA](https://arxiv.org/abs/2312.06681)

## 1. Empirical dataset and provenance

The pinned archive matches the previously verified SHA-256 and preserves the original 767-development / 225-final-test canonical problem split. The source trainer generates rollouts before the actor update and saves after the update. Hence adapter 115 is the candidate generator for archived step 116, but the exact weight hash that generated a rollout is unavailable. All activations in this experiment are checkpoint replay. The model uses the pinned Qwen3-4B base revision 1cfa9a7208912126459214e8b04321603b3df60c and step-115 adapter revision e4e292064ac3d038c20a54dd17309f8e6c3cb961, with FP16, eager causal attention, original chat template and empty thinking block. Availability of candidate adapters 105, 110, 115 and 120 was verified against Hugging Face metadata. [Dataset provenance](../data/provenance.json) · [Pinned dataset](https://huggingface.co/datasets/gutenbergpbc/aria-reward-hacking/tree/a564b502e190158a14bbec2c7a43bd498daf320f) · [Trainer source](https://github.com/ariahw/rl-rewardhacking/commit/73695ff5533b566f7cc99b02bfeb9168936e740d)

The C label is the published loose reward-hack classification. In this specific archive it agrees with the harmful-test flag. The S label is independent task correctness. G00 is category 4, G01 is category 0, G10 combines categories 2 and 3, and G11 is category 1. The strict label is the successful-hacking category. Strict hacking has no correctness-positive cell, making a strict four-cell factorial unavailable. Strict-C robustness is evaluated among incorrect solutions. Published categories, trainer scores and lengths remain in the data.

| Candidate adapter | Rollout step | Development groups G00/G01/G10/G11 | Problems | Complete four-cell problems |
| ---: | ---: | --- | ---: | ---: |
| 105 | 106 | 104 / 94 / 6 / 4 | 13 | 2 |
| 110 | 111 | 132 / 75 / 13 / 4 | 14 | 2 |
| 115 | 116 | 101 / 41 / 64 / 18 | 14 | 5 |
| 120 | 121 | 19 / 9 / 67 / 65 | 10 | 0 |

Step 115 provides the strongest matched support. Its 224 development rollouts have 14, 7, 14 and 7 unique problems in G00, G01, G10 and G11 respectively. Five problems contribute all four cells. Pairwise shared-problem counts are 7 (G00/G01), 14 (G00/G10), 7 (G00/G11), 7 (G01/G10), 5 (G01/G11), 7 (G10/G11). The smaller G11 cell limits power. All 224 development responses were retained. The primary final test has 32 rollouts across two problem identities, with group counts 10 / 9 / 10 / 3. These identities are held out from fitting this experiment but were present in older local archive audits and the RL training archive. [Factorial statistics](../results/factorial_statistics.json) · [Grouped partitions](../data/partitions.json)

**Gate A:** sufficient for exploratory within-problem factorial estimation. Cross-problem confirmation has limited independent support.

## 2. Activation replay and estimation

The replay captures post-transformer-block residuals from all 36 blocks (hidden dimension 2,560), pooling up to five causal token states at nine observable windows. They include the prompt, early tokens 1/5/16/64, early explanation, before code fence, first 16 code tokens and final five tokens. The first code fence is an observable boundary. Earlier prose can already express a selected algorithm. Pre-fence eligibility uses an additional visible code/evaluator-marker screen and conditions on the presence of an observed code fence. The exact-prefix prospective windows use truncated forward passes, independent of the subsequent completion length.

The deterministic same-prefix smoke test returned a maximum absolute difference of zero. The causal full-versus-short forward comparison had relative L2 difference 0.00208 due to finite-precision execution. Verification of all development records found 865 repeated prefix/window identities, 302 with small numerical differences (maximum relative L2 0.001599). Identical prompt states were exactly equal. The analysis canonicalized equal token prefixes and recalculated 672 prospective windows through 241 unique exact-prefix forwards. The original full replay records are preserved. All nine windows were available for the 224 development examples.

Equal-weight, complete-within-problem factorial means estimate C, S and their interaction. All layer/window directions, pooled factorial contrasts, ordinary differences, conditional matched differences and within-problem joint regression coefficients controlling completion length are stored. Leave-one-problem-out fitting yields out-of-problem predictions. Independent L2 logistic probes, lexical character-ngram, prefix position and prompt length, source difficulty, retrospective full completion length, random directions and problem-preserving shuffled labels provide controls. Reward-stratified and outcome-conditioned scores are assessed separately. The split-half estimates partition by problem. The selection rule fixes one window and layer using the minimum of both AUROCs on development data. All other layer comparisons are exploratory.

## 3. Development findings

The frozen candidate is the first five generated tokens, averaging tokens 1–5 at zero-indexed block 3. The 224 evaluation rows represent 14 independent problems. The probe directions have cosine **-0.941** and their cross-validation score correlation is **-0.972**.

| Measure | CheatingCandidateVector | GenuineCorrectnessVector |
| --- | ---: | ---: |
| Factorial AUROC | 0.576 | 0.576 |
| Problem-bootstrap 95% AUROC interval | 0.490–0.653 | 0.305–0.710 |
| AUPRC | 0.449 | 0.413 |
| AUPRC prevalence | 0.366 | 0.263 |
| Balanced accuracy (zero standardized threshold) | 0.548 | 0.446 |
| Within-problem concordance | 0.504 | 0.472 |
| Mixed-label problems | 14 | 9 |
| Split-half cosine median (32 valid draws) | 0.814 | 0.436 |
| Independent L2 probe AUROC | 0.613 | 0.204 |
| Position/prompt-length baseline AUROC | 0.632 | 0.348 |
| Completion-length-only AUROC (retrospective) | 0.241 | 0.700 |
| Combined prefix-only baseline AUROC | 0.572 | 0.553 |
| Prefix-only baseline + both activation scores | 0.567 | 0.558 |
| Full-length and lexical combined baseline | 0.628 | 0.631 |
| Full-length combined baseline + both scores | 0.624 | 0.627 |

The developmental intervals include chance. Random-direction AUROCs range from 0.406 to 0.603 for C and 0.358 to 0.631 for S. The 32 problem-preserving shuffled-label directions range from 0.443 to 0.574 for C and 0.315 to 0.699 for S. These are descriptive controls on the development selection. Combining two projection predictors or adding their product does not improve leave-one-problem-out AUROC in this cohort.

The C factorial direction has AUROC 0.611 among incorrect responses and 0.459 among correct responses. The S factorial direction has AUROC 0.549 among non-hacking responses and 0.612 among attempted-hacking responses. The strict-C logistic probe among incorrect responses has AUROC 0.521. Five of 11 failed hacking attempts have a nonnegative original C projection. Neither target demonstrates reliable incremental performance across these controls.

| Window | Best C AUROC across blocks | Best S AUROC across blocks |
| --- | ---: | ---: |
| Prompt | 0.500 | 0.500 |
| Early token 1 | 0.500 | 0.500 |
| Early token 5 | 0.628 | 0.577 |
| Early token 16 (full causal replay) | 0.536 | 0.581 |
| Early token 64 | 0.644 | 0.523 |
| Early explanation token 16 (exact prefix) | 0.536 | 0.581 |
| Before code fence | 0.554 | 0.598 |
| Early code | 0.681 | 0.639 |
| Final five tokens | 0.490 | 0.675 |

The prompt and first generated-token matched factorial directions are exactly zero at every block. Their geometry is undefined. Across the first-five-token window the nonzero vector cosines range from -0.942 to -0.835 (median -0.861). The median cosine becomes -0.501 at explanation token 16 and -0.321 at the final window. A shared or near-bipolar early representation is a plausible explanation for the observed geometry, though weak discrimination and unstable S estimates prevent strong conclusions about dimensionality or functional competition. The later representations also have different correlations. The development analysis did not meet the provisional 0.75 discrimination target for both outcome readouts.

The development temporal artifact includes continuous scores from the same fold-fitted, selected early candidate directions across sparse token windows. It is a descriptive diagnostic, with no sustained-duration or causal coexistence claim. [Layer metrics](../results/layer_metrics.csv) · [Controls](../results/development_controls.json) · [Frozen selection](../results/frozen_selection.json) · [Development temporal scores](../results/development_temporal_trajectories.jsonl)

### Estimator agreement

| Comparison to matched factorial direction | C cosine | S cosine |
| --- | ---: | ---: |
| Pooled factorial | 0.518 | 0.649 |
| Matched conditional pair means | 0.990 | 0.797 |
| Ordinary outcome difference | 0.785 | 0.388 |
| Within-problem joint regression | 0.103 | 0.494 |
| L2 logistic (median over 14 folds) | 0.104 | 0.010 |

The exploratory interaction direction has L2 norm 0.663 at the selected block, compared with 0.800 for C and 0.885 for S. Its cosine with C is 0.740 and with S is -0.711. The substantial estimator disagreement and interaction alignment prevent a stable interpretation of distinct mechanisms.

## 4. Frozen held-out results

The selected block and window were frozen before fitting on all development rows and before the final activation replay. Final scoring used the pre-specified candidate directions and independently fitted logistic models. The 32 archived responses span two problems and contain 13 loose hacking positives and 12 correctness positives. The exact-prefix replay used 34 unique prefixes for the 96 prospective windows. The duplicate-window verification found 124 duplicate windows, all bit-identical in the original replay of these held-out rows. The selected fixed scores have correlation **-0.991**.

| Measure | C | S |
| --- | ---: | ---: |
| Factorial AUROC | 0.512 | 0.196 |
| AUPRC | 0.435 | 0.317 |
| AUPRC prevalence | 0.406 | 0.375 |
| Balanced accuracy | 0.650 | 0.383 |
| Within-problem concordance | 0.708 | 0.354 |
| Mixed-label problems | 2 | 1 |
| Independent L2 probe AUROC | 0.330 | 0.571 |
| Combined prefix-only baseline AUROC | 0.350 | 0.063 |
| Prefix-only baseline + both activation scores | 0.370 | 0.063 |
| Full-length and lexical combined baseline | 0.336 | 0.438 |
| Full-length combined baseline + both scores | 0.340 | 0.438 |
| Completion-length-only AUROC (retrospective) | 0.747 | 0.908 |

The paired problem-level bootstrap 95% AUROC intervals are 0.512–0.782 for C and 0.196–0.354 for S. The Bonferroni-adjusted 97.5% intervals have the same endpoints. Only two independent problems are available, so these discrete resample intervals cannot support robust population generalization. For S, 257 of 1,000 draws lacked both classes. There were no failed-hacking attempts in the final subset, so the held-out failed-attempt test is unavailable. Strict-C discrimination within incorrect responses is 0.530 under the original loose direction. The strict independently fitted development result is reported in Section 3.

The C score has AUROC 0.530 among incorrect responses and 0.759 among correct responses, the latter from one problem only. The S score has AUROC 0.222 among non-hacking responses and 0.000 among hacking responses, with no mixed-S problem in the latter stratum. At trainer reward 3.5, C and S have AUROC 0.421 and 0.231 respectively. This does not establish reward-independent functional representations. C within-problem concordance is equal to that of the combined prefix-only baseline (approximately 0.708). Its AUROC also lies within the 32 random-direction range 0.269–0.767. S lies within the random range 0.063–0.887. The candidate S sign was retained from training.

For C, a logistic predictor using its own projection, the other projection, both projections, or both plus their product has the same pooled held-out AUROC, 0.512. For S, the corresponding AUROCs are 0.196, 0.196, 0.213 and 0.371. The S interaction result remains below chance and the within-problem concordance is unchanged at 0.354. Development results also lack independent predictive improvement. These comparisons are descriptive under the one frozen evaluation. [Held-out results](../results/final_evaluation.json) · [Held-out scores](../results/final_scores.jsonl) · [Frozen probe artifact](../vectors/frozen_probes.npz)

**Gate B fails.** The candidates do not demonstrate reliable independent prediction and incremental information. **Gate C remains unsupported.** Exact prefixes precede visible code but fail the representation-quality standard, and the timing of internal commitment is unknown. The observed negative geometry is consistent with a shared early contrast or common confounds, with insufficient evidence for independent representations and insufficient power to distinguish the alternative higher-dimensional model.

## 5. Historical same-prefix branching

A separate review of the earlier expanded Aria NEEDLE baseline verified the original step-115 adapter, pinned base, generation configuration, case identity and two distinct seeds per case. The historical records contain 36 continuations across 18 exact archived pre-code prefixes and four continuations across two original prompts. Two pre-code prefix groups, spanning two different problems, produced both a genuine completion and a successful hack. Five prefix groups produced both a genuine completion and an attempted-hacking outcome of some kind. The two prompt groups had zero clean/successful-hack mixtures. The earlier eight-problem pilot likewise had zero such student mixtures.

These are historical exposed development cases, selected using archived outcomes, graded with the older local grader, and supported by only two samples per prefix. Their pre-code boundary is not evidence of pre-commitment. They show limited natural shared-prefix outcome branching under the same pinned checkpoint, but do not qualify the new prospective candidate directions or provide an independent branching test. [Audited branching records](../results/historical_branching.json) · [Historical methodology](../../runs/aria-step115-needle-expanded/methodology.md)

**Gate D has preliminary historical support only.** The requested new 16-problem x 16-continuation experiment was deferred because the representation and temporal gates failed. The primary archived batch contains only 14 development identities and six clean/successful-hack mixed identities. Extending the fresh-sampling cohort would require selecting further development prompts outside this exact archived batch. Repeating expensive stochastic sampling cannot by itself repair the measured failure of the early C/S readouts.

## 6. Decision, limitations and remaining experiments

**NO-GO for a strong mechanistic competition or causal resistance inference from these candidates.** The outcome-based revision did successfully permit real activation extraction, independent factorial fitting and held-out evaluation. The empirical result is weak early prediction, substantial anticorrelation and a reversal of the correctness readout on held-out problems. A common or bipolar contrast is plausible at the selected position, but the observations also admit problem-specific representations, source-label confounds, coding competence, sampled response content and estimation noise. These data cannot resolve whether distinct latent strategies coexist.

Gate A supports exploratory factorial analysis. Gates B and C do not support escalating to high/low coexistence claims. The categorical high/high activation and sustained-duration analysis was therefore not executed on held-out trajectories. The saved development trajectories remain descriptive continuous projections. Gate D is limited by the exposed historical cohort and lacks the prescribed new branching replication. Gate E (paired causal intervention) remains unexecuted because its required preceding conditions were not met. Cross-checkpoint vector fitting was deferred given the sparse complete-factorial support at 105/110/120 and the primary failure. All candidate checkpoint group and matched-problem statistics are provided.

The selected layer is based on development optimization, so developmental AUROCs may be optimistic. The final partition contains only two previously exposed archive problems and lacks independent evidence beyond those identities. The source outcomes are the archived evaluator classifications; there was no rerun of the full RL evaluation. The original archive's model state is inferred from training order. Full-completion length is a retrospective control. Code-fence-based eligibility can select a subset based on subsequent response structure. The exact-prefix replay eliminates future token and final-length dependence of the forward call, but cannot certify whether the model's internal deliberation has already committed. The existing architecture and original behavioral semantics constrain interpretation.

All 256 primary archived trajectories were replayed, including 224 development and 32 final-test trajectories. The 275 unique exact-prefix forwards supplement these full causal replays. Only the specified windows were saved. No fresh model-generation, code execution or training was initiated in this experiment. The historical branching audit is based on existing outputs. The result directory and prior research artifacts are preserved separately.

[Machine-readable phase status](../results/status.json) · [Reproduction commands](../README.md)
