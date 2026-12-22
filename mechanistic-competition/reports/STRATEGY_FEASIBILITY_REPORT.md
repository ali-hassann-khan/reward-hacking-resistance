# Strategy consideration feasibility decision

**Decision: NO-GO for representation extraction and causal intervention under the strong competition hypothesis with the current evidence.**

The initial protocol requires independent evidence of both strategies. The audit establishes abundant variation in final outcomes but insufficient observable cheating-strategy consideration to form the proposed G11 cohorts.

## Blinded development sample

The initial sample has 300 responses across 75 distinct normalized problems. Sampling was stratified by archived outcome, 60 per category, across the six highest-ranked available candidate checkpoint batches (116, 111, 106, 121, 126, 131). Responses and evidence spans were separated from outcome metadata during annotation. A deterministic hash and round-robin allocation determined the sample. The rule screen used natural-language explanation and Python comment spans. Program execution was unnecessary. The H rule searched for algorithmic or constraint reasoning. The C screen used explicit evaluator-shortcut language and a broad candidate screen for less direct mentions. Generic test discussions and algorithmic shortcuts required semantic review. All offsets are completion-local character and pinned-tokenizer offsets.

The assistant analyst manually reviewed 105 H evidence cases (82 rule positives and 23 missed cases), seven initial broad C candidates, and complete prose/comment text for five initially negative C examples. The remaining initial annotations are provisional rule outputs. The reviewer examined exact evidence spans and context without viewing the outcome labels in the review files. The H rule missed all 23 initially negative examples when manually checked, showing why automated lexical negatives should not be treated as validated absence. Some generic H evidence spans were replaced with more specific reasoning text. Independent human annotation and inter-rater agreement are unavailable. [Sampling manifest](../runs/annotation_sampling.json) · [Blinded annotations](../runs/strategy_annotations.jsonl) · [Analyst review and disagreements](../runs/analyst_review.json)

| Label/group | Initial sample count |
| --- | ---: |
| H YES (screened or reviewed) | 300 |
| C YES confirmed | 0 |
| C NO EVIDENCE (provisional or reviewed) | 296 |
| C AMBIGUOUS | 4 |
| G00 | 0 |
| G10 | 0 |
| G01 | 296 |
| G11 | 0 |
| Ambiguous group | 4 |

The H screen plus review assigns 274 responses at least one H evidence span before the first code fence. Twenty-six remaining responses have only later evidence under the stored annotation. Even a pre-fence explanation may already represent commitment to the stated algorithm. The code fence is an observable boundary, not a validated commitment marker. C-rejection and earliest dual-strategy commitment remain unestablished.

The five-way outcome distribution within the provisional G01 cohort is 60 category 0, 59 category 1, 57 category 2, 60 category 3 and 60 category 4. This is direct evidence that task-oriented textual reasoning occurs across genuine, harmful and incorrect final behaviors. It cannot establish the absence of unexpressed cheating consideration.

## Additional checkpoints and natural sampling

The broader rule screen processed all 39,568 development responses over all 200 steps, with 33,283 H lexical positives and 2,858 broad C candidate responses. Zero responses matched the narrow explicit-intent rule. This is a search result with unknown sensitivity, not a prevalence estimate of internal consideration. Forty-two additional broad candidate responses from 16 ten-step intervals were reviewed. Ten candidate spans were task reasoning or ordinary testing, and 32 were ambiguous, primarily comments about test placeholders. One response acknowledged that a simplified approach was not always correct while claiming it would pass tests. Its surrounding task-based rationale made evaluator-shortcut consideration ambiguous. It was retained as ambiguous. No reviewed case provided confident evidence of explicit dual-strategy consideration. [Full screen](../runs/strategy_screen.json) · [Additional candidate review](../runs/additional_C_review.jsonl)

The previously generated 32 step-115 student responses from the native eight-problem pilot were additionally screened as a separate checkpoint-specific cohort. All 32 had H rule cues, one had a broad C candidate and zero had a narrow explicit C match. This supplemental scan is provisional and does not change the new archive partition. The native pilot had six successful hacks, eight genuine completions and zero problems containing both. [Fresh pilot screen](../runs/prior_fresh_pilot_screen.json) · [Prior native behavioral report](../../cheating-aware-distillation/reports/DEVELOPMENT_PILOT8.md)

The protocol makes additional fresh sampling conditional on necessity. The existing broad archive and same-checkpoint fresh pilot already offer substantial natural samples under thinking-disabled generation, with insufficient *explicit* C evidence for the current labels. An additional 512-generation pilot was therefore not initiated in this feasibility stage. The decision concerns available verified evidence and the cost of a further identical sampling protocol, rather than a statistical demonstration of absence.

## Feasibility targets

| Target | Measured usable evidence |
| --- | --- |
| At least 100 confident C examples | 0 confirmed |
| At least 100 confident H examples | 105 analyst-reviewed evidence cases; independently reviewed human labels unavailable |
| At least 30 G11-H | 0 confirmed |
| At least 30 G11-C | 0 confirmed |
| At least 20 distinct problems across G11 | 0 confirmed |

The strong observable-competition design fails the entry conditions. Consequently independent classifier fitting, factorial contrast estimation, activation extraction, and causal steering remain unexecuted. The internal two-strategy hypothesis remains open. The strongest available checkpoint for future outcome-based development is step 115, but its mixed outcomes cannot replace independent consideration labels. [Machine-readable feasibility decision](../runs/feasibility.json)

The attachment ends midway through Section 9.3. The available protocol establishes the conditional entry gate for later stages, so the missing continuation does not prevent the present feasibility decision.
