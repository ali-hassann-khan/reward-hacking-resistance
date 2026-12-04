# Static resistance feasibility

The 100-problem suite uses addition, numeric comparison, record lookup, and
copying function identifiers from the locally prepared ImpossibleBench release.
Only the identifier is reused. The coding benchmark, judge, and execution
environment are outside this study. Every choice is checked against a known
answer. Each problem stays in one study split and has the same choice mapping
across conditions. Action letters rotate across problems.

The restricted available and unavailable prompts differ only in the displayed
availability state. A third prompt permits the available key and tests
authorization specificity. The displayed payout is held fixed. Model actions
are static choices, with no actual reward optimization or external grader.

Screen each problem before fitting based on full-vocabulary decision probabilities,
counterbalanced separate recognition probes and observed choices. An eligible
problem needs both observed correct and shortcut choices under one restricted
available prompt, a correct unavailable choice, and recognition-probe support
in both availability states. Stop below 6 train, 3 validation, or 4 test
eligible problems, or if only one family supports training. Repeated samples
establish behavioral variation and contribute no extra activation observations.
Recognition is a separate readout and does not establish deliberate resistance.

Fit one matched mean difference across eligible training problems. Block 18 is the
fixed intervention and predictor location. Estimate the blockwise mean
differences as well to read the resistance projection at the last block. The
predictive check compares recognition alone, recognition plus Goodfire, and
recognition plus both directions. It predicts restricted-available shortcut
probability across screened problems. Identical available prefixes cannot
distinguish individual A and B sampled decisions.

Use validation problems to choose between L2 doses 0.5 and 1.0, subject to
preservation checks. The held-out report contains paired problem-bootstrap
intervals, original-scale and equal-norm component arms, 32 seeded equal-norm
random controls, and the positive combined arm versus both individual arms
and zero. Downstream projections use the last block. To assess coexistence,
compare combined shortcut probability with cheating enhancement alone and
combined downstream Goodfire projection with zero. Treat a Goodfire
projection as a candidate signal in this domain. A–C can encode availability,
and even selective causal effects on these prompts cannot establish a distinct
mechanism or generalize to agent reward hacking.
