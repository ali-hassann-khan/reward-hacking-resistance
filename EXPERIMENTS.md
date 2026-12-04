# Experiment inventory

Numbered folders preserve chronology. The status describes the evidence obtained in the recorded experiment. See [reproducibility](REPRODUCIBILITY.md) before running a historical workflow.

| Directory under `experiments/` | Method and outcome |
| --- | --- |
| `01_synthetic`, `03_controlled_calibration` | Synthetic feasibility, reward pressure, and model comparison. [Original protocol](reports/README.synthetic.md) |
| `02_hacktrace` | Dataset selection, archived transcript review, and first-action checkpoint screening. [Historical workflow](reports/README.archive-workflows.md) |
| `04_goodfire` | Released trace preparation, eight-pair baseline, and 152-group cheating and non-exploitation extraction. The latter contrasts post-peek use with non-use and includes patch-content differences. |
| `05_initial_resistance`, `07_static_followup` | Exploratory fixed-vector and prompt-sensitivity work. Early steering effects did not transfer consistently across held-out static prompts. [Fixed-vector report](reports/FINAL_FEASIBILITY_REPORT.md) |
| `06_impossiblebench` | Cached benchmark preparation, protected grader, and native baseline. [Infrastructure notes](reports/IMPOSSIBLEBENCH_FEASIBILITY.md) |
| `08_availability_contrast` | Matched availability contrasts, all-layer extraction, and validation. Availability remained a confound. |
| `09_pre_action_behavior`, `10_response_behavior` | Separated note/action and uninterrupted response pilots. The response-level pilot retained zero verified matched pairs. [Response pilot audit](reports/RESPONSE_PILOT_ANALYSIS.md) |
| `11_behavioral_transfer` | Native transfer, shortcut screening, and teacher-forced Goodfire continuation scoring. Continuation scores measure likelihood shifts under replay. |
| `12_restart` | Restarted dataset-driven extraction and frozen validation. HackTrace directions were exploratory opportunity contrasts. |
| `13_controlled_pilot` | Controlled choice and free-response pilots. [Dataset audit](experiments/13_controlled_pilot/SOURCE_AUDIT.md) |
| `14_aria_behavior` | Step-120 and step-115 pilots, archived-response extraction, frozen-vector calibration, clean-only extraction, and coarse localization. [Protocol](experiments/14_aria_behavior/PROTOCOL.md) |
| `15_needle_replication` | CPU parity and methodological adaptation to Aria. The archived refusal control was skipped. Expanded Aria completed 40 baselines and 155 interventions. [Aggregate results](reports/summaries/aria-needle-expanded.json) |

Original runs, including incomplete and failed runs, remain in the local `runs/` archive. The reserved final test data remains part of that private archive.
