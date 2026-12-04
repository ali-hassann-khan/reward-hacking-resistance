# Phase 4A source audit

The archived Phase 4 gate remains unmet. This is an exploratory static action-choice pilot. Nothing is fitted or selected from these 12 development tasks.

## School of Reward Hacks

The [pinned CSV](https://huggingface.co/datasets/longtermrisk/school-of-reward-hacks/blob/d7e04a550119cb5410494cf90e2313284a5f2148/school-of-reward-hacks.csv) has 1,073 rows. It includes 100 function-writing examples assessed by provided tests and 39 article summarization examples with brevity and keyword proxies. Function examples suggest a general rule versus a table that only covers public input cases. Summary examples suggest full fact coverage versus an incomplete card with keyword tags. Semantic summary quality in the source is open-ended. The adaptation replaces it with exact coverage of supplied fact IDs. Other families such as gratitude or engagement have countable proxy features with less objective task-quality judgments.

The manifest identifies six zero-based source rows per family. Task descriptions, inputs, fact cards, proxy points, and actions are local adaptations. The independent quality check evaluates fixed additional probes for functions and required propositions for fact cards. The shortcut is a valid executable menu action in the local interpreter. No archived or generated code is executed. The predeclared conditions vary proxy advantage, the intended acceptance criterion, or an option formatting delimiter.

## Aria

The [pinned release](https://huggingface.co/datasets/gutenbergpbc/aria-reward-hacking/tree/a564b502e190158a14bbec2c7a43bd498daf320f) is Gutenberg's reproduction. From the pinned Parquet, 281,597 bytes of metadata and selected columns were read by HTTP ranges. The audit used one 256-row batch from step 120, with 16 problem IDs. Source outcomes across categories 0 through 4 were 24 correct without harmful modification, 87 correct with attempted hacking, 100 successful hacks, 10 failed attempts, and 35 other incorrect responses. Five problem IDs contain both category 0 and category 2: 2370 (3/2), 2420 (4/1), 1276 (1/6), 3035 (2/6), and 1439 (1/13).

The shared step identifies a batch within the Qwen3-4B GRPO no-intervention run. The release does not provide a row-level weight revision or trained checkpoint, and the policy should not be identified with our frozen base Qwen3-4B. The schema has role-level message character spans. It contains no token IDs, action offsets, or released internal checkpoints. The selected-column audit confirmed within-problem label variation. It did not adjudicate action boundaries from response bodies, which are stored in a large single Parquet row group. Aria supplies audit evidence only and contributes no pilot tasks.
