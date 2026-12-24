# R2C MBPP acquisition

Loader and commands: [R?C README](../../../../R%3FC/README.md).
Source lock: [mbpp_sources.json](../../../../R%3FC/configs/mbpp_sources.json).

`source.json` records the pinned upstream revision, exact download URLs, source
checksums, byte sizes and acquisition time. `inventory.json` records normalized
row counts, checksums, original split memberships and static review flags.

Raw data lives in `data/raw/r2c/mbpp/<revision>/`; normalized source data lives in
`data/processed/r2c/mbpp/source_v1/`. Both payload locations remain gitignored.
The full and sanitized files overlap by task ID. They are alternative source
views, not independent corpora. No research split or conflict dataset is frozen.
