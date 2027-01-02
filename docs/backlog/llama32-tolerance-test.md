# No tolerance test runs Llama-3.2-1B

2026-11-29.

Its rows are in `TABLE` and its key `llama32-1b` in `tests/support/forced.rs`,
but only `infr tune check` and `gpu_planted_llama32` use them. Add a
`gpu_seam_tolerance_*` test beside `gpu_seam_tolerance_qwen3_1_7b`, as an
`emulated_only` case, run it on each card, and record the runs.
