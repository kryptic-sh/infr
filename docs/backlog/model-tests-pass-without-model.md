# Model tests can still pass without their model

2026-12-29.

A skipped test passes, and two ways are left. Read in the code, nothing run.

- **A valid but wrong repo id or file name**, a renamed file among them, reads
  as not downloaded. `infr_hub::test_support::cached_file` cannot tell the two
  apart. A table of the names tests may use would repeat the tables and literals
  they already spell them in, and a typo copied into it would pass. A run with
  `INFR_TEST_REQUIRE_MODELS=all` on a machine that has every model is what
  catches one today.
- **The llama.cpp dump comparisons** (`cpu_backend/llama_dump.rs`,
  `INFR_LLAMA_DUMP_MODEL`) and `int8_prefill_accuracy_against_the_cpu_reference`
  (`INFR_ACC_MODEL`) skip whatever `INFR_TEST_REQUIRE_MODELS` says. They are
  `#[ignore]`d and need dumps as well as a model, so whether `1` should fail
  them is a choice: a run of every ignored test would then need the dumps.

The related case of one test that skips on every runner is
[`sidecar-tokenizer-test`](sidecar-tokenizer-test.md).
