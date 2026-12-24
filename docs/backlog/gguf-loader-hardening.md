# What a read of `infr-gguf` left open

2026-12-21.

**Tag:** loader · hardening · **Blocked on:** nothing

A review of `crates/infr-gguf` (2026-12-21, read only, nothing run) found no
real bug; the parser bounds counts, offsets, alignment, layout and block sizes,
and its block table matches ggml and the Prism fork. Left open:

- **Diagnostics:** a big-endian GGUF fails the version check in `read_header` as
  "GGUF version 50331648"; gguf.cpp checks `(version & 0xFFFF) == 0` and names
  the endianness mismatch.
- **Nits:** `tensor_byte_count_overflow_errors` does not assert which check
  fired; `real_model_if_path_set` skips silently when `INFR_TEST_GGUF` is unset.
- **Not reviewed:** the middle of `dequant/affine.rs` (`factor_q2_k` to
  `factor_q6_k`), `hf/config.rs` beyond `gguf_shape`, `hf/tokenizer.rs` beyond
  `vocab`, and the `exl3/exl3_tests.rs`, `hf/hf_tests.rs` and `hf/exl3_tests.rs`
  modules.

## GGUF tensor lookup is O(n) per call (CR-N2, perf half)

Re-read 2026-11-12 and declined as it stands: each lookup scans the tensor
names, so a load costs about n² name comparisons — around 10⁶ at n ≈ 10³,
milliseconds against seconds of load. Four more `tensors().iter().find` scans in
infr-llama mean indexing `resolve` alone would not remove the cost. Worth doing
only after measuring total name-lookup time on a model with about 2000 tensors.
