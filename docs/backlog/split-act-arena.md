# Split act_arena.rs into feature modules

2026-12-29.

**Tag:** tests

`crates/infr-vulkan/src/adapter/adapter_tests/act_arena.rs` is 3,033 lines: 0
production and 3,033 test lines (23 tests, 5 `#[ignore]`d for a GPU). The
organisation test-file limit is about 3,000 lines, so split it by feature area
into a directory of modules with the shared harness in its own module.

Proposed seams:

- `harness`: shared helpers (`patterned`, `upload_f32`/`upload_i32`,
  `download_f32`, `backend_with_arena`, `ResetArenaHooks`, `DummyBuf`,
  `cpu_q8_env`, and the Q4_K upload/download helpers).
- `parity`: `TransformerBlock` and the GPU parity and planted-overlap tests for
  `Internal` and `ExtraScratch` aliasing.
- `q8_memo`: Q8 producer/consumer scratch keys, memo reuse and mismatch, and
  wide-norm Q8 row-limit planning.
- `pool`: `maxStorageBufferRange` fallbacks, unplanned `ScratchPool`
  allocation/reuse, and padded-destination lifetime.
- `moe`: small-m Q4_K MoE scratch coverage and Q8 memo publish/reuse.
- `fusion_aliasing`: fused Linear+Add, Add+RmsNorm, indexer-mask folds,
  zero-fill due ordering, and scratch/lifetime overlap checks.

Verification: compare test inventories before and after
(`cargo nextest list --workspace --run-ignored all`) to keep the same tests and
ignore flags, confirm the split is a pure move, run the `infr-vulkan` light
gate, and run the ignored GPU tests on one device.
