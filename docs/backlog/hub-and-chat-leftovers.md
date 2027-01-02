# Model copies, crash leftovers and weak tests in the CLI, hub and platform crates

2026-11-12.

Left by a full read of `infr-cli`, `infr-hub`, `infr-chat` and `infr-plat`:

- **A copy is recognised as a blob only by size.** On a filesystem with neither
  symlinks nor hard links the snapshot holds copies, which doubles disk use per
  model (logged once) and means an up-to-date pull whose HEAD cannot be answered
  fails rather than keeping the file.
- Temp files left by OTHER processes that crashed between link and rename are
  not swept; with the copy fallback one is model-sized.

- **Not run on Windows:** a real power loss during a commit, or a filesystem
  that refuses a directory sync.
- **The CPU `decode_parity` sweeps use the decoder the kernels share**, so they
  prove the GEMV path and cannot see a decode bug. `infr-gguf` has known-answer
  tests from `ggml-quants.c` for Q8_0, Q3_K, Q4_K, Q5_K and Q6_K only.
- **Metal tests that prove little:** several attention parity tests use a
  tolerance about as wide as one key's contribution, so they cannot catch an
  off-by-one mask; `pcache.rs`'s round-trip test returns before any assertion on
  a device without binary archives; the `*_probe` and `*_wall` tests assert
  nothing and run in CI under `--include-ignored`.
