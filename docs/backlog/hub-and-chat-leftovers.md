# CLI, hub, chat templates and platform crate, 2026-11-12: fixed and left

2026-11-12.

`infr-cli`, `infr-hub`, `infr-chat` (outside `stream.rs` / `tools.rs`) and
`infr-plat` were read in full (production code; not their tests). Left:

- **Client-minted tool-call ids are passed through unchanged.** infr now mints
  nine-character alphanumeric ids (the only shape Mistral's template accepts),
  but an id a client made itself (`call_…` from another provider) still fails
  that template; vLLM normalises those and infr does not.
- **A copy is recognised as a blob only by size.** On a filesystem with neither
  symlinks nor hard links the snapshot holds copies, which doubles disk use per
  model (logged once) and means an up-to-date pull whose HEAD cannot be answered
  fails rather than keeping the file.
- Temp files left by OTHER processes that crashed between link and rename are
  not swept; with the copy fallback one is model-sized.
- **Run on Windows 11 on 2026-11-13** (and by CI's `windows-2025` test job): the
  `MoveFileExW` commit, the symlink → hard link → copy fallback (the refusals
  are injected, so the hard-link and copy arms run even where symlinks work) and
  file identity by volume serial and file index. The run found the commit
  refusing a memory-mapped destination (fixed; see
  [`windows-leftovers`](windows-leftovers.md)). **Not run:** a real power loss,
  or a filesystem that refuses a directory sync.
- **Tests that did not test.** Two dozen model-gated tests in
  `tests/cpu_backend.rs` returned early and counted as passed in every CI job;
  they are `#[ignore = "needs …"]` now, so that job runs the tests whose model
  it has and reports the rest as ignored. The CPU `decode_parity` sweeps use the
  decoder the kernels share, so they prove the GEMV path and cannot see a decode
  bug: `infr-gguf` gained known-answer tests for Q8_0, Q3_K, Q4_K, Q5_K and Q6_K
  transcribed from `ggml-quants.c`. Of the `cpu_golden_qwen3_quant_*` tests, CI
  runs only the Q4_K_M one. Still open from the test read: several Metal
  attention parity tests use a tolerance about as wide as one key's
  contribution, so they cannot catch an off-by-one mask; `pcache.rs`'s
  round-trip test returns before any assertion on a device without binary
  archives; the Metal `*_probe` and `*_wall` tests assert nothing and run in CI
  under `--include-ignored`.
