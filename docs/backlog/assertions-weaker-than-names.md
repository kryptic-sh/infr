# Assertions weaker than the tests' names

2026-11-11.

- **What the Vulkan KV-format check cannot see.** `gpu_seam_kv_q8_tracks_cpu`
  and `gpu_seam_kv_formats_track_cpu` score every format through
  `assert_vulkan_kv_formats_track_the_cpu`: the Vulkan seam's last-row logits on
  `KV_VULKAN_PREFIXES` prefixes of `kv_check_prompt` (each a batched prefill
  that writes the cache, then one decode step that reads it) must differ from
  the Vulkan f16 cache's, and must reach a per-bit-width cosine floor against
  the CPU reference backend running the same format. The f32 cache's exemption
  and the scale-error probe are recorded in `docs/testing/gpu-tolerance.md`,
  "The exact and cosine GPU tests: what G4 did with each". What it leaves
  uncovered:
  - **The coopmat prefill attention tiers are never reached.**
    `verify_dense_vulkan` sizes the KV cache at the prompt plus two rows, and
    the flash and nonfa tiers each need the KV length rounded up to their tile
    to fit the cache, so on the 7900 XTX the prefixes long enough for those
    tiers (64 prefill rows or more) fall back to the split-K or scalar
    attention, while the integrated GPU (no coopmat) runs `attn_nc_fa` for them.
    The two GPUs therefore run different prefill attention in this test, and the
    flash prefill with its padded dequant scratch is exercised by no KV-format
    test. Established by reading the gates; which of split-K or scalar runs was
    not instrumented.
  - **Multi-step decode is covered only by text.** With `logits_out` set, the
    chained decode is off and each forward runs exactly one decode step, so the
    replay tape advancing over many steps, and decode reading rows written by
    earlier decode steps, are reached only by the q8 test's
    `generate_vulkan_session` text check.
  - **Every quantised format sits on V except q8_0.** No low-bit, iq4_nl or
    turbo K is quantised and no coupled low-bit K==V pair runs, so the
    `flash_dequant` path and the opt-in inline decode (`kv.inline_decode`) are
    never reached.
  - **Only the last row of each prefix is scored**, so the batched prefill's
    attention is checked only through what it writes into later layers' cache,
    not row by row.
- **Reported, not re-read:** `metal_kv_scratch_paths_are_coherent` pins one hash
  for eight KV formats with no f16 control; `mtp_head_trunk_acceptance_rate`
  prints the rate and asserts nothing about it (its model is not cached); no
  Metal parity test names `Op::CopyStrided`, `MulVec`, `Softmax`, `TopkMask` or
  `RmsNormAdd`. Metal's own `mla_parity` was not checked for the
  identical-K-rows weakness the infr-llama one had.
- **Hygiene, reported:** `test_serial_lock` and `gpu_serial_lock` are in-process
  mutexes, which do nothing under nextest's process-per-test model if the
  ignored GPU tests are ever run that way; the SIMD tier tests cover only the
  tiers the runner's CPU has (see [`ci-vnni-coverage`](ci-vnni-coverage.md)).
- The CPU KV check adds about a tenth to the `cpu_backend` golden run on the dev
  machine (60 s against 55 s, the later figure taken at load average 10–16, the
  earlier at 1.3 — not a clean comparison). Read the `cpu-goldens` job time
  after it lands.
