# Batched expert GEMMs take only whole 64-column tiles

2026-11-25.

**Kind:** what the fix for the synthetic deepseek2 Q8_0 NaN left, and what it
measured on the way. The fix is recorded in `docs/kernel-tuning.md`, after
`moe.int8_experts`.

Left:

- **Kernel tail support was not written.** The alternative to the width gate
  (`moe_expert_gemm_widths_ok`) is a column guard in every `native_gemm_mmq_*`
  shader: `tilesN` rounded up, the weight-column index clamped to `n - 1` in the
  staging loops (the last expert's overread would otherwise leave the bank), and
  the store skipped past `n`; the host grid would use `n.div_ceil(bn)`. Declined
  for now because it changes the SPIR-V of every shape that is already right (a
  `min` per staged column and a compare per store, unmeasured) to serve shapes
  no known shipped file has; the gate costs aligned shapes nothing (one
  host-side branch). With it, such a model would also get its full prefill chunk
  back.
- **The small-m recorders are not under the work-bounded submit splitter.**
  `linear_native_id_multi`, `linear_native_id_multi_at` and
  `linear_native_id_multi_paged` dispatch through `dispatch_wide` and never call
  `work_next`/`tag_gemm` (read in `recorder/work_cut.rs`, not run), so a small-m
  chunk's cost is bounded only by the chunk height, which is why a model held to
  the chunk cap (`MOE_SMALL_M_CHUNK_MAX_ROWS`) relies on the chunk cap rather
  than on the splitter.
- **The capped path was run at toy sizes only.** `moe_batched_ffn_widths.rs` and
  the synthetic deepseek2 tests (prompts to 198 tokens, three capped chunks and
  a partial one, and the paged arm) cover it; no real-sized model with such a
  width exists here to time or to check against the watchdog.
- **Vulkan's small-m arm is up to 9.5e-2 of the logit RMS from the CPU on the
  Q8_0-banked synthetic deepseek2 file** (`n_ff_exp` 32, prompts 1 to 66, both
  GPUs), against 7.2e-2 for the batched arm at `n_ff_exp` 64. The op-level test
  holds the small-m arm to `SMALL_M_MAX_REL` (1e-4 of the RMS) against an f64
  reference with f32 activations, and it measured about 1e-6 there, so the gap
  is presumably the CPU's int8 activation rounding compounding over two MoE
  layers; not checked against the CPU's `reference()` mode.
- **Validation layers do not see this class** (the pre-fix run is recorded in
  `docs/kernel-tuning.md`, after `moe.int8_experts`). GPU-assisted validation
  was not tried.
- **Routing near-ties look like kernel errors on unbiased synthetic files.** A
  sweep of the deepseek2 file with flat routing and no `exp_probs_b` showed
  isolated prompt lengths 1.1 to 2.4 RMS away from the CPU on Vulkan (both arms,
  Q8_0/Q5_0/Q4_K banks), with neighbours at 2e-2 to 7e-2; consistent with a
  routing flip, not verified. The tests use `FORCE_BIAS` or a routing margin.
