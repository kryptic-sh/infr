# Chunked MoE verify: an MTP prime past the small-m expert row cap

2027-01-01.

**Tag:** vulkan · mtp · performance

The verify forward now takes MoE layers for a `qwen35moe` trunk
(`docs/models/mtp.md`; every other MoE arch is still refused), and refuses a
batch taller than the placement scope's small-m expert row cap
(`seam::moe_chunk_cap`, `infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS`) instead
of scheduling one `Op::MoeFfn` at that height — the height past which the
small-m path hangs the GPU (`infr-vulkan`'s `moe_small_m_threshold` table). What
that leaves open:

- **A prompt longer than cap + 1 tokens refuses MTP on such a model.** The MTP
  prime feeds the whole un-cached prompt as one verify batch (`mtp/spec.rs`), so
  on Vulkan a MoE model whose experts take the small-m path (widths failing
  `moe_expert_gemm_widths_ok`, or no batched expert GEMM covering them: the
  packed int8 arm off or unavailable and the batched fp32 K-quant arm not
  serving their banks) gets the refusal and no self-speculative run past that
  length. Test:
  `a_moe_verify_past_the_small_m_cap_is_refused_where_the_scope_pins_it`
  (`crates/infr-llama/src/mtp/moe_tests.rs`).
- **What chunking would take:** run the verify suffix in prefill-sized chunks
  the way `seam/runner/prefill.rs` does (`work_list`/`PfChunk`/`dispatch`), and
  stitch the per-chunk `h_out`, `verify_ids` and logits rows into the `[m, …]`
  outputs `verify_forward` returns, keeping `mtp_verify`'s attention-tier guard
  per chunk. The prefill loop's own MTP comment names the h-tap gap a chunked
  prime has to answer.
- **A tall verify on the batched arm is unbounded too, and separately
  unmeasured:** with no cap pinned, a verify batch is one `Op::MoeFfn` at `m`
  rows while every prefill chunk is held to `ubatch_rows` and the session's
  activation reserve is priced at that height. No test runs a dense or MoE MTP
  prime past a default chunk height.
- **The guard keys on the pinned cap, not the `MOE_MMQ_DTYPES` dtype scan.**
  Banks outside `MOE_MMQ_DTYPES` with 64-multiple widths, on an `i8_dot` device
  with `moe.int8_experts` on, pin no cap, so a verify batch past `moe.small_m`
  reaches the adapter's batched arm and fails there loudly ("vulkan adapter:
  batched MoeFfn needs a dtype in `infr_core::tensor::MOE_MMQ_DTYPES`"), not as
  a hang. Left out of the guard: the seam's scan (`moe_batched_ok`,
  `seam/runner/session_init.rs`) reads the trunk's MoE layers and not the head
  layer at `blk.{n_layer}` either, and no audited MoE GGUF has such banks.
