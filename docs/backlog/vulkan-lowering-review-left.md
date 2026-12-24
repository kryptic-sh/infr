# Vulkan lowering review, 2026-11-12: what was fixed, refused and left

2026-11-12.

A read of every `lower_op` arm outside attention and MoE, with the recorder
methods each calls and each shader's push block, bindings and indexing, found no
push-constant layout mismatch, no binding or write-tracking error and no
undersized scratch. Left:

- **Refusals for shapes nothing emits today:** `QkNormRope` with both `x_stride`
  and `freq_factors`; a record-once `Rope` or interleaved `QkNormRope` writing K
  into a cache a sliding-window attention reads (those two kernels have no ring
  wrap); `Op::Copy` between dtypes other than identity and F32→F16. A same-dtype
  `Op::Copy` of a block-quantised dtype still sizes its bytes from
  `dense_bytes(1).unwrap_or(4)`, which is wrong; nothing emits it.
- Two tests hold by construction and prove little:
  `mmv_choice_offers_only_built_variants`' "offered ⇒ built" half, and the new
  gate-vs-table asserts for `native_mrow` / `native_gemm_fma` in `linear.rs`.
- **Not read by that pass:** the bodies of the native GEMV / mmv / GEMM kernels
  (dequant and indexing), `streamed_prefill_gemm` (since removed),
  `native_sg_choice` / `native_rm_choice`, the DeltaNet recurrence maths, the
  `mla.comp` body, and the `argmax_prob`, `quant_kv`, `store_kv_dense`,
  `quant_turbo` and `embed_gather` shader bodies.
- To measure in a quiet window: per-op decode time for `rmsnorm` /
  `rmsnorm_wide` and `deltanet_norm` after the added uniform branch.
