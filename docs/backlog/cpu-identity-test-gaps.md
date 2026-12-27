# CPU bit-identity: what no test would catch

2026-11-17.

- **`CpuBackend::execute` could always take the uncapped copy:** outside the F16
  and BF16 dots from AVX-512 up, every tier gives the same bits, so an
  output-based test of anything else would not show it. Test: run it under
  `with_tier` on a one-thread pool and assert the recorded tier.
- **The uncapped copy could fall to scalar unseen:** `tier_tests` records no
  tier for it.
- **`op_hashes.rs`, lightning indexer:** splits into the same tasks at every
  thread count.
- **`deltanet_scan_bit_identical_to_serial`:** every shape has `kd == vd`, so a
  transposed index would pass.
- **`mul_add_exact`:** double rounding is tested only by the constructed cases;
  infinity and NaN inputs not at all.
- **`powf` is not proven correctly rounded** (math.md, "What it guarantees");
  needs a worst-case search over RoPE's pairs.
- **Never run through a model on the new math:** the final-logit softcap, MTP's
  `ArgmaxProb`, `MoeSharedExpertAdd`, diffusion with self-conditioning. The ops
  themselves are in `op_hashes.rs`.
- **MoE chunk-height identity on Linux:**
  `cpu_rows_give_the_same_bits_in_any_chunks` passed on Windows; no Linux run is
  recorded. It is ignored and loads ERNIE-4.5-21B-A3B, then Qwen3-30B-A3B.

Not reviewed: `Op::MoeFfn` at several rows against one, beyond the V4 fixtures
and `expert_gemm_range_matches_the_single_token_kernels_bitwise`; and
`Op::Linear` on paged weights.
