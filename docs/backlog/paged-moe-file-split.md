# Split the paged MoE lowering file

2027-01-02.

`crates/infr-vulkan/src/adapter/paged_moe.rs` is 2269 lines
(`wc -l crates/infr-vulkan/src/adapter/paged_moe.rs`), past the organisation's
split threshold, and every paged-MoE change adds to it in place.

**What is open:** the file holds three responsibilities on one `Op::MoeFfn`
lowering path:

- the entry point and expert staging — `execute_paged_moe`,
  `stage_paged_experts`, `ExpertPlacement`, `ExpertWindows` and the small
  `pooled_usage` helper;
- the batched arm — `paged_batched_arm`, `PagedFfn`, `paged_batched_ffn` (the
  bucket route, the int8 / fp32 expert GEMMs, the fused activation and the
  scatter reduce), with the fp32 gate/up already split out into `kq_fma.rs`;
- the small-m arm — `paged_small_m_ffn` and its id-GEMV helpers
  `mmv_idm_multi_paged` / `idm_multi_paged`.

**Suggested seam:** split by arm, as `kq_fma.rs` already does for one piece:
`paged_moe/batched.rs` (`paged_batched_arm`, `PagedFfn`, `paged_batched_ffn`)
and `paged_moe/small_m.rs` (`paged_small_m_ffn` and the id-GEMV helpers), with
`paged_moe.rs` keeping `execute_paged_moe`, the staging and the placement types.
The batched and small-m arms share the router prologue and the `PagedFfn` shape
through the parent module, so the split cuts cleanly at the arm functions.

**What it would take:** a move-only change per the organisation rules (one
commit, `git mv` or a line-range script, the same test names before and after,
`cargo fmt --all`/clippy with `--target` where applicable, and the paged MoE GPU
tests — `paged_batched_ffn_*`, `moe_paged_ep`, `moe_paged_ab`,
`moe_paged_handoff` — green on the moved tree). Widening visibility only to
`pub(super)`/`pub(crate)` as the move needs.
