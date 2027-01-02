# Move the `reg` GEMV's fixed-limit accuracy tests to computed limits

2027-01-02.

A slice moves the older fixed-limit accuracy tests of its kernels to computed
limits (owner). The one-subgroup layout of `native_q4k_rm2_reg{,_res}`
(`gemv.reg_single_max_in_f`) has not done that. These hold the kernel to a limit
set by hand:

- `gemv_variant_tests.rs`, `gemv_variants_match_tree`: plain and residual builds
  against the tree kernel, within `TOL` of the largest output.
- `gemv_variant_tests.rs`, `one_subgroup_matches_a_host_reference_at_any_width`:
  against an f64 host reference, within `TOL`. It came with the parameter.
- `decode_gemv_sg_tests.rs`,
  `all_converted_decode_gemvs_pass_at_default_32_and_native_64`: the `reg` leg,
  64 lanes against 32.
- `tests/decode_gemv_bw.rs`, `decode_gemv_bw`: the `reg` column against the tree
  kernel, within `F32_REORDER_TOL`.

## What the emulation needs

- A per-kernel case in `kernel_precision` with `gemv.variant` pinned to `reg`,
  named by the builds' `precision_table` row in place of "no per-kernel case
  yet".
- The order. Each of the `T` invocations takes the 32-weight sub-blocks `l`,
  `l + T`, and so on, adds a block's products in element order, then the block
  sums in turn, and a subgroup add joins the lanes. With one subgroup that is
  the shape of `Order::LaneBlocks`. A wider row runs 64 invocations, whose
  subgroup sums are then added in turn, which no `Order` models.
- `Q4_K` operands as the shader's `dqblk` computes them, starting from what the
  `native_gemv_kq_fma` cases decode.
- The shader's sums are not `precise`, so a compiler may contract or regroup
  them: `measure_reduction_orders` has to say what each device runs.
- The residual add of the `_res` build.

See also [per-kernel GEMV and GEMM cases left](per-kernel-gemv-gemm-cases.md).
