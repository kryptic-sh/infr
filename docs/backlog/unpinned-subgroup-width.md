# Kernels that add across lanes at a width the driver picks

2026-12-24.

**Tag:** vulkan · accuracy

A pipeline built with `be.kernel` names no subgroup width. A driver may then
compile two builds of one shader at different widths, as ANV does in
[`xe1-verify-subgroup-width`](xe1-verify-subgroup-width.md), and a
floating-point `subgroupAdd` rounds differently. Read from every `be.kernel`
call in `recorder/` and the shaders' subgroup built-ins; nothing was run.

- **Matters, two builds must agree bit for bit:** `native_mmv_mrow.comp`, called
  from `linear_mmv_mrow_rows_at` and `linear_mmv_mrow_fuseq_at`. Its header
  promises the "same subgroupAdd width", and `mmv_row1_bit_identical` and
  `mmv_q4k_meta` test the bits. The first compares 1 row with 3, so it never
  reaches the 8-row builds.
- **Last bits can move between drivers, no promise found between builds:**
  `native_gemv_mrow.comp` (`linear_native_mrow_at`; one build per format, and
  decode uses another kernel), `native_gemv_id.comp` and
  `native_gemv_id_multi.comp` (`linear_native_id_at`,
  `linear_native_id_multi_at` and their `_paged` twins, which are separate
  builds), `native_gemv_rm_v2.comp` (`linear_native_rm_v2_at` and
  `linear_add_native_at`, opt-in), `native_gemv_bf16.comp` and
  `native_gemv_bf16_anyk.comp` (`linear_native_at`, `linear_bf16_at`).
- **Cannot matter:** `moe_topk.comp` takes only a minimum and a maximum. The
  scalar `mla` builds and every other unpinned kernel use no subgroup
  arithmetic.

**To do:** pin the first group (above); compare all its row counts and formats
in `mmv_row1_bit_identical`; decide whether a paged expert build must match its
resident one bit for bit; and add a host test that fails when a shader with a
floating-point `subgroupAdd` is built without a width and is not on a list with
its reason.
