# Kernels that add across lanes at a width the driver picks

2026-12-24 (updated 2026-12-25).

**Tag:** vulkan · accuracy

A pipeline built with `be.kernel` names no subgroup width. A driver may then
compile two builds of one shader at different widths, as ANV does in
[`xe1-verify-subgroup-width`](xe1-verify-subgroup-width.md), and a
floating-point `subgroupAdd` rounds differently.

- **Landed (`30fb72b0`):** `native_mmv_mrow.comp` builds are pinned to their
  subgroup width; the host SPIR-V guard
  `unpinned_fp_subgroup_add_kernels_are_explicitly_listed` enforces an explicit
  allowlist for unpinned floating-point `subgroupAdd` shaders; and
  `mmv_row1_bit_identical` was extended across row counts and formats and passed
  on RX 7900 XTX (`Vulkan0`) and Raphael (`Vulkan1`).
- **Still open (explicitly allowlisted, no bit-identity promise today):**
  - Decide whether paged expert builds (`native_gemv_id` and
    `native_gemv_id_multi` `_paged` twins) must match their resident builds bit
    for bit, and pin them if so.
  - Review the remaining unpinned allowlist entries (`native_gemv_mrow`,
    `native_gemv_rm_v2`, `native_gemv_bf16`, `native_gemv_bf16_anyk`) if any
    gain cross-build bit-identity guarantees.
