# Performance review — Vulkan backend, multi-vendor (Intel / NVIDIA / AMD)

What is still open from the 2026-07-31 review of per-vendor kernel routing in
`crates/infr-vulkan/` (condensed 2026-12-08). The review's main finding, replace
vendor detection with capability detection, was carried out: `vendor_intel` no
longer exists, `Capabilities` has no vendor field, and the decode tier takes the
same rows=1 kernel on every vendor. The other findings were either fixed or
judged negligible, and are gone from this page; `git log` for this file has
them. The open items below are tracked in
[`vulkan-vendor-routing-questions`](../backlog/vulkan-vendor-routing-questions.md).
Re-locate code by symbol, not by line.

The 2026-08-11 hardware-capability audit found one thing the review did not
consider: the capability-first design trusts what the device enumerates, and
llama.cpp documents drivers that misreport cooperative-matrix support. That is
`caps::coopmat_trust`, recorded in `docs/kernel-tuning/gemm.md` (`gemm.cm8`);
what stays unchecked on non-RADV hardware is in
[`coopmat-vendor-rules-unrun`](../backlog/coopmat-vendor-rules-unrun.md).

## Open: Intel Arc `gemm.cm8` has never been measured

Intel Arc (Mesa ANV, Alchemist) enumerates f16 cooperative matrix only at the
8x8x16 shape. `gemm.cm8` (default `false`, see `docs/kernel-tuning/gemm.md`) is
the switch for the `native_gemm_warp` `_cm8` prefill GEMM. Without it every
prefill GEMM goes through the non-coopmat tier (`nc_mmq` dp4a for quantized
weights, `nc_fma` for f16/bf16/f32). The reason for the default is llama.cpp's
documented regression for cooperative matrix on Intel pre-Xe2; the gap between
`nc_mmq` and the `_cm8` warp GEMM has never been measured in infr, and the
regression may be stale on current Mesa. The `_cm8` build only covers
`n%128 && k%64` shapes, so turning it on for a class is additive.

The measurement:
`INFR_TUNE=gemm.cm8=true infr bench model.gguf -p 512 -n 0 -r 3`, alternated
with the default, on an Alchemist card, plus the GPU-gated parity tests. If it
wins, a `table.toml` row for that class and driver turns it on. Needs an Arc
A770-class card; the Xe1 iGPU (`docs/perf/devices/xe1-anv.md`) is not it.

## Open: `attn_nc_fa` has no bm=64 build

`attn_nc_fa_spv` (`kernels/attn.rs`) builds bm=32 for hd<=256 and bm=16 for
hd<=512, with no bm=64 variant, while the coopmat flash-warp kernel has both.
The coopmat flash-warp kernel is only built at 16x16x16, so on an 8x8x16-only
Arc `gemm.cm8=true` reaches the `_cm8` GEMM and attention stays on `nc_fa`. If
`gemm.cm8` stays opt-in, a bm=64 `nc_fa` build gated on shared memory (as
`flash_bm` does for the coopmat kernel) is the lever for Arc prefill attention:
one shader variant, one `build/shaders/attn.rs` entry, one arm in
`attn_nc_fa_spv`. It needs a measurement on Intel hardware before it is worth
building.

## Open: NVIDIA flash attention tile size

NVIDIA exposes 48 KB of shared memory (RADV: 64 KB), so `flash_bm` picks bm=32
where the bm=64 tile needs about 61 KB, and `flash_reg_br` picks BR=64 where
BR=128 needs about 62 KB. That is twice the workgroups for the same rows, each
doing half the work. Whether it matters is unmeasured: profile pp512 with
`INFR_PROF_OPS=1` on an NVIDIA GPU. Under about 20% of prefill wall time in
attention, the tile is not the lever; over about 40%, a register-heavy redesign
that stages less in shared memory is worth scoping (class 6 in
`docs/perf/playbook.md`'s bottleneck taxonomy). `docs/perf/devices/mx550.md`
covers an NVIDIA part, but only the non-coopmat `nc_fa` path.

## Not traced

- MoE dispatch overhead (paged expert GEMMs, router and top-k readback). The
  batched-MoE dispatch-collapse win is in `docs/perf/playbook.md`, "Where the
  time went".
- Dense layer streaming (`quant_linear` / `float_linear` with a slot address),
  sized by `paging.cache` / `paging.dram`.
- The `AttnMask::Canvas` path (DiffusionGemma), which is benchmarked as dg-step
  rather than pp/tg.
- Metal parity: Linux builds compile the Metal sources blind, so changes to
  shared types (`Capabilities` fields, `Op` variants) are verified on macOS CI
  only.
