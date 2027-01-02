# The shader-core count exists on every vendor; of the occupancy constants, only the prefill GEMM split-K uses it

2026-11-17.

**Tag:** vulkan · nvidia · intel · **Blocked on:** NVIDIA/Intel hardware to
validate; a RADV re-measure of the GEMM split-K window; per-site measurements
for the attention split-K constants

`caps::shader_core_count` sources the count the way llama.cpp does —
`VK_NV_shader_sm_builtins`' `shaderSMCount` on NVIDIA,
`VK_AMD_shader_core_properties2`' `activeComputeUnitCount` on AMD, and a PCI
device-id table on Intel transcribed verbatim from
`ggml_vk_intel_shader_core_count` — with the old `VK_AMD_shader_core_properties`
(v1) product kept as a fourth fallback so an AMD driver advertising only v1 does
not regress to 0. It lands in `Capabilities::compute_units` (0 = unknown) and in
the tuning table's device facts (`cu=` in `infr tune show`'s match key).

Verified on this box: both AMD devices report the same number through v2 as they
did through the v1 product (RX 7900 XTX 96, Raphael iGPU 2), so preferring v2 is
a no-op here. **The NVIDIA and Intel branches have never executed** — no such
part exists on this machine.

**Consequence nobody has watched run:** besides the split-K window (below), the
consumer is `infr_core::integrated_ubatch_rows` via
`infr_llama::seam::default_ubatch_rows`, which scales the integrated prefill
chunk from the count. An Intel iGPU in the table (0xB080, Panther Lake Xe3
LPG, 12) previously got 0 → the 128-row floor and would now get 768 rows. That
is what the scaling function means, but it is a 6x larger per-submit chunk on a
watchdog-sensitive part, unvalidated. If an Intel iGPU ever hangs in prefill,
this is the first thing to look at; `INFR_UBATCH` overrides it.

**The split-K window scales with the count on ONE driver.** The coopmat prefill
GEMM splits K when its plain tile grid is under
`max(split_k.fixed_grid, split_k.fill_per_cu · CUs)` (128, and 4 per CU) with
`split_k.scale_by_cu` on, else under the fixed 128 alone. The generic default is
off; the built-in table's `amd-proprietary-split-k` row (vendor `amd`, driver
`AMD_PROPRIETARY`) turns it on, because that is the one driver it was measured
on: an RX 7900 XTX (96 CUs) under the AMD Windows driver, where the 128-wg pp512
projections the fixed window left unsplit got faster (Qwen3-30B-A3B
`attn_output` 458 → 302 us, SmolLM3-3B `ffn_down` 1392 → 962 us). Below 32 CUs
the floor is the larger term, so the integrated GPU behaves as before.

**Unmeasured, so still on the fixed window:** RADV (the platform the README /
`docs/perf/results.md` benchmarks ran on, and where the fixed window was tuned),
AMDVLK, NVIDIA and Intel. To extend it to one of them: run
`infr bench -p 512 -n 0` on a dense model (SmolLM3-3B) and an MoE one
(Qwen3-30B-A3B) with `INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1`, once as is and
once with `INFR_TUNE=split_k.scale_by_cu=true`, interleaved, and compare the
`native_gemm_warp_*` rows at 128-384 workgroups; where they win, time pp512,
tg128 and the 16k and 32k cells, run the tolerance gate, and add a row for that
driver to `table.toml` with the numbers as its `source`.

The other occupancy constants are tuning parameters now but still constants, not
derived from the count:

- the flash and PV split-K policies (`attn_flash.*`, `attn_pv.*`: no split at
  1024+ workgroups, a target of 2048, at most 8). Their implied
  workgroups-per-core ratio (2048/96 ≈ 21 for attention) is a different
  per-kernel occupancy factor from the GEMM's, so each needs its own
  measurement, not the GEMM's constant; a row or `INFR_TUNE` can now try one
  without a rebuild.
- `gemm_i8cm_kq.l_fill_per_cu` (2) does scale with the count, on the one driver
  where that GEMM runs.
- the wide-tile grid floor `gemm_warp.wide_min_grid` (a fixed 128, not derived
  from the count).
- The decode attention chunk policy (`attn_split.*`, reported `fixed`) is
  **duplicated in GLSL** (`attn_live.comp` recomputes it on the GPU), so a
  device-derived target there needs a new push constant first
  ([tunable-kernels](../plan/tunable-kernels.md) S11).
