# The wave64 path is untested on GCN hardware here

2026-11-16.

**Tag:** vulkan · amd · **Blocked on:** a GCN card (Polaris, Vega, Renoir),
issue #94; the reporter of issue #207 has a Renoir and runs tests on it

Wave64-only devices run the wave32 kernels through `shaders/wave64.glsl` (ported
from the KessokuNet fork, commit `b108ff42f` by korewaChino, then reworked
here): every pipeline runs at subgroup 64 and sets the `W64` specialization
constant. A workgroup of at most 32 invocations runs as one subgroup (id 0, lane
= `gl_LocalInvocationIndex`, plain subgroup operations over exactly its own
lanes); every larger one is 64-aligned in x, asks for full subgroups, and runs
each 64-lane subgroup as two 32-lane halves with cluster-32 operations.
Cooperative matrix is off on that path (`caps::subgroup_mode`, the `!wave64`
filter on `coopmat_f16`).

- **Unpinned on RADV before GFX10 (issue #207, reported on a Renoir):** the
  driver reports a range of [64, 64] (Mesa's `radv_physical_device.c`:
  `minSubgroupSize` 32 from GFX10 on and 64 before, `maxSubgroupSize` 64),
  `subgroupSizeControl` and `computeFullSubgroups`, and no stage in
  `requiredSubgroupSizeStages` before GFX10. From v0.10.0 the backend refused
  such a device. It is now accepted (`caps::subgroup_mode`) and no required size
  is chained (`SubgroupPin::for_stage`); full subgroups are asked for as before.
  RDNA cannot reproduce that unpinned path: `force_wave64` there still requires
  the size.
- **Run on a Renoir by the reporter of #207** (2026-12-28, Ryzen 5 5600G, Vega
  7, RADV, Mesa 25.0.7, the fix as it landed): accepted, `subgroup:64-64`, no
  packed int8 dot; gemma-3-1b `Q4_K_M` and gemma-4-26B-A4B UD-Q4_K_XL read
  right. `infr bench`, t/s: gemma-4-E4B `Q4_K_M` pp512 9.8, tg128 12.9; the
  26B-A4B pp512 12.0, tg128 9.4 (experts paged, ubatch 64). No llama.cpp figure,
  and no accuracy test: the tolerance gate had not run on GCN then.
- **Telemetry on a Vega 7 Renoir by the reporter of #248** (2027-01-01, the same
  Ryzen 5 5600G, Mesa 26.2.4, `main` `8990958`, `subgroup:64-64`, no packed int8
  dot): every model tried loaded and ran on the wave64 path. Dense/hybrid
  `pp512`/`tg64`, t/s: Qwen3-1.7B-Q4_K_M 228.96 / 32.05, Qwen3.5-0.8B-Q4_K_M
  500.47 / 53.47, gemma-4-E2B-it-Q4_K_M 154.04 / 23.74, Ternary-Bonsai-2-2B-Q2_0
  31.68 / 21.43 (`pp512` 220.05 with the fp32 tile for `Q2_0`,
  [`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md#gemmkq_fma)). MoEs at
  `ubatch=64`: LFM2-8B-A1B 85.78 / ~29, gemma-4-26B-A4B 36.76 / 9.18,
  Qwen3-30B-A3B 40.01 / 12.52. With the MoE chunk cap fixed (`main` `1d02bff`),
  LFM2-8B-A1B `Q4_K_M` reads `pp512` 168.91 by default and 169.41 at
  `ubatch=512`.
- **One tolerance check has passed on GCN** (the same reporter, 2027-01-02,
  `main` `1d02bff`, Mesa 26.2.4): `infr tune check` on Qwen3.5-0.8B Q4_K_M, with
  decode mean KL 4.014e-8 against 2.5e-6, no top-1 miss in 88, and greedy decode
  0 misses in 96 (`gpu`) and 123 (`gpu-float`). Owed there: gemma-3-1b, a MoE
  model, and a `Q2_0` file, whose tile came after that commit.
- **Against llama.cpp there** (the same reporter, 2027-01-02, `main` `a80885a`,
  llama.cpp `96585a55b`, Vulkan; `pp512` and `tg64`, infr / llama.cpp, t/s, a
  video decode running beside both): Ternary-Bonsai-2-2B `Q2_0` 220.05 / 409.90
  and 20.96 / 41.32; gemma-4-E4B 83.44 / 265.35 and 7.75 / 11.53;
  gemma-4-26B-A4B 76.45 / 133.79 and 9.12 / 13.31; Qwen4-35B-A3B 60.74 / 108.42
  and 6.71 / 8.85 (the last three UD-`Q4_K_XL`, the gemmas QAT; infr's Bonsai
  run had `prof.ops` on, the others did not). Closing that gap is a campaign of
  its own, with issue #248 as its channel.
- **E4B's slow prefill there** has its cause and its fix in
  [`kq-fma-gemm-default`](kq-fma-gemm-default.md).
- **Verified here (2026-11-16/17):** the same path on RDNA, forced with
  `kernels.vulkan.force_wave64` (`INFR_FORCE_WAVE64=1`), under AMD's Windows
  driver on the RX 7900 XTX and the RDNA2 iGPU: the GPU gate (op parity, the
  `infr-vulkan` lib, the whole-model GPU-vs-CPU and golden tests) and
  `mmv_mw_parity`; results are in the PR that landed it. Both drivers report a
  subgroup range of [32, 64].
  `subgroup::tests::subgroup_kernels_are_wave64_safe` checks every built module
  statically.
- **Not verified by us:** GCN itself. The fork author reports two GPU-vs-CPU
  model tests passing on an RX 580 (RADV, Mesa 26.2.5) with the fork's ORIGINAL
  commit, before our changes (include placement, the one-subgroup mode for small
  workgroups, the scan rewrite, full subgroups, coopmat off). GCN under AMD's
  Windows driver has not been run by anyone we know of.
- **Still assumed, and checked at startup:** a workgroup of at most 32
  invocations on a pipeline run at 64 is ONE subgroup (wherever its lanes sit in
  the wave), and its inclusive scan runs in `gl_LocalInvocationIndex` order —
  the second only `deltanet_gates.comp` needs. `wave64_probe.comp` measures both
  on every device that takes the wave64 path (`caps::check_wave64_layout`), and
  a driver that breaks either is refused. The probe is one 32-wide workgroup; a
  driver that treated some other pipeline differently would not be caught.
- **No ordering assumption otherwise:** the 64-aligned workgroups use virtual
  subgroup ids and lanes only relative to each other, and full subgroups make
  the halves dense. The earlier note that the wave32 kernels all rely on
  in-order lane packing was wrong; only `deltanet_gates` mixes the subgroup lane
  with the invocation index.
- **Unreachable builds:** the `_sg16` decode builds include `wave64.glsl` but
  are never dispatched on the wave64 path: `sg_pref` stays 32 there, since 16 is
  outside the [64, 64] range the path reports.
- **The Qwen3-30B-A3B "KV capacity 0" failures were not this path (settled
  2026-11-17):** on a quiet box, `gpu_seam_paged_moe_matches_resident_and_cpu`
  passed 62 of 62 runs alternating `origin/main` and the branch (15+15 native,
  15+15 forced, 8+8 back to back after the test that precedes it in the gate),
  and the test's resident leg measured the same live room after its weights on
  `origin/main`, the branch and the branch forced, to the byte in the same round
  (3.19 GiB at its 1-row chunk). A capacity of 0 needs that room under the 0.30
  GiB a one-token context and the driver reserve take, so about 2.9 GiB more
  device memory held by another process between the expert-budget snapshot and
  the post-load measurement. The earlier failures all came within a few hours of
  each other, when other GPU work on the box is the likeliest cause; nothing
  recorded what held the memory then. Such a session now refuses at load with
  the measured numbers (`reclamp_ctx_to_live_room`), so the next one explains
  itself.
- **Integer inclusive scan:** `vw_half_inclusive_add` is float-only, so an
  integer `subgroupInclusiveAdd` under the header fails to compile (glslc: the
  macro's float arm cannot be assigned to a `uint`). No kernel has one; a kernel
  that needs one needs an integer twin added first.
- **Possible later optimization:** a 32-wide workgroup on this path leaves half
  of each wave idle. The dense subgroup GEMV (`native_gemv_sg`) runs 64 lanes
  natively there; the fork's other wave64-native kernels (`a1f58563b` and
  follow-ups) are [tunable-kernels](../plan/tunable-kernels.md)'s S6 onwards.
