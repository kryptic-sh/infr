# Audit existing capability usage and add next-gen NVIDIA/AMD probes & opt-in kernels

2026-12-05, updated 2027-01-02.

**Kind:** Vulkan capability detection + opt-in next-gen math kernels (off by
default behind tuning parameters where unmeasured, per `AGENTS.md`).

The capability probes and the opt-in kernels `gemv.bf16_dot`,
`gemv.subgroup_rotate`, `gemm_f8cm.coopmat2`, `attn_flash.coopmat2`,
`gemv.coopvec` and `moe.coopvec` are on `main`, default off, each described in
`docs/kernel-tuning.md`. What is owed is hardware validation.

**Working rule (owner, 2026-12-06):** one writer at a time on these opt-in
kernels. Build them all here, compile-checked and `spirv-val`-validated with
gating and parity tests, off by default, and test and tune them on the real
hardware later.

Owed:

- **RX 7900 XTX:** a measurement of `gemv.bf16_dot` and `gemv.subgroup_rotate`,
  both of which it reports.
- **NVIDIA Ada/Blackwell, `VK_NV_cooperative_matrix2`:** validate
  `gemm_f8cm.coopmat2` and `attn_flash.coopmat2`. Run the ignored
  `attention_prefill_flash_coopmat2_matches_cpu` on a `cm2:y` device, which is
  also the only test of its routing, then measure it against `attn_flash_warp` /
  `attn_flash_sg` at pp512 and at depth 16k and 32k. The same two switches also
  select builds with no parity test at all: attention at `hd` 64, 256 and 512
  and for MLA, and the F16, `Q4_K`, `Q6_K` and expert GEMMs
  (`docs/kernel-tuning/gemm.md`). Write those tests first. The BF16 build has no
  route.
- **NVIDIA Ada/Blackwell, `VK_NV_cooperative_vector`:** run the ignored
  `moe_f16_coopvec_gemv_matches_host`, then validate `gemv.coopvec` and
  `moe.coopvec` and measure `moe.coopvec` against `native_idm_f16`. Read the
  mapping caveat in `docs/kernel-tuning/gemv.md` before judging a slow result.
  The `Q8_0` and `Q4_K` builds of both need parity tests first; the raw INT8 and
  FP8 ones have no route.
- **Intel Xe2 (Battlemage, Lunar Lake):** no cooperative-matrix prefill has been
  timed there. Read first which f16 tile the driver lists: with 16x16x16 the
  default coopmat kernels run and `gemm.cm8` has no effect; with 8x8x16 only,
  time pp512 with `gemm.cm8` on and off over the formats its builds cover
  (`docs/kernel-tuning/gemm.md`). The same switch on Xe1 is in
  [`vulkan-vendor-routing-questions`](vulkan-vendor-routing-questions.md).
- **Native FP4 (`E2M1`) coopmat kernels** are blocked until glslang accepts E2M1
  cooperative-matrix components ([`kernel-tuning.md`](../kernel-tuning.md)).
