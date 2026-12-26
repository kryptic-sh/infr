# Audit existing capability usage and add next-gen NVIDIA/AMD probes & opt-in kernels

2026-12-05.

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
  `attn_flash_sg` at pp512 and at depth 16k and 32k.
- **NVIDIA Ada/Blackwell, `VK_NV_cooperative_vector`:** run the ignored
  `moe_f16_coopvec_gemv_matches_host`, then validate `gemv.coopvec` and
  `moe.coopvec` and measure `moe.coopvec` against `native_idm_f16`. Read the
  mapping caveat in `docs/kernel-tuning.md` before judging a slow result.
- **The coopvec kernels' f16 activation range:** an activation past 65504
  becomes inf (the down projection's input is not normalised). A scaled input,
  or an F32-input entry where a device lists one, would close it.
- **Native FP4 (`E2M1`) coopmat kernels** are blocked until glslang accepts E2M1
  cooperative-matrix components ([`kernel-tuning.md`](../kernel-tuning.md)).
- **Naming nit:** `native_gemm_f8cm_q8_0.comp`'s `-DUSE_CM2` callback
  `descaleElem` lacks the domain prefix GLSL helpers take (it would be
  `gemm_f8cm_descale`); for a change that touches that shader anyway.
