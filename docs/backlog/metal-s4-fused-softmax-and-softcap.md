# Metal's S4 halves: the fused self-conditioning softmax and the LM-head softcap epilogue

2027-01-01.

**Tag:** metal · perf

S4 in
[`docs/plan/diffusion-gemma-beyond-vulkan.md`](../plan/diffusion-gemma-beyond-vulkan.md)
landed both halves on Vulkan on 2027-01-01: `Op::SoftmaxLinear` (the
self-conditioning softmax folded into the `sc_embT` GEMM) and the `-DSOFTCAP`
epilogue of the LM-head warp tile. Neither has a Metal port yet:

- **Fused self-conditioning softmax.** `MetalBackend::sc_softmax_linear` is
  `false` and `check_supported_graph` refuses `Op::SoftmaxLinear`, so Metal's
  denoise plan keeps the split `Op::Softmax` + `Op::Linear`, and the row
  `max`/`Z` its `dg_eb_sample` writes wait unused in `EbBufs`
  ([`metal-diffusion-gemma-perf.md`](../plan/metal-diffusion-gemma-perf.md) S5).
  The port is a `-DSC_SOFT` arm of its coopmat f16 GEMM that applies
  `exp(x·t − m) / z` while loading the activation.
- **LM-head softcap epilogue.** `linear_f16_cmm_ks` takes the same in-place
  epilogue. The core pass already plans the fold (`FusionCfg::softcap`,
  `crates/infr-core/src/fusion.rs`) and Metal passes `softcap: None`; Metal's
  fused GEMM would apply `cap · tanh(y / cap)` where the standalone `softcap`
  runs today, which stays correct there meanwhile.

The Vulkan numbers and the build set are in
[`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md) ("LM head at `m = 256`") and
the plan's S4 entry.
