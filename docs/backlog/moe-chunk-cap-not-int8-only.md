# Unrun Vega 7 cell of the MoE chunk cap fix

2027-01-02.

**Tag:** vulkan · moe · amd · perf

The prefill chunk cap now follows the expert arm that serves the chunk
(`seam::moe_expert_arm`): a backend answers `Backend::moe_experts_kq_fma` per
routed layer (Vulkan: `gemm.kq_fma` and the batched fp32 expert GEMM's dtype,
width, activation and shared-memory conditions), so a device without an
accelerated int8 dot whose experts take that arm is no longer held at
`MOE_SMALL_M_CHUNK_MAX_ROWS`. A device whose experts only the small-m path
serves — the int8 switch off with no fp32 arm, a format or activation the arm
declines, widths it cannot cover, `moe.small_m` at the cap, a shared-memory
refusal — keeps the cap.

What is left is the measurement on the reporter's hardware (issue #248,
`@netkid4ever`), which no machine here can reproduce (RX 7900 XTX, `i8dot:y`):
`LFM2-8B-A1B-Q4_K_M` (`prof.ops=false`, `r=2`, ABBA) on the Ryzen 5 5600G iGPU
(Vega 7, `RADV RENOIR`, `i8dot:n`), `pp512` with `--set device.ubatch=512`. The
figure to beat is `85.78 t/s`, what the card did on the batched arm with the cap
at 64 rows still on (`41.37 t/s` was the same chunk with `moe.small_m=64`, the
slower arm). Expected now: the 512-row chunk survives and `pp512` is clearly
above that. If the chunk is still 64, the model's bank dtypes or activation
declined the fp32 arm, which is a finding for the record.

Related: `mtp-moe-verify-chunking.md` (same cap in the verify path),
`kq-fma-gemm-default.md` (the parameter it rides).
