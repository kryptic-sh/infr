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
(Vega 7, `RADV RENOIR`, `i8dot:n`), `pp512` with `--set device.ubatch=512`. That
run was capped to 64 rows before, at `41.37 t/s` against `85.78 t/s` with
`moe.small_m=8` (batched). Expected now: the requested chunk survives and
`pp512` lands near the uncapped figure; a cap still pinning it means the model's
bank dtypes or activation declined the fp32 arm, which is a finding for the
record.

Related: `mtp-moe-verify-chunking.md` (same cap in the verify path),
`kq-fma-gemm-default.md` (the parameter it rides).
