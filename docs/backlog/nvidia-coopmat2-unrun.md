# `VK_NV_cooperative_matrix2` is gated and has kernels; no device here reaches them

2026-08-11.

**Tag:** vulkan · nvidia · **Blocked on:** NVIDIA hardware; nothing else

Beside the capability gate described below and the kernels it gates
(`attn_flash_cm2` behind `attn_flash.coopmat2`, and the `_cm2` builds of the FP8
GEMM, `native_gemm_f8cm_cm2_q8_0`), there is `examples/coopmat2_test.rs`, a
standalone probe with its own instance and device. The probe is unusually well
prepared: its header records the `coopMatPerElementNV` signature (a `void` with
an `out` result, not a value-returning call), confirms via `spirv-dis` that it
lowers to `OpCooperativeMatrixPerElementOpNV` with no shared memory and no
`OpControlBarrier`, and it benches two epilogue strategies (single-tile and a
full 512×2048×2048 int8 GEMM) to answer whether per-element access removes the
int8 "rescale tax". It has been run on RDNA4 RADV behind the driconf flag
`radv_cooperative_matrix2_nv=true`, where per-element access did not help
([`perf/playbook.md`](../perf/playbook.md)). **It has not been run on NVIDIA**,
and there is no NVIDIA part here, so the question is open there.

The direct motivation was the int8-coopmat fragment-layout question (closed by
`95fa3ce`, which verifies the empirically derived mapping with an init-time
probe rather than trusting it): coopmat2's per-element callback addresses
`(row, col)` **portably**, which would retire that probe and the empirically
derived fragment mapping entirely on hardware that has it.

**The GATE now exists** (`caps::check_coopmat2_support` over `Coopmat2Probe`,
probed by `probe_coopmat2` in `probes/facts.rs` and reported as `cm2:` in the
device banner). It is a transcription of llama.cpp's — all seven coopmat2
feature bits plus `bufferDeviceAddress`, then fp16 A/B with fp16 AND fp32
accumulators at BOTH 128- and 256-invocation workgroup sizes, then
`maxDimension >= 512` — and it fails closed on anything it cannot establish.

What was exercised here: the refusal path on lavapipe, which advertised
`VK_NV_cooperative_matrix2` and was refused because
`cooperativeMatrixWorkgroupScope` is clear — the case that proves an
extension-string check would have been wrong. CPU devices are no longer listed,
so no run reaches that path now. No device here has ever reached `Ok`, so the
ACCEPT side of the gate rests on unit tests alone. The optional bf16 half of
upstream's gate was deliberately not copied: it only feeds bf16 coopmat2
shaders, and there is no bf16 coopmat2 shader.

`examples/coopmat2_test.rs` deliberately does NOT go through this gate. It uses
only `coopMatPerElementNV`, not flexible dimensions / tensor addressing / block
loads, so the full gate would make it skip on hardware where its own experiment
would run.
