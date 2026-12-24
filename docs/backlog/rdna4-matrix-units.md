# Use RDNA4's int8, BF16 and FP8 matrix units on the RX 9060 XT

2026-12-01.

**The owner's order (2026-12-01).** A correct kernel stays behind its parameter,
and is on only where it wins.

1. **The int8 K-quant tier at depth** (`gemm_i8cm_kq.enabled`, RADV): pp512 at
   d0, d8192 and d32768, plus the deep tolerance check. Shallow it is about
   +0.65% (`docs/kernel-tuning.md`), so only depth could justify a row. AMD
   Windows is [`rdna4-unmeasured`](rdna4-unmeasured.md).
2. **BF16 and FP8 prefill again on a newer Mesa** (`gemm_bf16cm.enabled`,
   `gemm_f8cm.enabled`), parity tests first. On Mesa 26.1.4, BF16 was 12 to 27%
   slower than the F16-operand path, and FP8 tied it with prepacked weights and
   ran at 0.73x without (`docs/perf/playbook.md`, "Coopmat operand tiers").
3. **An emulation for FP8.** The tolerance gate refuses it today, so an FP8
   kernel cannot be scored by its data type.
4. **An FP8 KV cache.** It does not exist and needs a plan first: a `DType`,
   `parse_kv_dtype`, the store path, a CPU reference, and the Vulkan attention
   reads.

New opt-in kernels follow the one-writer rule in
[`nextgen-vulkan-capabilities`](nextgen-vulkan-capabilities.md).
