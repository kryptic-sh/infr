# The Raphael's int8 verdict at 16k hangs on one position

2026-12-26.

**Tag:** vulkan · accuracy · igpu

`gpu_deep_tolerance_qwen35`, config `gpu` (int8), on the Raphael iGPU under
AMD's Windows driver (`driver_version=0x800161`), 16,449 tokens. The bound on
the prefill's top-k cosine is 0.991800:

| Prefill, int8      | `70cb7b8e`        | `25e1b4a2e`       |
| ------------------ | ----------------- | ----------------- |
| worst top-k cosine | 0.990054 at 16376 | 0.997796 at 16328 |
| mean KL            | 4.74e-4           | 5.00e-4           |
| verdict            | fail              | pass              |

The pass is not a fix: the mean is slightly worse and only the worst position
moved. Any change that shifts int8 rounding can turn the verdict again. The
bound stays as it is.

**What would settle it:** the spread over several deep prompts, first. It is a
run, not new code, and shows whether 0.9918 is within this card's normal range.
Scoring against the emulated GPU order at depth says more about the cause, but
needs [`emulation-attention-gaps`](emulation-attention-gaps.md) and the int8
order under this driver ([`int8-reading-amdwin`](int8-reading-amdwin.md)).
