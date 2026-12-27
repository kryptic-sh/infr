# The Raphael's int8 deep verdicts sit on their bounds

2026-12-26.

**Tag:** vulkan · accuracy · igpu

On the Raphael iGPU under AMD's Windows driver, two deep `gpu` (int8) verdicts
turn on int8 rounding. `gpu_deep_tolerance_qwen3` is red on decode under driver
26.12.1, marginal on both its figures. `gpu_deep_tolerance_qwen35` passes, but
has failed on its worst prefill cosine. The figures, what is known about the
cause and what is not:
[`gpu-tolerance.md`](../testing/gpu-tolerance.md#int8-at-16k-on-the-raphael-under-amds-windows-driver).

Open: why Qwen3's worst decode KL rose against `70cb7b8e` even with the fused
norm off, and whether either verdict is within this card's normal range.

The rows stay as they are (Qwen3's: 4.0e-2 worst, 2.4e-3 mean), with no
known-defect entry and no other exemption, so the Qwen3 case stays red on this
card and driver. Loosening it is the owner's decision.

**What is left** for Qwen3, once the int8 block-sum change
([`gpu-large-activation-overflow`](gpu-large-activation-overflow.md)) has
landed, and not before, since it moves these bits: one run at 16k, and one with
the emulated reference on the deep case (`INFR_TOL_DEEP_EMULATE=1`), which says
how far this prompt can move at all. The computed limits are one input for
[plan 23](../plan/23-tolerance-by-data-type.md); they need
[`emulation-attention-gaps`](emulation-attention-gaps.md) and the int8 order
under this driver ([`int8-reading-amdwin`](int8-reading-amdwin.md)).

For Qwen3.5, the spread over several deep prompts, which is a run, not new code,
and shows whether 0.9918 is within this card's normal range.
