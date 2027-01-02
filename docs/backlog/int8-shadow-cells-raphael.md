# Two Int8 decode cells of the shadow gate are over their limit on the Raphael

2027-01-02.

**Tag:** vulkan · accuracy · tolerance

Two decode cells [Int8] on the Raphael iGPU under RADV, at the default tuning,
are over the computed `kl_max` limit:

- `qwen3-0.6b` `gpu-ub32`, prompt 2: 1.4136e-2 at position 195 against 1.3984e-2
  (the emulated run's own offset is 5.5935e-3). Seen on 2026-12-22 (`d74f845f`,
  Mesa 26.3.1) and in the baseline of 2026-12-23 (`60907984`, Mesa 26.3.2).
- `qwen35-0.8b` `gpu`, prompt 1: 1.0597e-2 against 1.0000e-2, in that baseline.

The baseline is "The Raphael baseline" in
[`precision-and-op-tap.md`](../testing/gpu-tolerance/precision-and-op-tap.md).
The old `TABLE` rows pass both, and the shadow gate only reports on `main`, so
neither is red today. They have to be settled before the card is switched
([computed-limits](../plan/computed-limits.md) step 3).

Neither is diagnosed, nor was either run with the tuning from before `8bef1c62`.
That they are the summation noise which
[gpu-order-emulation](../plan/gpu-order-emulation.md) models is an assumption,
and they are not among the cells its S4 has to pass.

**To do:** read both cells again in the sweep S4 takes on that chip. If they
pass with the GPU's orders modelled, delete this. If not, find the first op
whose int8 codes differ between the GPU and the emulation, then fix the kernel
or the emulation.
