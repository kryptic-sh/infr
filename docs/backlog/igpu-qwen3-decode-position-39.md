# One int8 decode row of Qwen3-0.6B crosses its shadow limit on the Raphael

2026-12-28.

**Tag:** vulkan · accuracy · igpu

`gpu_seam_tolerance_qwen3` passes on the Raphael iGPU under AMD's Windows driver
26.12.1, but logs one `UNEXPECTED` shadow verdict: `gpu`, prompt 1, `decode`
`[Int8]`, position 39. The card only logs the shadow verdicts; once it switches
to the emulated gate, this line fails it. No limit is changed for it.

The same position before and after the int8 block sum became an integer code sum
(before: a build of 2026-12-27; after: `2a3a5a905`), `kl_max` against the
emulated reference:

| Cell       | Before                          | After                          |
| ---------- | ------------------------------- | ------------------------------ |
| `gpu`      | at most `6.7432e-3` (the phase) | `1.9864e-2`, limit `1.2162e-2` |
| `gpu-ub32` | `1.7116e-2`, limit `3.4142e-2`  | `5.24e-3`, limit `1.2162e-2`   |

The limit fell with the emulated run's own offset, from `1.3657e-2` to
`2.5328e-3`; `1.2162e-2` is the row's rounding floor. Over the gate's 18 int8
phases the mean of the `kl_mean` went from `1.506e-3` to `1.235e-3`, and the 36
float phases have the same figures.

That the row tips with rounding is a reading of these figures, not shown. An RX
7900 XTX under RADV logs a like line after the same change, at prompt 0's
position 33 ([`int8-code-sum-xtx`](int8-code-sum-xtx.md)).

What would settle it:

- the row's margin and entropy, in the f32 and the emulated reference;
- the first op whose int8 codes differ between the GPU and the emulation at that
  position, and whether the difference is one step;
- the same gate under RADV on the same chip (the Linux machine's Raphael, in the
  next full round).
