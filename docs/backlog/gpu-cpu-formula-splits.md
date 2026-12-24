# Three ops the GPU computes by another formula than the CPU reference

2026-12-23.

In these a GPU kernel and the CPU reference differ in the formula, not only in a
summation order, so they cannot be bit-equal however the sums are modelled. Read
in the code:

- **The sigmoid gate.** `mul_sigmoid.comp` computes `a / (1.0 + exp(-g))`, with
  one rounding after the denominator. The CPU's `gated_act_row`
  (`infr-cpu/src/kernels.rs`) takes `math::sigmoid_slice`, whose
  `sigmoid_finish` (`infr-core/src/math.rs`) rounds `1.0 / (1.0 + e)`, and then
  multiplies by `a`.
- **DeltaNet's softplus.** `deltanet.comp` and `deltanet_gates_seq.comp` compute
  `log(1.0 + exp(-abs(x)))`; the CPU's `math::softplus` uses `ln_1p`.
  `deltanet_gates.comp` and `deltanet_chunked.comp`, on the other prefill
  routes, and `deltanet_strided.comp`, a decode build that is off by default,
  write it as the first two do.
- **DeltaNet's normalization of `q` and `k`.** In prefill `deltanet_norm.comp`
  forms a reciprocal (`kinv = 1.0 / sqrt(..)`, `qinv = qscale / sqrt(..)`) and
  multiplies by it, as `deltanet_prep.comp` and `deltanet_chunked.comp` do.
  Decode's `deltanet.comp` (and `deltanet_strided.comp`) and the CPU's
  `deltanet_scan` (`infr-cpu/src/exec/recurrent.rs`) divide, `x / n * qscale`.
  So the GPU's prefill and decode differ from each other too.

**Neither side changes now.** Which side the emulation follows is decided in
`docs/plan/41-gpu-order-emulation.md`, "Goal and acceptance".

**Open:** Ternary-Bonsai-2's kernels have to be added to plan 41's inventory and
given slices. DeltaNet is out of scope there until an inventory names it, and
`mul_sigmoid` is in no slice. DeltaNet, the convolution, `mul_sigmoid` and the
F32-weight Linears are the ones to add.

**Effect: not measured separately.** The op tap's worst blocks for these ops
(DeltaNet and the activations) are in `docs/testing/gpu-tolerance.md`, "The op
tap"; each such figure also holds the op's other differences.
