# Three ops the GPU computes by another formula than the CPU reference

2026-12-23.

In the sigmoid gate (`mul_sigmoid`), DeltaNet's softplus and DeltaNet's `q` /
`k` normalization a GPU kernel and the CPU reference differ in the formula, not
only in a summation order, so they cannot be bit-equal however the sums are
modelled. Which shader does what, and why decode depends on the route, is in
[`internals/math.md`](../internals/math.md), "Where the GPU computes by another
formula than the CPU".

**Neither side changes now.** Which side the emulation follows is decided in
`docs/plan/gpu-order-emulation.md`, "Goal and acceptance".

**Open:** Ternary-Bonsai-2's kernels have to be added to
[gpu-order-emulation](../plan/gpu-order-emulation.md)'s inventory and given
slices. DeltaNet is out of scope there until an inventory names it, and
`mul_sigmoid` is in no slice. DeltaNet, the convolution, `mul_sigmoid` and the
F32-weight Linears are the ones to add.

**Effect: not measured separately.** The op tap's worst blocks for these ops
(DeltaNet and the activations) are in
`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The op tap"; each such
figure also holds the op's other differences.
