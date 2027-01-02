# Metal: most newer architectures and several ops have no check against the CPU

2027-01-02.

Every architecture loads on Metal. Fifteen of the newer ones have a synthetic
Metal-vs-CPU test that the macOS CI job runs (`*_metal_matches_cpu` in
`crates/infr-llama/tests/`). The architectures that the
[model matrix](../models/README.md) marks **Wired (open)** or **Built** for
Metal have at most a test that the load is not refused, so a wrong kernel or a
wrong graph would not be noticed. The compressed layers of `deepseek4` and
`deepseek41` are in [deepseek-v4-compressed](../plan/deepseek-v4-compressed.md).

**Ops with no parity test** in `crates/infr-metal`: `Mamba2`, `Kda`, `AttnRes`,
`GaussianTopk`, `MatchMagnitude`, `AltupPredict`, `PleGate`,
`HyperConnectMixIndep`, `HyperConnectPostIndep`, `HyperConnectPreGated`,
`HyperConnectPostGated`, `Xielu`, `ExpSparseSoft` (a host loop,
[diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md) S10)
and the ungated activations `Silu`, `Gelu`, `GeluErf` and `ReluSquared`. Of the
gated ones, `Activation::Situ` is named by the routing tests only. `GeluErf` and
`Sigmoid` also run through `gatedactfused_f32` and `gatedactfused_srow_f32` in
`crates/infr-metal/src/exec/exec_tests.rs`, which compares one Metal kernel with
the other, not with the CPU.

[metal-parity-through-ci](../plan/metal-parity-through-ci.md) S3 has the rest:
`Hadamard`, `HadamardPerm`, `CopyStrided`, `MoeSharedExpertAdd`, `GatherI32`,
`MulVec` past its empty-tensor case, and `Attention` with `comp`.

What it takes: for each architecture, the twin of the Vulkan test its
`synthetic_*.rs` file already has, asserting the kernel names through
`MetalBackend::dispatched_kernel_names`; for each op, a case in
`crates/infr-metal/tests/parity/`. Both can be written on Linux and run with
`gh workflow run metal.yml -f filter=...`. Start with the ops, which cover
several architectures each.

Also never run on Metal: a tapped canvas step
([`models/diffusion-gemma.md`](../models/diffusion-gemma.md)). Real files are in
[`hot-models-real-file-checks`](hot-models-real-file-checks.md) and its
siblings.
