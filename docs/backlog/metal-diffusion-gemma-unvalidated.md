# DiffusionGemma has never run on an Apple GPU

2026-11-10.

Blocked on a Mac that can hold the model.

The Metal denoise path is built (including `head_dim = 512` bidirectional and
causal split-KV attention for Gemma 4 global layers via
`attention_canvas_hd512_*` / `attnsplit_hd512_*`), and CI's `macos` job checks
its kernels against the CPU. No real model has run. To do on a Mac:

- `infr run --dev metal <gguf>`: coherent text over several self-conditioned
  steps. This is the first dispatch of `softmax_wide_f32` and of `sc_embT`'s f32
  `Linear` at the real `[canvas, vocab]` shape.
- `infr bench --dev metal <gguf> -p 128 -n 256`, beside Vulkan on the same
  machine. Canvas attention always takes the split-KV kernel, so the first
  figure is a lower bound.
- On a small machine, tell `weight_buf`'s "would exceed the GPU working set"
  (`sc_embT` is cached as f32, about twice its f16 size) from a wrong result.

Its experts run on the host; the device path is
[metal-parity-through-ci](../plan/metal-parity-through-ci.md) S14.
