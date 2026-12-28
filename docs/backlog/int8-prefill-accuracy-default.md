# What int8 prefill activations cost in accuracy

2026-11-15.

Waiting on the owner.

**Tag:** vulkan · precision · **Needs:** a decision on the default (the numbers
for it are in `docs/internals/int8-activations.md`, "What int8 prefill
activations cost")

Open: the decision on the default above, whether the int8 cooperative-matrix
K-quant prefill (`gemm_i8cm_kq.enabled`, off in the built-in defaults) stays on
where the `amd-proprietary-i8cm-kq` row turns it on (AMD Windows, outside
RDNA4), given its accuracy cost.

The owner decides. Options: (a) keep the row on; (b) switch
`amd-proprietary-i8cm-kq` off, so that these cards prefill as the built-in
defaults do, at the cost of the row's gain: pp512 is 1.56 to 1.72 times faster
with it on the RX 7900 XTX (2026-11-15, the evidence of
`amd-proprietary-i8cm-kq` in `table.toml`).

The f16 KV cache and flash attention share of llama.cpp's row was not measured.
infr trails llama.cpp on Qwen3-1.7B top-1 (0.9765 against 0.9824; ties on
SmolLM3-3B), not looked into.
