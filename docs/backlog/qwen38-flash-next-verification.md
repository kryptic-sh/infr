# Qwen3.8-Flash-Next: 512-expert synthetic check and real UD-IQ1_S run

2026-12-30.

`Qwen/Qwen3.8-Flash-Next` (`qwen4exp`, 48 layers, 512 experts / 10 active, ~66.4
GB smallest quant including a ~28.8 GB PLE table) parses in `Config`
(`qwen38_flash_next_metadata_shape_parses`) and shares the `qwen4exp` execution
path ([`models/qwen4exp.md`](../models/qwen4exp.md)).

Still open (depends on
[`qwen4exp-paged-experts-without-ple`](qwen4exp-paged-experts-without-ple.md)
for VRAM fit):

- Add a 512-expert synthetic `qwen4exp` test exercising `moe_topk` above 256
  experts against CPU routing
  ([`moe-above-256-experts`](moe-above-256-experts.md)).
- Pull `unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S` and verify streamed CPU and
  Vulkan execution against `llama.cpp` (logits, QSA score tie-breaking, and
  128-wide `IQ4_NL` PLE row decoding).
