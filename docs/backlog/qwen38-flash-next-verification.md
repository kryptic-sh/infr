# No MoE model above 256 experts has been run

2026-09-03, updated 2027-01-02.

`moe_topk.comp` once wrote past a shared array above 256 experts. That is fixed
and the ceiling is enforced (`MOE_TOPK_MAX_EXPERTS`, 1024;
`moe_topk_shader_ceiling_matches_host` holds the shader to it). What is not
shown is that such a model routes correctly: the defect was read off the code,
and no test or model here has had more than 256 experts. Two known models do,
both with 512 experts and 10 active, and both only parse so far:

- `Qwen/Qwen3.8-Flash-Next` (`qwen4exp`, 48 layers; the smallest quant is about
  66.4 GB, a 28.8 GB PLE table included;
  [`models/qwen4exp.md`](../models/qwen4exp.md));
- `Qwen/Qwen3.8-2.4T-A95B` (`qwen35moe`, 397 GB at the smallest;
  [`models/qwen35.md`](../models/qwen35.md)), which does not fit any disk here.

To do:

- A synthetic 512-expert `qwen4exp` test that holds `moe_topk`'s choice to the
  CPU router's.
- Pull `unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S` and check streamed CPU and
  Vulkan runs against `llama.cpp` (logits, QSA score tie-breaking, and the
  128-wide `IQ4_NL` PLE row decoding). It needs
  [`qwen4exp-paged-experts-without-ple`](qwen4exp-paged-experts-without-ple.md)
  to fit.
