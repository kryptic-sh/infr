# Mistral Small 4: real-file metadata, tokenizer and oracle checks

2026-12-26.

`mistral4` runs on the `deepseek2` path, the fused `ffn_gate_up_exps` bank
included. Its synthetic tests
(`crates/infr-llama/tests/synthetic_deepseek2/mistral4.rs`) compare with infr's
own `deepseek2` path and, for fused banks and the rope knobs, with llama.cpp's
logits (`mistral4_llama_cpp.rs`), on the CPU. No real Mistral Small 4 GGUF has
been dumped.

Still open:

- Dump a real Mistral Small 4 GGUF and confirm its metadata keys (`mistral4.*`
  prefix), tensor layout and `tokenizer.ggml.pre`. The model card also needs
  checking for an official sampling recommendation.
- Check a real file's token ids and EOG markers against llama.cpp's, with its
  `tekken` or `tekken-num3` pre-type.
- Large expert activations can overflow on a GPU:
  [gpu-large-activation-overflow](gpu-large-activation-overflow.md).
- On a real file: the CPU logit oracle against llama.cpp, a CPU golden, a GPU
  seam test, and an `infr compare` spot check (shallow plus a depth cell) once a
  local quant fits.
