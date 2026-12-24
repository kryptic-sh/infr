# Match llama.cpp's sampler order: top-p before temperature

2026-11-25.

**Decided by the owner, not built.** Top-p is to cut on the raw probabilities,
with temperature applied last. Today `truncated_softmax` applies the temperature
first, as do `infr_core::sampling::top_k_support` (the CPU backend's
`sample_token`), `sample_topk.comp` and the Metal sampler. Below temperature 1
that keeps fewer tokens than llama.cpp.

- Change all of them together.
- Test: logits `[2, 0, 0]`, temperature 0.6, top_p 0.9. The raw probabilities
  are 0.787, 0.107 and 0.107, so all three tokens stay and token 0 is drawn at
  0.933. Today only token 0 stays.
- The GPU parity tests and `reference_full_sort` pin the old order and change
  with it. Check decode speed.
- Today's order is Hugging Face transformers', and the `arch_sampling` defaults
  come from its `generation_config` files. Say so in the changelog entry
  (`Breaking`).
