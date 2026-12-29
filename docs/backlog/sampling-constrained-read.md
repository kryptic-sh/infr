# Sampling and constrained decoding: what a first full read found

2026-11-15.

**Tag:** sampling · serve · parity · perf · **Evidence:** read from the code and
compared with llama.cpp `5676dfbe0` (`common/common.h`, `src/llama-sampler.cpp`,
`tools/server/server-context.cpp`); nothing was built or run. Earlier passes had
cleared only seed handling, penalty indexing, `StopMatcher` and the GPU sampler
shader bodies.

- **What is left of `logit_bias`, `min_p`, `logprobs` and `n`.** `infr serve`
  now applies `logit_bias` (in `Penalties::apply`, ahead of the penalties) and
  `min_p` (in `truncated_softmax`) on the dense seam decode loop and in MTP
  (`mtp::spec`), answers `n > 1` with a 400, and returns `logprobs`
  ([`logprobs-reply-questions`](logprobs-reply-questions.md)). `infr run` and
  `infr serve` expose `--min-p`, and `top_k` uses `whole_number` so non-integer
  values return a 400 naming `top_k`. Still open: DiffusionGemma's denoise
  sampler and `SpecChat` apply neither `logit_bias` nor `logprobs` (`SpecChat`
  now honors `RequestCtx` `temperature`, `top_k`, `top_p`, `min_p`, `seed`, and
  cancellation), and `serve` refuses requests carrying unsupported fields
  (`refuse_seam_only_fields`, a 400). Returning several choices is feature work
  nobody has asked for. `sample_from_dist` (MTP's draw over `truncated_dist`, id
  order when `top_p` is 1) keeps the zero-draw shape `sample_logits` was fixed
  for: a uniform of exactly 0 takes the lowest id with any mass.
  [`serve-json-mode-leftovers`](serve-json-mode-leftovers.md) records what JSON
  mode (`response_format`) left.
- **Question, needs a run:** `constrained_step` (`grammar.rs`) resamples the
  whole row, with a new vocabulary-sized vector, each time `try_accept` rejects
  a candidate. The module doc implies the mask and `consume` agree, so
  rejections may never happen; count them on a forced tool call before changing
  anything.

Checked and found right: empty and all-`-inf` rows, a `-inf` token is never
drawn while a finite one exists, the top-p `>=` comparison, request parameter
ranges, and no sampler plan is cached across requests. Not read: MTP and
Diffusion-Gemma sampling, the argmax shaders, the recorder's sampling dispatch,
CLI flag validation, and the tokenizer beyond the streaming detokenizer.
