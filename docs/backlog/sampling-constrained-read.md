# Sampling and constrained decoding: what a first full read found

2026-11-15.

**Tag:** sampling · serve · parity · perf · **Evidence:** read from the code and
compared with llama.cpp `5676dfbe0` (`common/common.h`, `src/llama-sampler.cpp`,
`tools/server/server-context.cpp`); nothing was built or run. Earlier passes had
cleared only seed handling, penalty indexing, `StopMatcher` and the GPU sampler
shader bodies.

- **`SpecMetalChat` ignores a request's `temperature` and `seed` without a
  word.** `SeamModel::generate_metal_spec` decodes on the process sampler; since
  `44aef85b` it takes `req`, but reads only its cancel latch and tail flush.
  Fix: reject or log a request with `temperature > 0`. Needs macOS to run. The
  parked MTP paths share the gap ([`mtp-unpark`](mtp-unpark.md)).
- **What is left of `logit_bias`, `min_p`, `logprobs` and `n`.** `infr serve`
  now applies `logit_bias` (in `Penalties::apply`, ahead of the penalties) and
  `min_p` (in `truncated_softmax`) on the dense seam decode loop, answers
  `n > 1` with a 400, and returns `logprobs`
  ([`logprobs-reply-questions`](logprobs-reply-questions.md)). Still open:
  DiffusionGemma's denoise sampler and `SpecMetalChat` apply neither, and now
  refuse a request carrying either, or a penalty (`refuse_seam_only_fields`,
  a 400) — applying them there is separate work; the parked MTP paths read only
  the process sampler; `infr run` has no `--min-p`, which needs a
  `sampling.min_p` config key, its env and manifest entries and the flag, and
  the GGUF's `general.sampling.min_p` is still ignored (see
  `SamplingHeader::unapplied`). Returning several choices is feature work nobody
  has asked for. `sample_from_dist` (MTP's draw over `truncated_dist`, id order
  when `top_p` is 1) keeps the zero-draw shape `sample_logits` was fixed for: a
  uniform of exactly 0 takes the lowest id with any mass. `top_k` is still typed
  `Option<i64>`, so `"top_k": 40.0` or a string is a body-parse 400 that names
  no parameter, where `n` and `top_logprobs` now name theirs. The
  `SpecMetalChat` refusal compiles only on macOS and has not been built or run.
  [`serve-json-mode-leftovers`](serve-json-mode-leftovers.md) records what JSON
  mode (`response_format`) left.
- **MTP's `residual_dist` is quadratic in the support.** `dist_prob` is a linear
  search and `residual_dist` (`seam/model/spec.rs`) calls it per entry, so two
  distributions spanning the vocabulary cost about the square of its size per
  call. A `top_p` of 1 with no top-k always returns the whole support (the old
  sorted path usually did too). Only matters once MTP is un-parked with sampling
  on; index one side by token id.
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
