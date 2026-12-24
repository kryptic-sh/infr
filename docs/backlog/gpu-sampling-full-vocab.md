# Requests with `top_k = 0`, penalties or min-p leave the GPU sampling path

2026-11-08.

`gpu_sample` (`seam/runner/setup.rs`) needs `top_k` from 2 to `SAMPLE_KMAX`, no
penalty or `logit_bias`, no `min_p` and no logprobs; `can_chain` needs it or a
GPU argmax. So Llama 3's own defaults (`top_k = 0`) and every penalised request
pay a submit, a full logits download and a host softmax per token, and never
chain. Estimated at 5 to 10% of decode on an 8B model, more on small ones; not
measured.

- **Full-vocabulary top-p in `Op::Sample`:** stage 1 also emits each workgroup's
  max and rescaled sum, so the denominator covers the vocabulary; fall back to
  the host when the kept set does not reach `top_p`.
- **Penalties on the device,** over a history buffer: a separate, larger slice.
- **On the host path:** `Penalties::apply` builds a `HashSet` of the whole
  window per token; the `top_k > SAMPLE_KMAX` arm of `truncated_softmax`
  allocates a vocabulary-sized `Vec` per token.

To measure: `infr run --temp 0.6 --top-p 0.9 --top-k 0` against `--top-k 40` on
a 0.6B and an 8B model. `infr bench` always decodes greedily.
