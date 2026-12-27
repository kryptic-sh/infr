# `infr tune check` cannot pass on a latent-attention model

2026-12-28.

**Tag:** tolerance · tuning · latent attention · **Kind:** defect, from reading

`tune_check.rs` builds its case with `gate::Case::of_model`, which leaves
`decode_refusal` at `None`, `chains` at `true` and `emulated_prompts` at `All`,
and has only the three shared prompts, not GLM-4.7-Flash's own.
`GLM-4.7-Flash-Q2_K.gguf` has tolerance rows, so the command accepts it, and
then:

- the greedy check expects a replayed decode recording, which the backend
  refuses for `Op::Mla`, and a chained decode, so it must fail;
- every prompt is emulated without the reference cache: about 4 to 5 hours a
  run, by estimate from the gate's reference times.

Not run. To do: give `Case::of_model` (or the command) the same per-model facts
that the tests' `support/forced.rs` holds, from one place both read, and check
it with the synthetic latent-attention model.
