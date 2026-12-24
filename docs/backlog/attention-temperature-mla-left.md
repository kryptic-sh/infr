# What `Op::AttnTemp` and the MLA magnitude left

2026-11-25.

What shipped is in `docs/models/deepseek.md`: `yarn_mscale_ratio` under "What is
verified, and what cannot be" and `mla_rope_magnitude` under "Questions that
were open" (item 6).

- **The Metal kernel has only been compiled for `aarch64-apple-darwin`, never
  run.** `attn_temp_matches_the_reference_factor` in
  `infr-metal/tests/parity/attention.rs` runs `attn_temp_f32` in CI's macOS
  Metal job; the MSL source itself is compiled only at run time on a Mac.
  Nothing runs a Mistral-Large-3 graph on Metal anywhere.
- **A graph holding `Op::AttnTemp` loses the decode replay** on Vulkan
  (`decode_refusal`, `NoDynKernel`) and on Metal (`replay_shape`,
  `static_walk_live_positions`), because the op's position is baked in. Those
  refusals can never fire for a decode: the record-once plan is built at
  position 0 with one row, and the runner emits no `Op::AttnTemp` there. So the
  runner keeps any model with a temperature off the replay plan itself
  (`replay_plan_covers_every_step`, tested by
  `a_temperature_keeps_decode_off_the_replay_plan`); the test bypass of
  `mirror_admits` does not lift it. Mistral-Large-3 lost nothing by it: its
  decode was already the per-token rebuild (`mirror_admits` excludes every
  `deepseek2` model, and both backends refuse `Op::Mla`), which bakes each
  step's position into the op. llama4 is capped before its temperature would
  emit. A `_dyn` build reading the position from the replay params, as
  `rope_f16_dyn` does, plus a plan that holds the op from position 0, would be
  needed once MLA (or llama4's f16 K write) could otherwise replay.
- **Not done: fold the decode temperature into `Op::Mla`'s scale.** For a
  single-row decode the factor is one scalar, so past the length it could
  multiply the MLA score scale instead of running an `Op::AttnTemp` dispatch,
  saving one dispatch per layer per token. Not measured.
- **Tensor parallelism refuses `Op::AttnTemp`** through the catch-all arm of
  `TensorParallelBackend`'s lowering in `infr-vulkan/src/tp/lower.rs`. The op is
  a per-row scale, so a sharded input only needs its `n` divided by the world. A
  Mistral-Large-3 run under `INFR_TENSOR_PARALLEL` is refused before any
  lowering, as it was before this slice, by `dense_multi_gpu_guard` (it is MoE);
  a dense `deepseek2` file with a temperature (none is known) would now be
  refused at the `AttnTemp` op where it was refused at `Op::Mla`.
- **The expert-parallel and pipeline wrappers have not run `Op::AttnTemp`.**
  Both pass the op through unchanged (read); no test runs a Mistral-Large-3
  graph through `INFR_EXPERT_PARALLEL` or `INFR_PIPELINE`, though the expert-
  parallel path is the one a model of its size would take.
- **The llama.cpp oracle checks the temperature one row at a time only.** The
  oracle file's f32 expert banks have no batched MoE kernel, so every token
  there is a one-row graph. A chunk straddling the length is checked against
  that one-row path instead
  (`synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time`, CPU
  bit-exact; Vulkan at the default chunk too). The Q8_0 oracle trial is in
  `docs/models/deepseek.md`, "The attention temperature and the MLA magnitude:
  oracle findings".
- **No real Mistral-Large-3 file has been run.** The temperature is checked
  against llama.cpp only on the synthetic file
  (`synthetic_mistral_large3_cpu_matches_llama_cpp`); the real one is about
  675B.
- **Why llama.cpp does not load the synthetic deepseek32 file is not known**
  (`030ebb5`; that it does not, and the f64 check that stands in, are in
  `docs/models/deepseek.md`, stage 3). With the MLA cache keys added
  (`attention.head_count_kv` 1, `key_length`, `value_length`) it fails
  `GGML_ASSERT(ggml_can_mul_mat(a, b))`; with the indexer widened to 64 it fails
  a view-size assert instead. Not investigated further.
- **The `deepseek2` rule without a multiplier rounds differently from the
  reference.** With YaRN and no `yarn_log_multiplier`, `llama-context.cpp` sets
  `yarn_attn_factor = get_mscale(f, 1) · (1 / (1 + 0.1·ln f))`, which infr's MLA
  score scale takes as exactly 1 (and the rope magnitude as `get_mscale(f, 1)`):
  equal for `f ≥ 1` up to the rounding of that product, but for a YaRN factor
  below 1 the reference's factor is `1 / (1 + 0.1·ln f)` and infr's is 1. Read,
  not run; no file declares YaRN without a multiplier or with a factor below 1.
- **The MLA magnitude gain rows are synthetic weights**
  (`mla_q_rope_gain_rows`), uploaded after the ones-vectors the same way. Not
  run with a magnitude other than 1: the pipeline and expert-parallel wrappers,
  and any real file (none has one).
- **Validation finding, pre-existing and not introduced here:** under
  `VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation`,
  `cargo test -p infr-vulkan --lib -- --include-ignored` reports
  `VUID-vkDestroyDevice-device-05137` (child objects alive at device destroy)
  once each in
  `recorder::tests::embed::embed_gather_refuses_a_forced_fold_on_an_unaligned_row`,
  `moe_topk_refuses_above_the_expert_ceiling` and
  `moe_topk_refuses_groups_it_cannot_route`, on both GPUs. Each test makes a
  dispatch refuse with an error and drops its recorder without `finish` (read,
  likely the cause, not confirmed); this slice's diff leaves those tests and the
  methods they call untouched. Confirmed pre-existing 2026-11-25: a detached
  worktree of `824c5989` (before the `quant_q8.experts_hi` slice) reported the
  same error once in each of those three tests on the integrated GPU. Not fixed.
