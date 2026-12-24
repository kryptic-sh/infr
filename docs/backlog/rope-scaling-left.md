# What is left of applying every rope scaling our architectures' models declare

2026-12-06.

Owner request.

The owner put this ahead of Bonsai and right after plan 23 (2026-12-06). The
loader refuses, and the archs apply, the rope formats real models declare; the
survey and the refusal rules are in `docs/config.md` ("Rope scaling a model file
declares"), the checks against llama.cpp in `docs/testing/gpu-tolerance.md`
("Against llama.cpp: rope scaling a file declares"). Owner's rule (2026-12-06):
refuse flat out any rope format infr does not apply, and support every format
real models of the listed architectures use.

**Open: DeepSeek and the keys llama.cpp now reads for every arch.**
`llama_model_base::load_hparams` at `89a6a470` (upstream #33032) reads
`rope.scaling.yarn_beta_fast` / `_slow` / `yarn_ext_factor` / `yarn_attn_factor`
for every arch, deepseek2 and deepseek32 included; the earlier reading, that
llama.cpp ignores the betas on `deepseek2`, held for the older loaders it was
taken from, and `deepseek2_yarn_knobs_match_the_reference` pins the old
behaviour. infr's DeepSeek path still ignores them (corners 32 / 1, full ramp,
`Config`'s `rope_yarn_beta_fast` / `_slow`), so it differs from the current
reference only for a file declaring them. Such files exist: llama.cpp's
converter writes the betas into Mistral-converted `deepseek2` files
(`set_mistral_config` and `TextModel.set_gguf_parameters`). Following the new
reference means `Config::from_gguf` reading them for deepseek2 / deepseek32
through `Yarn::declared`'s helpers and that test changing; not done, because it
flips a recorded decision, which only the owner may do.

**Owed:**

- **Run-time opt-in YaRN against llama.cpp** (`rope.scaling = yarn`,
  `docs/config.md`, `[rope]`): the comparison at an extended context on the CPU
  and on Vulkan (`cpu_act_quant`'s `llama_cpp_last_row_against_the_reference`
  takes the `INFR_ROPE_*` variables), for qwen3 and for smollm3, whose per-layer
  gain has been checked against `smollm3.cpp` and `get_rope_params` by reading
  only.
- **A dedicated `--rope-scaling` / `--rope-scale` / `--yarn-orig-ctx` CLI flag**
  (none in `crates/infr-cli/src` today; `--set rope.…` covers it).
- **The gemma-3 4B tolerance row:** the next `measure_gpu_tolerance` run adds
  `gemma-3-4b-it-Q4_K_M.gguf` on Vulkan0 and Vulkan1 and a gate for it (no row
  reads a `linear` file today).
- **Not checked for YaRN files:** how the gap grows with depth (the ramp touches
  the low-frequency pairs, which matter more as positions grow); one more YaRN
  model of another arch (qwen2 and qwen3moe share the path and have only the
  config tests; no real file of either declaring YaRN is cached); Metal on a
  YaRN file or a `linear` file at all (Vulkan is checked; the divisors ride the
  `rope_freqs` Input, which gemma4 and llama already exercise on both). For
  gemma-3's `linear`, how the gap grows with depth (the global layers see the
  full context).
- **The Raphael iGPU's fourfold rise** under YaRN on the Bonsai-1.7B tolerance
  row is unexplained (the iGPU never takes flash, so the score-scale change
  cannot move it); the row stands (`docs/testing/gpu-tolerance.md`).
