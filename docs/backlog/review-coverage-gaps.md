# Code no review has read

2026-11-12.

Merges the "not read" lists of the 2026-12-07 and 2026-12-21 reviews; check each
line against later reviews when picking it up.

- **infr-vulkan:** subgroup-width assumptions in kernels, submit timeouts
  against the i915/xe and NVIDIA watchdogs, the Windows Intel heap layout,
  `VK_NV_cooperative_vector` without tensor cores; `dg_eb_sample.comp`,
  `argmax_prob.comp`.
- **infr-server:** most tests, hyper's disconnect detection,
  `infr.example.toml`'s `[serve]` block. Whether logprobs or a constrained
  decode allocates device buffers per request was not traced.
- **infr-llama:** MTP sampling (`seam/model/spec.rs`), `ParallelSeam::checkout`,
  the Metal and diffusion sessions, `grammar.rs`, the streaming-decode window of
  `tokenizer.rs`, most of `gpu_tolerance.rs`, `Emulation::from_report`.
- **infr-chat:** `stream.rs`, `tools.rs`, `tool_schemas.rs`, `LogprobStops`,
  `OaiRenderer`, the `jinja2_text` tests, `token_is_hidden` (whether Gemma's and
  Qwen's markers reach `ChatStream` as text).
- **infr-gguf:** the `AffineSink` decoders in `dequant/affine.rs`, most of
  `hf/config.rs` and `hf/tokenizer.rs`, `hf/lfm3.rs`, `watch.rs`, the `hf` and
  `exl3` tests.
- **infr-hub, infr-plat:** the hub's test bodies and `testhttp.rs`; `persist`,
  `lock` and `fileio`.
- **infr-cpu:** the thread pool, for the claim that results do not depend on the
  thread count.

- **Pull requests #112, #117 and #118:** whether resident buffers and streamed
  arena slots leave the few bytes of slack that the Q4_0 decoder (like the other
  word-load decoders) reads past a weight's last block; `cancel_on_hangup`,
  `arm_deadline` and `DoneGuard` beyond their call sites; the Metal side; the CI
  workflow edits.

## Left unread by the 2026-11-12 passes

- **Vulkan:** `matmul_native_off`, `matmul_native_splitk`, `matmul_native_f16a`,
  `matmul_native_f32a`, `dispatch_gemv_chunked`; the bodies of the native GEMV,
  mmv and GEMM kernels (dequant and indexing), the DeltaNet recurrence maths,
  and the `mla`, `quant_kv`, `store_kv_dense`, `quant_turbo` and `embed_gather`
  shader bodies.
- **infr-llama:** the MTP graph builders and head loader; the DiffusionGemma
  emitters against their reference fork.
- **Tests, not read end to end:** most of `infr-metal/tests/parity/` and
  `kernel_names.rs`; the host tests in `infr-vulkan/tests/gemm_bench.rs` and
  `moe_id_gemv_real_dims.rs`; `tests/synthetic_deepseek2/`; the non-ignored
  `seam_op_parity` bodies; `seam/runner/runner_tests/`, the tests of
  `seam/weights.rs`, `recorder/recorder_tests/`; `infr-hub/src/testhttp.rs`; the
  `infr-server` tests.
- **Formats never compared with a reference:** NVFP4 and the I2_S layout in
  `infr-gguf`; `turbo.rs` (llama.cpp has no counterpart). Q2_0 can be compared
  with the Bonsai fork now.

Also not read by the 2026-12-08 pass over `infr-prof`, `infr-prof-rt` and
`infr-testkit`: `infr_core::decode_spec`, the `infr_gguf` internals the test kit
calls, and the `#[infr_prof::instrument]` sites beyond a grep.
