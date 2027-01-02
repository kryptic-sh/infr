# Engineering rules, naming, and file layout

Detailed project rules for work priorities, accuracy and performance policy,
references, naming conventions, file size, and splitting/moving code. Always-on
invariants live in [`AGENTS.md`](../../AGENTS.md).

## What to work on

- **The order (owner, 2026-12-26):** what blocks other work, then accuracy
  defects, then new model families, then the remaining speed gaps, then smaller
  gains and cleanup. A free machine takes the highest item it can do. The target
  is to beat llama.cpp on every supported model and on every machine's hardware,
  shallow and at 16k and 32k depth, with accuracy held.
  [`docs/backlog/work-queue.md`](../backlog/work-queue.md) has the current
  queue.
- Accuracy comes first. A change whose output is bit-identical needs no further
  proof. Any other performance change passes three gates, each with its own job
  (owner, 2027-01-02), on every model family and configuration it touches:
  1. **Correct:** the tolerance tests against the emulated reference, with
     computed limits. They repeat the kernel's own rounding, so they prove that
     we compute what we meant to and catch bugs. They do not say whether that
     rounding is acceptable. A limit is never widened to fit. A fail against the
     older fitted rows (`TABLE`, `DEEP_TABLE`) where the computed limit passes
     does not count: those rows are being replaced.

     **Move the tests along with the work (owner, 2027-01-02).** A new test uses
     computed limits, and a slice also moves the older tests of the kernels and
     routes it changes: fitted rows, stored hashes and fixed cosine floors
     become computed limits. Do it in a commit of its own. The new test is seen
     to fail on a planted fault before the old one goes, and covers what that
     one covered. A row that several cards share goes only when the case passes
     its computed limit on each of them. Tests that stay exact are listed in
     [workflow-and-delivery](workflow-and-delivery.md). Where the emulation does
     not reach a kernel yet, the old test stays and a backlog item says what is
     missing.

  2. **Coherent:** greedy replies of the real model read well. This is needed
     but never enough: a doubled residual in every DeepSeek-V2 style model went
     unnoticed because its text read well.
  3. **Close enough:** on the same real text and the same model file, the logits
     are no further from the f32 reference than llama.cpp's on the same device,
     shallow and deep: mean KL no higher than llama.cpp's within an uncertainty
     small enough to tell, with the worst KL, the top-1 agreement and the
     perplexity beside it. `crates/infr-llama/tests/int8_prefill_accuracy.rs`
     has the start of it, Vulkan prefill at 512 tokens for one switch; compare
     its "dumped" rows with llama.cpp's. What it lacks is in
     [`real-text-accuracy-gate`](../backlog/real-text-accuracy-gate.md), and
     until that exists the owner decides on the figures. Where llama.cpp cannot
     run the model, the owner decides on the figures.

  A kernel that rounds more than today's may become a default once it passes all
  three, an int8 kernel in place of a float one included. The change states what
  moved and by how much. Fast and wrong is not an option.

- Performance comes next, ahead of everything else in improvement work. Where a
  change fails a gate, take the accuracy, then look for a way to win the speed
  back without giving it up. An accuracy gap that exists today is a defect to
  investigate and close, not a cost that was accepted.
- **Between two settings that pass (owner, 2027-01-02):** where both pass the
  three gates and differ in how much they round, such as the ratio at which an
  activation block is split, the more exact one wins if it costs less than 3% of
  the speed. Measure both: the accuracy over every gate model, against the f32
  reference, and the speed of prefill and decode. At 3% or more the faster one
  stays, and its docs hold the figures. A tolerance test cannot make this
  choice, since it passes either setting.
- Depth outweighs shallow work. A performance change that makes shallow prefill
  or decode (short prompts, small KV depth) slower is acceptable when it makes
  long or deep prefill and decode (long prompts, deep KV) faster: coding agents
  run at depth, and that is where speed matters most. Take wins where they are:
  a change that matches at depth (within the run-to-run spread) and is faster
  shallow is accepted too. Measure both ends, state the trade-off in the change,
  and keep the accuracy rule above.
- Keep a correct kernel even when it is not faster on the devices we have. A
  kernel that passes its accuracy checks (bit identity, or the three gates)
  lands behind its tuning parameter, off by default where it does not win, so
  users on hardware we do not have can try it and report back. Record what was
  measured and on which devices in the parameter's docs; the backlog holds only
  what is still open. A kernel is removed only once the hardware it could serve
  is well covered and it is known for a fact to be of no use there.
- Keep an experimental kernel we plan to revisit or keep developing, even when
  it fails its accuracy checks today. It is marked experimental by name (see
  Naming), lands off by default behind its tuning parameter, and no row in
  `table.toml` may select it: a user reaches it only by choosing it explicitly.
  Its parameter's docs say it is experimental, what it fails and by how much, on
  which devices; a backlog entry names the planned work and what it would
  change. When that work is dropped, the kernel is removed with its entry. When
  it passes its checks, it loses the prefix and becomes an ordinary kernel under
  the rule above.
- Make kernel shapes and tiers tunable per hardware. Every new GPU kernel
  variant, tile geometry, split-K / chunking policy, or dispatch threshold must
  be exposed through `crates/infr-vulkan/src/tuning/` (`families/` +
  `table.toml` + `.toml` fixture snapshots + `docs/config.md`,
  `docs/kernel-tuning.md` / `docs/kernel-tuning/` and `infr.example.toml`)
  rather than hardcoded to one device class. Keep safe defaults for untested
  GPUs and enable hardware-specific shapes via device or class rows in
  `table.toml` once verified and measured on that hardware.
- Promote cross-tier tuning wins to defaults. When a tuning parameter is
  measured as a win on both slow GPUs (such as integrated GPUs or entry-level
  discrete cards) and fast discrete GPUs (such as the RX 7900 XTX), it scales
  across hardware classes and should have its default flipped in
  `crates/infr-vulkan/src/tuning/families/` rather than staying opt-in per
  device. Remove now-redundant opt-in rows from `table.toml` and keep explicit
  overrides only for hardware where the parameter was measured to lose or must
  stay off.
- Run a targeted perf check on direct perf changes before setting them as
  default. Even when a full-matrix sweep is deferred to the end of a wave, any
  direct performance change (a new kernel, fusion, or tuning parameter whose
  default is being raised or enabled) may run a short targeted ABBA check on its
  affected shape(s) before flipping the default, so defaults are always backed
  by measurement rather than left unverified or deferred indefinitely.
- Only hardware-accelerated compute and math features belong in `Capabilities`.
  Mark a Vulkan compute or math feature (`i8_dot`, `f16`, `bf16`, `f8`,
  cooperative matrix, etc.) as available in `Capabilities` only when the driver
  reports it as hardware-accelerated — never treat a software-emulated driver
  extension (such as `VK_KHR_shader_integer_dot_product` when
  `integerDotProduct4x8BitPackedSignedAccelerated` is false) as available,
  because emulated paths are slower than native float.
- Speed is not given up for cleaner or more convenient code (owner, 2026-12-22).
  A converted or refactored hot path becomes the default only once it is shown
  no slower than what it replaces, on each driver.
- Which subgroup width a card and driver runs is decided by measurement: the
  hardware's own width by default, and a `table.toml` row where another native
  width is faster. Never an emulated width.
- When a GPU built-in (`exp`, `tanh`) is a source of error, report its per-op
  error, its share of the gap and what a precise version costs. The owner
  chooses between modelling it in the emulation and changing the kernel.
- Do not shy away from a large refactor when it is worth it for correctness, for
  performance, or for both. Say what it buys, and verify it: a test that can
  fail for correctness, a measurement for performance.
- New model families and planned features are in scope, in the order above.
  Support recent models people will actually run; an older or less useful family
  gets support only when it is genuinely little work. The reference for a port
  is the llama.cpp checkout at `ref/llama.cpp` (gitignored: clone
  https://github.com/ggml-org/llama.cpp there), and for Prism ML Bonsai models
  (ternary/1-bit formats, `Q2_0`/`PQ2_0`/`PTQ1_0`, Bonsai 2/2.5) the fork at
  `ref/llama.cpp-bonsai` (gitignored: clone
  https://github.com/PrismML-Eng/llama.cpp there). Performance comparisons for
  Bonsai models must always use `llama-bench` built from `ref/llama.cpp-bonsai`
  as the baseline — never upstream `ref/llama.cpp` — because the fork carries
  better overall Bonsai support, and every run record names the fork and commit.
  For what llama.cpp does not cover, the references sit beside it in the same
  gitignored `ref/` directory, each a shallow clone of the upstream repository:
  `ref/transformers` (https://github.com/huggingface/transformers: Hugging Face
  safetensors directories, configs, tokenizers, FP8 / GPTQ / AWQ),
  `ref/diffusers` (https://github.com/huggingface/diffusers: image generation
  pipelines, FLUX.2), `ref/mlx` and `ref/mlx-lm`
  (https://github.com/ml-explore/mlx, https://github.com/ml-explore/mlx-lm: MLX
  quantized formats), `ref/exllamav3`
  (https://github.com/turboderp-org/exllamav3: EXL3) and
  `ref/stable-diffusion.cpp` (https://github.com/leejet/stable-diffusion.cpp:
  FLUX GGUF layouts). The plans
  ([`docs/plan/image-input.md`](../plan/image-input.md),
  [`docs/plan/image-generation.md`](../plan/image-generation.md),
  [`docs/plan/model-formats.md`](../plan/model-formats.md)) say which slice uses
  which. [`docs/internals/model-formats.md`](../internals/model-formats.md):
  before changing how a model file is read.
  [`docs/internals/vulkan-memory.md`](../internals/vulkan-memory.md): before
  changing how Vulkan memory is allocated or recycled. `ref/.venv` is the Python
  environment that runs them as oracles;
  [`docs/testing/reference-implementations.md`](../testing/reference-implementations.md)
  says how to recreate it.
- A reference is used only under a licence compatible with infr's MIT licence:
  MIT, BSD or Apache-2.0, checked before it is cloned and recorded in the
  README's Acknowledgments. Reading a reference and writing our own code is the
  norm. Code transcribed from an Apache-2.0 source (`transformers`, `diffusers`)
  keeps its copyright and licence notice where it lands, as that licence
  requires. A GPL or unlicensed source is not used as a reference.
- Streaming is a standing goal: disk to DRAM to VRAM, so that any model size
  runs on any hardware. That includes the cache eviction logic in every tier,
  which should be as fast as it can be made.
- `infr bench`'s default workload stays llama-bench compatible:
  `rand() % n_vocab` ids for prefill, the depth fill and decode, as llama-bench
  does, so numbers compare directly. Real text in and the model's own decoded
  tokens out is an opt-in mode. DiffusionGemma is the exception: its sampler
  needs real text, so its default is fixed chat prompts
  ([`diffusion-gemma.md`](../models/diffusion-gemma.md#benchmarking)).
- No backward compatibility before 1.0, for a removal as much as a rename. A
  change may rename or remove a config key, `INFR_*` variable, CLI flag, tuning
  parameter, public API or file format outright: no alias, deprecated path or
  fallback. Remove it, update every caller, test and doc that used it, and give
  it a `Breaking` entry for the changelog.

## Naming

infr's own, beside the organisation's "Naming" rules:

- **Shaders:** a kernel is `<op>.comp`, a shared include `<topic>.glsl`. A
  kernel name is the op followed by its variant suffixes
  (`native_gemm_warp_bf16`, `attn_flash_warp_bm32`, `attn_nc_fa_hd128_g2`,
  `_bda`, `_pvfull`). Use `attn_` (not `attention_`) for attention kernels, and
  prefer the canonical lowercase dtype spelling for quant suffixes (`q4_k`,
  `q2_0`).
- **Experimental kernels:** besides the kernel name, the tuning value that
  selects it starts with `exp_` (`exp_native_gemv_kq_warp_i8_q4k`,
  `gemv.kq_warp_act = "exp_int8"`), so a log, a profile or a config shows at a
  glance that an experimental kernel ran. A switch whose only effect is to turn
  an experimental kernel on is named `exp_` itself (`gemv.exp_foo = true`), so
  the tuning tests that refuse `exp_` values and parameters cover it too.
- **Settings:** a tuning parameter is `family.param` (`gemm.kq_fma`,
  `attn_nc_fa.gqa_heads`), with `@format` for a per-format value
  (`mmv_mw.decode_int8@q4_k`); a config key is a dotted path
  (`kernels.cpu.packed_tile`); an environment variable is `INFR_` plus upper
  snake case (`INFR_DEV`).
- **Environment variables, no exceptions:** the prefix is `INFR_`, on every
  variable the project reads, a bench script, a build script and a one-off
  experiment included (`INFR_UMA_PROBE_MIB`, not `UMA_PROBE_MIB`). A temporary
  variable is still a name someone types and greps for. Only variables another
  tool owns keep their own names (`CARGO_*`, `OUT_DIR`, `RUSTC`, `HOME`,
  `XDG_*`, `HF_HOME`, `HF_TOKEN`, `RAYON_NUM_THREADS`, `CI`). A runtime knob is
  read through the config layer (`config/env.rs`, listed in `config::manifest`'s
  `KEYS`); a test or probe knob read straight from the environment is listed in
  `NOT_MIGRATED` with its reason and in the env-read guard's `FIXTURE_KEYS`
  (`config/tests.rs`). Never route around those guards with an unprefixed name
  or a name kept in a constant. Before committing, grep the change for
  `env::var`, `env_usize`, `env!` and `option_env!` and check every name it
  adds.
- **Branches:** the `<machine>` of `<machine>/<slice>` may be a vendor
  (`rdna4-linux/…`, `intel/…`, `nvidia/…`).

## File size

infr's own, beside the organisation's "File size" and "Splitting is a move"
rules:

- **Tests:** infr's own style is `<module>_tests.rs`. An inline test module that
  outgrows its file moves out, declared with
  `#[cfg(test)] #[path = "…"] mod tests;` so no test path changes: the moved
  module keeps its existing name (`mod tests`, or `mod logits_tests` and so on).
  A module with a directory keeps them in `<module>/<module>_tests.rs`
  (`adapter/adapter_tests.rs`); one without a directory in a sibling
  `<module>_tests.rs` (`seam/logits_tests.rs`); a crate root's go to
  `src/lib_tests.rs` or `src/main_tests.rs`. A crate-level test-only module
  (`kq_gemm_tests.rs`) is a plain `#[cfg(test)] mod`.
- **`infr-llama/src/config/`** holds no test file named `tests.rs`: two scans in
  `infr-core/src/config/tests.rs` skip any path ending `config/tests.rs`, so
  such a file would go unread.
- **Exempt here, by decision:** `infr-core/src/iquant_grids.rs` (lookup tables),
  `infr-core/src/graph/op.rs` (`Op` stays one enum), the declarative tables
  `tolerance/known_defects/defects.rs` and `precision_table.rs`, and
  `infr-vulkan/shaders/native_decode.glsl` (one block per format, a build reads
  one).
- **Functions:** a match over `Op` with arms that share state gets a context
  struct before the function is split.
- **Shaders:** a variant is built with defines (`-DINT8`), never as a copied
  file: copies drift, and a fix lands in one and not the other. An experimental
  variant does too, with its own `exp_` names and its own `.glsl` include for
  what only it uses. A split body moves the shared code into a `<topic>.glsl`
  include.
- **Moves and splits (code, docs, and data):** the "Splitting is a move" rule in
  [`AGENTS.md`](../../AGENTS.md) applies to every move or split of code, docs,
  and generated snapshot or data files. Use `git mv` to move or rename files and
  directories, and use the project's own generator (for example
  `INFR_TEST_TOKENS_UPDATE=1`) or a deterministic script to move or split lines
  of code, docs, or data — never retype code or values by hand.
- **Splitting existing code is a move.** A move can still change behaviour, so a
  review checks these by name:
  - **Profiler sites.** `infr_prof::instrument` names a site by
    `module_path!()`, so a moved function's name changes, and an `impl` block
    carrying `#[cfg_attr(feature = "profile", infr_prof::instrument)]` that is
    split across modules loses instrumentation unless each new block carries the
    attribute. Update the `docs/perf/` text that names a moved site.
  - **Source scanners.** Tests that read source files by path must still see
    what they saw before, and the commit shows it: `recorder_source_files`
    (`infr-vulkan/src/precision_tests.rs`, which reads `recorder.rs` and the
    top-level `recorder/*.rs` files, skips `_tests` stems, and fails on a method
    head its `method_head` parser does not read), the raw-end allowlist in
    `infr-vulkan/src/lib_tests/staging.rs`, `no_platform_libm` and
    `no_bare_print` (`infr-core/tests/`, the latter with its per-file report and
    harness lists), and the config env and key scans
    (`infr-core/src/config/tests.rs`).
  - **Test inventory.** Compare
    `cargo nextest list --workspace --run-ignored all` before and after: the
    same tests by name, unless the move renames paths on purpose, in which case
    list the renames and update every exact-name filter (`ci.yml`'s `test(=…)`).
  - **The diff.**
    `git diff --color-moved=dimmed-zebra --color-moved-ws=allow-indentation-change`
    shows the moved lines apart from the rest. A moved test module loses one
    indent level: dedent the old block mechanically, run rustfmt on both sides,
    and the two must be identical.
