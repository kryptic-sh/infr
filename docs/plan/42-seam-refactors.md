# 42 — Seams the unified runner outgrew

**Status:** planned 2026-12-21 on the owner's request ("refactors that are
sorely needed, mainly older seams that need to adapt to the new way we use
them"). Not started. The owner put these refactors, with the accuracy and
performance work, ahead of new model support (2026-12-21). Its companion, plan
43, splits the large files; "Sequencing with plan 43" orders the two.

## Why

infr runs every architecture through one seam: a graph built in
`crates/infr-llama/src/seam/` and executed by the CPU, Vulkan and Metal
backends. The interfaces around that seam grew one parameter, one backend copy
or one side door at a time, and some still describe the engine that came before
it:

- **Wrong-buffer bugs the compiler cannot catch.**
  `seam::runner::generate_dense_backend` and `generate_dense_backend_bound` take
  long runs of positional `Option` arguments, and `verify`, `logits_out` and
  `h_out` share one type (`Option<&mut Vec<f32>>`). Swapping two compiles and
  fills the wrong buffer. Most call sites are runs of `None,`.
- **Copies that drift.** The DiffusionGemma session exists once per backend, the
  parked MTP gate is copied in each chat backend, the sampler's bounded top-k
  arithmetic is copied between the host sampler, the CPU `Op::Sample` and a
  Vulkan test's host model, and GGML block sizes are restated beside
  `infr_core::decode_spec`. Only comments keep each set in step.
- **A side door around the graph.** `Backend::eb_sample_reduce` is an op only
  Vulkan implements, outside compile and execute, so the CPU reference cannot
  check it and Metal falls back to full logits.
- **A trait shaped by one backend.** Most of `infr_core::Backend`'s methods that
  only Vulkan overrides are memory and paging hooks.
- **Dead paths and stale docs.** A Metal mode of `CpuDenseChat` no build can
  reach, a BDA capability read only by a debug assertion and a test, a second
  qwen35 metadata parse nothing calls, a crate (`infr-engine`) that only
  re-exports `infr-chat`, and doc comments naming types (`ChatSession`,
  `Llama::set_sampling`) that no longer exist.

The survey that found these (2026-12-21, read only) found nothing left of ROCm,
no pre-BDA weight fallback, no `#[allow(dead_code)]` outside tests hiding dead
code, and every `NOT_MIGRATED` variable still read.

## Rules for every slice

- **One slice, one coder, one reviewer**, as AGENTS.md "How work is run" says.
- **Behaviour does not change** unless the slice says it does. A slice that
  changes what is computed shows it is bit-identical (greedy token stream and
  logits on a fixed prompt, before and after, on the CPU and on the RX 7900 XTX)
  or passes the tolerance gate on every model it reaches.
- **Moves land apart from changes**, in their own commits.
- **A removed or changed public item is a `Breaking` entry** in `CHANGELOG.md`;
  a changed behaviour is `Changed`. There is no backward compatibility before
  1.0, so no alias or deprecated path is kept.
- **`cfg` arms.** Code under `feature = "mutations"` is checked with
  `cargo clippy --workspace --all-targets --features infr-llama/mutations` and
  the mutations tests. `target_os = "macos"` arms: the Apple-target clippy from
  AGENTS.md locally where it covers the crate (it does not cover `infr-llama` or
  `infr-cli`), and CI's macOS leg; a slice that edits them waits for that leg's
  verdict before the next slice touches the same code.
- **Shared files are sequenced** (AGENTS.md "Work across machines"): before a
  slice edits a file another session has open work in, the orchestrator asks
  that session to land or park it, the slice lands, and the session rebases.

## Slices, in build order

### R1 — Stale docs that name the old engine

Docs and comments only. Every mention of `ChatSession`, `generate_moe`,
`Llama::set_sampling` and the "bespoke `Llama`" (a grep finds them in `chat/`,
`seam/`, `sampling.rs` and `tests/cpu_backend.rs`); the doc comment in
`adapter.rs` that describes a QkNormRope peephole and is now attached to
`type ScratchPool`; and "the bespoke path" in `adapter.rs` and `runner.rs`. Each
comment is rewritten to what the code does now, or removed.

**Verified by:** `cargo doc` with `-D warnings`; a grep for each removed name
coming back empty.

### R2 — Dead code

Each item is checked to have no caller first, and removed with its docs.

- **`CpuDenseChat`'s Metal mode** (its `metal` field and `new_metal`). Its only
  caller is the non-macOS arm of `build_chat_model` in `infr-cli`, which always
  answers "only available on macOS"; macOS uses `MetalSeamChat`. The non-macOS
  arm of `DiffusionGemmaChat::new_metal` is the same dead path. Both are refused
  at backend selection instead, with the same message. `Breaking` for the
  removed constructors; `Changed` for where the refusal happens.
- **`Capabilities::buffer_device_address`.** Read only by a `debug_assert!` in
  `DensePager::new` and by `tests/moe_id_gemv_real_dims.rs`; Vulkan refuses a
  device without BDA before either runs. The field, those two reads and the
  `has_bda` branches in device setup after the refusal go. `Breaking`.
- **`qwen35.rs`'s `Cfg`, `render_chat`, `render_chat_messages` and
  `is_qwen35`.** Called only from that file's tests; every real caller uses
  `SeamModel::render_chat`. Its eos/bos refusal test moves onto `SeamModel`. The
  same commit deletes `B-PR-AUDIT-2026-11-26`'s bullet about
  `qwen35::Cfg::from_gguf`. `Breaking`.
- **`Chat`'s `'a` lifetime** (`Box<dyn ChatModel + 'a>` in `chat/mod.rs`). It
  was for the old borrowed `ChatSession`; every `ChatModel` impl now owns its
  model, so the lifetime and its parameter on `Chat` go. `Breaking`.
- **`kv.rs`**, which holds only `MoeConfig`: the type moves to where plan 43's
  `config.rs` split puts the MoE reader (M12), or to `config.rs` if R2 lands
  first, and M12 carries it.

**Verified by:** the full gate; the macOS leg for the Metal refusal.

### R3 — Retire `infr-engine`

`crates/infr-engine/src/lib.rs` only re-exports `infr_chat`, its own doc says
there is no engine seam left, and its manifest declares dependencies it does not
use.

- Rewrite every `infr_engine::` import to `infr_chat::`.
- Remove the crate from the workspace members and the workspace dependency
  table, the `infr-cli` and `infr-server` manifests, the publish list and the
  comment that names it in `ci.yml`, `docs/architecture.md`, the module docs of
  `infr-server` and `infr-chat` that mention it, and `B196`'s list of crates in
  `docs/backlog.md`.
- `Breaking`: the crate is no longer published; its released versions stay on
  crates.io.

**Verified by:** the compiler; the full gate; `cargo publish --dry-run` (or
`cargo package`) for `infr-server` and `infr-cli` locally before pushing, since
the release job runs only on a tag.

### R4 — `ForwardJob`: one struct for the runner's optional inputs and outputs

Replace the positional `Option` arguments of `generate_dense_backend` and
`generate_dense_backend_bound` with one `ForwardJob` struct with `Default` and
named fields. That covers the grammar constraint, `verify`, `verify_ids`,
`logits_out`, `h_out`, the denoise request and the request context, and
`_bound`'s `prefill_logits`, `route` and `prebound`. Every call site names what
it fills. The `verify_*` wrappers in `seam/mod.rs` and the DiffusionGemma
sessions shrink to the fields they set.

Behaviour unchanged. This goes before plan 43's runner split (M5), so the pieces
that split extracts take one struct.

**Verified by:** the compiler; `cpu_backend.rs`, `seam_op_parity` and the
mutations tests; the tolerance gate on the XTX on one dense, one qwen35 and one
DiffusionGemma model (a wrong field fills the wrong buffer, which those catch);
a greedy-stream bit-identity check on the same models.

### R5 — One DiffusionGemma session

Replace `DiffusionGemma{Cpu,Vulkan,Metal}Session` (`seam/model.rs`), the
`DiffusionSession` trait with its forwarding impls (`diffusion.rs`) and the
`DiffusionSess` enum (`chat/diffusion.rs`) with one generic
`DiffusionGemmaSession<B, X>`, on the pattern of the existing generic
`DenseSession<B, X>`. The copies differ in the backend type, the weight binder,
and Vulkan's placement pins and pager stats.

- The entropy-bound `u` stays `Option<&[f32]>` and is passed only where the
  backend reduces it (Vulkan). Passing it on the CPU and Metal would compute the
  same output but add an upload and three readback buffers per denoise step.
- `gpu_seam_matches_cpu_diffusion_gemma_denoise` calls the Vulkan `denoise` with
  `u: None` directly; that call keeps working.
- `Breaking`: the per-backend session types are public (`seam::model`,
  `diffusion`).

**Verified by:** `gpu_seam_matches_cpu_diffusion_gemma_denoise` and the
DiffusionGemma cases in `cpu_backend.rs` on the XTX and CPU; bit-identity of the
Vulkan and CPU denoise streams before and after. The Metal arm is only
compile-checked, by the macOS leg; CI runs no DiffusionGemma model.

### R6 — One MTP gate

The MTP branch with `wants_mtp`, `mtp_head` and `mtp_checked` is copied in
`chat/vulkan.rs` and `chat/metal.rs`, and the branch again in `chat/cpu.rs`. One
`MtpGate` helper holds it, so unparking MTP (`B-MTP-UNPARK`) touches one place.
The path stays parked. Cheap, and low value until MTP is unparked: it goes last
in the small slices and is the first dropped if time is short.

**Verified by:** a new unit test of the gate's memoisation (checked once, the
head cached), shown to fail on a broken gate; the `chat/mod.rs` and CLI chat
tests; the macOS leg.

### R7 — One bounded top-k sampler core

The host sampler (`sampling::truncated_softmax` and `sample_logits`), the CPU
`Op::Sample` (`infr_cpu::sample_token`) and the Vulkan test's `host_sample`
agree only on the bounded top-k path the GPU sampler is gated to (`k` below the
vocabulary, no `min_p`). The host sampler also has a `min_p` cut, an index-order
full-vocabulary path for `top_k == 0`, an index-order support for `top_p >= 1`
and a zero-draw argmax; `sample_token` sorts the whole vocabulary instead.

Move only the shared bounded top-k core (select, softmax, nucleus, draw) into
one `infr_core` function that all three call. Each caller keeps its other paths
as they are. Behaviour unchanged.

**Verified by:** `sample_topk_matches_host`, `sample_f32_matches_cpu` and the
`sample_token_*` tests; a fixed-seed sweep showing the three callers' outputs
bit-identical before and after, over `top_k` in and out of the bound,
`top_k = 0`, `top_p` below and at 1, and `min_p` set.

### R8 — Every block size from `decode_spec`

- `infr-cpu/src/repack.rs` hard-codes the Q4_K and Q5_K block sizes.
- `infr-testkit/src/gguf.rs` keeps a reverse dtype-to-GGML-id table mirroring
  `infr-gguf`'s `ggml_type_to_dtype`.
- `infr-gguf`'s `dequant_codebook` repeats each format's block size per arm, and
  `is_quant` / `has_factored_form` list the same formats twice. These are
  `B-GGUF-REVIEW-2026-12-21`'s nits; this slice deletes them from that entry.

All read `decode_spec::block_layout` or one shared table instead. If the
`infr-gguf` signatures change (they are public), `Breaking`.

**Verified by:** the dequant and repack tests; a new test that every GGML id
round-trips through both directions, shown to fail with one entry broken.

### R9 — The entropy-bound sample becomes an `Op`

Replace `Backend::eb_sample_reduce` with an op every backend runs through
compile and execute. The CPU implementation becomes its reference; the existing
Vulkan kernel is held to it by the tolerance harness. Metal implements it, or
keeps its full-logits fallback as an explicit lowering of the op; it never
refuses, since DiffusionGemma runs on Metal through that fallback today.

Changes how DiffusionGemma samples on the CPU (through the op): `Changed`, and
`Breaking` for the new `Op` variant and the removed trait method.

**Verified by:** a seam op-parity case for the new op; the DiffusionGemma
tolerance and denoise tests on the XTX; bit-identity of the Vulkan and CPU
denoise streams before and after; the macOS leg for the Metal lowering.

### R10 — Group the Vulkan-only memory hooks

Design first, in this file, before code. The `Backend` methods only Vulkan
overrides that are memory and paging hooks (`kv_spill_armed`,
`device_alloc_room`, `release_reclaimable`, `live_budget`, the MoE and dense
pager hooks, `copy_kv_prefix` and the rest; not `moe_experts_int8`,
`max_decode_chain` or `eb_sample_reduce`, which are not memory hooks) move
behind one `fn memory(&self) -> Option<&dyn DeviceMemory>`. The design step
lists each method's callers, which the survey did not check, says what a caller
does on a backend that returns `None`, and covers every implementor: the test
mocks that override a memory hook (`Hooked<H>`, `RoomOnly`, `RoomCpuBackend`,
`CountKv`, `FailingKvCopyBackend`, `FailingSeedBackend`, `SpyCpu`,
`HostReadAudit`, `ClassedCpu`; a grep of the hooks' names finds them all) and
the multi-GPU wrappers (`TensorParallelBackend`, `ExpertParallelBackend`,
`PipelineBackend`). `Breaking`.

**Verified by:** `vram_limit_tests.rs`, the placement and paging tests, and the
multi-GPU tests.

### R11 — Generate the SPIR-V accessors

`infr-vulkan/src/gemm.rs` holds hundreds of hand-written
`fn x_spv() -> &'static [u32]` accessors with the same body, mirroring the
`builds` table in `build.rs`, which already generates `built_stems.rs` and
`native_gemm_map.rs`. Generate those accessors too; the few with another shape
(`native_idm_f16_coopvec_spv` returns a tuple) stay hand-written. It makes
`B-SHADER-NAMING-CLEANUP` a one-place rename. Done with plan 43's `build.rs`
split (M9).

**Verified by:** the build (a missing stem fails it); the generated accessors
diffed against the hand-written ones before those are deleted: same names, same
stems.

## Sequencing with plan 43

- R1 to R3 first: small and independent of the splits.
- Plan 43's M0 (tests out of the large files) before R4, so R4's diff is not
  buried in test code.
- R4 before M5 (the runner) and M6 (`seam/mod.rs`).
- R5 before M7 (`seam/model.rs`).
- R11 with M9 (`build.rs` and `gemm.rs`).
- R9 and R10 after M3, M4 and M8, so they edit the split files (R9 adds an `Op`
  arm to all three executors M4 splits), and R9 after M5, since it edits the
  runner's denoise branch.

## Not in this plan

- **Serve request handling in the CLI.** About a thousand lines of it
  (`SeamGenerator`, `run_prepared`, the forced-tool fallback, constraint retry,
  the logprob resolution) live in `infr-cli/src/main.rs`. Moving it into
  `infr-server` would make the server crate depend on `infr-llama` and the GPU
  crates, which its crate doc rules out; moving it into `infr-llama` would need
  `infr-llama` to depend on `infr-server`, where `ChatGenerator` lives. It stays
  in the CLI crate and becomes its own module there in plan 43's M10.
- **The two speculative decoders** (the Metal draft-model `SpecMetalChat` and
  the parked MTP) share `spec_accept` but not their drivers. Whether to unify
  them is a question for un-parking MTP; `B-MTP-UNPARK` carries it.
- **`OpDispatch` / `run_ops`** (`infr-core/src/exec.rs`) has one production
  implementation (Metal's); its module doc says why. It costs little and stays.
- **Accuracy workarounds** are `B-ACCURACY-HACKS-AFTER-PLAN-23`'s.

## Risks

- **R4 and R5 touch every generate path.** A slot or backend mix-up shows only
  on the GPU, which CI does not have: their gate runs on the XTX.
- **R9 changes the CPU's DiffusionGemma path**, and only CI's macOS leg compiles
  the Metal one.
- **Other sessions' branches** in `seam/` and `infr-vulkan`: handled by the
  sequencing rule above.
