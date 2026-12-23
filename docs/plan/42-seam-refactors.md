# 42 — Seams the unified runner outgrew

**Status:** planned 2026-12-21 on the owner's request ("refactors that are
sorely needed, mainly older seams that need to adapt to the new way we use
them"). R1 (`ec35bf31`), R2 (`e20bcead`), R3 (`b36ed9d6`), R4 and R5 are on
`main`. The owner put these refactors, with the accuracy and performance work,
ahead of new model support (2026-12-21). Its companion, plan 43, splits the
large files; "Sequencing with plan 43" orders the two.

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

### R10 — Group the device-memory hooks

Ten `Backend` methods that only Vulkan implements, and that make sense only
together, move behind a required
`fn memory(&self) -> Option<&dyn DeviceMemory>`. Behaviour and speed do not
change. `Breaking`. Line numbers are at `a55a0108`.

#### What moves and what stays

The trait has 36 methods (`infr-core/src/backend.rs:674`), 8 of them required.

Moves (today's default in brackets):

- `device_alloc_room` [`None`], as `alloc_room() -> u64`
- `device_reclaimable` [`None`], as `reclaimable() -> u64`
- `release_reclaimable` [nothing]
- `live_budget` [`false`]
- `post_kv_reserve` [`None`], as `u64`
- `activation_peak` [`None`], as `u64`
- `kv_spill_armed` [`false`]
- `set_kv_spill_reserve` [nothing]
- `moe_paged_layers` [empty]
- `promote_paged_moe_layer` [`Ok(())`]

The last two are here because their only trait caller, the promotion policy,
also needs the room, the live flag and the peak.

Stays:

- Required on every backend: `name`, `capabilities`, `alloc`, `upload`,
  `download`, `compile`, `execute`, `sync`.
- Implemented by more than Vulkan: `alloc_uninit`, `execute_chain`,
  `decode_replay_ready`, `weight_progress` and `kv_row_align` (Metal too);
  `op_phase` and `deltanet_strided` (the CPU too); `moe_experts_int8` and
  `copy_buffer` (the wrappers too).
- `host_streams`: only the CPU implements it.
- `copy_kv_prefix`: the default is a correct byte-prefix copy, and the wrappers
  override it. On `None` every caller would need its own copy.
- `kv_overflow_report`: the wrappers forward it to their ranks (`tp.rs:997`,
  `ep.rs:580`, `pipeline.rs:715`), and a rank can spill by itself
  (`alloc.rs:1076`). A wrapper has no memory to report but does have this report
  to make.
- `kv_alloc_cost`: read with `kv_row_align` as one value (`KvAlign::of`,
  `kv_size.rs:338`), and valid without a live room.
- `moe_paged`, `dense_paged`, `dense_holds_every_block`: execution state.
  `runner/decode.rs:290` reads them negated to admit decode replay, so
  `is_some_and` in place of `is_none_or` would turn replay off on Metal and only
  cost speed. The Vulkan adapter also calls the first two on its own type.
- `max_decode_chain`, `eb_sample_reduce`: not memory. R9 removes the second.

#### The trait

In a new `infr-core/src/backend/memory.rs`, with `PagedMoeLayer`; both are
re-exported from `backend`.

    pub trait DeviceMemory {
        fn alloc_room(&self) -> u64;
        fn reclaimable(&self) -> u64;
        fn release_reclaimable(&self);
        fn live_budget(&self) -> bool;
        fn post_kv_reserve(&self) -> u64;
        fn activation_peak(&self) -> u64;
        fn kv_spill_armed(&self) -> bool;
        fn set_kv_spill_reserve(&self, bytes: u64);
        fn moe_paged_layers(&self) -> Vec<PagedMoeLayer>;
        fn promote_paged_moe_layer(&self, layer: usize, buf_ids: &[usize])
            -> Result<()>;
    }

- **No default bodies**, so a backend with a room answers everything.
- **`Backend::memory` is required too.** A default of `None` would let the
  Vulkan backend or a wrapper lose every hook without a word. The cost is a
  one-line `None` in 13 implementors.
- **Object safe:** no generics or closures in any signature. The returned borrow
  is tied to `&self`. No `Send + Sync` bound: nothing stores it.
- **Room and reclaimable stay two methods.** Most refusals must read the bare
  room (`refuse_unallocatable_kv`'s doc), and `placement_room` already returns
  the pair.
- **`moe_paged_layers` does not replace `moe_paged`:** one lists candidates, the
  other says whether a pager session exists.
- **Name:** `infr_server::DeviceMemory` is an unrelated struct. The CLI writes
  that one with its full path, so they do not clash.

#### Callers

Paths are under `infr-llama/src/seam/`. "Today" is a backend with the defaults:
the CPU, Metal and the wrappers.

- `device_alloc_room`
  - `reclamp_ctx_with_host` (`kv_spill.rs:483`): the window is returned
    unchanged. `None`: the same early return.
  - `room_with_reclaimable`, `placement_room` (`placement.rs:953`, `963`): no
    room. Both take `&dyn DeviceMemory` and return plain numbers; callers map
    over `memory()`.
  - Cold init (`runner.rs:988`, test builds only): stays an `Option`.
- `device_reclaimable`: the same two helpers and `runner.rs:988`. Every
  production use already ends in `unwrap_or(0)`.
- `release_reclaimable`: `placement_room`, only when the cache can spill.
- `post_kv_reserve`: `backend_post_kv_reserve` (`placement.rs:972`), called from
  `kv_spill.rs:388`, `489` and `runner.rs:1075`, `1126`. Each is reached only
  with a room or an armed spill. The helper goes.
- `kv_spill_armed`
  - Through `dyn Backend`: `refuse_unhostable_forks_with_host`
    (`kv_spill.rs:374`), `reclamp_ctx_with_host` (`506`), cold init
    (`runner.rs:1043`). `None` is `false`.
  - On a `VulkanBackend`: `clamp_default_ctx`, `fit_explicit_ctx`,
    `refuse_explicit_ctx` (`model/ctx_fit.rs:116`, `321`, `378`) and
    `vulkan_moe_binder` (`binders/moe.rs:438`). They call the new trait
    directly, with no `Option`.
- `set_kv_spill_reserve`: cold init (`runner.rs:1130`) and its `RestoreReserve`
  guard (`1115`), only when armed. The guard holds a `&dyn DeviceMemory`.
- `live_budget`: `MoePromotion::load` (`moe_promote.rs:72`). `None` disarms.
- `activation_peak`: the over-reserve check (`runner/decode.rs:999`, skipped on
  `None`), `promote_moe_expert_layer` (`moe_promote.rs:149`), and the test
  `llc_sweep` (`infr-vulkan/src/llc.rs:1061`, `1073`).
- `moe_paged_layers`: `moe_promote.rs:70`, `150`, `164`. `None` reads as no
  layers.
- `promote_paged_moe_layer`: `moe_promote.rs:156`. Its default `Ok(())` would
  log a promotion that never happened; nothing reaches it today, and nothing can
  afterwards.

Defaults that carry a value, where a change could slip in:

- **`post_kv_reserve`:** `None` becomes `POST_KV_DEVICE_RESERVE` in the seam.
  Only mocks that report a room and no reserve reach it: `RoomOnly`,
  `RoomCpuBackend`, `Hooked`. The first two return the constant themselves; the
  constant stays.
- **`device_reclaimable`:** `None` is read as 0.
- **`activation_peak`:** `None` skips the check; 0 runs it and finds nothing.
  Only `RoomCpuBackend` moves from one to the other, and gains a debug line.
- **`kv_spill_armed`, `live_budget`:** `false`, which `None` must still mean.

#### Implementors

There are 17.

- `VulkanBackend` overrides all ten: `Some(self)`. The new impl goes in its own
  file and carries the `infr_prof::instrument` attribute.
- `CpuBackend`, `MetalBackend`: override none; `None`.
- `TensorParallelBackend`, `ExpertParallelBackend`, `PipelineBackend`: override
  none; `None`. They must not forward a rank's memory or merge several: either
  would start clamping contexts and holding spill reserves in multi-GPU runs.
  They keep forwarding `kv_overflow_report`.
- Test mocks that return `Some`:
  - `RoomOnly` (`seam_helper_tests/mod.rs:238`) overrides five of the ten:
    `Some(self)` when it has a room, else `None`.
  - `RoomCpuBackend` (`runner_tests/context.rs:673`) overrides the room only:
    `Some(self)`, with the other nine stated.
  - `Hooked<H>` (`runner_tests/harness.rs:347`) overrides the room, reclaimable,
    release and peak: returns the device's `memory()` whole. Its spill, reserve,
    live flag and paged-layer answers change from the defaults to the device's.
    Its tests need a GPU run for that reason.
- Mocks that override none of the ten, so `None`: `MockBackend` (`infr-core`),
  both `SpyCpu`, `HostReadAudit`, `ClassedCpu`, `CountKv`,
  `FailingKvCopyBackend`, `FailingSeedBackend`. `CountKv` forwards only hooks
  that stay.

#### Cost

None of the ten is called per token or per op. They run at cold init, when
forking, or at most a few times at the end of a generate call. There the change
adds one `Option` check and one virtual call beside a driver query or a lock.
The paging predicates the adapter reads per replayed token
(`adapter/exec.rs:53`) and per op (`646`) stay as they are.

#### Commits

1. **Tests first**, against today's trait, each shown to fail with its hook
   stubbed out.
2. **Add `DeviceMemory` and `Backend::memory`** in every implementor. Nothing
   calls it yet; the old methods stay.
3. **Convert the callers:** promotion, then the fit, the spill and cold init.
4. **Remove the ten methods** and update the docs and `CHANGELOG.md`. The
   compiler finds any caller left behind.

Tests that fail if a hook stops being read. These are from reading the tests;
none was mutated.

- `alloc_room`: `reclamp_only_shrinks_and_never_a_pinned_ctx`; on a GPU,
  `explicit_ctx_short_of_the_room_after_the_weights_is_refused`.
- `reclaimable`, `release_reclaimable`:
  `the_placement_room_is_read_after_the_release_where_the_cache_can_spill`, and
  the re-clamp and forks versions beside it.
- `post_kv_reserve`: `the_fit_holds_back_the_devices_post_kv_reserve`.
- `kv_spill_armed`: the armed `RoomOnly` tests in
  `seam_helper_tests/kv_spill.rs`; on a GPU,
  `a_spilled_ctx_fills_to_its_length_with_part_of_the_kv_on_host`.
- `set_kv_spill_reserve`: only on a GPU,
  `overflow_spills_a_second_slot_past_the_reserve`.

Missing today, to add in commit 1:

- **Spill reserve, no GPU:** `RoomCpuBackend`, armed and recording the calls,
  runs one cold init whose cache fits. Expect `0`, then the reserve.
- **Activation peak, no GPU:** the same mock reports a peak of `u64::MAX`. After
  one generation, `claim_act_over_reserve_report()` in that placement scope
  returns `false`, because the check already claimed it.
- **Live flag, paged layers and promotion, no GPU:** a mock with one paged layer
  whose room grows after `MoePromotion::load`. Expect `promote_moe_expert_layer`
  to promote that layer, and `load` to return `None` when the budget is not
  live. Today's tests cover only the pure functions, and the GPU promotion test
  calls the inherent method.
- **Vulkan, GPU:** the ten answers equal the backend's own figures. From commit
  2 it reads them through `memory()`.
- **Wrappers, GPU:** a one-device world of each wrapper reports no room and no
  armed spill; from commit 2, `memory()` is `None`.

CI has no GPU, so commits 2 to 4 also need `vram_limit_tests`,
`vram_fill_tests`, the `Hooked` tests and the paged-MoE tests run on a discrete
card, and the multi-GPU tests where two are present. The macOS leg checks
Metal's one line.

#### Is it worth it

Modestly.

- **Gain:** `Backend` drops from 36 methods to 27, and four `Option` returns
  become plain numbers. A backend that adds a room must answer the rest; Metal
  is the likely one (`B14` in the backlog). Today it could add
  `device_alloc_room` alone, compile, and silently get the generic reserve and
  no peak check.
- **Price:** a breaking change, 17 implementors touched, about ten functions
  converted, and longer mocks. It fixes no bug and speeds nothing up.
- **Moving the paging predicates too** adds adapter churn and the replay risk
  above, for no contract gained.
- **The smaller fallback** is to reorder the trait into headed groups and change
  no code. That gives a reader most of the benefit and enforces nothing.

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

Plan 43's "Build order and sequencing with plan 42" is the one order; this
repeats what it puts on this plan's slices.

- R1 to R5 are on `main`: small and independent of the splits.
- The owner's expedite: right after office-infr's `intel/int8-warp-gemv` lands,
  M2, M2t, M3, M4's adapter part and M3t (`recorder.rs` and `adapter.rs`) go
  ahead of the other splits, and ahead of R9 and R10, which edit those files.
- R11 with M9 (`build.rs` and `gemm.rs`).
- R8 before M21 (`infr-gguf/src/lib.rs`), which moves the `ggml_type_to_dtype`
  and block-size code R8 edits.
- M15 (`graph.rs`) before R9, which adds an `Op` arm.
- R9 and R10 after M3, M4 and M8, so they edit the split files (R9 adds an `Op`
  arm to all three executors M4 splits), and R9 after M5, since it edits the
  runner's denoise branch.
- M17 (`infr-vulkan`'s `pager.rs`) and the `vram_limit_tests` split of M13
  before R10.
- M18 (`mtp/mod.rs`) after R6.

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

- **R9 changes the CPU's DiffusionGemma path**, and only CI's macOS leg compiles
  the Metal one.
- **Other sessions' branches** in `seam/` and `infr-vulkan`: handled by the
  sequencing rule above.
