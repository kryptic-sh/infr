# Paging optimizations found by review, measured but not built

2026-08-04.

**Tag:** paging review 2026-08-04 · **Blocked on:** nothing; each is scoped out
of the slice that found it

A read of the whole paging path (DISK `blockio`, DRAM `hostpager`, VRAM
`infr-vulkan::pager`, the CPU `paged` pools and the seam placement) against the
counters `INFR_PAGER_STATS` reports. What follows is what it left open.

- **Auto-sizing: macOS and Windows not benchmarked, Linux figure from the old
  rule.** The probe arms and the rule are in `docs/internals/disk-streaming.md`
  §4.1. The macOS and Windows arms are only checked for plausible figures (the
  `*_live_probe_is_plausible` tests, which pass on CI's macOS and Windows legs);
  neither has been benchmarked against a cap. The Linux 7.44 GB / 0.38 t/s
  figure (`docs/internals/disk-streaming.md`, §10) was taken under the old rule
  and was not re-measured; under an 8 GB cap the new rule takes about half as
  much, for the Vulkan tiers too.
- **The unified-memory path's sizing is unverified.** An iGPU/APU streams
  `DISK → GPU-accessible RAM` with no host cache (`HostPager::stream_only`,
  selected by `DeviceCaps::unified_memory`). The mechanism, its coverage on a
  discrete GPU and the selection are recorded in
  `docs/internals/disk-streaming.md`, "4.0 Unified memory has TWO tiers, not
  three". What is NOT covered is the sizing: nothing sizes `paging.cache` (which
  on such parts comes out of shared RAM) against HOST memory the way
  `paging.dram` is. Left: the feature (a host-memory term in the arena sizing).
  Metal has no pager until phase 4, so it inherits none of this yet.
- **Layer-major prefill: where it does not reach.** Recorded in
  `docs/internals/disk-streaming.md`, "Prefill order decides what a sweep
  costs". The residue:
  - **The remaining gap to the single-chunk arm is HOST cost, not I/O.** Same
    6.31 GB read as the single-chunk arm, but 779.9 t/s against its 1049.6:
    layer-major builds and compiles a graph per (layer, chunk) — 40 x 4 here —
    where the one-chunk arm builds one. `build_graph` re-declares every weight
    handle for the whole model on each call and `alloc_scratch` re-allocates the
    whole Internal set per execute, so both scale with the dispatch count. A
    per-(layer, batch-shape) plan cache, or a span band wider than one layer, is
    the obvious next lever; neither was tried.
  - **The activation reserve is priced at the FULL context, not the prompt.**
    `layer_major_act_bytes` reserves `ctx * n_embd` f32 out of the streaming
    budget (`dense_stream_budget_at`) because those buffers are allocated
    mid-prefill and the arenas are sized before any prompt arrives. A session
    that never fills its window holds that back for nothing — at ctx 32k /
    n_embd 5120 it is 671 MB of arena. Sizing it against a per-request prompt
    length, or reserving in bands, needs the budget to be re-decidable after
    load, which it is not today.
  - **Only the dense Vulkan path, and DeepSeek V4 on the CPU's host arena**
    (since 2026-11-17, `Backend::host_streams`; §
    [`cpu-expert-paging-left`](cpu-expert-paging-left.md)). Vulkan's MoE expert
    paging, MTP, Metal and every other family on the CPU keep chunk-major: the
    gate is `Backend::dense_paged` (or `host_streams` with
    `seam::host_layer_major`), and the E2B arch is refused by
    `layer_major_prefill`'s `spannable` arm (its `per_layer_inp` is
    prologue-built and a later span cannot see it). A paged MoE prefill has the
    same `ceil(P/ubatch)` structure and was never swept; whether the expert
    cache's locality makes it the same win is unknown.
  - **Not measured: more than one prompt length, and any model but this one.**
    The sweep is P=4096 on one dense model, one drive, one GPU. The claim that
    the ratio grows with prompt length is arithmetic (`ceil(P/ubatch)` sweeps
    become one), not an observation.
  - **`Capabilities::graph_input_inplace` is answered, not tested, for Metal.**
    It is set true there on the strength of `infr_core::exec::writes_back` being
    shared with the CPU interpreter — read, not run. Nothing on Metal takes the
    layer-major path today (its backend hosts no dense pager), so the flag is
    inert there until something forces it on.

- **The dense session mutex spans the disk read.** `stage_dense_linear`
  (`infr-vulkan/src/adapter/paged_stream.rs`) holds `be_.dense_pager().lock()`
  across `DensePagerSession::stage`, which reaches `HostPager::fill` and blocks
  on I/O. Irrelevant to `bench` (one sequence), but under
  `infr serve --parallel N` every sequence serializes on every other sequence's
  disk reads. Related to the `--parallel` sizing gap recorded in
  [`tiered-paging-phase4-5`](tiered-paging-phase4-5.md) but a distinct problem:
  that one is about arena capacity, this one is about lock hold time.

- **The GPU-side cost of an eviction was never measured:** the LUT write, the
  ring rotation, and whether the uploads of one batch of misses go together.

Paged MoE prefill is planned in
[paged-moe-staging](../plan/paged-moe-staging.md).
