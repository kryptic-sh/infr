# Tiered weight paging — VRAM → DRAM → disk

Plan for running models that fit neither VRAM nor DRAM, by extending the
existing block pager into a **tiered** one whose bottom tier is the model file
itself, read by explicit positioned I/O rather than left to the OS page cache.

Status: **phases 0–3 landed and the tier now beats mmap on both backends** (CPU
2.06x at a 1.5 GB cap, Vulkan 2.17x on decode at an 8 GB cap with a 7 GB arena —
`docs/perf/results.md`), **and turns itself on when a model does not fit**
(§4.1) rather than waiting for a budget nobody could guess. Phase 4 is not
built; phase 5 is three levers in — the concurrent reader, the admission
doorkeeper, and auto-sizing. §5 lists what shipped; what did not is in
`backlog.md` § B35/B36, and §7 holds the questions still open, including whether
phase 4 should be attempted at all on a machine that cannot run it. Claims about
the tree name the file and symbol they came from. Numbers come from a command
that was run, not an estimate; the one worked example in §2 is labelled as
illustrative arithmetic, not a prediction.

## 1. What exists today

The residency machinery is already block-agnostic and already has two policies:

- `infr_core::pager::Pager` — pure host-side bookkeeping (`n_slots` slots, a
  `BlockId → slot` map, LRU order, batch epochs). No bytes, no device types.
  Three entry points: `touch` (recency/LRU, MoE decode), `touch_cold`
  (scan-resistant, prefill sweeps) and `schedule` (cyclic sweep: a stable
  resident prefix of `n_slots − 1` blocks, within `(n_slots − 1)/(n_blocks − 1)`
  misses per pass of Belady's optimum — dense layer streaming). `ring_bytes`
  prices the staging ring.
- `infr_vulkan::pager::GpuPager` — a `Pager` plus a VRAM slot arena (BDA), a
  device LUT, and uploads through a reused pinned staging ring.
  `MoePagerSession` drives it with `(layer, role, expert)` blocks;
  `DensePagerSession` drives it with per-layer weight-group blocks
  (`DenseSource`, `DensePoolSpec`).
- The **source of bytes** was zero-copy GGUF mmap views for both:
  `DenseSource::segments` was `Vec<Arc<dyn AsRef<[u8]> + Send + Sync>>`, built
  in the Vulkan binder (`infr-llama/src/seam/mod.rs`) by calling
  `Gguf::tensor_bytes_arc` once per component tensor. Phase 3 replaced that
  field with `DenseBytes`, and `ExpertSource::bytes` with `ExpertBytes`, whose
  second arm reads the host tier instead (§3.7).
- Placement is decided once per load in the seam: the MoE tier ladder, then the
  dense try-resident → smaller-ubatch → KV spill → stream ladder, priced against
  `Backend::device_alloc_room`.
- The CPU backend never copies weights: `CpuBuffer::Mapped(TensorBytes)` reads
  straight out of the mapping (`CpuBackend::map_weight`).
- The Metal backend has **no pager at all** and does not mmap: `alloc`/`upload`
  put every weight in a `StorageModeShared` `MTLBuffer`, i.e. wired anonymous
  memory. A model that exceeds RAM on Apple silicon cannot load at all today.

So the missing tier is exactly one: **below DRAM**. Above it, the policy layer
exists and is unit-tested.

### 1.1 What "DRAM tier" means today — and why it is not enough

Today the DRAM tier is the OS page cache, reached through the GGUF mmap
(`Gguf::open` maps the file and `madvise`s `WillNeed` + `HugePage`). That
already runs a model bigger than RAM — the kernel demand-pages it — so this
feature is **not** "make it possible". It is "make it not thrash":

1. **Wrong eviction policy.** The page cache is recency-based. A dense forward
   pass is a cyclic sweep over the whole weight set, which is LRU's pathological
   case: every page evicted exactly before its next use. Same pathology
   `Pager::touch_cold`/`schedule` exist to fix (that doc records the in-tree
   measurement: 768/768 blocks re-uploaded per rep on Scout pp512 under plain
   LRU). We can apply a near-optimal sweep policy per tier; the kernel cannot,
   because it does not know the sweep order.
2. **No prefetch we control.** Kernel readahead is a sequential heuristic over
   file offsets. Our access order is known for the whole pass on dense, and one
   layer ahead for MoE on CPU (the router runs on the host), so reads can be
   issued before the stall instead of after the fault.
3. **No accounting.** Nothing can answer "what fraction of my weight working set
   is resident", so the placement ladder is blind below VRAM and the user gets
   no honest report of what the run will cost.

A fourth reason is about degree, not category: `DensePagerSession::stage`
memcpys mmap bytes into the pinned ring while holding the session mutex (see
`stage_dense_linear` in `infr-vulkan/src/adapter.rs`), and `schedule_staged`'s
copy is a rayon parallel section under that same `std::sync::Mutex`. A major
fault there **already** blocks on disk under the lock. An explicit read does not
invent that stall, it lengthens it — and, unlike the fault, it can be moved off
the critical path by prefetch. The fence wait that follows is outside the guard,
so the guard is not held across submission.

**Phase 0 measured the premise — DONE.** `scripts/paging-baseline.py` runs the
CPU backend under a cgroup-v2 `MemoryMax` with the model's page cache dropped
first, so the weights genuinely do not fit the memory the process may use. Full
table in `docs/perf/results.md`; on Llama-3.2-1B F16 (2.48 GB):

- **Decode collapses 23–33×** once the cap bites (22.5 t/s unlimited → 0.96 at 2
  GB → 0.67 at 1.5 GB), with 420–460 k major faults per 32-token run.
- **Prefill is flat** (46.9 → 46.6 t/s, −0.6%), reading 3.7 GB for the whole run
  — one weight sweep amortized over 512 tokens.
- At 1.5 GB decode moved **153 GB for 32 tokens = 1.9× the whole model per
  token**, where never caching anything at all would have read 1.0×. Recency
  eviction against a cyclic sweep, plus 4 KiB granularity and readahead, costs
  nearly double what a policy that simply gave up would.

That last line is the bar: a tier whose per-pass traffic is
`model − VRAM_home − DRAM_home` and whose I/O is issued in whole blocks starts
from under half the bytes, before any hit-rate benefit. The gaps in the baseline
— no GPU-side figure, no genuinely-over-RAM blob on this host — are recorded
with the table.

### 1.2 The constraint prior art already established

Backlog **B30** records a rejected experiment: copying the GGUF into an
anonymous mapping. Measured on a 16 GiB Qwen3.6-27B, warm cache: load 1.87 s →
10.5 s (5.6x), and 14 GiB of evictable page cache became 20.2 GiB of anonymous
RSS.

- **Anonymous, non-evictable host memory is the expensive kind.** Our DRAM arena
  is exactly that, so its budget is explicit, bounded, and off unless the
  placement plan says the model does not fit.
- **The mmap fast path must survive untouched.** When the model fits, we keep
  zero-copy mmap views and pay nothing — no arena, no copies, no worker threads.

### 1.3 The VRAM tier: MoE expert paging, dense layer streaming and the resident-BDA arena

The settings that choose among these (`paging.cache`, the size grammar,
`paging.stats`) are in [`config.md`](../config.md#what-is-tunable) under
`[paging]`. This section is what the mechanisms do.

**MoE expert placement.** The experts are resident when the expert banks fit
VRAM. Otherwise every layer pages through a VRAM-resident LRU expert cache
(`infr_vulkan::pager`) sized to the remaining VRAM, and `paging.cache` forces
that path with a given budget whatever the fit. Every bank shape pages: split
gate/up (llama4, Qwen3-MoE, Qwen3.6-MoE), fused gate_up (DiffusionGemma, Gemma-4
MoE, one double-width slot per expert) and mixed-dtype roles (unsloth-dynamic
quants that bump a subset of layers' banks to a wider K-quant, one arena pool
per (role, byte size)).

**Dense layer streaming.** A dense model bigger than VRAM streams its per-layer
projection weights (attn q/k/v/o and FFN gate/up/down, as the same fused
qkv/gate_up groups the loader uploads) through the same paged VRAM machinery,
but schedule-driven instead of LRU: a dense forward visits layers in one fixed
order, so residency follows the cyclic-sweep policy of `Pager::schedule` (§1)
and nothing is read back. Every miss is known in advance and rides a recorded
ring-to-arena copy on the pipelined, fenced-half staging ring the MoE path uses,
so the host's memcpys for later layers overlap the GPU's execution of earlier
ones. Streamed dispatches are the ordinary dense kernels reading the pool arena
at a slot element offset (the `w_off` convention), with no kernel variants, so
streamed output is token-identical to the resident run. Embeddings, lm_head,
norms and biases stay resident: lm_head is read at every token edge, so
streaming it would add its full bytes to every token's PCIe bill with no
locality to exploit. An MoE model whose dense part does not fit is out of scope
and errors clearly.

A cache that holds every block decodes through the record-once replay like a
resident model, re-recorded whenever a placement changes, so its decode steps
stage nothing and `paging.stats` counts no hits for them. A cache that evicts
re-records every token.

**What streaming costs.** Prefill amortizes the uploads across the whole batch:
Qwen3-14B Q8_0 (~15.7 GB) at `INFR_CACHE=8g` ran pp512 at 987 t/s against 1505
t/s resident, 0.66x. Decode has no locality to exploit, so it is capped at
PCIe_bw ÷ overflow_bytes per token: on the same setup ~7.0 GB is re-uploaded per
token at ~22 GB/s, a ~3.1 t/s ceiling, and 3.1 t/s was measured. The CPU backend
did 4.4 t/s at that ~45% overflow, so streaming beats the CPU only when less of
the model overflows; the measured crossover is around a quarter of the model
overflowing. These figures come from the README section written on 2026-07-11
(`9bfd76df`), which does not name the device.

**Resident-BDA weight arena.** Always on, and the only weight path. Every weight
allocation goes into one `bufferDeviceAddress` arena and the kernels read their
weights by 64-bit device address instead of through per-tensor SSBO descriptor
bindings: dense projection weights and MoE expert banks through `-DSTREAMED`
kernel twins, sub-tensors through sub-range descriptor binds, with the paged
expert cache composing on top unchanged. The addressing is bitwise-identical to
the retired u32-SSBO descriptor path across the whole model zoo (dense, MoE,
qwen35/DeltaNet, DiffusionGemma and the paged Scout experts, proven by the
`gpu_seam` goldens and the streamed-parity suites), and runs at or faster than
that path on RDNA3 (7900 XTX) on the dense and qwen3-MoE paths.

### 1.4 The slot-indexed `Pager`: decisions and surprises

Recorded 2026-11-13, when the slot-indexed `Pager` (plan 06 step 2) landed and
was checked against the old pager by a differential test:

- **Behaviour that may surprise: the group-touch path's timing moves with code
  it does not run.** Resident decode with group touches measured 4.2–4.7 ns per
  group touch slower than `HEAD` with the first build of step 2 and 3–4 ns
  faster with the final one, which changed only the id hash's finish and a pin
  check on the miss path. Read a few nanoseconds per call on that path as code
  placement, not as a change, unless it holds across builds.
- **Considered and declined: a direct-index `id → slot` table.** Measured 1–4 ns
  per call faster than the FxHash map, but it sizes itself to the largest id
  named, and `BlockId` is opaque to the pager: a caller packing sparse ids would
  allocate up to 16 GiB. Worth revisiting only with a constructor that takes the
  id space (`trace::PoolInfo::n_blocks` already carries it for traced pools).
- **Considered and declined: batch-aware victim selection.** A batch of k
  cold-end misses walks past its own k earlier inserts, k²/2 steps; on the
  DeepSeek-scale generated prefill that is 66–127 ns per miss all in.
- **Behaviour that may surprise:** after a group touch the members' own list
  nodes stay where they were, stale, and are unlinked when a victim walk reaches
  them; a group's node is dropped once no member is left in its run. Neither
  changes an outcome (the differential test), but a debugger shows both.

## 2. Physics — what this can and cannot deliver

Per forward pass, with each block assigned one home tier (§3.5):

```
disk→host bytes = model − VRAM_home − DRAM_home
host→VRAM bytes = model − VRAM_home                    [discrete GPU only]
t_pass         ≈ max(disk_bytes/disk_bw, host_bytes/pcie_bw, t_compute)
```

The two boundaries carry different byte counts, so the pass is bounded by the
slower of the two transfers, not by one ratio.

For a dense model there is no locality to exploit — every weight is read exactly
once per token — so decode throughput is that bound divided by one token.
Illustrative arithmetic with round numbers (**not** a prediction; phase 0
supplies the real `disk_bw`, and `VRAM_home` is what is left after KV, the
activation reserve `dense_act_reserve_at` prices, and the staging ring, not the
raw card size): a 40 GB model with 20 GB of VRAM home and 8 GB of DRAM home
streams 12 GB/token from disk; at a few GB/s that is well under one token/s.
**That is the honest ceiling and it is the point** — it turns "cannot run" into
"runs", and the same bytes amortize across a whole prefill chunk, so prefill
stays usable while interactive decode does not. §7 turns this into a decision.

The phase-0 baseline is that same split measured from the other side: under a
hard memory cap, prefill lost 0.6% and decode lost 23–33×, because only decode
pays a whole weight sweep per token (§1.1).

MoE is the opposite case and the real prize: routing is skewed, so a small hot
set carries most tokens and the in-tree MoE pager already runs at a high
steady-state hit rate on Scout prefill (recorded in the pager campaign notes;
phase 0 re-measures it rather than carrying the figure forward). A DRAM tier
below it only has to cover the cold tail. The dense parts of a MoE model
(attention, norms, shared expert, router, embeddings, lm_head) stay fully
resident — small, and hit every token.

## 3. Architecture

### 3.1 Module layout

Two new modules in `infr-core`, and **no reorganisation of what exists**:

- `infr-core/src/blockio.rs` — `BlockExtent`, `BlockDesc`, the `BlockIo` trait,
  `FileBlockIo`, and the reader pool.
- `infr-core/src/hostpager.rs` — `HostPager`: the DRAM tier (arena, pins,
  prefetch queue), built on today's `infr_core::pager::Pager`.

`pager.rs` stays where it is. Folding all three into a `paging/` directory is
churn until there is a third reason to; do it then, with re-exports.

Both modules stay device-free: no `ash`, no `metal`, no GGUF types. That is what
lets three backends share them and what keeps the policy unit-testable without
hardware, as `pager.rs`'s own test module already is.

### 3.2 The block model

A **block** is one unit of paging: exactly what the seam's `wload` closure
(`infr-llama/src/seam/runner.rs`) uploads as a group — a fused qkv triple, a
fused gate+up pair, a single projection, one MoE expert's one role. That
definition already exists on both sides and keeping it is what stops the plan
and the loader drifting.

```rust
/// One contiguous byte range of the model file.
pub struct BlockExtent { pub offset: u64, pub len: usize }

/// A block's identity and where its bytes are, in upload order. A fused group
/// lists one extent per component tensor.
pub struct BlockDesc { pub id: BlockId, pub extents: Vec<BlockExtent>, pub nbytes: usize }
```

`TensorInfo` already carries `offset`/`nbytes` and `Gguf` knows
`data_region_start`, so the extents are derivable — but `Gguf` keeps only the
`Mmap`, not the path or the `File` (`Gguf::open` drops the descriptor). So
`infr-gguf` must **gain** a retained path (or `File`) plus an accessor returning
`(absolute_offset, len)` for a named tensor. Single file only: `Gguf::open` maps
one file, and sharded-GGUF support is deferred (§7).

**Blocks that cannot be re-read from the file.** The seam rewrites some tensors
at load — the qwen2 NEOX q/k row permute, the BitNet `I2S` → f16 dequant — and
the Vulkan dense streaming path already excludes them for that reason. It also
excludes dtypes the streamed dispatch cannot read from an arena slot
(`infr_vulkan::linear::dense_stream_supported`): every native quant format and
bf16 take an element offset into the slot, and F16/F32 run the resident float
kernels, which read their weight from a 64-bit base address, at the slot's
address (a float slot is aligned like a resident weight,
`dense_stream_slot_align`). So since 2026-11-15 an f16 or f32 checkpoint streams
like a quantised one. Both exclusions are conditions on the tier planner, not
afterthoughts: the eligibility predicate moves out of the Vulkan-only
`dense_plan` block in `seam/mod.rs` and next to `fuse_gu_decision` /
`fuse_qkv_decision`, where the other shared enumeration rules live, so CPU and
Metal planning read the same predicate.

**The fused-group concat.** `wload` today materializes every multi-name group
into `WBytes::Owned(Vec<u8>)`, and the Vulkan streamed binder then ignores those
bytes and re-fetches per-component mmap views — the concat is built and dropped.
Paged blocks must not build it at all, so `wload` needs a "this group is paged"
arm that computes the group's byte total (for the existing drift guard, which
compares the plan's segment total against `tb.len()`) without concatenating.

### 3.3 Pins — the change the core `Pager` needs

Both new consumers hold a block's bytes across work the pager does not see: a
CPU kernel reads a whole weight for the duration of an op; a GPU staging copy
reads a host slot until the copy is recorded. A slot must be un-evictable while
borrowed, and the batch epoch cannot express it (per-batch, while a borrow is
per-op).

This is a bigger change to `Pager` than "add two methods":

- `pin(id)` / `unpin(id)` refcounts, and `take_slot` skipping pinned entries.
- `take_slot`'s all-slots-unavailable path currently **panics** (the
  within-batch assert). Pin exhaustion is runtime-reachable, so it must return
  an error — and `touch`/`touch_cold`/`schedule` return `Resolution`, not
  `Result`. Making exhaustion recoverable changes three public signatures and
  every caller in `infr-vulkan`. Budget for that, or keep exhaustion a panic and
  make the **sizing floor** a load-time check that cannot be violated at
  runtime.

**The sizing floor is not per-pass, it is per-pass × concurrency.**
`infr-server` admits `n_parallel` concurrent generations through one backend
(`slots: Arc<Semaphore>`), each at its own layer. The floor is therefore
`n_parallel × (max blocks pinned by one op)` — one layer's weight groups for
dense, top-k experts per layer for MoE. `TierPlan` prices that, and a budget
that cannot cover it is rejected at load with the knob named. Incremental
blocking acquisition of an unordered pin set across N requests is a deadlock, so
if the budget is tight the fallback is one permit for paged forwards
(serialize), stated in the banner — never a wait.

**The arena needs an aliasing argument, not a lifetime trick.**
`HostPager::pin(&self) -> Pin<'_>` hands out `&[u8]` into an arena other threads
mutate through the same `&self`. That is interior mutability with a real
soundness obligation: slot storage in `UnsafeCell`, the invariant "a pinned slot
is never written, and only the reader that owns the slot writes it before the
pin exists", and something that **enforces** it (the pin refcount, checked
inside the same lock that hands out slots) rather than a comment. Phase 1 runs
Miri over this module — the workspace already has a weekly miri job for
`SpinPool`, and this is exactly the kind of code it exists for.

```rust
pub struct Pin<'a> { /* Deref<Target = [u8]>; Drop → unpin */ }
impl HostPager {
    pub fn pin(&self, id: BlockId) -> Result<Pin<'_>>;      // blocking: may read disk
    pub fn try_pin(&self, id: BlockId) -> Option<Pin<'_>>;  // hit-only, never reads
    pub fn prefetch(&self, ids: &[BlockId]);                // queue; never blocks
}
```

### 3.4 Address-keyed caches — the silent-corruption trap

Three in-tree caches key on a **weight slice's address**, which is stable only
because weights are mmap'd or uploaded once. A paged slot reuses one address for
different blocks at identical length, so those keys collide and hand back
another block's data — plausible garbage, not an error:

- `infr-cpu`'s `repack_cache`: `q4k_pack_for` now keys on `repack::PackKey` —
  the `CpuBuffer`'s uid plus the slice's byte offset and length, not its
  address. Every `CpuBuffer`, a paged weight's included, takes a fresh uid, so a
  reused address no longer collides.
- `infr-cpu`'s `weight_cache` is safe as written — it keys on the `CpuBuffer`
  object address, not the slice — but it caches a dequantized f32 copy, so it is
  a budget consumer, not a correctness one.
- `infr-metal`'s `qui_cache` keys on `MTLBuffer::id()`, so a placeholder per
  block keeps it correct; but its factored arm **copies the transformed weight
  out** and retains it unboundedly. On a paged Metal model that is a second full
  copy of every touched block in host RAM, which defeats the whole budget. The
  Metal tier is therefore gated on the native-kernel arm (Q4_K/Q6_K read the
  bound buffer directly), with the factored path either bypassed or budgeted.

Every one of these is a cache whose key encodes an assumption paging breaks. The
audit for "what else keys on an address" is part of phase 1, not a later
cleanup.

### 3.5 The I/O engine

```rust
pub trait BlockIo: Send + Sync {
    /// Fill `dst[..desc.nbytes]` from the block's extents, in order.
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()>;
}
```

`FileBlockIo` uses positioned reads — `std::os::unix::fs::FileExt::read_at` /
`std::os::windows::fs::FileExt::seek_read` — so there is no shared cursor and no
seek/read race between workers. No new dependency. A fixed worker pool serves
the prefetch queue; thread count and prefetch depth are **hardcoded** until a
measurement demands a knob (§4).

A trivial in-memory `BlockIo` in `infr-testkit`, with fault injection (short
reads, errors, delays), is what makes every tier assertion able to go red.

**Deliberately not in v1**, recorded so it is not re-proposed: io_uring
(Linux-only, new dependency, and the win is queue depth threads already give);
`O_DIRECT`/`F_NOCACHE` (alignment constraints, and it loses whenever the page
cache is helping); mapping the file and memcpying from it (that is the page
cache again, with the fault-under-the-lock problem intact).

**Double caching is real.** A buffered `read_at` leaves a page-cache copy of
what we also hold in our arena, which on a model far larger than RAM halves
effective DRAM. `posix_fadvise(DONTNEED)` / `F_NOCACHE` is the phase-5 lever,
gated on the phase-0 counters.

**The file can change under us.** `Gguf::open` documents this as an unenforced
invariant and `infr_gguf::watch::WeightWatch` only detects it at CLI/request
checkpoints (backlog B30). Runtime re-reading makes it worse than it is with a
mapping: a truncate gives short reads and a rewrite gives silently different
bytes mid-generation. Minimum handling: `FileBlockIo` records
`(len, mtime, ino)` from its own fd at open and re-stats **once per forward
pass** (not per read), failing the generation loudly on a change. That is one
syscall per pass and it turns a silent-wrong-output class into an error.

### 3.6 Tier policy — two shapes, chosen by model class

**Dense: partition, do not cache.** For a cyclic sweep, caching the same block
in two tiers is waste — a block resident in VRAM never needs a DRAM copy. So
`TierPlan` assigns each block one home tier at load: VRAM home takes as many
blocks as its budget holds minus a streaming window, DRAM home takes as many of
the remainder as its budget holds, and everything left streams from disk each
pass into those windows under the existing `schedule` (cold-insert, stable
prefix) policy. Per-pass disk traffic is then `model − VRAM_home − DRAM_home`,
which is within a fraction of a block per pass of the minimum any policy
achieves on a sweep (Belady rotates which blocks it keeps and saves
`(n_slots − 1)/(n_blocks − 1)` misses per pass more).

**The DRAM half of that partition is LANDED, without `TierPlan`.**
`HostPager::fill` reaches the same place by first-touch rather than by planning:
it admits a block only while a slot is free, and once the arena is full it reads
straight past it into the caller's buffer, never evicting. On a cyclic sweep
that IS the partition — the first pass fills the arena, and every later pass
finds the same set resident — and it needs no plan because the sweep order
supplies one. What a real `TierPlan` would add is choosing WHICH blocks get the
DRAM home rather than taking whichever came first, which only matters once
blocks differ in size or in access frequency. Measured as worth 1.6x on the
Vulkan path over the evict-and-cache shape (phase 3).

**MoE: cache, and fill from the read path only.** Routing is skewed and
unpredictable, so both tiers cache with the existing policies (`touch` for
decode, `touch_cold` for prefill sweeps). The DRAM tier is filled **only** from
disk reads — never by copying a block back from VRAM, which spends a device→host
transfer on bytes that can be re-read from disk instead. **LANDED** on the
Vulkan MoE session: `stage_role` takes `HostPager::pin` (the evicting shape) on
a VRAM miss and only then, passing the tier below the insertion policy the arena
is using for that batch. A VRAM hit never reaches the host tier, as on the dense
path.

What that means for policy: the DRAM tier's recency is the stream of VRAM
_misses_, not of every touch, so it holds the experts most recently missed
rather than a copy of VRAM's hot set. An expert that keeps hitting in VRAM ages
out of DRAM, which is what frees DRAM for experts VRAM does not hold — closer to
exclusive placement than to the inclusive mirror of VRAM's recency this tier had
while it was also consulted on hits (and paid a disk read on such a hit whenever
DRAM had already evicted the expert). The cost: an expert hot for a long stretch
and then evicted from VRAM may no longer be in DRAM, because DRAM never saw its
recent use, so its next miss reads the disk. Which shape misses less depends on
the routing trace and has not been measured; the two-tier simulator in
`docs/plan/06-pager-eviction.md` is the instrument for it.

**Prefill order decides what a sweep costs.** A prefill chunk is a sweep: a
chunk-major prompt of `n` chunks reads the streamed weights `n` times. Every
streamed model on a device pager prefills layer-major (every chunk through layer
`l` before any reaches `l+1`; `seam::layer_major_prefill`), so a prompt reads
each block once. On the CPU's host arena DeepSeek V4 does too since 2026-11-17,
its expert banks read once per prompt instead of once per chunk, with residency
hints from the producer: a layer's chunks insert what they pin at the hot end
(`WeightReuse::Again`), and its last chunk demotes the layer's weights so the
next layer evicts them first (`WeightReuse::Done`, `Pager::demote`). Measured
and what is left: `docs/models/deepseek-v4-prefill.md` § "Layer-major prefill on
the CPU" (mechanism), `docs/perf/cpu.md` § "DeepSeek V4 prefill on the CPU"
(numbers), `backlog.md` § B-CPU-EXPERT-PAGING.

Recorded when layer-major prefill landed on the dense Vulkan path, re-measured
on the shape of the 2026-08-04 paging review:

The chunk loop now runs inside the layer loop for a streamed model
(`seam::layer_major_prefill`, the `spans`/`chunks` walk in
`generate_dense_backend`), so a prompt sweeps the weight set once instead of
once per chunk. Re-measured on the paging review's shape — Qwen3-14B Q8_0 / RX
7900 XTX, `MemoryMax=8G`, `paging.cache=2g`, `paging.dram=6g`, P=4096, three
rounds with the arm order permuted and a cold page cache before every run — at
the 1024-row default chunk: 25.27 → 6.31 GB read and 341.9 → 779.9 pp t/s, the
read volume now exactly a single-chunk prefill's.

**Prefetch:**

- Dense, any backend: the order is known for the whole pass; issue block `l+k`'s
  read when layer `l` starts.
- MoE on CPU: the router runs on the host, so layer `l`'s ids are known before
  its FFN executes — prefetch at the router, execute after.
- MoE on GPU: ids arrive by device→host readback per layer (the paged `MoeFfn`
  arm in `adapter.rs`), so the next layer's ids do not exist yet and there is no
  exact prefetch to be had. v1 does nothing clever here; frequency-warmed
  promotion is a phase-5 lever, not part of the architecture.

### 3.7 Backend integration

`WBytes` (`seam/mod.rs`) gains a `Paged(BlockDesc)` variant — and **loses its
`Deref<Target = [u8]>` impl in the same change**. The `Deref` is infallible, so
leaving it forces a panic arm and silently keeps compiling at the sites that use
it (`pipeline_binder`'s `pad_to_u32_align(&tb)`, `tensor_parallel_binder`'s
`tp_slice_column(&tb, …)` / `tb.to_vec()`). Replacing it with
`fn bytes(&self) -> Result<&[u8]>` makes the compiler enumerate every site that
must now handle a paged block. A binder that receives `Paged` registers the
block with its backend's pager instead of allocating and uploading — what the
Vulkan dense binder already does via `DensePagerSession::register`.

**CPU (`infr-cpu`).** New `CpuBuffer::Paged` beside `Mapped`/`Owned`, and a
`CpuRead::Pinned(Pin<'_>)` variant so the existing `Deref<Target = [u8]>`
uniformity carries every kernel unchanged. `CpuBuffer::read` returns no
`Result`, so the disk error must surface **before** it: the interpreter pins
every weight an op names in a fallible pre-step, then executes with `read()`
infallible over already-pinned slots. That pre-step is also where prefetch for
the next op is issued. This is where tiering matters most — today the CPU
backend's only answer to "bigger than RAM" is the page cache.

**Vulkan (`infr-vulkan`) — LANDED.** `DenseSource`'s segments became
`DenseBytes`: `Mmap(segments)` (fast path, unchanged) or `Host`, which reads the
block from the pool's own `HostPager` (`DensePoolSpec::host`). One host pager
per VRAM pool, because a pool is already exactly a block-size class — the
uniform-slot shape the host tier needs — so both tiers name the same blocks by
the same `block_id`, with no mapping table between them. `stage` has the three
cases: VRAM hit (nothing copied); VRAM miss with DRAM hit (memcpy arena → pinned
ring); VRAM miss with DRAM miss (`HostPager::pin` reads the model file, then the
same memcpy). The pin is released before `stage` returns, so one host slot per
pool is enough for a sweep to make progress. The `-DSTREAMED` shader twins are
**not** a new cost: `build.rs` already makes the streamed form the sole weight
build.

**What that gives up, and why.** The plan originally had the double-miss read go
**straight into the pinned ring**, to avoid a second host touch. It is not
built, because the saving only exists for a block that will never be re-read:
reading into the arena and memcpying costs one read plus one memcpy, and reading
into the ring and admitting afterwards costs exactly the same — the copy
disappears only if you **skip** admission, and which blocks may be skipped is
the `TierPlan` disk/DRAM partition (§3.6), which is deferred. Against that, the
pinned ring is write-combined device-local memory on a ReBAR host, so a `pread`
into it has an unmeasured cost a memcpy out of cached DRAM does not. Phase-5
lever, gated on a measurement, once there is a partition that makes it
meaningful.

**Vulkan MoE (`MoePagerSession`) — LANDED.** The same shape, one tier lower down
the same file: `ExpertSource::bytes` became `ExpertBytes::{Mmap, Host}`, and a
`Host` bank registers **one block per expert** in the pool's `HostPager`, at
that expert's own file offset inside the bank, under the same global
`layer_base + local_id` the arena already keys on. That per-expert granularity
is the whole point — a routed miss reads ONE expert off the file instead of
faulting in a whole bank through the mapping, which is what §2 means by MoE
being the tier's best case. `stage_role` is the one entry point, for prefill
sweeps and decode's routed readback alike: it consults the tier below only on a
VRAM miss, with the insertion policy the arena uses for that batch — cold for a
full-set prefill sweep, MRU for a routed decode touch (§3.6 says what that does
to the DRAM tier's recency). `register` checks every one of a layer's experts is
present below, so a bank that was mis-registered fails at load rather than on
the first routed miss that names the missing id.

**Metal (`infr-metal`).** Unified memory collapses the VRAM and DRAM tiers into
**one**: an arena slot is host memory the GPU reads directly, so a disk read
lands in the final destination with no staging ring and no second copy. Slot
offsets need no new kernels — `set_buffer` takes a per-binding byte offset and
`exec.rs` already binds weights at non-zero offsets; weights bind to `device`
address space, so the only alignment obligation is the 4-byte one the encoder
path already checks, and `slot_bytes % 4 == 0` (which the Vulkan arena already
requires). The real Metal work is the arena + `Pager` + `read_block` into
`contents()` at the slot offset, plus the `qui_cache` gate from §3.4. The same
single-tier collapse applies to **UMA Vulkan** (APU / iGPU / Strix Halo).

**Out of scope, stated so it is not assumed:** the multi-GPU wrappers
(`tensor_parallel_binder`, `expert_parallel_binder`, `pipeline_binder`) bypass
the pager entirely today — EP keeps experts resident per rank — and a host tier
under N devices needs its own budget story. MTP declares its own `BindWeight`
and loads a second weight set, which is a second unbudgeted claim on the tier.
Both keep the mmap path until a later slice.

### 3.8 Placement

`TierPlan` is pure arithmetic in `infr-core`, fed by the seam: the block list
with sizes, the VRAM ceiling (`Backend::device_alloc_room` — the measurement
that already outranks estimates), the host DRAM budget, the KV and activation
reserves the ladder already prices, and `n_parallel`. It returns each block's
home tier, the per-tier window sizes, and the numbers for the banner.

The existing ladder gains one rung at the bottom, and the banner states per-pass
disk bytes and the throughput ceiling they imply — so a user sees the number
before waiting for it.

**Host DRAM budget.** There is no host-memory probe in the tree. Explicit
`paging.dram` always wins; otherwise probe via the existing `libc` dependency
(`sysconf(_SC_PHYS_PAGES)`/`_SC_AVPHYS_PAGES`, `sysctl hw.memsize` + `vm_stat`).
Where no probe exists — Windows, which CI does not build (B30) — an explicit
budget is required and the absence is reported, never guessed. See §7.

**Fit pricing under `INFR_VRAM_LIMIT`.** The fit prices exactly the chunk the
placement runs: the paged fit (`paged_load_held` on the fit's refuse rung, with
`paged_fit_ctx` over `paged_fit_candidates`), and for dense streaming
(`dense_stream_load_held`) one predicate (`dense_stream_fits_at`) shared with
the tallest rung the admitted window fits at (`dense_stream_fit_rung`), which
`streamed_preload_fit` pins. A fit pin pre-empts the streaming sweep's taller
choice, so the sweep's `pin_ubatch` is `repin_ubatch_lower` (it may lower, never
raise). The `Spill` arm hands `preload_spill_split` the `PreloadHeld` the retake
computed and whether that retake streams, so a paged or streamed model under
`INFR_KV_OVERFLOW` is priced from its own footprint and its reserve carries the
layer-major prefill exactly when the dense pager runs (`spill_split_held`);
`refuse_explicit_ctx` keeps the resident pricing, and the `Resident` retake is
byte-identical to before.

**Streaming under `INFR_VRAM_LIMIT`, measured.** Moved here on 2026-12-15 from
the 9950X3D PC's device pages. RX 7900 XTX (`perf/devices/rx7900xtx-radv.md`):
Measured 2026-12-02 under Mesa RADV 26.3.1 (commit `a38dcb82`), Qwen3-8B Q6_K at
`INFR_VRAM_LIMIT=3g`, no `--ctx`: the default context opened at 4144 tokens,
streaming, and four tokens decoded (before the fix the run was refused). Raphael
iGPU (`perf/devices/raphael-radv-ddr5-6000-64gb.md`): Measured 2026-12-02 under
Mesa RADV 26.3.1 (commit `a38dcb82`), Qwen3-8B Q6_K at `INFR_VRAM_LIMIT=3g`, no
`--ctx`: the default context opened at 3592 tokens, streaming, and four tokens
decoded (before the fix the run was refused).

### 3.9 Locks and panics in the CPU expert pager

Recorded 2026-11-16 and 2026-11-17, after a broken bank stride hung a test for
six minutes:

**The six-minute hang on a broken bank stride (2026-11-16) is explained as far
as it can be: not the pool; a same-thread double lock is the one mechanism
found, and it now fails loudly.** Breaking `CpuBackend::moe_banks` so every bank
held whole takes the gate bank's stride fails
`paged_experts_compute_what_whole_banks_compute_while_evicting` in about a
second (checked with and without `RUST_BACKTRACE=1`): `SpinPool::run` already
caught task panics and waited for its workers. Writing that same break as
`bufs[0].len_bytes()` inside the `.map` that holds `b.read()` hangs instead,
with no panic at all: for bank 0, `len_bytes` relocks the `Mutex` whose guard
`read()` holds, and a `std` mutex is not reentrant. Whether the original break
was spelled that way is unknown. The graph-level form of the same deadlock — one
owned buffer bound to two operands an op holds locked at once — is now refused
by `refuse_relock` in `Op::MoeFfn` (router against every bank, `down_scale` and
`exp_probs_b`; each bank against the others) and `Op::Mla` (`k_cache` against
`wk_b`/`wv_b`), pinned by `moe_ffn_refuses_one_owned_buffer_bound_to_two_banks`
and `mla_refuses_one_owned_buffer_bound_to_the_cache_and_a_weight` (both hang to
the 60 s `within` limit with the check disabled). `Op::LightningIndexer` holds
its k-cache lock for the op body but locks no other owned buffer (its `q` and
`weights` come from the interpreter's f32 values), so it needs no guard. No
other arm of `CpuBackend::execute` holds two owned locks at once (read
2026-11-17: `Op::Attention` takes its K, V and compressed-cache guards one
statement at a time; `Op::Linear` and the gathers hold one). A code path outside
a graph that relocks, like the `len_bytes` break above, is not guarded.

**Locks above the CPU backend after a panicking forward: settled for
`infr serve`.** A panicking generation becomes a failed request
(`spawn_blocking`; non-streaming gets a 500 carrying the panic message,
streaming an error frame from `DoneGuard`), and no backend state is reused:
`SeamModel::with_cpu`'s `Lease` drops the resident (backend, caches, paged
store, bound weights) when `std::thread::panicking()`, and its slot lock uses
`into_inner` and is never held across the closure; `generate_dense_cpu_mode`
allocates a KV cache per call; `lock_recovered` resets DiffusionGemma's session
(`reset_kv` drops it); MTP on the CPU builds a `CpuBackend` per call;
`ParallelGenerator` is Vulkan-only; and no production code catches a panic
around `execute` and keeps going. So clearing poison in `lock_bytes` changes
nothing a `serve` user sees; it matters to a library caller that catches the
panic and reuses the backend, which must then discard its session state.

## 4. Configuration

Two new keys in the `paging` section of `infr-core/src/config/manifest.rs`,
following the spellings already there (`paging.cache`, `paging.ring`,
`paging.stats`):

| env                | key                  | type | meaning                                                          |
| ------------------ | -------------------- | ---- | ---------------------------------------------------------------- |
| `INFR_DRAM_CACHE`  | `paging.dram`        | Size | DRAM tier budget — unset = automatic, `0` = off, `N` = pinned    |
| `INFR_DRAM_BYPASS` | `paging.dram_bypass` | Flag | No host cache: blocks read disk → GPU memory (the unified shape) |

**LANDED with three states, not two.** Unset means SIZE IT AUTOMATICALLY (see
below); a value pins the arena and wins over every automatic rung; and `0` turns
the tier off entirely. The third state is not decoration — once unset stopped
meaning "off", there was no way left to A/B the tier against the mmap path it
replaces, and `scripts/paging-baseline.py`'s baseline arm had silently become a
second paged run until it was fixed to pass `paging.dram=0`.

**`INFR_DISK_STREAM` / `paging.disk` was never built and is withdrawn.** It
would have been a flag asking the user to say something the placement ladder
already knows: both Vulkan tiers are only reached once residency was REJECTED,
and the CPU backend can compare the pageable bytes against available RAM itself.
Turning the tier on is therefore a consequence of the model not fitting, not a
switch.

**`INFR_DRAM_BYPASS` is how the unified shape is tested on hardware that is not
unified.** A unified device takes that path automatically (below); this flag
forces it anywhere, which is the only reason it has any coverage at all — the
machine this was built on has a discrete GPU. It is also a legitimate setting in
its own right: a host whose RAM is better spent elsewhere still wants
block-granular reads rather than the page cache.

**`INFR_CACHE` (`paging.cache`) keeps its meaning** — the VRAM paging budget —
and is the other half of the testing story: capping it is what forces residency
to be rejected on hardware that would otherwise hold the model, and
`INFR_DRAM_CACHE` then pins what sits underneath. Every figure in
`docs/perf/results.md` was taken that way on a card with room to spare.

Reader threads, prefetch depth and page-cache dropping are **hardcoded** until a
measurement says otherwise — a knob with no known good value is a question
shipped to the user. `INFR_PAGER_STATS` grows per-tier lines.

### 4.0 Unified memory has TWO tiers, not three

On an iGPU or APU the streaming arena is already GPU-accessible host RAM. A host
cache beneath it would hold a second copy of the same bytes in the same RAM,
readable only by the CPU — every hit still copied through the staging ring,
while the identical bytes spent on the arena above are read in place. So the
ladder there is `DISK → GPU-accessible RAM`, and what sits at the bottom is a
READER, not a cache: `HostPager::stream_only`, whose every `fill` is a
positioned read straight into the ring. That is what the arena above needs in
order to hold a model far larger than the machine, and it is strictly better
than the mmap path it replaces for the same reason the discrete tier is — the
page cache evicts by recency, which is the pathological policy for a cyclic
sweep.

**Verified first on a discrete GPU** via `INFR_DRAM_BYPASS`, which covers the
mechanism — `dense_tier_parity`'s third leg content-checks the arena-less dense
path, and `gpu_seam_paged_moe_host_tier_matches_resident`'s bypass leg is
token-identical on the MoE path (both shown to fail when the tier serves a
neighbouring block). The SELECTION, that `DeviceCaps::unified_memory` is set
where it should be, has since been seen on integrated GPUs (below). What is NOT
verified is that the arena above is sized sensibly out of shared RAM on such a
part. Metal has no pager at all (phase 4) and is unaffected until it does.

Recorded when integrated GPUs first selected the arena-less tier (the Windows
run on 2026-11-15):

The SELECTION is seen on the Ryzen 9950X3D's Raphael iGPU (RADV):
`unified_memory` is set there and the banner prints `UNIFIED MEMORY` (run).
Streamed models DO run on the Windows box's iGPU (`Vulkan1`, 2026-11-15, the
arena-less `stream_only` host tier selected automatically): ERNIE-4.5-0.3B and
LFM3-1.7B F16 at `paging.cache=200m` are token-identical to resident
(`gpu_seam_dense_stream_f16_matches_resident`), and the GPU gate filter
(`test(gpu_seam) | test(stream) | test(tier) | test(paged)`, the Qwen3-1.7B
`gpu_seam_dense_stream_*` tests among them) passes there; ERNIE-4.5-0.3B F16
measured pp512 271.1 and tg32 11.9 t/s streamed against 295.7 and 37.4 resident.

### 4.1 How the automatic budget is decided

`infr_core::hostmem`. The probe and the arithmetic are separate so the policy is
testable without a machine that happens to have the right amount of RAM free.

- **`available_bytes`** — Linux reads `MemAvailable` (the kernel's own estimate
  of what a new allocation can have without swapping, so reclaimable page cache
  is already accounted for) and then takes the MINIMUM with the tightest cgroup
  ancestor's `memory.max - memory.current` (v2) or
  `limit_in_bytes - usage_in_bytes` (v1). The cgroup half is not optional:
  `/proc/meminfo` is host-wide, and measured on this box an 8 GiB `systemd-run`
  scope still reports 54.6 GB available — sizing an anonymous arena from that is
  an OOM kill in every container. Verified at 53.57 GB unconstrained, 8.59 GB
  under an 8 GiB cap, 2.15 GB under 2 GiB. The probe itself is
  `infr_plat::mem::available`, which also answers on macOS (host-wide) and
  Windows (Job-Object-clamped); a platform with no probe answers `None`, which
  callers treat as "do not auto-size" and never as "assume plenty".
- **`auto_arena_bytes`** — the automatic budget is
  `min(pageable, available - committed - max(1 GiB, available / 2))`, and 0
  below a floor worth having. `committed` is what the run holds besides the
  arena: zero for the GPU tiers (their KV lives in VRAM), and for the CPU
  backend (`seam::cpu_committed_bytes`) its KV cache at `device.ctx` (else the
  trained context capped at 8192, priced f16), the weights too small to page, a
  1 GiB activation reserve, and the repack cache budget where the fused Q4_K
  expert path can fill it (`seam::cpu_repack_reserve`). Half, not a fixed
  margin, so it scales: the shared-box test guard's `UNIFIED_HOST_MARGIN` cap as
  a floor would turn the tier off on any host with less available, while an
  eighth (the rule until 2026-11-16) gave DeepSeek V4-Flash a 38.47 GB arena on
  a host with 43.97 GB available and starved it. Verified on that file with no
  `INFR_DRAM_CACHE`: 45.48 GB available gave a 21.56 GB arena beside 1.19 GB
  committed, and the process stayed within it over a 48-token run (private bytes
  20872 MiB); available memory bottomed at 19154 MiB, under the 21687 MiB half
  because buffered reads grew the system file cache by about 3.4 GiB (backlog
  B-DSV4-REAL).
- **The CPU backend's split of that budget** (`infr_cpu::paged::plan_pools`) —
  one pool per block size and read pattern; whole weights (read in full every
  pass) are seated before expert pools (an expert bank paged one block per
  expert, read only when routed), each class first given its floor (one block,
  or every expert one `Op::MoeFfn` pins at once).
- **The CPU's fit test uses the same accounting** — the mapping is kept only
  when `pageable + committed <= available` (no headroom: page-cache pages are
  reclaimable). One byte past it the half rule's arena applies, a deliberate
  step: a recency-evicting page cache short by a little misses on nearly every
  block of a sweep, so a smaller arena should still win there (inferred, not
  measured at the boundary).
- **`cpu_arena_plan` / `streaming_arena_plan`** — the two decisions, differing
  in one rung: the Vulkan tiers are already past the fit decision, while the CPU
  backend has to make it. Both answer with a reason when they decline, because
  "we cannot tell" and "it fits" lead to opposite advice and must never be
  collapsed into one silent `None`.

Recorded 2026-11-16, when the rule changed from an eighth to half:

The trade on the GPU side, measured on this box by forcing the two rules'
budgets for a 9 GB-available machine on Qwen3-30B-A3B Q4_K_M (RX 7900 XTX,
`paging.cache` 2 GiB): decode 7.96 → 7.53 tokens/s, host-tier hit rate 53-55% →
37-39%. Run automatically on this box both rules size the whole 17.55 GB of
experts, so comparing against the old tree there would measure nothing.

## 5. Phasing

Phases 0–3 shipped, and the per-phase build log that used to live here is in
`git log`
(`git log -S'Phase 3 — Vulkan third tier' -- docs/internals/disk-streaming.md`
finds the last copy). In one line each:

- **Phase 0** — the mmap baseline, measured by `scripts/paging-baseline.py`.
- **Phase 1** — `blockio` / `hostpager` / pins in `infr-core`, no backend wired.
- **Phase 2** — the CPU backend on the DRAM tier (`infr_cpu::paged`).
- **Phase 3** — the Vulkan third tier under dense streaming and the paged MoE
  cache, verified by `infr-vulkan/tests/dense_tier_parity.rs` and
  `gpu_seam_dense_stream_host_tier_matches_resident`.
- **Phase 5, landed levers** — the concurrent reader (`IO_FANOUT`), the
  second-miss admission rule, and auto-sizing `paging.dram` (§4.1).

What is NOT built — phase 4 (Metal / UMA collapse), prefetch, and the
measurement-gated phase-5 levers (io_uring, frequency-warmed DRAM for MoE,
exclusive VRAM/DRAM placement for MoE, multi-GPU and MTP coverage) — lives in
`backlog.md` § B35 and § B36, with the reasons each is deferred. The phase-4
question needing the user's call stays in §7 below.

## 6. Verification rules specific to this feature

- **Every tier transition is observable.** `INFR_PAGER_STATS` reports per tier:
  hits, misses, evictions, bytes read, and for disk how many reads were served
  from a completed prefetch versus blocked on the critical path. A prefetch that
  silently never fires is indistinguishable from one that works in every metric
  except throughput.
- **Correctness under churn is what breaks silently.** A wrong slot, a torn
  multi-extent read, an eviction under a live pin, or a stale address-keyed
  cache entry all produce plausible garbage rather than an error — hence
  content-checked tests at every tier, not residency-count tests.
- **Report the ceiling.** The banner states per-pass disk bytes and the implied
  throughput. A user waiting on sub-1 t/s should have been told.

## 7. Decisions

Superseded, kept so they are not re-argued:

1. ~~The dense disk tier is opt-in.~~ Reversed: `paging.disk` was never built
   (§4), and the tier engages whenever placement rejects residency, sized by
   §4.1's probe.
2. ~~Sharded GGUF is out of scope for v1.~~ Shipped:
   `infr_core::blockio::FileBlockIo::from_handles` serves a `gguf-split` set,
   and `cpu_paged_store` / `vulkan_host_tier` in `infr-llama/src/seam/mod.rs`
   build it from `Gguf::shard_handles()` — the descriptors the model was mapped
   from, never its paths.
3. ~~Windows host-memory probe.~~ Shipped: `infr_core::hostmem` delegates to
   `infr_plat::mem::available`, which has Linux (cgroup-clamped), macOS
   (`host_statistics64`) and Windows (Job-Object-clamped) arms; CI runs all
   three platforms.

Needing the user's call:

4. **Phase 4 (Metal) cannot be verified on this machine.** There is no Apple
   hardware here and `infr-metal` does not compile on this box, so the only
   evidence a Metal tier could carry is that CI type-checks it. That is exactly
   the shape the repo rules call a stub documented as working. Options:
   - **Skip it** and leave §3.7's Metal paragraph as the design (recommended if
     no Mac is coming): the tier stays a CPU + Vulkan feature, and Apple silicon
     keeps today's behaviour, which is that an over-RAM model cannot load at
     all.
   - **Write it unverified**, clearly marked in code and docs as never having
     run, for a later Mac session to finish. Cheap to write, and the risk is a
     reader mistaking "compiles" for "works".
   - **Defer until a Mac is available**, which is the honest version of option 1
     if one is.

   Nothing else in the plan is blocked on this — phase 5's levers are all
   CPU/Vulkan and each is gated on its own measurement.

## 8. Non-goals

KV cache on disk (`INFR_KV_OVERFLOW` already spills KV to host, and KV has
different access physics); compressed or re-quantized on-disk formats; network
or object-store block sources; training. Each changes the block model and
belongs to its own plan.
