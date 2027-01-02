# Tiered weight paging — VRAM → DRAM → disk

Plan for running models that fit neither VRAM nor DRAM, by extending the
existing block pager into a **tiered** one whose bottom tier is the model file
itself, read by explicit positioned I/O rather than left to the OS page cache.

Status: **phases 0–3 landed and the tier now beats mmap on both backends** (CPU
2.06x at a 1.5 GB cap, Vulkan 2.11x on decode and 2.17x on prefill at an 8 GB
cap with the arena it sizes itself — §10 below), **and turns itself on when a
model does not fit** (§4.1) rather than waiting for a budget nobody could guess.
Phase 4 is not built; phase 5 is three levers in — the concurrent reader, the
admission doorkeeper, and auto-sizing. §5 lists what shipped; what did not is in
[`tiered-paging-phase4-5`](../backlog/tiered-paging-phase4-5.md), and §7 holds
the questions still open, including whether phase 4 should be attempted at all
on a machine that cannot run it. Claims about the tree name the file and symbol
they came from. Numbers come from a command that was run, not an estimate; the
one worked example in §2 is labelled as illustrative arithmetic, not a
prediction.

## 1. What exists today

The residency machinery is already block-agnostic and already has two policies:

- `infr_core::pager::Pager` — pure host-side bookkeeping (`n_slots` slots, a
  `BlockId → slot` map, LRU order, batch epochs). No bytes, no device types.
  Three entry points: `touch` (recency/LRU, MoE decode), `touch_cold`
  (scan-resistant, prefill sweeps) and `schedule` (cyclic sweep: a stable
  resident prefix of `n_slots − 1` blocks, within `(n_slots − 1)/(n_blocks − 1)`
  misses per pass of Belady's optimum — dense layer streaming). `ring_bytes`
  prices the staging ring. Its clamp's upper bound is where a larger ring
  stopped helping: on Scout pp512 (miss-heavy steady state, ~22 GB staged per
  rep) a 256 MiB ring gave 224 t/s, 1 GiB 324, 2 GiB 404, and larger rings no
  more.
- `infr_vulkan::pager::GpuPager` — a `Pager` plus a VRAM slot arena (BDA), a
  device LUT, and uploads through a reused pinned staging ring.
  `MoePagerSession` drives it with `(layer, role, expert)` blocks;
  `DensePagerSession` drives it with per-layer weight-group blocks
  (`DenseSource`, `DensePoolSpec`).
- The **source of bytes** was zero-copy GGUF mmap views for both:
  `DenseSource::segments` was `Vec<Arc<dyn AsRef<[u8]> + Send + Sync>>`, built
  in the Vulkan binder (`infr-llama/src/seam/binders/moe/bind.rs`) by calling
  `Gguf::tensor_bytes_arc` once per component tensor. Phase 3 replaced that
  field with `DenseBytes`, and `ExpertSource::bytes` with `ExpertBytes`, whose
  second arm reads the host tier instead (§3.7).
- Placement is decided once per load in the seam: the MoE tier ladder, then the
  dense try-resident → smaller-ubatch → KV spill → stream ladder, priced against
  `DeviceMemory::alloc_room`. The KV spill split adds
  `DeviceMemory::reclaimable` to it, the memory the backend's KV placement gives
  back before it sends a buffer to system RAM.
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
   `Pager::touch_cold`/`schedule` exist to fix (measured in-tree on Scout pp512
   under plain LRU: 768/768 blocks re-uploaded per rep). We can apply a
   near-optimal sweep policy per tier; the kernel cannot, because it does not
   know the sweep order.
2. **No prefetch we control.** Kernel readahead is a sequential heuristic over
   file offsets. Our access order is known for the whole pass on dense, and one
   layer ahead for MoE on CPU (the router runs on the host), so reads can be
   issued before the stall instead of after the fault.
3. **No accounting.** Nothing can answer "what fraction of my weight working set
   is resident", so the placement ladder is blind below VRAM and the user gets
   no honest report of what the run will cost.

A fourth reason is about degree, not category: `DensePagerSession::stage`
memcpys mmap bytes into the pinned ring while holding the session mutex (see
`stage_dense_linear` in `infr-vulkan`'s adapter), and `schedule_staged`'s copy
is a rayon parallel section under that same `std::sync::Mutex`. A major fault
there **already** blocks on disk under the lock. An explicit read does not
invent that stall, it lengthens it — and, unlike the fault, it can be moved off
the critical path by prefetch. The fence wait that follows is outside the guard,
so the guard is not held across submission.

**Phase 0 measured the premise — DONE.** `scripts/paging-baseline.py` runs the
CPU backend under a cgroup-v2 `MemoryMax` with the model's page cache dropped
first, so the weights genuinely do not fit the memory the process may use. Full
table in §10 below; on Llama-3.2-1B F16 (2.48 GB):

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

This section records a rejected experiment (PR #90): copying the GGUF into an
anonymous mapping. Measured on a 16 GiB Qwen3.6-27B, warm cache: load 1.87 s →
10.5 s (5.6x), and 14 GiB of evictable page cache became 20.2 GiB of anonymous
RSS.

Anonymous pages are swap-only, so a model that nearly fills RAM goes from slow
to unrunnable — the 47.5 GiB Llama-4 Scout blob nearly fills a 60 GiB host. PR
#90 was reverted in `5ba6b3f`; its tensor byte-count overflow check was kept.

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
VRAM. Otherwise every layer, except one with an `I2S` expert bank (which stays
resident as a whole), pages through a VRAM-resident LRU expert cache
(`infr_vulkan::pager`) sized to the remaining VRAM, and `paging.cache` forces
that path with a given budget whatever the fit. Every bank shape pages: split
gate/up (llama4, Qwen3-MoE, Qwen3.6-MoE), fused gate_up (DiffusionGemma, Gemma-4
MoE, one double-width slot per expert) and mixed-dtype roles (unsloth-dynamic
quants that bump a subset of layers' banks to a wider K-quant, one arena pool
per (role, byte size)).

**Dense layer streaming.** A dense model bigger than VRAM streams its per-layer
`Op::Linear` projection weights whose bytes upload unmodified from the mmap —
classic attention (`attn_q/k/v`, `attn_qkv`, `attn_output`, `attn_gate`, QSA/MSA
`indexer.{q,k}_proj`, as the same fused qkv/gate_up groups the loader uploads),
MLA (`attn_q_a`, `attn_q_b` / `attn_q`, `attn_kv_a_mqa`, `attn_output`,
`attn_gate`, indexer projections), Qwen3.5 DeltaNet (`attn_qkv`, `attn_gate`,
`ssm_beta`, `ssm_alpha`, `ssm_out`), KDA, Mamba-2, LFM short-conv
(`shortconv.in_proj`, `shortconv.out_proj`), dense FFN (`ffn_gate`, `ffn_up`,
`ffn_down`), and Gemma 4 per-layer input projections (`inp_gate`, `proj`) —
through the same paged VRAM machinery, but schedule-driven instead of LRU: a
dense forward visits layers in one fixed order, so residency follows the
cyclic-sweep policy of `Pager::schedule` (§1) and nothing is read back. Weights
rewritten at load (NEOX-permuted `attn_q`/`attn_k`/`attn_qkv`, `bailingmoe3` VL
M-RoPE MLA projections, `qwen3next` split `ssm_in`/`ssm_ba`) or consumed by
non-`Op::Linear` ops (`attn_k_b`/`attn_v_b` via `Op::Mla`, `shortconv.conv`,
`ssm_conv1d`, `indexer_compressor_ape`), along with embeddings, `lm_head`, norms
and biases, stay resident. Every miss is known in advance and rides a recorded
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

Recorded 2026-11-13, when the slot-indexed `Pager` landed and was checked
against the old pager by a differential test:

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

### 1.5 What recorded traces show about eviction (2026-11-13)

Five recorded runs (Ryzen 9 9950X3D, RX 7900 XTX and its integrated GPU; counts
exact, machine busy), replayed by `pager_bench`:

- **A DRAM tier smaller than VRAM hits nothing.** Qwen3-30B-A3B Q4_K_M,
  `paging.cache=4g`, `paging.dram=1g`: 0 of 36,398 host requests hit. The tier
  sees only VRAM's misses, and between two misses of one block it is asked for
  more other blocks (median 910 to 1965) than it has slots (187 or 375). It
  could work only as a victim cache. At `paging.dram=12g` it hits 35 to 46%,
  disk reads fall to 21,500 and decode goes from 11.7 to 19.8 t/s.
- **Only constrained MoE decode leaves room for a better policy.** With a fifth
  of the experts in VRAM, Belady avoids 52 to 54% of the decode misses on that
  request sequence; none in the first prefill sweep; 0.5 to 5.8% on dense
  streaming, which is why dense stays on `schedule`.
- **What a Belady figure means.** The fewest misses this recorded sequence
  allows with the same slots, batch guard and pins. It is no bound for traces
  with `pin_if_resident` or `repin`, and it does not say what another policy
  saves end to end, since MoE requests depend on residency.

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

A **block** is one unit of paging: exactly what the seam's `wload` method
(`infr-llama/src/seam/runner/weight_order.rs`) uploads as a group — a fused qkv
triple, a fused gate+up pair, a single projection, one MoE expert's one role.
That definition already exists on both sides and keeping it is what stops the
plan and the loader drifting.

```rust
/// One contiguous byte range of the model file.
pub struct BlockExtent { pub offset: u64, pub len: usize }

/// A block's identity and where its bytes are, in upload order. A fused group
/// lists one extent per component tensor.
pub struct BlockDesc { pub id: BlockId, pub extents: Vec<BlockExtent>, pub nbytes: usize }
```

`TensorInfo` carries `offset`/`nbytes`, and `Gguf::tensor_file_range` returns
`(absolute_offset, len)` for a named tensor, the files of a `gguf-split` set
addressed end to end. `Gguf` keeps each file's `Mmap`, the `File` it was made
from and its path, which `Gguf::shard_handles` hands to a second reader.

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
`dense_plan` block in `seam/binders/moe/` and next to `fuse_gu_decision` /
`fuse_qkv_decision`, where the other shared enumeration rules live, so CPU and
Metal planning read the same predicate.

**The fused-group concat.** `wload` hands a multi-name group of a row format to
the binder as `WBytes::Concat`, its components' mapped views, so a binder that
registers their file ranges copies nothing and `WBytes::len` still gives the
group's byte total; `WBytes::materialize` joins them for a binder that reads the
bytes. A group the load has to rewrite (a permuted q/k component, a dequantized
I2S or EXL3 weight) is an owned buffer instead.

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
dense, top-k experts per layer for MoE. In the design a `TierPlan` (never built)
prices that, and a budget that cannot cover it is rejected at load with the knob
named. Incremental blocking acquisition of an unordered pin set across N
requests is a deadlock, so if the budget is tight the fallback is one permit for
paged forwards (serialize), stated in the banner — never a wait.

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

**Recorded 2026-11-16 (`2c41814f`).** On Windows a handle opened for synchronous
I/O runs its requests one at a time, so since 2026-11-16 every shard is opened
`IO_FANOUT` times and reads take the handles in turn: with random 2.75 MB reads
of the 98 GB V4 file, sixteen threads on one handle read 0.65 GB/s (one thread's
speed) and four threads on a handle each 1.05 GB/s, eight or sixteen no more
(standalone bench).

A trivial in-memory `BlockIo` in `infr-testkit`, with fault injection (short
reads, errors, delays), was planned to make every tier assertion able to go red.
It does not exist.

**Deliberately not in v1**, recorded so it is not re-proposed: io_uring
(Linux-only, new dependency, and the win is queue depth threads already give);
`O_DIRECT`/`F_NOCACHE` (alignment constraints, and it loses whenever the page
cache is helping); mapping the file and memcpying from it (that is the page
cache again, with the fault-under-the-lock problem intact).

**Double caching is real.** A buffered `read_at` leaves a page-cache copy of
what we also hold in our arena, which on a model far larger than RAM halves
effective DRAM. `posix_fadvise(DONTNEED)` / `F_NOCACHE` is the phase-5 lever,
gated on the phase-0 counters.

**The file can change under us.** On Windows the handle behind a mapping leaves
out write sharing, so no program can open the file for writing while the model
holds it. Elsewhere `infr_gguf::watch::WeightWatch` checks for a change at
CLI/request checkpoints
([`weight-watch-gaps`](../backlog/weight-watch-gaps.md)), and runtime re-reading
checks its own reads: `FileBlockIo` records `(len, mtime)` from the descriptor
the model was mapped from and, after **every block read**, re-`fstat`s each
shard that read touched (`FileStamp`, once per shard per read in the usual case:
a piece repeating the previous piece's shard is not checked again), failing the
read by name on a change. That is one syscall per shard per block, costed in
"The per-read file check" below, and it turns a silent-wrong-output class into
an error.

**Considered and rejected: an advisory `flock`.** `infr` cannot corrupt its own
mapping in the first place — `download.rs` downloads to a temp and renames,
nothing anywhere opens a blob for writing — so a lock has no in-house writer to
conflict with. And it does not bind the writer that actually matters:
`cp new.gguf live.gguf` opens the destination `O_TRUNC` and takes no lock, nor
does any editor, nor llama.cpp. If it is ever revisited, the machinery is
`infr_plat::lock::FileLock` (`flock` on Unix, `LockFileEx` on Windows; see
[`infr-plat.md`](infr-plat.md)), which takes only an exclusive lock today: a
revisit needs a shared mode, since an exclusive lock would stop two `infr`
processes sharing one model.

### 3.6 Tier policy — two shapes, chosen by model class

**Dense: partition, do not cache.** For a cyclic sweep, caching the same block
in two tiers is waste — a block resident in VRAM never needs a DRAM copy. So the
design (`TierPlan`, not built; only `HostTierPlan` in `seam/host_tier.rs`
exists) assigns each block one home tier at load: VRAM home takes as many blocks
as its budget holds minus a streaming window, DRAM home takes as many of the
remainder as its budget holds, and everything left streams from disk each pass
into those windows under the existing `schedule` (cold-insert, stable prefix)
policy. Per-pass disk traffic is then `model − VRAM_home − DRAM_home`, which is
within a fraction of a block per pass of the minimum any policy achieves on a
sweep (Belady rotates which blocks it keeps and saves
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
the routing trace and has not been measured; the two-tier simulator in "What
recorded traces show about eviction" (§1.5) is the instrument for it.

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
(numbers), [`cpu-expert-paging-left`](../backlog/cpu-expert-paging-left.md).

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

**Recorded 2026-08-05 (`0ce7b160`).** Streaming asks for layer-major
(`Backend::dense_paged`, or `host_streams` with `seam::host_layer_major`), and
`layer_major_prefill`'s `spannable` arm refuses gemma4-E2B, whose
`per_layer_inp` the graph prologue builds. That gate is load-bearing, not
belt-and-braces: E2B DOES take the batched-prefill path, so while the only
refusal was the `assert!` in `build_graph`, a streamed E2B panicked on an
ordinary `infr bench <e2b> --set paging.cache=200m`. Covered by
`gpu_seam_streamed_e2b_stays_chunk_major`.

**Prefetch:**

- Dense, any backend: the order is known for the whole pass; issue block `l+k`'s
  read when layer `l` starts.
- MoE on CPU: the router runs on the host, so layer `l`'s ids are known before
  its FFN executes — prefetch at the router, execute after.
- MoE on GPU: ids arrive by device→host readback per layer (the adapter's paged
  `MoeFfn` arm), so the next layer's ids do not exist yet and there is no exact
  prefetch to be had. v1 does nothing clever here; frequency-warmed promotion is
  a phase-5 lever, not part of the architecture.

### 3.7 Backend integration

`WBytes` (`seam.rs`) gains a `Paged(BlockDesc)` variant — and **loses its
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
**not** a new cost: `build/main.rs` already makes the streamed form the sole
weight build.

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
`exec/linear.rs` already binds weights at non-zero offsets; weights bind to
`device` address space, so the only alignment obligation is the 4-byte one the
encoder path already checks, and `slot_bytes % 4 == 0` (which the Vulkan arena
already requires). The real Metal work is the arena + `Pager` + `read_block`
into `contents()` at the slot offset, plus the `qui_cache` gate from §3.4. The
same single-tier collapse applies to **UMA Vulkan** (APU / iGPU / Strix Halo).

**Out of scope, stated so it is not assumed:** the multi-GPU wrappers
(`tensor_parallel_binder`, `expert_parallel_binder`, `pipeline_binder`) bypass
the pager entirely today — EP keeps experts resident per rank — and a host tier
under N devices needs its own budget story. MTP declares its own `BindWeight`
and loads a second weight set, which is a second unbudgeted claim on the tier.
Both keep the mmap path until a later slice.

### 3.8 Placement

`TierPlan` was designed as pure arithmetic in `infr-core`, and not built. It
would be fed by the seam: the block list with sizes, the VRAM ceiling
(`DeviceMemory::alloc_room` — the measurement that already outranks estimates),
the host DRAM budget, the KV and activation reserves the ladder already prices,
and `n_parallel`. It returns each block's home tier, the per-tier window sizes,
and the numbers for the banner.

The existing ladder gains one rung at the bottom, and the banner states per-pass
disk bytes and the throughput ceiling they imply — so a user sees the number
before waiting for it.

**Host DRAM budget.** Explicit `paging.dram` always wins; otherwise the probe is
`infr_plat::mem::available` (Linux with its cgroup limit, macOS, and Windows
with its Job Object limit; see [`infr-plat.md`](infr-plat.md)). Where no probe
exists — any other platform — an explicit budget is required and the absence is
reported, never guessed. See §7.

**Fit pricing under `INFR_MAX_VRAM`.** The fit prices exactly the chunk the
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

**A resident placement can clamp the context below the request**
([`resident-fit-clamps-context`](../backlog/resident-fit-clamps-context.md)).
Recorded 2026-12-07, before an explicit `--ctx` was kept under resident
placement (`2a9e1f2e`, 2026-12-13). RX 7900 XTX (RADV Mesa 26.3.1),
`gemma-4-31B-it-UD-Q5_K_XL.gguf`,
`INFR_PROF_VRAM=1 infr bench <gguf> --dev Vulkan0 --pg 16384,64 -r 1`:

- With another process holding about 1.7 GiB of VRAM (driver budget 22774.2 MiB
  at the post-fit checkpoint), `7772c0f1` streamed (350 weight blocks across 16
  pools, 266 slots cached, 15.69 GB arena and 2.15 GB ring, ctx 16464,
  chunk 128) and ran pg16384+64 at 270.5 t/s.
- With the device free (budget 24518.7 MiB), `7772c0f1` and `35a96771` both
  placed the weights resident with a 256-row prefill chunk, then clamped the
  context from 16464 to 13312 tokens against the 2.69 GiB left, and the run
  ended "prompt 16384 + gen 64 exceeds the session KV capacity 13312".

The command is still clamped: a `--pg` shape does not set `device.ctx`, so
`post_load_ctx` treats the context as the session's own choice (read from the
code, not re-run).

Not a regression: both binaries agree at the same free VRAM. The MX550 shows the
same boundary in small (Qwen3-1.7B on `7772c0f1`: the pre-load fit chose
streamed at 3072, the post-load fit refused it).

Recorded 2026-08-04 for
[`memory-fit-estimates-left`](../backlog/memory-fit-estimates-left.md), when the
context fit was sized from the measured VRAM instead of an estimate:

The original entry claimed the reserve's runaway term was the non-flash score
tile, priced as "2 live pools at the final ctx" while the real pools "ACCUMULATE
across the ~150+ chunks of a deep prefill". **Both halves were wrong**, and the
measurement that settled it is now permanent machinery:
`DeviceMemory::activation_peak` (a high-water mark of live `Activations` bytes)
and the runner's `activation reserve too low` warning. Each chunk's `execute`
drops its pool before the next builds, and every layer of a chunk shares one
`kv_len`, so ONE tile is live — the model was over-reserving, by 3.5x at a
128-row chunk.

What actually broke the fit, on the reported gemma-4-31B UD-Q5_K_XL case
(reproduced at margin 1.0, `bench -p 0 -n 4 -d 19000`, which died on a 4 MiB
alloc **2 MiB** past the guard budget):

| term            | planner        | actual                         | delta   |
| --------------- | -------------- | ------------------------------ | ------- |
| weights         | 21 871 930 488 | 22 353 012 736 (217 arena blk) | +481 MB |
| KV              | 2 559 590 400  | ~2 504 MB                      | −56 MB  |
| activation peak | 911 343 616    | 262 MB                         | −649 MB |
| driver-side     | 0              | 187 MB after load → 368 at pk  | +368 MB |

**Streaming under `INFR_VRAM_LIMIT`, measured.** Moved here on 2026-12-15 from
the 9950X3D PC's device pages. RX 7900 XTX (`perf/devices/rx7900xtx-radv.md`):
Measured 2026-12-02 under Mesa RADV 26.3.1 (commit `a38dcb82`), Qwen3-8B Q6_K at
`INFR_VRAM_LIMIT=3g`, no `--ctx`: the default context opened at 4144 tokens,
streaming, and four tokens decoded (before the fix the run was refused). Raphael
iGPU (`perf/devices/raphael-radv-ddr5-6000-64gb.md`): Measured 2026-12-02 under
Mesa RADV 26.3.1 (commit `a38dcb82`), Qwen3-8B Q6_K at `INFR_VRAM_LIMIT=3g`, no
`--ctx`: the default context opened at 3592 tokens, streaming, and four tokens
decoded (before the fix the run was refused).

Recorded 2026-11-25, when the streamed spill's window was measured for
`overflow_streams_weights_beside_a_wholly_spilled_cache`
(`crates/infr-llama/src/seam/model/max_vram_tests/spill.rs`): Qwen3-1.7B Q4_K_M,
ctx 40960, RX 7900 XTX: 1800 MiB of room left the arenas short of their floor,
1850 and 1900 streamed with the whole cache in system RAM, 1950 kept the weights
resident. The test derives its room from the spill rung's own pricing
(`spill_resident_room`) and skips, saying so, where no window exists.

**Qwen3-30B-A3B offload on the 16 GB card, measured.** Moved here on 2026-12-15
from the backlog (2026-12-14); its table is in `perf/devices/rx9060xt-radv.md`,
Run 5, and from the same page's "2026-12-13: Qwen3-30B-A3B offload on the 16 GB
card" section:

The model (18.55 GB, `Q4_K_M`) does not fit the 16 GB card, so it is offloaded.
This table is separate from the summary because **the two sides are not the same
configuration**: infr pages experts over PCIe into a VRAM cache, while llama.cpp
computes twelve layers' experts on the CPU. The ratio compares two offload
strategies, not one placement.

The 2026-12-13 sweep's offload row on `docs/perf/devices/rx9060xt-radv.md`
compares infr's automatic expert paging (all 48 expert layers paged through a
VRAM cache of about 59% of the expert blocks: 10920 of 18432 cached) with
`llama-bench -ngl 99 -ncmoe 12`, which keeps 36 of 48 layers' experts on the
GPU. That makes infr's decode look about 24% behind when the gap is mostly
placement. A second llama.cpp arm at `-ncmoe 20` (28 of 48 layers resident, 58%)
matches infr's resident share; it was measured, and goes onto the page beside
the `-ncmoe 12` arm with the share reasoning.

infr's round-1 pp512 was a cold 675.3 t/s (a 91.5 t/s first rep) and is left
out; the infr and `-ncmoe 12` runs saw 1-minute loads of 0.68 to 1.49. At a
matched resident share infr is about even on tg128 and ahead at depth and on
pp512. infr has no knob that pages only some expert layers (placement is all
resident or all paged, a layer with an `I2S` expert bank aside), so the share is
matched on llama.cpp's side.

Recorded 2026-12-02, when the start-up VRAM re-read and the promotion of paged
MoE layers landed (for
[`paged-experts-slow-start`](../backlog/paged-experts-slow-start.md)), from
bench runs on the RX 7900 XTX:

`vram_info` reports `heapBudget - heapUsage`, which keeps counting a process
that has just exited until the driver releases its buffers, so a first-load read
within ~150 ms of another infr exiting could page every expert layer for the
run's whole life or refuse it outright; on a 24 GiB card, paging every layer of
Qwen3-30B-A3B costs 59% of decode (88.4 against 217.9 t/s), which is why the
promotion path exists.

Decided during the expert-placement recovery work, 2026-11-25:

Declined: whole re-placement (drop KV and weights, load again: seconds of
upload, serve loses its KV and prefix cache, a failure midway leaves no model);
only a bigger arena (a fully held paged model still runs the paged kernels
without decode replay, 88.4 against 217.9 t/s above); budgeting against the heap
size instead of the live `VK_EXT_memory_budget` figure.

**Spill before stream (the orchestrator's call, 2026-11-25; the owner may still
overrule it).** The order decided on 2026-11-13 streams the weights first. Under
`kv.overflow`, when no cache format fits beside the weights but the weights fit
alone, placement keeps the weights resident and spills the cache instead:
spilled rows are read over PCIe in proportion to the depth a generation reaches,
streamed weights in full every token, and the fit before the load already prices
the window on resident weights. No run compared the two. When the weights do not
fit even alone, streaming comes first.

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
by `check_relock` in `Op::MoeFfn` (router against every bank, `down_scale`,
`exp_probs_b` and the router and expert biases; each bank against the others)
and `Op::Mla` (`k_cache` against `wk_b`/`wv_b`), pinned by
`moe_ffn_refuses_one_owned_buffer_bound_to_two_banks`,
`a_router_bound_twice_to_one_buffer_is_refused` (the router against the biases,
on `Op::MoeFfn` and `Op::MoeRoute`) and
`mla_refuses_one_owned_buffer_bound_to_the_cache_and_a_weight`. With the check
disabled, the `Op::MoeFfn` and `Op::Mla` cases hang to the 60 s `within` limit;
`Op::MoeRoute` refuses the same binding although it holds one lock at a time.
`Op::LightningIndexer` holds its k-cache lock for the op body but locks no other
owned buffer (its `q` and `weights` come from the interpreter's f32 values), so
it needs no guard. No other arm of `CpuBackend::execute` holds two owned locks
at once (read 2026-11-17: `Op::Attention` takes its K, V and compressed-cache
guards one statement at a time; `Op::Linear` and the gathers hold one). A code
path outside a graph that relocks, like the `len_bytes` break above, is not
guarded.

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
  because buffered reads grew the system file cache by about 3.4 GiB
  ([deepseek-v4-compressed](../plan/deepseek-v4-compressed.md), "Performance").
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
  collapsed into one silent `None`. The `RANDOM_ACCESS` and `SEQUENTIAL_SCAN`
  open flags did not prevent that in a standalone bench.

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
[`tiered-paging-phase4-5`](../backlog/tiered-paging-phase4-5.md) and §
[`paging-optimizations`](../backlog/paging-optimizations.md), with the reasons
each is deferred. The phase-4 question needing the user's call stays in §7
below.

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
   and `cpu_paged_store` / `vulkan_host_tier` in
   `infr-llama/src/seam/host_tier.rs` build it from `Gguf::shard_handles()` —
   the descriptors the model was mapped from, never its paths.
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

Compressed or re-quantized on-disk formats; network or object-store block
sources; training. Each changes the block model and belongs to its own plan. A
KV cache on disk is not a non-goal: the owner decided on it on 2026-11-25
([kv-disk-store](../plan/kv-disk-store.md)).

## 9. A streamed model that fits runs at resident speed (2026-11-15)

Recorded 2026-11-15, when the streamed-at-resident-speed plan (last present at
`90540239`) landed its steps 0 to 4 and 6 on Vulkan. Its goal and the
measurements follow as the plan wrote them; "step N" names that plan's steps.
Step 5 (Linear+Add fused for streamed weights) landed later, in `6fd58c542`, so
what follows describes the unfused state. Step 7 (early submit off for the
static forwards of a session that holds every block, only if a gap remains) was
not built: it is in
[`float-dense-streaming-left`](../backlog/float-dense-streaming-left.md).

**Goal:** on Vulkan, a dense model that streams (disk → host tier → VRAM arena)
but whose blocks all have a slot runs, after its first pass, at nearly the speed
of the resident path, with nothing given up when blocks do not fit.

**Why:** the streamed path engages whenever a budget is capped or placement
decides a model is borderline, and it cost throughput even when nothing was ever
evicted. The recorded case is ERNIE-4.5-0.3B F16 (RX 7900 XTX, every block
resident: prefill and decode both well below the resident figures, same
kernels).

### What step 0 measured

`infr bench <gguf> --dev Vulkan0 -r 3 --json`, `-p 512` for prefill and
`-p 0 -n 128` for decode, on the RX 7900 XTX, two interleaved rounds, host CPU
load 0–6% at every start and at least 37 GB of host memory free. "Holds all" is
a `paging.cache` at which every pool has a slot per block (`INFR_PAGER_STATS=1`
showed `slots=n/n` and no evictions): 1G for ERNIE-4.5-0.3B F16, 2G for
Qwen3-1.7B Q4_K_M. The evicting control is 512M and 800M. "nobar" is a temporary
build that skipped both arena barriers on a block already resident (all of them,
after the first pass, at a holds-all budget); it paid an environment lookup per
streamed Linear that the shipped change does not. Figures are t/s, round 1 /
round 2.

| Case                                    | ERNIE pp512   | ERNIE tg128   | Qwen3 pp512   | Qwen3 tg128   |
| --------------------------------------- | ------------- | ------------- | ------------- | ------------- |
| resident                                | 22607 / 21626 | 449.4 / 450.1 | 12110 / 11896 | 478.8 / 478.8 |
| resident, `INFR_SEAM_NO_REPLAY=1`       |               | 380.1 / 380.9 |               | 331.0 / 331.7 |
| resident, `INFR_DECODE_CHAIN=0`         |               | 448.3 / 448.4 |               | 477.0 / 476.6 |
| resident, no replay, `INFR_NO_FUSE_ADD` |               | 375.2 / 376.7 |               | 329.9 / 327.4 |
| streamed, holds all                     | 8227 / 8454   | 357.7 / 357.9 | 4149 / 4077   | 293.0 / 292.4 |
| + `paging.layer_major=false`            | 22443 / 22261 |               | 7655 / 7604   |               |
| + `paging.early_submit=0`               | 7842 / 7883   | 344.2 / 343.8 | 3923 / 3870   | 271.8 / 268.7 |
| + layer-major off, early submit off     | 21929 / 22334 |               | 7571 / 7523   |               |
| + nobar (layer-major off for pp)        | 22529 / 22624 | 385.0 / 384.7 | 7717 / 7629   | 307.9 / 307.7 |
| + nobar, early submit off               | 22752 / 22200 | 371.0 / 371.4 | 7582 / 7544   | 291.0 / 291.4 |
| streamed, evicting                      | 6719 / 6972   | 72.2 / 72.0   | 3803 / 3756   | 58.3 / 57.8   |

What that splits the gap into:

- **Prefill, ERNIE:** layer-major on a one-chunk prompt is the whole gap (8.3k →
  22.4k against 22.1k resident). The barriers and early submit are within run
  noise.
- **Prefill, Qwen3 Q4_K_M:** layer-major is 3.5k of the 7.9k gap. The rest is
  the int8 cooperative-matrix K-quant GEMM the streamed path does not route to
  (finding 3): the resident run with `INFR_NO_I8CM_KQ=1` prefilled 7536 / 7562
  against 7582 / 7603 streamed with layer-major off, interleaved. Barriers are
  about 1%.
- **Decode, ERNIE:** the record-once replay is worth 69 t/s (449.8 → 380.5) and
  the chain within it 1.4; the barriers are worth 27 (357.8 → 384.9). Streamed
  without the barriers then sits at the resident no-replay figure, so replay and
  barriers are the whole decode gap. Linear+Add fusion is about 1% (380.5 →
  376.0).
- **Decode, Qwen3:** replay is worth 147 t/s (478.8 → 331.4), the barriers 15
  (292.7 → 307.8). That leaves 24 t/s between streamed without barriers and
  resident without replay, which fusion (about 3) does not explain. Not
  diagnosed: the streamed GEMV route for a K-quant (`linear_native_at`) against
  the resident decode GEMV choices, and the per-op staging bookkeeping, are the
  two unmeasured candidates.
- **Early submit** is a gain on every streamed decode measured here (ERNIE 357.8
  against 344.0 with it off, Qwen3 292.7 against 270.2) and no loss on prefill,
  so step 7 has nothing to take back yet.

The measurement changes the order of what is left: replay (step 3) is the
largest decode lever on both models, and the K-quant prefill routing (now
step 4) is larger than fusion (now step 5), which is about 1%.

### Findings

Extra work the streamed path did per forward once every block was in VRAM, in
the order step 0 found them to cost:

1. **Layer-major prefill ran even when it saves no reads.** Fixed by step 1.
2. **Decode never replayed and never chained.** The adapter's `replays` was
   false while `dense_paged()`, and the runner's `mirror_admits` repeated the
   condition, so every token rebuilt, recompiled, re-recorded and waited. Fixed
   by step 3 for a cache that holds every block.
3. **Quantised streamed Linears skipped resident kernel tiers.** Fixed by step
   4: the streamed route had its own decision tree, which left out the int8
   K-quant coopmat GEMM, the multi-row GEMVs and every decode GEMV tier but the
   plain one. It was the whole remaining Q4_K_M prefill gap on the RX 7900 XTX,
   and most of the streamed Q4_K_M decode gap on both GPUs.
4. **Two arena barriers per streamed Linear, hit or miss.** Fixed by step 2.
5. **Linear+Add is unfused for streamed weights** (`execute_static`), although
   `Recorder::linear_add_at`, `linear_add_native_at` and `linear_add_mmv_at`
   take an address. About 1% of resident decode with replay off.
6. **Early-submit cadence** is active only on paged paths, and a net gain there.
7. **The paged MoE path still records its arena barriers on a hit.** The
   adapter's `execute_paged_moe` records one `arena_stream_barrier` before and
   one after each paged `MoeFfn`'s staging whether or not anything was copied,
   so a wholly resident expert layer pays two full barriers. Not measured, not
   changed here; the same copies-only rule is a possible later step for the MoE
   path.

Checked and found the same on both paths: fused QKV and gate/up decisions, KV
handling, per-op pager bookkeeping on a hit (tens of nanoseconds), and
statistics, which are opt-in.

Already declined with evidence (§1.5 and "The paged MoE decode step"), not to be
re-proposed here: busy-polling the fence at drains, splitting the staging copy
finer than the shipped 4 MiB chunks, carrying the cadence across a ring
rotation, a fixed-count cadence.

### Steps

0. ~~Split the gap with existing switches.~~ Done; above.
1. ~~Layer-major only when it can save reads.~~ Done:
   `seam::layer_major_this_prompt` runs it for a prompt of more than one chunk
   on a cache that cannot hold every block (`Backend::dense_holds_every_block`,
   answered by `DensePagerSession::holds_every_block`); `paging.layer_major`
   still forces it either way. The activation reserve stays priced for the
   session, since the arenas are sized before any prompt. Observable:
   `VulkanBackend::static_executes`, asserted per prefill in
   `synthetic_streamed_prefill_is_layer_major_only_where_it_saves_reads`.
2. ~~Barriers only around a copy that was recorded.~~ Done:
   `DensePagerSession::stage` records the two arena barriers around a miss's
   copy and none on a hit; its doc carries the ordering argument. Observable:
   `VulkanBackend::arena_barriers`, asserted in
   `synthetic_streamed_arena_barriers_only_around_copies`.
3. ~~Replay and chain decode while placements are stable.~~ Done: a dense
   streaming session whose cache holds every block replays and chains its decode
   like a resident one; see below.
4. ~~Resident kernel routing for quantised streamed Linears.~~ Done; see below.
5. **Keep Linear+Add fused for streamed weights**, through the address-taking
   variants, in the static path and in the replay. Observable: a streamed decode
   forward has the same dispatch count as a resident one.
6. ~~Find the Qwen3 decode residue~~ (24 t/s on the RX 7900 XTX, and a third of
   resident on the iGPU). It was the streamed GEMV route, removed by step 4:
   streamed Qwen3 decode holding every block went from 308 to 387 t/s on the RX
   7900 XTX (resident with replay: 479), and from 9.3 to 26.9 on the iGPU
   (Qwen3-1.7B Q4_K_M, `Vulkan1`, 2026-11-15) against 27.5 resident. Whether
   anything is left once replay lands is step 3's to measure.
7. **Only if a gap remains:** early submit off for static forwards of a session
   that holds every block, decided by measurement.

### Results of steps 1 and 2

Same harness and cases as step 0, the three builds interleaved in a rotating
order over two rounds: the tree before this phase, step 1 alone, and steps 1
and 2. RX 7900 XTX, host CPU load 0–7% at every start. t/s, round 1 / round 2.

| Case          | before        | step 1        | steps 1+2     |
| ------------- | ------------- | ------------- | ------------- |
| ERNIE pp512 R | 22209 / 21932 | 22697 / 21986 | 22763 / 22134 |
| ERNIE pp512 S | 8505 / 8236   | 22412 / 22588 | 22614 / 22707 |
| ERNIE pp512 E | 6533 / 6676   | 22153 / 21864 | 21733 / 21903 |
| ERNIE tg128 R | 449.8 / 450.0 | 449.7 / 449.8 | 449.8 / 449.6 |
| ERNIE tg128 S | 357.5 / 358.3 | 357.7 / 358.3 | 385.3 / 383.4 |
| ERNIE tg128 E | 72.4 / 72.3   | 72.2 / 72.4   | 72.5 / 72.5   |
| Qwen3 pp512 R | 11917 / 11916 | 12083 / 12003 | 12159 / 11970 |
| Qwen3 pp512 S | 4148 / 4226   | 7696 / 7606   | 7711 / 7666   |
| Qwen3 pp512 E | 3832 / 3726   | 7547 / 7521   | 7586 / 7546   |
| Qwen3 tg128 R | 479.0 / 478.7 | 478.8 / 478.5 | 478.8 / 478.7 |
| Qwen3 tg128 S | 292.3 / 291.9 | 293.3 / 292.7 | 307.7 / 307.8 |
| Qwen3 tg128 E | 58.4 / 58.4   | 58.4 / 58.4   | 58.6 / 58.5   |

R is resident, S holds every block, E the evicting control. A 512-token prompt
is one chunk at the default 1024-row ubatch, so the evicting prefill gains too:
it reads one sweep either way and no longer pays a span per layer. Nothing
regressed. What is left: ERNIE prefill is at resident speed; ERNIE decode is the
replay (step 3); Qwen3 prefill is the int8 K-quant GEMM (step 4); Qwen3 decode
is the replay plus the 24 t/s residue (step 6).

Spot check on the integrated GPU (`Vulkan1`, Raphael iGPU, unified memory), one
round, same three builds, host CPU load 0–5%. The default chunk there is 128
rows, so pp512 is four chunks; at 1G / 2G every pool still holds every block.

| Case          | before | step 1 | steps 1+2 |
| ------------- | ------ | ------ | --------- |
| ERNIE pp512 R | 294.1  | 293.7  | 295.1     |
| ERNIE pp512 S | 294.2  | 292.2  | 292.7     |
| ERNIE pp512 E | 278.7  | 279.5  | 279.8     |
| ERNIE tg128 R | 37.59  | 37.60  | 37.59     |
| ERNIE tg128 S | 36.33  | 36.35  | 36.43     |
| ERNIE tg128 E | 15.00  | 14.85  | 15.06     |
| Qwen3 pp512 R | 231.9  | 231.9  | 231.9     |
| Qwen3 pp512 S | 223.7  | 231.9  | 231.9     |
| Qwen3 pp512 E | 215.8  | 215.2  | 215.4     |
| Qwen3 tg128 R | 27.44  | 27.43  | 27.44     |
| Qwen3 tg128 S | 9.26   | 9.26   | 9.28      |
| Qwen3 tg128 E | 7.42   | 7.37   | 7.40      |

The iGPU is GPU-bound, so the host work these steps remove barely shows, except
Qwen3's streamed prefill, now at the resident rate. Qwen3's streamed decode
there is a third of resident with nothing evicted (9.3 against 27.4 t/s); ERNIE
F16 shows no such gap. Not diagnosed; the streamed K-quant GEMV route is the
first suspect, as for the smaller Qwen3 residue on the discrete GPU.

### Results of step 4

What the two routes did before, by device and row count, for a native quantised
weight (F16/F32 already shared `float_linear`):

| Rows | Resident, coopmat device                                                                                                                                       | Streamed before, coopmat device               | Resident, no coopmat                   | Streamed before, no coopmat |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- | -------------------------------------- | --------------------------- |
| 1    | multi-warp int8 GEMV where wave32-native, else the int8 mmv (opt-in), else the SG → RM-v2 → RM → plain dequant GEMV                                            | plain dequant GEMV                            | same as coopmat                        | plain dequant GEMV          |
| 2–16 | the int8 multi-row GEMV (m ≥ 3, weight ≥ 8M elements, int8 dot) or the dequant one (m ≤ 8), per `MROW_BANDS`                                                   | plain GEMV per row                            | same                                   | plain GEMV per row          |
| > 16 | opt-in `_cm8`/fp8/int8 Q8_0/bf16 coopmat tiers, then the int8 K-quant coopmat GEMM (Q4_K/Q5_K/Q6_K, AMD proprietary), then narrow Q4_K mmq, then the warp tile | narrow Q4_K mmq (or dp4a), else the warp tile | dp4a K-quant GEMM (m > 64) or mmq, fma | same as resident            |

Now both run one function, the adapter's `quant_linear`, with the weight given
as an address plus the resident buffer when there is one. A streamed slot skips
only the opt-in tiers whose kernel binds the weight buffer (`_cm8`, fp8, int8
Q8_0 and bf16 coopmat), reads the narrow Q4_K mmq through its arena-addressed
build, and keeps the chunked per-row GEMV for a weight past the u32 addressing
cap (`bda_weight_breaches`). A non-coopmat grid past the x limit stays on its
tiled GEMM, which splits it (`dispatch_wide`). A resident weight takes that GEMV
too at up to the multi-row band's 16 rows, where the multi-row GEMVs, which are
not chunked, used to take a breaching weight; past 16 rows the resident Linear
still fails loudly, as before. With `gemm.cm8`, `gemm_f8cm.enabled`,
`gemm.i8_coopmat_q8` or `gemm_bf16cm.enabled` set, a streamed Linear takes the
next tier down from its resident twin, so the bit-identity below holds on the
default configuration only. The bf16 `_cm8` GEMM of `gemm.float_cm8` reads its
weight by address and takes a streamed slot like a resident weight. The
quantised-activation memo is keyed by the activation only and its pooled scratch
lives for the whole forward, so staging copies, early-submit cuts and ring
rotations between two Linears that share `x` do not invalidate it;
`streamed_quant_takes_the_resident_kernels` counts one quant pass per execution
over three Linears on an evicting pool. The K-quant GEMVs (`gemv.kq_warp`,
`gemv.kq_fma`) read the weight by address, so a streamed decode row or MTP
verify batch takes the one its resident twin takes. No counter sees them, so
`streamed_quant_takes_the_fp32_k_quant_gemvs` turns each on and asserts the
dispatched kernel by name.

Observable: `VulkanBackend::i8cm_kq_counts` and the new `linear_tier_counts`
(multi-row int8 and dequant GEMVs, dp4a K-quant GEMMs), asserted equal between a
streamed and a resident run in `streamed_quant_takes_the_resident_kernels`
(`infr-vulkan/tests/streamed_nc_gemm.rs`), with bit-identical outputs. On the
tree before the step it fails on both GPUs: on `Vulkan0` the m=200 Q4_K case
counts no int8 coopmat tile streamed against six resident, and the m=1 case
differs in the first output element; on `Vulkan1` the m=4 case counts no
multi-row GEMV streamed against six resident.

Measured with the step 0 harness, the tree before the step and after it
interleaved in alternating order over two rounds on the RX 7900 XTX, host CPU
load 0–9% and at least 36.8 GB of host memory free at every start. "Holds all"
is `INFR_CACHE=2G` for both models (`INFR_PAGER_STATS=1` showed every pool at
`slots=n/n`, no evictions); the evicting control is 800M for Qwen3-1.7B and 1G
for SmolLM3-3B. t/s, round 1 / round 2:

| Case          | before        | after         |
| ------------- | ------------- | ------------- |
| Qwen3 pp512 R | 12031 / 11818 | 11841 / 11798 |
| Qwen3 pp512 S | 7659 / 7576   | 12122 / 12037 |
| Qwen3 pp512 E | 7508 / 7480   | 11893 / 11889 |
| Qwen3 tg128 R | 479.1 / 478.5 | 479.1 / 478.2 |
| Qwen3 tg128 S | 308.3 / 308.0 | 387.4 / 387.5 |
| Qwen3 tg128 E | 58.4 / 57.9   | 59.3 / 58.7   |
| Smol pp512 R  | 6289 / 6245   | 6299 / 6260   |
| Smol pp512 S  | 4033 / 4042   | 6344 / 6320   |
| Smol pp512 E  | 3986 / 3968   | 6111 / 6092   |
| Smol tg128 R  | 228.0 / 228.2 | 228.0 / 228.3 |
| Smol tg128 S  | 172.2 / 172.1 | 251.6 / 250.7 |
| Smol tg128 E  | 21.90 / 21.72 | 21.78 / 21.57 |

The integrated GPU (`Vulkan1`), one round, same budgets, host CPU load 0–3%:

| Case          | before | after |
| ------------- | ------ | ----- |
| Qwen3 pp512 R | 231.5  | 231.8 |
| Qwen3 pp512 S | 231.7  | 231.7 |
| Qwen3 pp512 E | 214.4  | 214.2 |
| Qwen3 tg128 R | 27.47  | 27.45 |
| Qwen3 tg128 S | 9.28   | 26.85 |
| Qwen3 tg128 E | 7.23   | 13.64 |
| Smol pp512 R  | 120.3  | 119.8 |
| Smol pp512 S  | 120.4  | 119.6 |
| Smol pp512 E  | 110.6  | 110.8 |
| Smol tg128 R  | 12.90  | 12.66 |
| Smol tg128 S  | 4.64   | 12.68 |
| Smol tg128 E  | 3.45   | 5.48  |

Streamed prefill is now at the resident rate on the discrete GPU, holding every
block or evicting (one 512-token chunk reads one sweep either way). On the iGPU
prefill already took the same non-coopmat GEMMs, and nothing moved. Streamed
decode gains on both GPUs; holding every block it now sits 2.2% (Qwen3) and
0.2–1.7% (SmolLM3) below resident on the iGPU. On the RX 7900 XTX the replay
(step 3) is the expected rest of the gap; this window did not split it. The
evicting decode on the RX 7900 XTX moved within run noise (SmolLM3 0.5–0.7%
lower, Qwen3 1.4% higher). The resident rows did not change in code; the 1.9%
SmolLM3 decode difference on the iGPU is one round of noise, not retaken.

### Results of step 3

What was built:

- **Admission.** The adapter's `replays` admits a dense streaming session when
  `DensePagerSession::holds_every_block`, and the runner's `mirror_admits` asks
  `Backend::dense_holds_every_block`. A cache that cannot hold every block keeps
  the static path, unchanged; so does a model the replay cannot express
  (SmolLM3's NoPE layers,
  [`smollm3-record-once-replay`](../backlog/smollm3-record-once-replay.md)).
- **Placement epoch.** `GpuPager::placements` counts every placement change (a
  miss placing its block and its eviction, a rolled-back miss, a placement
  `forget_unsubmitted` takes back); `DensePagerSession::placement_epoch` sums it
  over the pools. A decode recording stores the epoch its slot addresses were
  read at (`DecodeReplay::epoch`).
- **Before every replay or chained submit** (the adapter's `current_replay`,
  called from `execute` and `execute_chain`), the epoch is read under the dense
  session's lock; a moved epoch drops the recording and records again, as a
  rebound buffer does, and the lock is held until the replay has completed.
- **Staging pass.** Before recording, any streamed weight of the graph that is
  not resident yet is staged in a forward of its own (`stage_for_replay`,
  through `DensePagerSession::stage`, blocking submit). The recording then reads
  each slot address through `DensePagerSession::resident_addr`, which changes
  nothing, and fails with an error if a streamed weight is not in that set.
- **Fusion.** The recording drops the Linear+Add fusion of a streamed weight
  through the same helper the static path uses (`unfuse_streamed_adds`); keeping
  the pairs fused was step 5, done since (`6fd58c542`).
- **Statistics.** A replayed step calls no `stage`, so it counts no hit and
  moves no recency; with a slot per block there is no victim to choose, so
  recency decides nothing. `paging.stats` and `dense_pager_totals` say so.

The ordering argument is on `DensePagerSession::stage`: a replay reads only
slots whose copies, with their trailing arena barrier, were submitted and waited
before the recording was made, and that barrier's second scope covers the
replay's pointer reads in either `INFR_GPU_POS` mode; a slot a recording reads
can be written only after its block leaves it, which moves the epoch. It assumes
executes on one backend are serialised, which `serve --parallel` does with its
step baton; the execute sites were traced, as the next paragraph lists. Every
placement change is shown to move the epoch by
`every_placement_change_moves_the_dense_epoch`.

Every execute reachable from `ParallelSeam::generate`
(`generate_dense_vulkan_session` into `generate_dense_backend_bound`) runs
inside a `RequestCtx::gate_pass` scope: placement and the cold init, the
prefix-seed KV copy, the recurrent-state reset, restore and snapshot, the decode
IO allocations, each prefill chunk or layer-major span, the record-once plan's
build and its drop, and every decode-loop iteration (chained chunk, replayed
step, per-token rebuild, and the logits, hidden-state and sampled-id readbacks).
The verify and denoise branches are not reachable from it. The engine's warmup
decodes a token before any request, which stages every block, so under
`serve --parallel` a cache that holds every block is full before two sequences
run and its epoch then moves only on a taken-back or rolled-back placement.
`synthetic_streamed_parallel_sequences_rebuild_on_an_epoch_move` runs two
sequences on one engine with a forced move between them.

Observable: `decode_recordings()` reads one after a streamed decode that holds
every block and none on an evicting one
(`synthetic_streamed_decode_replays_while_every_block_is_held`, F16 and F32,
chain on and off, and `gpu_seam_dense_stream_holding_every_block_replays` on
Qwen3-1.7B Q4_K_M and ERNIE-4.5-0.3B F16), two after a forced epoch move
(`synthetic_streamed_replay_records_again_when_placements_move`,
`VulkanBackend::force_dense_epoch_move_after`), and a one-token prompt on an
empty cache stages every block once, runs no static forward and replays from one
recording (`synthetic_streamed_replay_stages_an_empty_cache_first`). Tokens are
the resident run's and the streamed run's with `INFR_SEAM_REPLAY=0` in every
case.

Measured with the step 0 harness, the tree before the step and after it
interleaved in alternating order over two rounds on the RX 7900 XTX, host CPU
load 0–4% at every start but one (26%, the first round's evicting ERNIE decode
on the tree before), and at least 35.8 GB of host memory free. "Holds all" is
`INFR_CACHE=2G` for Qwen3-1.7B and SmolLM3-3B and 1G for ERNIE-4.5-0.3B; the
evicting control is 800M, 1G and 512M. t/s, round 1 / round 2:

| Case          | before        | after         |
| ------------- | ------------- | ------------- |
| Qwen3 tg128 R | 479.3 / 478.5 | 479.0 / 478.8 |
| Qwen3 tg128 S | 386.4 / 385.5 | 469.4 / 469.1 |
| Qwen3 tg128 E | 59.1 / 58.7   | 58.8 / 58.6   |
| Qwen3 pp512 R | 11953 / 11904 | 12020 / 11857 |
| Qwen3 pp512 S | 12212 / 12079 | 12232 / 12094 |
| Qwen3 pp512 E | 11910 / 11871 | 11999 / 11885 |
| ERNIE tg128 R | 449.9 / 449.5 | 449.7 / 449.9 |
| ERNIE tg128 S | 384.7 / 384.8 | 444.3 / 444.2 |
| ERNIE tg128 E | 71.2 / 71.5   | 72.6 / 71.5   |
| ERNIE pp512 R | 22141 / 22261 | 22330 / 22046 |
| ERNIE pp512 S | 22287 / 22409 | 22805 / 22767 |
| ERNIE pp512 E | 22050 / 21768 | 21804 / 21871 |
| Smol tg128 R  | 228.6 / 227.1 | 228.2 / 228.1 |
| Smol tg128 S  | 251.8 / 251.0 | 251.2 / 251.5 |
| Smol tg128 E  | 21.7 / 21.6   | 21.6 / 21.6   |
| Smol pp512 R  | 6269 / 6275   | 6274 / 6258   |
| Smol pp512 S  | 6333 / 6319   | 6330 / 6303   |
| Smol pp512 E  | 6080 / 6071   | 6094 / 6075   |

The integrated GPU (`Vulkan1`), Qwen3-1.7B tg128, one round, same budgets, host
CPU load 0–6%:

| Case          | before | after |
| ------------- | ------ | ----- |
| Qwen3 tg128 R | 27.39  | 27.42 |
| Qwen3 tg128 S | 26.81  | 27.54 |
| Qwen3 tg128 E | 12.95  | 12.92 |

Streamed decode holding every block is now within 2.0% of resident for Qwen3
(469 against 479) and 1.2% for ERNIE (444 against 450). Fusion (step 5) is the
known difference left: step 0 measured it at about 1% of ERNIE's resident decode
without replay and about 3 t/s of Qwen3's. SmolLM3 does not replay (NoPE) and is
unchanged, as are prefill and the evicting budget, within run noise.

### Checks and measurements not in the step results

**SmolLM3-3B decodes faster streamed than resident** (RX 7900 XTX, tg128: 251.3
t/s at `INFR_CACHE=2G` against 228.3 resident, 2026-11-15). Linear routing is
identical at m = 1, and neither run replays (SmolLM3's NoPE layers keep it off
the record-once replay,
[`smollm3-record-once-replay`](../backlog/smollm3-record-once-replay.md);
resident with `INFR_SEAM_NO_REPLAY=1` is 228.4). The difference was early submit
(`paging.early_submit`), which only a paged forward had then: the streamed run
with `--set paging.early_submit=0` drops to 223.0, and resident with
`INFR_NO_FUSE_ADD=1` (the Linear+Add fusion the streamed run lacks) is 224.8, so
streamed without early submit sits just below resident for the missing fusion.
Resident static decode then recorded the whole forward before submitting, while
the streamed one overlapped recording with the GPU. It has an early submit of
its own since (`submit.early_dispatches`,
[`vulkan-memory.md`](vulkan-memory.md#the-early-submit-of-a-resident-forward)).
One `INFR_PROF_OPS=1` tg64 of each shows the same kernels except the fused
`_res` GEMVs against plain GEMVs plus `add` (resident 40128 dispatches, streamed
44736), but profiling itself serializes the forward (resident with and without
replay give the same 40128-dispatch report, 255.8 and 256.9 ms device total, so
it cannot show the overlap) and the streamed profile's per-dispatch times came
out about twice the resident ones (attention 43.8 against 24.1 us), which reads
as a GPU clock difference under the profiler, not a kernel one.

**The arena-barrier change is checked by output, not by a validator.** The
streamed parity suites passed 5 times on `Vulkan0` and 3 on `Vulkan1` after
barriers went to copies only. Synchronization validation was tried
(`VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation` with
`VK_LAYER_VALIDATE_SYNC=1`, SDK 1.4.357) and logged no hazard, but it logged
none either with `INFR_NOBARRIER=1`, so it was not shown to be running and
proves nothing. In layer 1.4.370, shader accesses count only under
`syncval_shader_accesses_heuristic`, which is off by default and which that run
did not set. Validation also cannot see the arena's pointer reads at all. The
same holds for the streamed decode replay (step 3 above): its ordering argument
is written on `DensePagerSession::stage` and checked only by token identity, the
streamed parity suites passing 5 times on `Vulkan0` and 3 on `Vulkan1` with no
flake.

### The paged MoE decode step (2026-11-14)

Qwen3-30B-A3B and ERNIE-4.5-21B-A3B Q4_K_M on the RX 7900 XTX,
`infr bench -p 0 -n 128`, from a build with temporary timers in `execute_static`
(wall, GPU time from the segment timestamps, time blocked in `vkQueueWaitIdle`
and fence waits, time in `stage_and_window`, router drains), averaged over the
last 64 forwards of a run. Total CPU load 1-6% (`typeperf`) throughout; no other
GPU work was arranged around it. Per forward, `early` = `paging.early_submit`:

| model, configuration                                    | early | wall, ms | GPU, ms | host not waiting, ms | staging, ms | drains | segments | t/s   |
| ------------------------------------------------------- | ----- | -------- | ------- | -------------------- | ----------- | ------ | -------- | ----- |
| Qwen3, `cache=20g -d 365` (all layers resident)         | 0     | 6.071    | 5.176   | 0.698                | 0.007       | 0      | 1        | 160.7 |
| Qwen3, `cache=20g -d 365`                               | 8     | 5.493    | 5.365   | 0.881                | 0.008       | 0      | 8        | 176.6 |
| Qwen3, `cache=20g -d 0` (no misses, readback per layer) | 0     | 8.211    | 5.422   | 0.956                | 0.042       | 48     | 49       | 114.7 |
| Qwen3, `cache=20g -d 0`                                 | 8     | 7.702    | 5.309   | 1.668                | 0.036       | 48     | 98       | 121.4 |
| Qwen3, `cache=4g dram=12g -d 365` (evicting)            | 0     | 12.403   | 5.793   | 4.315                | 3.387       | 48     | 49       | 80.6  |
| Qwen3, `cache=4g dram=12g -d 365`                       | 8     | 12.152   | 5.646   | 5.157                | 3.388       | 48     | 98       | 82.2  |
| ERNIE, `cache=20g -d 365`                               | 0     | 5.838    | 5.138   | 0.505                | 0.004       | 0      | 1        | 166.2 |
| ERNIE, `cache=20g -d 365`                               | 8     | 5.442    | 5.323   | 0.605                | 0.004       | 0      | 7        | 178.2 |
| ERNIE, `cache=20g -d 0`                                 | 0     | 6.720    | 5.018   | 0.630                | 0.014       | 27     | 28       | 141.8 |
| ERNIE, `cache=20g -d 0`                                 | 8     | 6.866    | 5.135   | 1.629                | 0.018       | 27     | 83       | 138.0 |

Before and after, interleaved (`infr bench -r 2`, two runs of each build,
alternated; each cell is the two runs' averages; total CPU load 0.4-5.8% across
the whole matrix):

| model, configuration                   | `HEAD` t/s     | early submit t/s |
| -------------------------------------- | -------------- | ---------------- |
| Qwen3 tg128 `cache=4g dram=12g`        | 50.4, 50.2     | 51.3, 52.4       |
| Qwen3 tg128 `cache=4g dram=12g -d 365` | 76.7, 79.8     | 82.5, 82.1       |
| Qwen3 pp512 `cache=4g dram=12g`        | 444.0, 467.9   | 451.0, 470.0     |
| Qwen3 tg128 `cache=20g -d 365`         | 160.4, 158.7   | 176.8, 177.1     |
| Qwen3 tg128 `cache=20g`                | 116.1, 117.5   | 120.5, 120.3     |
| Qwen3 pp512 `cache=20g`                | 3146.8, 3157.9 | 3193.5, 3199.0   |
| Qwen3 tg128 `-d 365`, resident         | 186.3, 186.4   | 186.4, 186.4     |
| Qwen3 pp512, resident                  | 3153.2, 3142.7 | 3137.6, 3142.4   |
| ERNIE tg128 `cache=4g dram=12g`        | 123.9, 123.8   | 123.6, 123.2     |
| ERNIE tg128 `cache=4g dram=12g -d 365` | 88.8, 88.9     | 89.6, 88.6       |
| ERNIE pp512 `cache=4g dram=12g`        | 1160.9, 1177.6 | 1166.7, 1171.9   |
| ERNIE tg128 `cache=20g -d 365`         | 166.2, 165.8   | 177.9, 178.1     |
| ERNIE tg128 `cache=20g`                | 141.6, 141.5   | 139.8, 139.1     |
| ERNIE pp512 `cache=20g`                | 2995.9, 3024.2 | 3109.2, 3120.8   |
| ERNIE tg128 `-d 365`, resident         | 184.1, 184.5   | 184.5, 184.4     |
| ERNIE pp512, resident                  | 3084.9, 3090.2 | 3063.1, 3073.5   |
| SmolLM3-3B tg128, resident             | 227.8, 227.7   | 228.9, 227.2     |
| SmolLM3-3B pp512, resident             | 3988.9, 3982.9 | 3992.4, 3999.3   |
| Qwen3-1.7B tg32, iGPU, `cache=200m`    | 5.5, 5.4       | 5.6, 5.5         |
| Qwen3-1.7B pp128, iGPU, `cache=200m`   | 117.3, 117.2   | 130.5, 130.2     |

The readback rows above (`cache=20g -d 0`) come from experts no token routed to:
no layer became wholly resident because nothing had read those experts.
`MoePagerSession::request_fills` now has a background thread read them, straight
into a host-memory staging buffer, and a layer that drains for its router ids
copies what is ready into free slots in the segment it is about to wait for
(`stage_ready_fills`), only in pools with a slot for every registered expert. A
budget that holds most of the model (ERNIE at `paging.cache=10g` holds its
routed set, not every expert) never fills and keeps the readbacks. On the RX
7900 XTX (`INFR_DEV=Vulkan0`), `infr bench`, three builds alternated (`HEAD`
without fills; the first fill build, whose forward copied each read expert from
a host buffer into the staging ring; this one), two runs of each; each cell is a
run's average; total CPU load 0.6-8.1% across the matrix (`typeperf`, sampled
before each run):

| model, configuration            | `HEAD` t/s   | first fill build t/s | this build t/s |
| ------------------------------- | ------------ | -------------------- | -------------- |
| Qwen3 tg128 `cache=20g`         | 121.4, 119.8 | 113.1, 113.5         | 117.0, 117.7   |
| Qwen3 tg2048 `cache=20g`        | 123.7, 123.8 | 165.7, 167.7         | 167.6, 168.6   |
| Qwen3 tg128 `cache=20g -d 365`  | 176.8, 176.9 | 177.0, 176.9         | 177.0, 177.2   |
| Qwen3 tg128 `cache=4g dram=12g` | 52.0, 51.8   | 51.9, 52.6           | 52.4, 51.9     |
| Qwen3 tg128 `-d 365`, resident  | 186.1, 186.4 | 186.0, 186.2         | 186.3, 186.4   |
| ERNIE tg128 `cache=20g`         | 139.1, 139.9 | 132.1, 133.8         | 136.6, 135.9   |
| ERNIE tg2048 `cache=20g`        | 141.1, 140.6 | 174.5, 174.5         | 174.4, 174.5   |
| ERNIE tg128 `cache=20g -d 365`  | 177.7, 177.9 | 177.9, 178.1         | 177.9, 177.9   |
| ERNIE tg128 `cache=4g dram=12g` | 122.2, 123.2 | 123.4, 122.8         | 121.8, 122.3   |
| ERNIE tg128 `-d 365`, resident  | 183.8, 184.2 | 184.3, 184.2         | 184.6, 184.3   |

- A layer that is not wholly resident drains the queue for its router ids: 48
  drains a token on Qwen3-30B-A3B, about 37 µs each beyond the GPU's own time on
  the RX 7900 XTX.
- An evicting budget is bound by bytes: about 72 expert misses a token, 3.39 ms
  of staging at about 21 GB/s.
- **Declined, measured:** busy-polling the fence at the router drain (75.1 to
  76.0 t/s against 80.9 to 81.7); splitting an expert's staging copy into 256
  KiB chunks instead of `par_copy_to_mapped`'s 4 MiB (62.2 to 62.5 against 81.4
  to 81.8); cutting every 8 dispatches (149.7 and 151.1 against 177.1 and
  176.6); carrying the cadence across a ring rotation (1 to 2% slower on the
  evicting decode, level on dense).
- **Declined for the fills, measured:** a submission of their own (114 to 117
  against 117), staging in ReBAR VRAM (no faster, and outside the cache budget),
  reading synchronously in the forward (`infr run` decode 5.6 to 2.5 t/s).
- While the fills run, a short decode loses 2 to 3%. With the reads replaced by
  a sleep it loses nothing, so the cost is the reads
  ([`moe-fill-left`](../backlog/moe-fill-left.md)).

## 10. Weights that do not fit memory — the mmap/page-cache baseline

The phase-0 measurement for the tiered weight pager: what the GGUF mmap plus the
OS page cache deliver today when the weights do not fit the memory the process
may use. It is the bar this design has to beat, and every later phase re-runs
this harness.

`scripts/paging-baseline.py`, CPU backend, Llama-3.2-1B-Instruct **F16 (2.48
GB)**, r=2, each run started cold (`posix_fadvise(DONTNEED)` on the model). The
squeeze is a cgroup-v2 `MemoryMax` rather than a bigger model — page cache
charged to the cgroup is reclaimed under the limit, so the access pattern is the
one a 60 GB model shows on a 48 GB host while the sweep still runs in minutes.
`majflt` is major faults (`ru_majflt`), `read` is what the process pulled off
the device (`ru_inblock`).

| MemoryMax | pp512 t/s | pp majflt | pp read | tg32 t/s | tg majflt | tg read |
| --------- | --------: | --------: | ------: | -------: | --------: | ------: |
| unlimited |      48.0 |     2 407 | 1.87 GB |    21.72 |     5 584 | 2.37 GB |
| 3 GB      |      46.9 |     2 406 | 1.87 GB |    22.48 |     5 870 | 2.37 GB |
| 2 GB      |      45.9 |     4 649 | 3.62 GB | **0.96** |   460 780 |  100 GB |
| 1.5 GB    |      46.6 |     5 061 | 3.73 GB | **0.67** |   419 517 |  153 GB |
| 1.2 GB    |      47.5 |     5 046 | 3.73 GB | **0.66** |   426 478 |  154 GB |

**Decode falls 23–33×** the moment the limit bites (22.5 → 0.96 → 0.67 t/s)
while **prefill is flat** (46.9 → 46.6, −0.6%). That split is the whole physics
of streaming weights: prefill amortizes one weight sweep over 512 tokens and
read only 3.7 GB for the entire run, decode pays a sweep per token.

**The page cache is doing worse than no cache at all.** At 1.5 GB it moved 153
GB for 32 tokens — 4.8 GB per token against a 2.48 GB model, i.e. **1.9× the
whole model per token**, where never caching anything would have read 1.0×. The
extra comes from evicting by recency against a cyclic sweep (every page dropped
just before its next use) plus 4 KiB fault granularity and readahead pulling in
neighbours that are evicted before they are read. It is not a small constant to
shave: it is the policy being wrong for the access pattern, which is the case
`Pager::schedule` already handles for VRAM.

**Not measured here:** the Metal path, and any model whose blob genuinely
exceeds host RAM — the largest local blob is Llama-4-Scout Q2_K at 36.8 GiB
against 60 GB of RAM, so the cgroup squeeze is what stands in for that case.
Both are gaps in the baseline, not results. The Vulkan path is measured below,
with a forced VRAM budget standing in for a card the model overflows.

### The host tier against that baseline (CPU backend)

Same harness, same model, `--dram 1g` adding a second arm that runs with
`paging.dram=1g` — a 0.81 GB arena of 1 MiB+ weight blocks read from the file by
`pread`, evicted by the cyclic-sweep policy instead of by recency:

| MemoryMax | mode | pp512 t/s | tg32 t/s | tg majflt | tg read |
| --------- | ---- | --------: | -------: | --------: | ------: |
| 2 GB      | mmap |      45.2 |     1.01 |   489 002 |   94 GB |
| 2 GB      | dram |      43.8 | **1.29** | **1 459** |   75 GB |
| 1.5 GB    | mmap |      47.8 |     0.63 |   448 882 |  153 GB |
| 1.5 GB    | dram |      44.2 | **1.30** | **2 136** |   75 GB |

**Decode is 1.28× faster at a 2 GB cap and 2.06× at 1.5 GB**, with **210–335×
fewer major faults** — the stalls moved from 4 KiB page faults inside kernel
loops to whole-block reads at the op boundary.

**The tier's read volume does not move with the cap** (75 GB at both, against
mmap's 94 → 153 GB as the cap tightens). That is the design claim, measured:
per-pass traffic is `model − resident`, and `resident` is what the budget says,
not what the kernel decided to keep. mmap gets _worse_ as memory gets tighter
because recency eviction against a cyclic sweep re-reads what it just dropped.

**Prefill costs 3–7.5%** (45.2 → 43.8, 47.8 → 44.2). Prefill was never the
problem — it amortizes one weight sweep over 512 tokens — so this is the tier's
extra copy showing up where there was nothing to fix. Nothing here is free; this
is what it costs.

Reproduce: `scripts/paging-baseline.py MODEL --limits 2G,1.5G --dram 1g`.

### The same tier under Vulkan dense streaming — now ahead of mmap

Same harness with `--dev Vulkan0 --cache 2g` (a forced 2 GB VRAM paging budget,
identical in both arms, which is what puts the run on the dense streaming path
at all). Qwen3-14B **Q8_0 (15.70 GB)**, `--prompt 64 --gen 8 --reps 1`. Every
row below is from the SAME binary; each `dram` row is paired with the `mmap` arm
of its own run, because the two alternate within one invocation:

| MemoryMax | mode      | pp64 t/s |  tg8 t/s | tg majflt | tg read |
| --------- | --------- | -------: | -------: | --------: | ------: |
| unlimited | mmap      |    110.7 |     1.74 |     6 091 |   15 GB |
| unlimited | dram `3g` |    110.7 |     1.75 |     1 568 |   15 GB |
| 8 GB      | mmap      |     11.3 |     0.18 |    66 108 |  232 GB |
| 8 GB      | dram `3g` |     15.6 |     0.24 |     1 653 |  174 GB |
| 8 GB      | dram `7g` |     25.0 |     0.39 |     1 728 |  110 GB |
| 8 GB      | dram auto | **24.3** | **0.38** |     1 913 |  110 GB |

The `mmap` arms pass `paging.dram=0` explicitly. That matters now that an unset
budget means "size it yourself": omitting the flag would quietly make the
baseline a second paged run and report a ratio near 1.0 for a tier doing plenty.

**The tier beats the mmap it replaces by 2.11x on decode** and 2.17x on prefill
with the budget it picks ITSELF — no flags — and is at parity when memory is
plentiful (1.75 vs 1.74; it does not regress the case it is not for). Major
faults are 35x lower under the cap and read volume falls 232 → 110 GB.

**The automatic budget is worth as much as the hand-tuned one.** `auto` measured
0.38/24.3 against the best budget found by sweeping, `7g`, at 0.39/25.0 — inside
the run-to-run spread. It gets there by asking the host what it can spare
(`MemAvailable`, floored by the tightest cgroup limit — §4.1 above), leaving an
eighth in reserve, and never budgeting past the pageable bytes. Under this 8 GB
cap that lands on 7.44 GB, which is why it matches the swept answer.

**The budget was the biggest lever in the whole feature, which is why it is no
longer a question the user is asked.** `3g` against `7g` is worth **1.6x on its
own** (0.24 → 0.39), because a bigger arena means fewer bytes read per pass and
this regime is bound by nothing else. That used to be a number the user had to
guess, with an unset budget disabling the tier outright on exactly the runs that
needed it. Note the arena must stay ANONYMOUS memory for a large budget to be
safe: the kernel then reclaims page cache in its favour, which is why a 7 GB
arena under an 8 GB cap does not thrash (major faults flat at ~1 700). The
"double-caching halves the budget" claim this document used to carry was
**wrong**, and a `mincore` probe is what settled it.

**Three fixes got the tier from 0.79x to here, and measurement found all
three.**

_The reader, worth 1.29x/0.79x._ The tier sat at 0.79x of mmap on decode until
`FileBlockIo::read_block` stopped being a single `pread`. A drive delivers its
bandwidth on queue depth: measured on this NVMe over 16-128 MB blocks, one
positioned read sustains 1.2-1.5 GB/s while the device does 2.2 GB/s at depth
2-4 (8 and 16 buy nothing). A serial reader was therefore losing to the mapping
for a structural reason — the kernel issues readahead faults in parallel for
free. One block is now split across `IO_FANOUT` concurrent positioned reads.
**Read volume, fault counts and residency policy were all unchanged** across
that fix; only bandwidth moved, which is the signature a reader-only change
should leave and the reason to believe the gain is the one claimed.

_The admission doorkeeper, worth a further 10% of bytes read._ The arena sits
under a tier that only calls down on ITS misses, and on the first pass nothing
is resident above — so admitting on the FIRST miss filled the arena with exactly
the prefix the VRAM pager then keeps resident forever, blocks that never call
down again. `INFR_PAGER_STATS` showed it plainly:
`host0: hits=50 misses=9 slots=9`, 9 slots holding 9 blocks of which only 5
could ever be hit. Admission now needs a SECOND miss, which no block the tier
above keeps ever reaches. Useful hits per pass went 5 → 9, bytes read −10.5%,
decode 0.22 → 0.24 and prefill 13.2 → 15.6.

_Auto-sizing, worth 1.6x — and the one nobody could have got by reading code._
Every figure above was taken with a budget picked by sweeping, which no user
would do. The tier now measures what the host can spare and sizes itself,
landing on 7.44 GB under this cap and within run-to-run noise of the swept
answer. Two things had to be true for that to be safe: the budget is capped at
the pageable bytes (past that it buys nothing), and the probe honours **cgroup
limits** — `/proc/meminfo` reported 54.6 GB inside an 8 GiB scope, and sizing an
anonymous arena from that figure is an OOM kill in any container.

**Before that came a fix worth 1.6x, which the first measurement is what
found.** The tier originally pinned each block in its arena and memcpy'd it to
the pinned ring, and measured 0.83 t/s decode / 54.7 t/s prefill unlimited —
0.48x and 0.50x of mmap. The cost was structural: on CPU the arena _replaces_
the mapping (the kernels read the slot directly, no copy added), but on Vulkan
the bytes must reach the ring either way, so `disk → arena → ring` is one copy
more than `page-cache → ring`. `HostPager::fill` now admits a block only while a
slot is free and, once the arena is full, reads it **straight into the ring** —
which is also the right residency call, because under a cyclic sweep the block
that just missed is the one whose next use is furthest away. Decode went 0.83 →
1.36 and prefill 54.7 → 85.8; the concurrent reader and the doorkeeper took it
from there.

**What is left is reading fewer bytes, not overlapping the reads.** This regime
is I/O-bound by orders of magnitude — roughly 12 GB read per token against tens
of milliseconds of GPU compute — so prefetch, which hides a read behind compute,
has almost nothing to hide it behind. That is why the two fixes that worked were
a faster reader and a smarter admission rule, and why the remaining items are
about volume: auto-sizing the budget (above), and a chunked prefill that
re-reads the whole model once per chunk — `ceil(prompt / ubatch)` full sweeps,
which at the 1024-row default makes a 32k prompt 32 of them. Layer-major prefill
would read it once. What is left of both is in backlog
**[`paging-optimizations`](../backlog/paging-optimizations.md)**.

_Corrected, because this document asserted otherwise._ The tier was said to be
held back by double-caching — a buffered `pread` leaving a page-cache copy of
what the arena already holds — with `posix_fadvise(DONTNEED)` ruled out because
`Gguf::open` maps the whole file. A `mincore` probe says both halves were wrong.
`DONTNEED` **does** reclaim mapped-but-untouched pages (65 536 → 0 in the
probe); only pages actually faulted THROUGH the mapping are pinned, and the tier
never touches paged ranges that way. And the fix is not needed anyway: an
anonymous arena already wins page-cache reclaim under a cap, which is what the 7
GB row above demonstrates.

**`paging.dram` is still off by default on the Vulkan path**, but the reason has
changed: the performance case is now made, and what is missing is coverage
(measured on one GPU, one drive, Linux only — the concurrent reader's speedup is
explicitly unverified on Windows, where a non-overlapped handle serializes
concurrent reads).

### The per-read file check (2026-11-25)

Linux, warm page cache (each read is a memcpy, so the check's share is at its
largest), Qwen3-0.6B-Q4_K_M cut into equal blocks, 40 passes with the check on
and off interleaved in one process, three runs at load average 1.2–1.6:

- `FileStamp::of` alone: 96 ns.
- 64 KiB blocks: +4.6% to +4.9% (about 100 ns on 2.1–2.2 µs).
- 256 KiB blocks: +0.65% to +1.24% (about 60–110 ns on 8.6–8.7 µs).
- 1 MiB blocks: +0.02% to +0.50%.
