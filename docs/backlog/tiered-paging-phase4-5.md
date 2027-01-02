# Tiered weight paging: phase 4 unbuilt, three phase-5 levers in

2026-08-04.

**Tag:** design slice 2026-08-04 · **Blocked on:** phase 4 needs Apple hardware
this host does not have

`docs/internals/disk-streaming.md` carries the design, the per-phase
verification and what phases 0-3 delivered. What is left:

- **Phase 4, Metal / UMA collapse.** Unbuilt and **unverifiable here**: no Apple
  hardware, and `infr-metal` does not compile on this box. Writing it blind
  would produce code whose only evidence is that it type-checks in CI. Today the
  Metal backend has no pager and does not mmap: every weight is a
  `StorageModeShared` `MTLBuffer` (wired anonymous memory), so a model larger
  than RAM cannot load. Unified memory removes the VRAM/DRAM split but not the
  working-set limit. Its own precondition is the `qui_cache` gate below: the
  cache keys on `MTLBuffer::id()`, but the factored arm copies the transformed
  weight out and retains it unboundedly, while the arm for formats in
  `weight_qui`'s `native_kern` table reads the bound buffer directly
  (`docs/internals/disk-streaming.md` still says Q4_K/Q6_K for that arm; the
  table is wider now). Streaming is a standing project goal, and this is its
  Metal half; [metal-parity-through-ci](../plan/metal-parity-through-ci.md)
  lists it under "Blocked on a Mac". The options and their trade-off are written
  out in the plan's §7 as an open question for the user — do not re-derive them.
- **Prefetch is deprioritized.** It is still unbuilt on every backend
  (`HostPager::pin` reads synchronously, and on Vulkan under the dense/MoE
  session mutex). The tier is I/O-bound by orders of magnitude, so hiding a read
  behind compute has nearly nothing to hide it behind
  (`docs/internals/disk-streaming.md`, "What is left is reading fewer bytes, not
  overlapping the reads"). Prefetch only becomes interesting once the arena is
  big enough that the tier stops being I/O-bound. Do not build it before then.
- **The reader's concurrency, by platform.** `FileBlockIo` splits a block across
  `IO_FANOUT` concurrent positioned reads, measured 1.2-1.5 → 2.2 GB/s on Linux
  on the Samsung 980. Untested on macOS. A rotational disk is also untested and
  is the one case where the concurrency could plausibly HURT (seek
  interleaving); nothing in the code adapts to device type.
- **The rest of phase 5**, still gated on measurements not taken: io_uring only
  if the reader proves queue-depth bound beyond what `IO_FANOUT` concurrent
  `pread`s reach (on this drive they already hit the device ceiling, so there
  may be nothing left), frequency-warmed DRAM for MoE-on-GPU, exclusive
  VRAM/DRAM placement for MoE, and multi-GPU/MTP coverage (TP/EP/pipeline
  binders and MTP's second weight set bypass the tier entirely).

Constraints the remaining phases must handle, recorded so they are not
rediscovered:

- `infr-metal`'s `qui_cache` factored arm copies the transformed weight out and
  retains it unboundedly, keyed by `MTLBuffer::id()`. Correct, but it is a
  second full copy of every touched weight in host RAM, so a paged Metal model
  must gate or budget it (plan §3.4).
- **Host paging is single-process-shaped.** `HostPager`'s exhaustion error names
  `paging.dram`, but nothing sizes the arena against `infr serve --parallel N`:
  the floor is N concurrent working sets and only 1 is priced. A tight budget
  under `--parallel` will surface as that error rather than a deadlock, which is
  the safe failure, but the sizing is still not done. The Vulkan tier is less
  exposed than the CPU one — `DensePagerSession::stage` drops its pin before
  returning, so its floor is one slot per pool regardless of N — while the CPU
  interpreter holds a whole op's pins across the op.
- **The per-read file check (2026-11-25): what it leaves.**
  `FileBlockIo::read_block` re-stats every shard a block touched, after the
  read, and fails it by name on a changed length or mtime. Its measured cost is
  in `docs/internals/disk-streaming.md`, "The per-read file check"; the blocks
  that matter are experts, a few hundred KiB each. A cheaper form (stat once per
  request or per forward pass) was not built; it would give up catching a change
  between two reads of the same request. Windows' `metadata()`
  (`GetFileInformationByHandle`) was not measured. What it leaves: a block
  already resident in the DRAM arena before the change keeps being served (it
  holds the bytes the model loaded, so it is consistent, not wrong); nothing
  reloads, so every later request fails until a restart; and the failure has
  only been driven by unit tests, never through `infr serve` or a paged run. A
  failing `fstat` after a read is reported with the path and the read's own
  error, but no test drives that path.

- **Concurrent reads on Windows:** a handle not opened with
  `FILE_FLAG_OVERLAPPED` has its concurrent reads serialised by the kernel, so
  `IO_FANOUT` may buy nothing there. Not measured.
- **Closing check for streaming:** one dense and one MoE model, on CPU,
  integrated and discrete GPU, at three budgets.

Exclusive placement and frequency-warmed DRAM are tracked in
[`moe-eviction-policy`](moe-eviction-policy.md).

The reader's fan-out does not reach single experts, which are smaller than its
smallest piece: [paged-moe-staging](../plan/paged-moe-staging.md).
