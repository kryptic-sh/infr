# What the MoE fill slice found and left

2026-11-14.

**Tag:** vulkan · perf · paging · **Blocked on:** nothing

Found while adding fills (`MoePagerSession::request_fills`, `stage_ready_fills`,
the drain arm of `execute_paged_moe` in `adapter/paged_moe.rs`); the
measurements are in `docs/internals/disk-streaming.md`, "The paged MoE decode
step".

- **A short decode from no prefill still pays for the fill reads.** At
  `paging.cache=20g`, tg128 with no prefill is about 3% below the build without
  fills on Qwen3-30B-A3B and 2% on ERNIE, and the first fill build was 6% and 5%
  below. The closed pager-eviction plan pinned it on the reader's file reads
  themselves (the sleep A/B and the interleaved figures), and the decode made no
  demand miss in either timed rep, so the reads are not delaying routed misses
  on the shared handle either. What in the reads slows the forward was not
  found: CPU or cache interference of the kernel's buffered-read copy,
  interrupts, or the file cache are all unchecked guesses. Two things to try,
  both outside the fill code: a file handle of the reader's own opened for
  overlapped or unbuffered I/O (on Windows `FileBlockIo` opens `IO_FANOUT`
  synchronous handles per shard, `docs/internals/disk-streaming.md` §3.5), and
  reading a run of a bank's adjacent experts in one call (`HostPager::read`
  reads one block).
- **Fill throughput is the reader's, and it is slow.** One background thread
  reads one expert at a time; an expert no token routed to was never read, so it
  comes off the drive cold. More reads in flight would shorten that (one 0.9 MB
  Qwen3 expert per 1.3 to 6.1 ms, with stalls of 48 to 200 ms, on 2026-11-14),
  under the same handle caveat as above.
- **Only a cache that holds every expert fills.** Filling a budget that holds
  only the routed set would need a policy for which free slots a fill may take
  without starving a later routed miss; not designed. The GPU-side LUT with a
  miss flag and redo (the closed pager-eviction plan, step 5) is the general
  answer for those budgets.
- **The demand gate is per layer and per forward.** A layer requests fills only
  when no expert was missed since its previous call; one miss anywhere cancels
  the queued reads. A decode that keeps missing now and then (a long, varied
  generation from a cold cache) therefore fills slowly. A stricter gate (eight
  whole forwards without a miss before any read) was measured and was not faster
  at tg128 (the closed pager-eviction plan), so the softer direction (a miss
  rate) is the one left untried. Because any demand miss cancels every queued
  fill, a varied generation may not start filling until its routed set is nearly
  warm; the end-to-end test (`gpu_seam_paged_moe_fills_until_wholly_resident`)
  repeats one prompt, so it does not show this, and it is unmeasured.
- **`infr run` at `paging.cache=20g` prefills a 9-token prompt in about 6.7 s**
  (Qwen3-30B-A3B, before and after this change alike). Not investigated; likely
  the same cold reads as
  [`paged-early-submit-left`](paged-early-submit-left.md)'s last item.
- **Not verified:** a model whose expert pools mix slot sizes (UD quants), where
  one role's pool can hold every expert and another's cannot — such layers never
  fill, by `MoePagerSession::fills_layer`, but no test runs one. Throughput was
  measured on the RX 7900 XTX only; the integrated GPU ran the fill tests for
  correctness, not for speed.
- **Test gaps:** no test kills the reader inside a session or a forward (the
  dead-reader path is tested on `FillReader` alone, in `pager/pager_tests.rs`),
  and concurrent forwards on one backend were not reviewed against
  `MoePagerSession::fills_copied`, which frees every staging slot whose
  recording's serial is at most the one just waited. The case to check: a second
  forward on another thread holding a recording with a lower serial that is not
  yet submitted, whose slots that call would free while its copies have still to
  run. Not reviewed.
- **The reader is still joined under the `moe_pager` lock on the rare paths:**
  `end_forward` hands it back to be dropped outside the lock, but turning fills
  off (`MoePagerSession::fills_off`, on a failed fill or a dead reader) and the
  last staged slot of an off session (`release_staged_fills`) drop it in place,
  waiting for a read in progress. Once per session at most; left as is.

A reader with several reads in flight is planned in
[paged-moe-staging](../plan/paged-moe-staging.md).
