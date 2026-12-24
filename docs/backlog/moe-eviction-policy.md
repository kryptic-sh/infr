# A better eviction policy for paged MoE decode

2026-11-13.

On a recorded Qwen3-30B-A3B decode with a fifth of the experts in VRAM, half of
the misses are avoidable (`docs/internals/disk-streaming.md`, "What recorded
traces show about eviction"). Each is an expert upload, and possibly a disk
read. Two questions, both answered in the simulator first
(`infr_core::pager::sim`, where a policy is one `Policy` impl):

- an admission filter by frequency (TinyLFU, S3-FIFO, ARC, LFU with aging): pick
  by misses on the recorded traces, then by bookkeeping cost;
- exclusive placement: DRAM holds the next-hottest experts, not the last missed.
  Needs a two-tier simulation, which does not exist.

Also seen: a prefill sweep evicts the decode's hot experts (ERNIE-21B at
`paging.cache=4g`: 21.6 ms a forward right after the prefill, 7.2 ms later).

- **A wholly resident layer's experts all rank as used, routed or not.** The
  cost is gone (`all_resident` and `touch_all_hits` are one call per layer and
  role: a block group in `Pager`, `pager::groups`), but the policy was kept on
  purpose: a group touch is defined as an MRU touch of every member in id order,
  and the recorded Qwen3-30B-A3B runs (18 GB and 4 GB/12 GB budgets) make
  identical eviction decisions before and after. So after a fast-path token
  every expert of the layer ranks above anything used earlier, in id order, and
  a miss that reaches such a layer takes its lowest-numbered expert, not its
  least-routed one. Ranking by routed use needs the routed ids on the host — the
  readback the fast path exists to avoid — or a usage record the GPU writes and
  the host reads later, off the critical path. To decide after a `sim`
  comparison on an almost-resident trace whether any other ranking misses less
  there; none was run.
