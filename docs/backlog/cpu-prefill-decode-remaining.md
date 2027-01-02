# What the CPU backend still leaves on prefill and decode

2026-11-14.

On the 9950X3D under Windows, pp512 is level with llama.cpp and decode within
about 6% (figures and what was declined: `docs/perf/cpu.md`, "Qwen3-1.7B pp512
and decode"). Not tried:

- **Attention:** a register-blocked q·k tile, several queries against several
  keys, keeping `dot`'s order so the bits stay.
- **Decode past 8 threads**, where the gap is. Not profiled. Candidates: the
  per-op handoff (about 480 ops a token), serial ops between the GEMVs, and
  quantizing the same input again for Q, K, V and for gate and up.
- **First forward on Windows:** the mapping gets no read-ahead hint there. Try
  `PrefetchVirtualMemory`; it may only fill the standby list.
- **Smaller:** a vectorized `q6k_pack_group_into`; a 16-row by 4-token tile for
  the packed GEMM; MoE stage C's activations from tiles of the gate/up block.

**Thread placement (`infr_plat::cpu::spread_placement`, Windows only), not
verified:**

- Hybrid CPUs: whether the default should be the P-cores alone (an 8P+16E part
  gets 24 threads).
- More than 64 logical processors: `process_mask` may confine everything to one
  group.
- Job objects with CPU-set limits, and parked or allocated CPU sets.
- Work that falls back to rayon threads gets no placement.

Linux is in the physical-core thread item
([`physical-core-threads-off-windows`](physical-core-threads-off-windows.md)).

The attention tile is slice A3 of
[cpu-attention-at-depth](../plan/cpu-attention-at-depth.md).
