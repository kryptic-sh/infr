# Multi-row norms on wide models take the slow fused Q8 kernel

2026-12-27.

**Tag:** vulkan · performance

`rmsnorm.fuse_q8_max_dim` is applied only to one row (`norm_rope.rs`,
`arena_scratch/q8_producer.rs`), so a multi-row batch on a 2048- or 4096-wide
model runs the fused norm and quantize, which quantizes serially. On Qwen3-8B
norm plus quantize took 1.22 ms a forward against 0.98 ms before the fusion.

RX 7900 XTX under RADV, `infr bench <model> -p 4 -n 0 -r 20`,
`unsloth/Qwen3-8B-GGUF:Q4_K_M`, tree `dbc3dd9a1`, under `gatr perf`, mean of a
forward and a reversed pass. The arms after v0.10.0 are **scratch builds** with
the two host fixes (byte-range barriers, cached `admits`):

| Arm                                 | t/s   | of v0.10.0 |
| ----------------------------------- | ----- | ---------- |
| v0.10.0                             | 478.8 |            |
| both fixes                          | 432.1 | 0.90       |
| both fixes, `rmsnorm.fuse_q8=false` | 451.7 | 0.94       |

A second run with a kept-arena scratch build added `INFR_FUSE_ADD=0` (no prefill
Linear+Add fusion) to `fuse_q8=false`: 466.4 against v0.10.0's 480.0 (0.97),
about 2% over `fuse_q8=false` alone.

**Open:**

- Apply `fuse_q8_max_dim` to small multi-row batches in both places. The fused
  and separate kernels are documented as bit-identical. Measure `pp8` to `pp64`
  first: more rows may favor the fusion. Only the switch that turns the fusion
  off everywhere was tried.
- The rest of the 8B gap is unexplained. `memory.act_arena=false` does not move
  it.
