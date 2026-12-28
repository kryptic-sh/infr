# Qwen3-1.7B `pp512@d16384` is 4% to 5% behind v0.10.0 on the RX 7900 XTX

2026-12-27.

**Tag:** vulkan · performance

The two host fixes (byte-range barrier tracking, cached `KernelLimits::admits`)
do not move this cell.
`infr bench unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d 16384 -r 6` under
RADV, tree `dbc3dd9a1`, under `gatr perf`, mean of a forward and a reversed
pass, the last arm a **scratch build**:

| Arm        | t/s    | of v0.10.0 |
| ---------- | ------ | ---------- |
| v0.10.0    | 6728.3 |            |
| candidate  | 6452.2 | 0.96       |
| both fixes | 6476.4 | 0.96       |

With the row limit of the fused norm as well, on a busier machine, the cell ran
at 6467.8 t/s against v0.10.0's 6798.2 (0.951).

From per-op profiles, of a forward of about 76 ms:

- About 0.4 ms is `attn_flash_combine`, whose loop `9bb80f5ae` rewrote for
  256-wide heads.
- About 0.3 ms is the prefill Linear+Add fusion.
- The other 2 ms or so comes and goes between runs and slows most kernels, so no
  cause is named.

**Open:** give the combine shader its single-element path back for narrower
heads, measure the Linear+Add fusion at depth, and find the rest.
