# Some kernels on the Raphael gain at 64 lanes, others lose

2027-01-02.

**Open.** On the Raphael (RDNA2, 2 CUs, RADV) the converted kernels run at 32
lanes. With the whole device at 64 lanes (`INFR_SUBGROUP_WIDTH=64`) short
prompts and shallow decode are faster, and decode at depth is slower. Which
kernels gain and which lose is not known, so there is no row to add yet.

**Evidence.** Qwen3-0.6B `Q4_K_M` on the Ryzen 9 9950X3D's Raphael, RADV of Mesa
26.3.3, `91554a7c8` under `gatr perf`, 3 reps a run, two runs per arm in
mirrored order, t/s. "Before" is the v0.12.0 release build. The 1-minute load
fell from 3.0 to 1.1 over the runs.

| Shape      | Before       | 32 lanes     | 64 lanes     |
| ---------- | ------------ | ------------ | ------------ |
| `tg128@d0` | 78.6, 78.6   | 78.3, 78.3   | 83.6, 83.6   |
| `tg64@d4k` | 40.8, 40.8   | 40.8, 40.7   | 37.0, 37.1   |
| `pp4@d0`   | 264.1, 262.0 | 262.2, 262.9 | 295.4, 295.3 |
| `pp16@d0`  | 277.7, 277.5 | 280.3, 280.2 | 321.1, 321.4 |

It is not the register-row GEMV: on a Ryzen 5 7600's Raphael (RADV, Mesa 26.3.1)
`tg128@d0` read 76.6 and 76.9 with that kernel at 32 lanes and 77.0 and 76.9
with its two builds at 64.

**To do,** as part of S9 of [tunable-kernels](../plan/tunable-kernels.md):

- Find the kernels that gain, one width at a time, from end-to-end runs or the
  driver's shader statistics. A per-op profile alone can charge one dispatch's
  end to the next.
- For each, first ask whether its 32-lane layout fits the card: a workgroup of
  several subgroups can leave some of them without work. A better layout helps
  every RDNA card; a 64-lane row helps one.
- Where 64 lanes stay ahead, give the family a width parameter (`WIDTHS` in
  `crates/infr-vulkan/src/tuning/width.rs`) and the Raphael a row, with the
  emulated order and the tolerance gate at that width.
