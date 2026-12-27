# gemma-3-1b `pp4@d16384` is 15% behind v0.10.0 on the RX 7900 XTX

2026-12-27.

**Tag:** vulkan · performance

`infr bench unsloth/gemma-3-1b-it-GGUF:Q4_K_M -p 4 -n 0 -d 16384 -r 8` under
RADV and `gatr perf`, the mean of a forward and a reversed pass, 1-minute load
below 1:

| Build                                                        | t/s    | of v0.10.0 |
| ------------------------------------------------------------ | ------ | ---------- |
| v0.10.0                                                      | 1110.1 |            |
| `dbc3dd9a1`                                                  | 755.6  | 0.681      |
| with byte-range barriers, cached admissions, fused-norm rows | 946.6  | 0.853      |

A per-op profile of the same cell (`INFR_PROF_OPS=1`, `-r 3`, untimed) shows
both v0.10.0 and the new build running `attn_partial_bda`, and less kernel time
in the new one: 8.9 ms against 9.3 ms over the three reps. So the gap is not in
the kernels. That it is host time is inferred, not measured.

**Open:** run the cell with `memory.act_arena=false` against the default and
v0.10.0, and take a host profile of both builds.
