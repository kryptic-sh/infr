# Short turns at 16k are slower than in v0.10.0 on the RX 9060 XT

2027-01-02.

**Tag:** vulkan · performance · amd

Qwen3-0.6B `Q4_K_M`, AMD Windows 26.12.1, one session under `gatr perf`, each
build once forward and once backward, the second half of 10 reps, no rep pause,
t/s:

| Build       | `pp16@d16k` | `pp8@d16k` |
| ----------- | ----------- | ---------- |
| `633b548e`  | 753 / 752   | 415 / 413  |
| v0.10.0     | 813 / 824   | 436 / 434  |
| v0.11.0     | 777 / 767   | 419 / 420  |
| `1213914b3` | 774 / 790   | 427 / 425  |
| `52f1da56e` | 785 / 782   | 424 / 427  |

**Open:** the commit or commits between v0.10.0 and v0.11.0 that took about 6%
on 16 rows and about 4% on 8; at `52f1da56e` 4% and 2% are left.
`attn_flash.sg_rows` moves these cells to another shader
([`amdwin-long-prompt-loss`](amdwin-long-prompt-loss.md)), so look again once it
is the default. Related, under RADV on another card:
[`qwen3-deep-prefill-v010-gap`](qwen3-deep-prefill-v010-gap.md).
