# Int8 decode moved away from the reference on the RX 9060 XT

2026-12-26.

**Tag:** vulkan · accuracy · amd

`gpu_deep_tolerance_qwen35` (Qwen3.5-0.8B Q4_K_M, 16,449 tokens) passes on the
RX 9060 XT under AMD's Windows driver 26.12.1, but the `gpu` (int8) config's
decode is further from the CPU reference than it was:

| Decode, int8       | `70cb7b8e` | `25e1b4a2e` |
| ------------------ | ---------- | ----------- |
| mean KL            | 2.35e-4    | 3.92e-4     |
| worst KL           | 1.12e-3    | 2.50e-3     |
| worst top-k cosine | 0.999494   | 0.998177    |

Its prefill barely moved (mean KL 7.65e-7 to 7.84e-7), and the float configs'
decode stays at a mean KL of 5.8e-7 or less. One deep prompt is one sample, so
this is not yet shown to be a trend.

`infr tune show` gives the same value on both commits for every parameter they
share, except the removed `memory.act_pool_max_mib`. Two suspects, neither
tested:

- **`rmsnorm.fuse_q8`**, new and on by default up to a width of 1,024, which is
  this model's.
- **The hd256 BM=16 coopmat flash prefill** (`9bb80f5ae`), which can change the
  state that decode starts from. No tuning parameter turns it off for this test:
  `attn_flash.min_rows` moves only chunks under 64 rows, and from 64 rows flash
  is taken whatever it says (`small_m_deep_covers`). Only `INFR_COOPMAT=0`
  avoids the kernel today, and it changes the GEMMs too. A switch for it is
  planned. In the same test one configuration's prefill now logs
  `attention F32 F16-operand` where it logged `F32`.

**To do:** run the test on two prompts with `rmsnorm.fuse_q8` off, and, once the
switch exists, with the flash kernel off. If the fusion is the cause, also
measure what it gains in t/s on this model, so that the owner can weigh the two.
