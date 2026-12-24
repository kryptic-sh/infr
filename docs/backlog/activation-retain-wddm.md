# Keeping more activation memory may speed up prefill under WDDM

2026-12-22.

With the activation recycler on, Qwen3-8B Q4_K_M `pp2048@d0` on the RX 9060 XT
under AMD Windows still opens 28 blocks over 11 forwards: an activation of
`DEDICATED_MIN` or more is dedicated, and the recycler never holds it. Turning
the recycler off (48 opens) costs about 25 ms per pp2048 there and nothing under
RADV, so an open looks expensive under WDDM. Not measured: whether removing the
rest helps.

- **First, on windows-9060xt, no code:** defaults against
  `memory.act_pool_max_mib=512`, the same with `memory.retain_mib=512`, and the
  recycler off, on Qwen3-0.6B and 8B, and on Qwen3-30B-A3B streamed. On the RX
  7900 XTX (RADV) the first two moved speed by about 1% or less, and the second
  cost about 320 MiB more at peak (`docs/internals/vulkan-memory.md`).
- **If it wins:** a driver-scoped row, and it counts towards building plan 46,
  the activation arena.
