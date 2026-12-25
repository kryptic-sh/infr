# Keeping more activation memory may speed up prefill under WDDM

2026-12-22.

Qwen3-8B Q4_K_M `pp2048@d0` on the RX 9060 XT under AMD Windows still opens
blocks over 11 forwards: activation buffers of `DEDICATED_MIN` or more are
dedicated and freed every forward. Turning the removed activation cache off (48
opens) cost about 25 ms per pp2048 there and nothing under RADV, so an open
looks expensive under WDDM. Not measured: whether removing the rest helps. The
activation recycler was removed on 2026-12-25; `memory.retain_mib` remains the
way to keep more empty pool blocks.

- **First, on windows-9060xt, no code:** defaults against
  `memory.retain_mib=512`, on Qwen3-0.6B and 8B, and on Qwen3-30B-A3B streamed.
  On the RX 7900 XTX (RADV) `memory.retain_mib=512` moved speed by about 1% or
  less and cost about 320 MiB more at peak (`docs/internals/vulkan-memory.md`).
- **If it wins:** a driver-scoped row for WDDM.
