# Does keeping more activation memory still help under WDDM?

2026-12-26.

**Tag:** vulkan · speed · amd

Opening a memory block is expensive under AMD's Windows driver, and the cost
grows with the bytes opened. `memory.retain_mib` keeps empty pool blocks between
forwards. RX 9060 XT, driver 26.12.1, `25e1b4a2e`, two runs each, t/s:

| `memory.retain_mib`                | 0       | 64      | 128     | 256     | 512     |
| ---------------------------------- | ------- | ------- | ------- | ------- | ------- |
| Qwen3-8B `pp512@d0`                | 1831.5  | 1844.6  | 1857.3  | 1887.1  | 1957.2  |
| Qwen3-8B `pp512@d16384`            | 851.6   | 854.6   | 857.9   | 860.5   | 868.1   |
| Qwen3.5-0.8B `pp2048@d0`           | 13621.1 | 14108.3 | 14530.1 | 15444.9 | 15494.4 |
| Qwen3-8B highest usage at 16k, MiB | 7431    | 7471    | 7535    | 7663    | 8175    |

Those figures are from before the fused residual adds shared one padded
destination, where most of the 8B's loss came from. With it shared, Qwen3-8B
gains nothing from `retain_mib=512` (0.2% or less), so that model is not owed
([`vulkan-memory.md`](../internals/vulkan-memory.md)). What was measured on the
RX 7900 XTX is under "Retention under RADV" there; `retain_mib` was never
measured alone.

**Left, with the shared destination:** the same comparison on Qwen3-0.6B, on
Qwen3.5-0.8B, which gained 13.8% from `retain_mib=512` before, and on a streamed
Qwen3-30B-A3B. If a gain remains, prefer keeping what the last forward used to a
fixed budget, and test it with a nearly full card, a context that just fits and
a second program on the GPU. If none does, delete this item.
