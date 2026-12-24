# Vulkan memory: who allocates, and what was decided

The allocator's types, schedule, retention, fit-to-request, settle wait and
reclaimable estimate are described in the module docs of
`crates/infr-vulkan/src/pool.rs` and `recycle.rs`.

## Who allocates

infr's Vulkan memory comes from heapr (owner, 2026-12-08; own repository on
crates.io, owner, 2026-12-13), over one lock, except P2P and the UMA probe's
import.

## Decisions

A retry after a refusal runs outside the pool's lock: an eviction hook inside it
would free into the heap that is allocating. `maxMemoryAllocationSize` caps a
shared block only; a dedicated request over it is passed to the driver, since
paged MoE arenas over 4 GiB load today. The spill, the host KV and the system
ring are counted, not budgeted. `VkMemoryDedicatedRequirements` is not queried
(no hit in the tree). VMA was considered and not taken: its C++ build would
break the cross-target clippy; that build was not read, so the reason is
unverified. Property tests use rngr, not proptest (owner, 2026-12-13). Near the
budget a block is sized to the request (owner, 2026-12-13).

## The activation recycler stays on at 64 MiB on every device

Since 2026-12-22 (`962a4c9f`; the record does not say who decided). On against
off, t/s of each run, `pp2048 -u 512` at d0:

| Device, driver                             | Model               | On               | Off              | Opens in 11 forwards | Highest usage, on to off |
| ------------------------------------------ | ------------------- | ---------------- | ---------------- | -------------------- | ------------------------ |
| RX 9060 XT, AMD Windows                    | Qwen3-8B Q4_K_M     | 1903.02, 1905.01 | 1860.00, 1860.40 | 28 to 48             | 5510.4 to 5310.4 MiB     |
| RX 9060 XT, RADV                           | Qwen3-8B Q4_K_M     | 2003.09, 2003.33 | 2003.97, 2001.73 | 28 to 48             | 5488.1 to 5288.2 MiB     |
| MX550, NVIDIA                              | Qwen3.5-0.8B Q4_K_M | 1525.51, 1518.49 | 1495.96, 1486.72 | 19 to 41             | 772.5 to 612.5 MiB       |
| Intel Xe1, ANV                             | Qwen3-0.6B Q4_K_M   | 692.83, 692.79   | 678.58, 677.60   | 4 to 32              | 761.7 to 641.7 MiB       |
| Raphael in the RX 7900 XTX's machine, RADV | Qwen3-0.6B Q4_K_M   | 366.02, 365.69   | 367.22, 366.46   | 4 to 32              | 669.8 to 606.0 MiB       |
| Raphael (7600), AMD Windows                | Qwen3-0.6B Q4_K_M   | 398.26, 397.47   | 395.64, 395.65   | 4 to 32              | 761.7 to 641.7 MiB       |
| Raphael (7600), RADV                       | Qwen3-0.6B Q4_K_M   | 390.60, 383.19   | 388.05, 379.87   | 4 to 32              | 736.4 to 616.4 MiB       |

Off costs about 2% of shallow prefill on the RX 9060 XT under AMD Windows, the
MX550 and the Xe1. The two Raphael RADV rows and the RX 9060 XT under RADV show
no difference beyond their spread. The clearest case against it: Qwen3-30B-A3B
Q8_0 streamed on the RX 7900 XTX (RADV), tg128 at d0 56.2, 56.0 on against 58.2,
56.1 off, about 2% at most. Commits: 5800d299 (MX550, Xe1), 3bdc1019 (RX 9060 XT
machine), the recycler A/B build (RX 7900 XTX machine). The depth cells and
conditions are in the closed plan 36 (`git log -- docs/plan/36-heapr.md`).

## Declined: a larger or adaptive recycler budget

A 128 or 256 MiB budget: both stop the churn on the MX550's qwen35, but peak
usage rises from 787.8 to 1040.2 MiB on a 2 GiB card. An adaptive cap at the
pooled high-water: that model's is about 257 MiB, so it changes nothing. This is
the exception config.md links to.
