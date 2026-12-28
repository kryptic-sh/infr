# The MX550 drops into a slow mode under sustained prefill, default config included

2026-12-01.

**Kind:** device or driver behaviour on the NVIDIA MX550 (TU117, proprietary
driver with GSP firmware), cause outside infr not pinned down; the submit
splitter bounds it. The diagnosis, the rep counts and the 2026-12-12 and
2026-12-14 recurrences at the default chunk are in `docs/internals/dispatch.md`,
"The MX550's slow mode under sustained prefill". The deep fill
(`infr bench -p 0 -n 512 -d 4096 -r 3`) stalls within one process and is the
quickest repro.

- **Next:** each of these is a system change on the laptop, and the owner
  deferred all three (2026-12-01, no rush); the same alternation then shows
  which of them, if any, removes the stall:
  - **GSP off:** the laptop runs the `nvidia-open` kernel modules, which always
    use the GSP firmware, so `NVreg_EnableGpuFirmware=0` needs the closed
    modules instead.
  - **NVK ([`mx550-nvk`](mx550-nvk.md)):** `vulkan-nouveau` is installed, but it
    runs only with the GPU bound to the `nouveau` kernel driver.
  - **A lower power limit:** `nvidia-smi -pl`, root.
- **Risk elsewhere:** `gemm.kq_fma` was written for GCN (an RX 580 under RADV,
  PRs 105 to 107 and 112). Whether any other device shows a slow mode like this
  is not known; the RX 580 contributor's issue (#124) is the place to ask for an
  `infr bench -p 2048 -n 0 -r 6` with `gemm.kq_fma` on.

- **Infr only, at 16k:** ERNIE F16 and Bonsai-2 `PTQ1_0` `pp512@d16384` have
  slow reps llama.cpp does not
  ([diagnosis](../internals/dispatch.md#the-mx550s-slow-mode-under-sustained-prefill-2026-12-01-to-2026-12-28)).
  Next: submit arms on ERNIE's cell
  ([`ernie-f16-mx550-prefill`](ernie-f16-mx550-prefill.md)).

Known issue:
[The NVIDIA MX550 drops into a slow mode under sustained prefill](../known-issues.md#the-nvidia-mx550-drops-into-a-slow-mode-under-sustained-prefill).
