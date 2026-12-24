# Priority order and per-machine queues

2026-12-21.

Read this first when picking up the project. Replace it, do not append to it,
whenever the queue changes.

**Priority (owner, 2026-12-22).** What blocks other work, then wrong results,
then the biggest speed gaps, then cleanup. A free machine takes its highest
item; a lower tier does not wait for every item above it.

1. **Unblock:** plan 23's S9 (`intel/tolerance-stack`: the Intel laptop's full
   accuracy runs are left), then plan 41's S1.
2. **Accuracy:** [`mx550-bonsai2-decode-bound`](mx550-bonsai2-decode-bound.md).
3. **Biggest speed gaps:** [`bonsai-gpu-speed`](bonsai-gpu-speed.md);
   [`rdna3-flash-few-rows-row`](rdna3-flash-few-rows-row.md);
   [`f16-gemv-structure`](f16-gemv-structure.md) S1; the full float kernel
   lineup for GPUs without fast int8 (plan 16, S1 and S3 to S6: full coverage,
   no benchmark here, then the RX 580's owner tests it); every subgroup width
   (plan 10, S6 onwards, and what S4 still owes; the hardware's own width
   becomes the default once it has passed its accuracy checks on a GPU running
   it, and a faster native width gets a tuning row); the `PTQ1_0` and `Q1_0`
   int8 tiers; the short Bonsai turns on the Xe1
   ([`xe1-mx550-beat-llama`](xe1-mx550-beat-llama.md), Slice 17).
4. **Smaller or unproven gains:**
   [`activation-retain-wddm`](activation-retain-wddm.md); plan 46's S0;
   [`int8-quantize-fusion`](int8-quantize-fusion.md); F16 GEMV S2 and S3; the
   parked RX 9060 XT tuning.
5. **Cleanup:** the long functions plan 47's S8 lists, the WDDM budget plan,
   `--man-dir`, plan 44 after plan 40's S2.
6. **New model support**, after all of these.

**Kernel slices of plans 10 and 16** are the kernels, their precision rows and
their per-kernel tests, with no routing, so several machines write them at once,
each owning the shader files it names. A slice lands off by default once its
accuracy cases pass on one of our GPUs with the width or lineup forced
(`docs/kernel-tuning.md`, "Subgroup width and rows of a `params.glsl` kernel").
Widths 8 and 16 are checked on the Xe1/MX550 laptop, 64 on any AMD GPU.

**Queues, in order.**

- **mxaddict-pc** (orchestrator): plan 41's S1;
  [`rdna3-flash-few-rows-row`](rdna3-flash-few-rows-row.md);
  [`f16-gemv-structure`](f16-gemv-structure.md) S1 (the routing in
  `adapter/linear_route/`, which this machine edits from now on);
  [`int8-quantize-fusion`](int8-quantize-fusion.md); F16 S2 and S3; a fresh
  `infr compare --standard` baseline on Raphael and the XTX; the XTX
  `fresh_acc` + fold + few-rows tolerance spread (no item holds it); its
  Windows-boot device pages.
- **infr-linux-intel-xe1-mx550:** only Intel/NVIDIA kernels and plan 41 (owner):
  plan 23's S9 for its two GPUs;
  [`xe1-mx550-beat-llama`](xe1-mx550-beat-llama.md) Slice 17;
  [`qwen35-mixed-decode`](qwen35-mixed-decode.md),
  [`qwen35-mx550-mixed-prefill`](qwen35-mx550-mixed-prefill.md) and
  [`experimental-int8-kq-warp`](experimental-int8-kq-warp.md).
- **infr-windows-9060xt:** the Bonsai slices
  ([`bonsai-gpu-speed`](bonsai-gpu-speed.md));
  `windows-9060xt/refcache-floor-entries`, rebased once S9 and its `TABLE` slice
  are on `main`; [`activation-retain-wddm`](activation-retain-wddm.md); plan
  46's S0; [`amdwin-mrows-row-depth4096`](amdwin-mrows-row-depth4096.md); the
  WDDM reservation run; [`man-page-per-subcommand`](man-page-per-subcommand.md).
- **infr-linux-9060xt:** the RDNA4 tolerance reruns;
  [`float-prefill-tile-formats`](float-prefill-tile-formats.md); the Bonsai
  benchmark on the RX 9060 XT; plan 16's S1 and the float routing;
  [`rdna4-flash-few-rows-row`](rdna4-flash-few-rows-row.md);
  [`rdna4-route-tests-rerun`](rdna4-route-tests-rerun.md);
  [`rdna4-mrows-min-rows-row`](rdna4-mrows-min-rows-row.md), with the rest of
  its Raphael A/B;
  [`deltanet-layer-major-untested`](deltanet-layer-major-untested.md);
  [`flash-fresh-acc-speed`](flash-fresh-acc-speed.md).

**Handed over (2026-12-23) to infr-linux-9060xt:** `xtx/int8-amplification`
(`9e5c035d`), plan 41 S1's measurement of how far the int8 path amplifies small
differences. The noise model, the cumulative and scaled sets and the op tap's
exception are written; none of it has run. Left: the crates' checks,
`gpu_int8_amplification`, `gpu_op_tap`, a red run for each new assertion, the
doc figures (from the earlier noise model) and another review.

**Parked branches on `origin`** are each named in their own item. Open outside
pull requests are under `pr/*`.
