# Priority order and per-machine queues

2026-12-28.

Read this first when picking up the project. Replace it, do not append to it,
whenever the queue changes.

**Open batch**, since the v0.11.0 commit `0318157fa`, the last one with a green
full gate. The latent attention's tolerance gate, #203 and the three-step gate
are in. It closes with the large-activations fix, which changes results and the
fingerprint of every cached CPU reference: once it is in, the orchestrator names
one commit and every machine runs the full round on it once. No release from
`main` before that, except for an urgent fix, which is cut from the tag.

**Under way** (2026-12-28; before the queues below). None of it is on `main`.

- **infr-linux-9060xt:** the check of the one-width subgroup fix (#207) on the
  Raphael; the streamed fit, which leaves a small context no room for its KV
  cache; `mistral3`, taken over from the Windows PC; then
  `mxaddict-pc/gate-switch` (not to land as it is: it still switches the
  integrated Xe1 and the MX550), `qwen4exp`, and steps 1 and 5 of "Faster tests"
  in [`computed-limits`](../plan/computed-limits.md).
- **infr-windows-9060xt:** offline since 2026-12-28; its branches are in
  [`amdwin-parked-2026-12-28`](amdwin-parked-2026-12-28.md). Only what needs
  AMD's Windows driver waits for it (its queue below); the rest has moved.
- **infr-linux-intel-xe1-mx550:** a subgroup width of its own for the 9- to
  16-row GEMV on the Xe1, which lost up to 24% of `pp16` in v0.11.0;
  `infr compare` saving each cell and stopping on a signal; the MX550's slow
  reps; the sweeps of both cards, one model at a time.
- **mxaddict-pc:** landing; from the Windows PC, the split of the server's
  `reply.rs`, `measure_reduction_orders` on request and the `Q2_0` warp tile
  ([`q2-warp-prefill-gemm`](q2-warp-prefill-gemm.md)); with its cards free, the
  RX 7900 XTX's 8B `pp512@d32768` cell for the large-activations fix, the sweeps
  of the models that changed and its part of the full round.

Known red, and not from this batch: gemma-3-1b on the Raphael and the RX 7900
XTX, documented as unstable ([`gpu-tolerance.md`](../testing/gpu-tolerance.md),
"How far one ulp moves the 33-token prompt"); `Q1_0` on the RX 9060 XT under
RADV ([`rdna4-q1-float-row`](rdna4-q1-float-row.md)).

**Priority (owner, 2026-12-26).** Accuracy defects first, then the model
families, in the order of "Post-perf model priority order" in
[`docs/plan/README.md`](../plan/README.md), then the remaining speed gaps. A
free machine takes its highest item.

1. **Accuracy.**
   - [`mx550-bonsai2-decode-bound`](mx550-bonsai2-decode-bound.md) (closes with
     plan 23's S9 switch of the MX550, the RX 7900 XTX and the Raphael);
   - [`qwen3-deep-int8-kl-mean`](qwen3-deep-int8-kl-mean.md),
     [`qwen3-ub32-prefill-rdna3`](qwen3-ub32-prefill-rdna3.md);
   - [`mla-sg-batch-order`](mla-sg-batch-order.md) (RADV checks and timing of
     the `mla_sg` fix, then the other kernels);
   - [`amdwin-deep-float-decode`](amdwin-deep-float-decode.md),
     [`deltanet-chunked-split-tolerance`](deltanet-chunked-split-tolerance.md),
     [`default-kernel-accuracy-audit`](default-kernel-accuracy-audit.md);
   - [`rmsnorm-q8-wide-sum-order`](rmsnorm-q8-wide-sum-order.md),
     [`flash-fold-fresh-acc-spread`](flash-fold-fresh-acc-spread.md);
   - unblocking these: plan 23's S9 (`intel/tolerance-stack`, not on `main`),
     then plan 41's S1 verification and S2a.
2. **Models.** Qwen3.8-27B's check ([plan 33](../plan/33-qwen38-support.md),
   Stage A: what is left of the logits on infr-linux-9060xt, the 18 GB `Q4_K_M`
   streamed on both 16 GB cards, as the test of a dense model that does not fit,
   and its resident benchmark on the RX 7900 XTX), then `mistral3` (plan 52's
   S2, on infr-linux-9060xt), then `qwen4exp` (plan 33's Stage C, on
   infr-linux-9060xt), then the rest of the plan README's order. The GPU fix for
   large activations
   ([`gpu-large-activation-overflow`](gpu-large-activation-overflow.md)) comes
   first, as accuracy.
3. **Speed gaps** (worst cells are in each `docs/perf/devices/` page's lagging
   table): Qwen3.6-35B-A3B prefill (short turns, 8k to 32k, and at depth) on the
   XTX ([`qwen36-deep-prefill-xtx`](qwen36-deep-prefill-xtx.md)); ERNIE F16 on
   the Raphael and XTX ([`f16-gemv-structure`](f16-gemv-structure.md));
   Bonsai-format prefill and PTQ1_0 / Q1_0
   ([`bonsai-gpu-speed`](bonsai-gpu-speed.md)); 2- and 4-row turns at depth
   ([`short-turns-at-depth`](short-turns-at-depth.md)); the MoE
   ([`moe-gap-rx7900xtx`](moe-gap-rx7900xtx.md)); the RDNA4 short turns
   ([`rdna4-flash-few-rows-row`](rdna4-flash-few-rows-row.md)); plan 10 from S6
   on and what its S4 still owes; plan 16's S1, the rest of its S3, and S4 to
   S6. Gaps found on one backend and still open on others, in order:
   1. 2 to 7 rows at 16k and 32k on the RX 9060 XT
      ([`short-turns-at-depth`](short-turns-at-depth.md));
   2. F32 weights on the FMA tile, then the float crossovers above 16 rows, on
      the RX 7900 XTX and RX 9060 XT
      ([`vulkan-float-prefill-gaps`](vulkan-float-prefill-gaps.md));
   3. the `live` mask in the other MoE expert GEMMs
      ([`vulkan-moe-dead-rows`](vulkan-moe-dead-rows.md));
   4. codebook prefill on the Xe1, MX550 and Raphael
      ([`vulkan-codebook-prefill-tiles`](vulkan-codebook-prefill-tiles.md));
   5. register spills on Xe1
      ([`xe-anv-register-spills`](xe-anv-register-spills.md));
   6. a wide `lm_head` at 2 to 4 rows (`vulkan-float-prefill-gaps`).

**When a coder is free:** [`q2-warp-prefill-gemm`](q2-warp-prefill-gemm.md).

**Beside the model work** (owner, 2026-12-26):
[plan 59](../plan/59-serve-api.md), the OpenAI and Anthropic APIs in
`infr serve`, on mxaddict-pc.

**Who takes what** (owner, 2026-12-27; the rules are in
[`AGENTS.md`](../../AGENTS.md), "Agent Orchestration and Workload"). The number
of coders is a start: each session adjusts it to what its machine carries.

| Machine                    | Host                           | Cards                             | Takes                                                                               | Coders to start with |
| -------------------------- | ------------------------------ | --------------------------------- | ----------------------------------------------------------------------------------- | -------------------- |
| mxaddict-pc                | Ryzen 9 9950X3D, 64 GB         | RX 7900 XTX (24 GB), Raphael      | landing and full gates, models over 16 GB, MoE, CPU kernels, workspace-wide changes | 3                    |
| infr-linux-9060xt          | Ryzen 5 7600, 32 GB            | RX 9060 XT (16 GB), Raphael; RADV | Vulkan kernels and the runtime around them, models up to 16 GB                      | 2                    |
| infr-windows-9060xt        | Ryzen 5 7600, 32 GB, low disk  | the same cards; AMD Windows       | What needs AMD's Windows driver                                                     | 2                    |
| infr-linux-intel-xe1-mx550 | Core i7-1355U, 15 GB, a laptop | Xe1, MX550 (2 GB)                 | Intel and NVIDIA kernels, the accuracy switch of its cards, small models            | 1                    |

**Queues, in order.**

- **mxaddict-pc** (RX 7900 XTX and Raphael; orchestrator): the import layout;
  the port of plan 23's S9 switch; `qwen3-deep-int8-kl-mean`,
  `qwen3-ub32-prefill-rdna3`, the XTX's S9 switch;
  [`rmsnorm-q8-wide-sum-order`](rmsnorm-q8-wide-sum-order.md) and
  [`flash-fold-fresh-acc-spread`](flash-fold-fresh-acc-spread.md);
  [`gpu-large-activation-overflow`](gpu-large-activation-overflow.md), then
  `gpt-oss` ([plan 58](../plan/58-frontier-and-emerging-models.md)); plan 60's
  S9; [`moe-gap-rx7900xtx`](moe-gap-rx7900xtx.md);
  [plan 51](../plan/51-cpu-kernel-speed.md);
  [`qwen36-deep-prefill-xtx`](qwen36-deep-prefill-xtx.md);
  [`int8-quantize-fusion`](int8-quantize-fusion.md) (Raphael parity and ABBA
  first); [`f16-gemv-structure`](f16-gemv-structure.md) S3;
  [`tunable-shape-cells-behind`](tunable-shape-cells-behind.md). When booted
  into Windows ([`windows-boot-checks`](windows-boot-checks.md)):
  [`deep-igpu-float-rerun`](deep-igpu-float-rerun.md),
  [`i8cm-kq-per-format`](i8cm-kq-per-format.md)'s RDNA3 measurement and the two
  AMD Windows device pages (last full sweeps older than the RADV ones).
- **infr-linux-intel-xe1-mx550** (Intel and NVIDIA kernels, and plan 23): plan
  60's S3 (the missing shapes and the adapter's routes; its runs on other
  drivers go to the machines that have them), S4 and S8; S9 for its two GPUs;
  [`xe1-mx550-beat-llama`](xe1-mx550-beat-llama.md) (Slices 16 to 18);
  [`qwen35-mixed-decode`](qwen35-mixed-decode.md) and
  [`qwen35-mx550-mixed-prefill`](qwen35-mx550-mixed-prefill.md) (re-check after
  S9); [`experimental-int8-kq-warp`](experimental-int8-kq-warp.md);
  [`xe1-verify-subgroup-width`](xe1-verify-subgroup-width.md);
  [`int8-tests-other-cards`](int8-tests-other-cards.md).
- **infr-windows-9060xt**, only what needs AMD's Windows driver: its part of the
  full round and the runs in
  [`amdwin-parked-2026-12-28`](amdwin-parked-2026-12-28.md);
  [`amdwin-gates-owed`](amdwin-gates-owed.md) and
  [`amdwin-big-moe-gates`](amdwin-big-moe-gates.md);
  [`amdwin-int8-decode-drift`](amdwin-int8-decode-drift.md);
  [`amdwin-rx9060xt-tuning-recheck`](amdwin-rx9060xt-tuning-recheck.md);
  `amdwin-deep-float-decode`; [`amdwin-sweep-owed`](amdwin-sweep-owed.md), the
  Bonsai models against the fork among them;
  [`activation-retain-wddm`](activation-retain-wddm.md);
  [`wddm-video-memory-budget`](wddm-video-memory-budget.md) (the reservation
  fill); the Windows timing of `mla-sg-batch-order` and plan 60's S7 runs. The
  orchestrator owes the decision in
  [`amdwin-mrows-row-depth4096`](amdwin-mrows-row-depth4096.md).
- **Moved from infr-windows-9060xt** (2026-12-28), since another machine can do
  it: to infr-linux-9060xt, `mistral3` and plan 60's S7 with its RADV runs; to
  mxaddict-pc, the rest of plan 59 and the server's backlog items,
  [`bonsai-gpu-speed`](bonsai-gpu-speed.md) on the RX 7900 XTX, step 4 of
  "Faster tests", the largest `Linear` inputs per model for
  [`coopmat-activation-scale`](../plan/coopmat-activation-scale.md), and
  `windows-9060xt/refcache-floor-entries` (not on `main`; waits for S9).
- **infr-linux-9060xt:** the
  [latent attention's prefill](../plan/latent-attention-prefill.md); the submit
  limit for the kernels in [`work-bound-gaps`](work-bound-gaps.md); byte ranges
  in the precision log; plan 60's S1, then S5; plan 41's S1 verification;
  [`float-prefill-tile-formats`](float-prefill-tile-formats.md) (landed as
  `60b4e837a`; the miss and the order A/B are left);
  [`rdna4-route-tests-rerun`](rdna4-route-tests-rerun.md);
  [`rdna4-flash-few-rows-row`](rdna4-flash-few-rows-row.md) with
  [`gqa-fold-rdna4`](gqa-fold-rdna4.md);
  [`rdna4-mrows-min-rows-row`](rdna4-mrows-min-rows-row.md);
  [`flash-fresh-acc-speed`](flash-fresh-acc-speed.md);
  [`deltanet-layer-major-untested`](deltanet-layer-major-untested.md); plan 16's
  S1; the Bonsai benchmark under RADV (its device page has no Bonsai cell); the
  RDNA4 reruns in [`precision-s2-gaps`](precision-s2-gaps.md).
