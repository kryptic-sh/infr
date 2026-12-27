# Priority order and per-machine queues

2026-12-27.

Read this first when picking up the project. Replace it, do not append to it,
whenever the queue changes.

**Open batch** (since `17e7cf1b0`): every machine runs the full round on
`dbc3dd9a1`; `main` has only gained docs, test comments and removed known-defect
entries since. Open before v0.11.0 is one accuracy question, the owner's:

- gemma-3-1b `Q4_K_M`, config `gpu`, on int8 prefill cards without a second int8
  code: prompt 1 leaves the Int8 row on the Raphael (RADV and AMD's driver) and,
  by 6% in its decode mean, on the RX 7900 XTX (RADV); prompt 2 leaves it on the
  Raphael under AMD's driver. On the Raphael that is how far prompt 1 scatters:
  under RADV 10 of 24 one-ulp perturbations of a norm weight leave the row (8
  before `54af6ceae`, paired p = 0.60), under AMD's driver 9 of 17 (7 at
  `70cb7b8ec`, p = 0.72). A second code (`gemm.mmq_lo`) on every format holds
  all 24 and costs 37% to 43% of pp512
  ([`gemma3-dp4a-int8-left`](gemma3-dp4a-int8-left.md)). Prompt 2 scatters the
  same way under AMD's driver: 7 of 17 files leave the row on either build. On
  the RX 7900 XTX one of 24 files leaves the row at `dbc3dd9a1`, two at
  `609079840` (decode, paired p = 0.86).

**Priority (owner, 2026-12-26).** Accuracy defects first, then the model
families, in the order of "Post-perf model priority order" in
[`docs/plan/README.md`](../plan/README.md), then the remaining speed gaps. A
free machine takes its highest item.

1. **Accuracy.**
   - [`mx550-bonsai2-decode-bound`](mx550-bonsai2-decode-bound.md) (closes with
     plan 23's S9 switch of the MX550 and the RX 7900 XTX);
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
2. **Models.** After v0.11.0 (it moves output bits, so every tolerance row
   reruns), the GPU fix for large activations
   ([`gpu-large-activation-overflow`](gpu-large-activation-overflow.md)), then
   plan 52's S2 and the rest of the plan README's order.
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

**After the v0.11.0 work:** [`q2-warp-prefill-gemm`](q2-warp-prefill-gemm.md).

**Beside the model work** (owner, 2026-12-26):
[plan 59](../plan/59-serve-api.md), the OpenAI and Anthropic APIs in
`infr serve`, on infr-windows-9060xt from slice 7 on.

**Who takes what** (owner, 2026-12-27; the rules are in
[`AGENTS.md`](../../AGENTS.md), "Agent Orchestration and Workload"). The number
of coders is a start: each session adjusts it to what its machine carries.

| Machine                    | Host                           | Cards                             | Takes                                                                               | Coders to start with |
| -------------------------- | ------------------------------ | --------------------------------- | ----------------------------------------------------------------------------------- | -------------------- |
| mxaddict-pc                | Ryzen 9 9950X3D, 64 GB         | RX 7900 XTX (24 GB), Raphael      | landing and full gates, models over 16 GB, MoE, CPU kernels, workspace-wide changes | 3                    |
| infr-linux-9060xt          | Ryzen 5 7600, 32 GB            | RX 9060 XT (16 GB), Raphael; RADV | Vulkan kernels and the runtime around them, models up to 16 GB                      | 2                    |
| infr-windows-9060xt        | Ryzen 5 7600, 32 GB, low disk  | the same cards; AMD Windows       | Windows and its driver, the server API                                              | 2                    |
| infr-linux-intel-xe1-mx550 | Core i7-1355U, 15 GB, a laptop | Xe1, MX550 (2 GB)                 | Intel and NVIDIA kernels, the accuracy switch of its cards, small models            | 1                    |

**Queues, in order.**

- **mxaddict-pc** (RX 7900 XTX and Raphael; orchestrator): the release round and
  the cut; the import layout; the port of plan 23's S9 switch;
  `qwen3-deep-int8-kl-mean`, `qwen3-ub32-prefill-rdna3`, the XTX's S9 switch;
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
  60's S3, S4 and S8; S9 for its two GPUs;
  [`xe1-mx550-beat-llama`](xe1-mx550-beat-llama.md) (Slices 16 to 18);
  [`qwen35-mixed-decode`](qwen35-mixed-decode.md) and
  [`qwen35-mx550-mixed-prefill`](qwen35-mx550-mixed-prefill.md) (re-check after
  S9); [`experimental-int8-kq-warp`](experimental-int8-kq-warp.md);
  [`xe1-verify-subgroup-width`](xe1-verify-subgroup-width.md);
  [`int8-tests-other-cards`](int8-tests-other-cards.md).
- **infr-windows-9060xt:** the Gemma 3 question above; plan 60's S7; plan 59
  from slice 7 on; [`amdwin-gates-owed`](amdwin-gates-owed.md) and
  [`amdwin-big-moe-gates`](amdwin-big-moe-gates.md);
  [`amdwin-int8-decode-drift`](amdwin-int8-decode-drift.md);
  [`amdwin-rx9060xt-tuning-recheck`](amdwin-rx9060xt-tuning-recheck.md); the
  timing left in `mla-sg-batch-order`; `amdwin-deep-float-decode`;
  [`bonsai-gpu-speed`](bonsai-gpu-speed.md) (re-measure PTQ1_0 and Q1_0 against
  the fork, record the gaps on its device page, then warp builds);
  [`activation-retain-wddm`](activation-retain-wddm.md);
  [`wddm-video-memory-budget`](wddm-video-memory-budget.md) (the reservation
  fill); `windows-9060xt/refcache-floor-entries` (not on `main`; waits for S9);
  [`amdwin-sweep-owed`](amdwin-sweep-owed.md). The orchestrator owes the
  decision in [`amdwin-mrows-row-depth4096`](amdwin-mrows-row-depth4096.md).
- **infr-linux-9060xt:** the
  [latent attention's prefill](../plan/latent-attention-prefill.md); the submit
  limit for the kernels in [`work-bound-gaps`](work-bound-gaps.md); byte ranges
  in the precision log; plan 60's S1, then S5; plan 52's S2 (`mistral3`); plan
  41's S1 verification;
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
