# Priority order and per-machine queues

2026-12-28, checked against the tree 2027-01-02.

Read this first when picking up the project. Replace it, do not append to it,
whenever the queue changes.

**Next release (owner, 2027-01-02):** deferred. Work goes on with the backlog
and the plans, and slices land as they are ready. It will be v0.13.0 by the
below-1.0 minor rule, since `[Unreleased]` carries `Breaking` entries. Before
its tag:

- the full round owed since v0.12.0;
- a tolerance gate run with the float lineup forced, gemma-3 included, since
  `[Unreleased]` turns that lineup on for cards without an accelerated int8 dot
  and no gate has run with it ([`kq-fma-gemm-default`](kq-fma-gemm-default.md));
- the decode regression on RDNA3 and RDNA4 under RADV: Qwen3-0.6B `Q4_K_M`
  `tg128@d0` went from 489 t/s at `1a45735d4` to 465 at `52f1da56e` on the RX
  9060 XT, and from 788 (v0.12.0) to 752 at `91554a7c8` on the RX 7900 XTX.
  `native_q4k_rm2_reg` ran at 64 lanes on the RX 9060 XT and is now pinned to 32
  (`9dccd8ed0`). infr-linux-9060xt is looking into a faster 32-lane build, with
  a width per kernel family as the fallback. The Raphael, the Xe1 and the MX550
  did not slow down;
- a loss of 12 to 13% at `pp16k` and `pp32k` on the RX 9060 XT under AMD Windows
  since `633b548e` (2026-12-14): our code or driver 26.12.1, infr-windows-9060xt
  is finding out;
- the MTP prime, which runs the prompt with the verify kernels instead of
  prefill's, so token identity with plain greedy is not assured (being fixed);
- the cause of DiffusionGemma's tolerance failure
  ([`diffusion-tolerance-case`](diffusion-tolerance-case.md)).

**Owed since v0.12.0:** the full round. The release was cut without it, since
the other machines had been stopped. On its last code commit passed: the CPU
gate on Linux, real tool calls (Qwen3-8B, Gemma 4 E2B), the Claude Code check,
and `synthetic_f32` on the RX 9060 XT. The int8 block sums, which change int8
results on every card, passed their accuracy runs on the RX 9060 XT and a
Raphael under Windows when they were written. Not run on the tag: every other
tolerance case and the ignored kernel suites, on any card. Next session: the
round on the tag, first `qwen3` with its deep case, `qwen35`, `gemma3`, GLM, one
Bonsai 2, `lfm3_q4` and `ernie_q4`; a new defect means a fix release.

**Under way** (2026-12-29; before the queues below). The branches named here are
not on `main`; what each machine has running now was not checked.

- **infr-linux-9060xt:** the measurement of the streamed fit on a 16 GB card
  ([`streamed-fit-kv-before-blocks`](streamed-fit-kv-before-blocks.md));
  `rdna4-linux/gate-switch` (CPU checks green, review open, no card switched);
  the f32 reference for Qwen3.8-27B; then `mistral3`'s tolerance gate and speed,
  what `qwen4exp` still needs (Models, below), and step 5 of "Faster tests" in
  [`computed-limits`](../plan/computed-limits.md).
- **infr-windows-9060xt:** only what needs AMD's Windows driver
  ([`amdwin-gates-owed`](amdwin-gates-owed.md)).
- **infr-linux-intel-xe1-mx550:** `intel/mrow16-width`
  ([`xe1-16-row-prefill-width`](xe1-16-row-prefill-width.md)); then
  [`mx550-16-row-turns`](mx550-16-row-turns.md) and the sweeps of both cards,
  one model at a time.
- **mxaddict-pc:** landing; step 4 of "Faster tests" and the server's backlog
  items; with its cards free, the 8B `pp512@d32768` cell of the int8 block sums
  on the RX 7900 XTX ([`int8-code-sum-xtx`](int8-code-sum-xtx.md)), the sweeps
  of the models that changed and its part of the full round.

Known red: gemma-3-1b on the Raphael and the RX 7900 XTX, documented as unstable
([`int8-activations.md`](../internals/int8-activations.md), "How far one ulp
moves the 33-token prompt"); `Q1_0` on the RX 9060 XT under RADV
([`rdna4-q1-float-row`](rdna4-q1-float-row.md)).

**Priority (owner, 2026-12-26).** Accuracy defects first, then the model
families, in the order of "Post-perf model priority order" in
[`docs/plan/README.md`](../plan/README.md), then the remaining speed gaps. A
free machine takes its highest item.

1. **Accuracy.**
   - [`mx550-bonsai2-decode-bound`](mx550-bonsai2-decode-bound.md) (closes with
     [tolerance-by-data-type](../plan/tolerance-by-data-type.md)'s S9 switch of
     the MX550, the RX 7900 XTX and the Raphael);
   - [`qwen3-deep-int8-kl-mean`](qwen3-deep-int8-kl-mean.md),
     [`qwen3-ub32-prefill-rdna3`](qwen3-ub32-prefill-rdna3.md);
   - [`mla-sg-batch-order`](mla-sg-batch-order.md) (RADV checks and timing of
     the `mla_sg` fix, then the other kernels);
   - [`amdwin-deep-float-decode`](amdwin-deep-float-decode.md),
     [`deltanet-chunked-split-tolerance`](deltanet-chunked-split-tolerance.md),
     [`default-kernel-accuracy-audit`](default-kernel-accuracy-audit.md);
   - [`flash-fold-fresh-acc-spread`](flash-fold-fresh-acc-spread.md);
   - unblocking these:
     [tolerance-by-data-type](../plan/tolerance-by-data-type.md)'s S9
     (`rdna4-linux/gate-switch`, not on `main`), then
     [gpu-order-emulation](../plan/gpu-order-emulation.md)'s S1 verification and
     S2a.
2. **Models.** Qwen3.8-27B's check
   ([`qwen38-27b-real-file-checks`](qwen38-27b-real-file-checks.md): what is
   left of the logits on infr-linux-9060xt, the 18 GB `Q4_K_M` streamed on both
   16 GB cards, as the test of a dense model that does not fit, and its resident
   benchmark on the RX 7900 XTX), then `mistral3`'s tolerance gate and speed on
   infr-linux-9060xt, then `qwen4exp`
   ([`qwen4exp-paged-experts-without-ple`](qwen4exp-paged-experts-without-ple.md)
   and [`qwen4exp-vulkan-speed`](qwen4exp-vulkan-speed.md), on
   infr-linux-9060xt), then the rest of the plan README's order. The timing and
   default flip left of the GPU fix for large activations
   ([`gpu-large-activation-overflow`](gpu-large-activation-overflow.md)) come
   first, as accuracy.
3. **Speed gaps** (worst cells are in each `docs/perf/devices/` page's lagging
   table): Qwen3.6-35B-A3B short turns on the XTX, and its 8k to 32k and deep
   cells measured again
   ([`qwen36-deep-prefill-xtx`](qwen36-deep-prefill-xtx.md)); ERNIE F16 on the
   Raphael and XTX ([`f16-gemv-structure`](f16-gemv-structure.md));
   Bonsai-format prefill and PTQ1_0 / Q1_0
   ([`bonsai-gpu-speed`](bonsai-gpu-speed.md)); 2- and 4-row turns at depth
   ([`short-turns-at-depth`](short-turns-at-depth.md)); the MoE
   ([`moe-gap-rx7900xtx`](moe-gap-rx7900xtx.md)); the RDNA4 short turns
   ([`rdna4-flash-few-rows-row`](rdna4-flash-few-rows-row.md));
   [tunable-kernels](../plan/tunable-kernels.md) from S6 on and what its S4
   still owes; [float-lineup](../plan/float-lineup.md)'s tolerance gate and RX
   580 run ([`kq-fma-gemm-default`](kq-fma-gemm-default.md)). Gaps found on one
   backend and still open on others, in order:
   1. 2 to 7 rows at 16k and 32k on the RX 9060 XT
      ([`short-turns-at-depth`](short-turns-at-depth.md));
   2. F32 weights on the FMA tile, then the float crossovers above 16 rows, on
      the RX 7900 XTX and RX 9060 XT
      ([`vulkan-float-prefill-gaps`](vulkan-float-prefill-gaps.md));
   3. timing codebook prefill on the Xe1, MX550 and Raphael
      ([`codebook-prefill-unmeasured`](codebook-prefill-unmeasured.md));
   4. register spills on Xe1
      ([`xe-anv-register-spills`](xe-anv-register-spills.md));
   5. a wide `lm_head` at 2 to 4 rows (`vulkan-float-prefill-gaps`).

**Beside the model work** (owner, 2026-12-26): the OpenAI/Anthropic `infr serve`
API work is done (`docs/server.md`); what is left is live client recordings and
two open questions
([`serve-recorded-client-fixtures`](serve-recorded-client-fixtures.md)), on
mxaddict-pc.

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
  the port of [tolerance-by-data-type](../plan/tolerance-by-data-type.md)'s S9
  switch; `qwen3-deep-int8-kl-mean`, `qwen3-ub32-prefill-rdna3`, the XTX's S9
  switch; [`flash-fold-fresh-acc-spread`](flash-fold-fresh-acc-spread.md);
  [`gpu-large-activation-overflow`](gpu-large-activation-overflow.md), then
  `gpt-oss` ([`hot-models-real-file-checks`](hot-models-real-file-checks.md));
  [retire-exact-tests](../plan/retire-exact-tests.md)'s S9;
  [`moe-gap-rx7900xtx`](moe-gap-rx7900xtx.md);
  [`aarch64-cpu-kernels`](aarch64-cpu-kernels.md) /
  [`bonsai-cpu-speed`](bonsai-cpu-speed.md);
  [`qwen36-deep-prefill-xtx`](qwen36-deep-prefill-xtx.md);
  [`int8-quantize-fusion`](int8-quantize-fusion.md) (Raphael parity and ABBA
  first); [`f16-gemv-structure`](f16-gemv-structure.md) S3;
  [`tunable-shape-cells-behind`](tunable-shape-cells-behind.md). When booted
  into Windows ([`windows-boot-checks`](windows-boot-checks.md)):
  [`deep-igpu-float-rerun`](deep-igpu-float-rerun.md),
  [`i8cm-kq-per-format`](i8cm-kq-per-format.md)'s RDNA3 measurement and the two
  AMD Windows device pages (last full sweeps older than the RADV ones).
- **infr-linux-intel-xe1-mx550** (Intel and NVIDIA kernels, and
  [tolerance-by-data-type](../plan/tolerance-by-data-type.md)):
  [retire-exact-tests](../plan/retire-exact-tests.md)'s S3 (the missing shapes
  and the adapter's routes; its runs on other drivers go to the machines that
  have them), S4 and S8; S9 for its two GPUs;
  [`xe1-mx550-beat-llama`](xe1-mx550-beat-llama.md) (Slices 16 to 18);
  [`qwen35-mixed-decode`](qwen35-mixed-decode.md) and
  [`mx550-untiled-int8-margin`](mx550-untiled-int8-margin.md) (re-check after
  S9); [`experimental-int8-kq-warp`](experimental-int8-kq-warp.md);
  [`int8-tests-other-cards`](int8-tests-other-cards.md).
- **infr-windows-9060xt**, only what needs AMD's Windows driver: its part of the
  full round, [`amdwin-gates-owed`](amdwin-gates-owed.md), and
  [`amdwin-big-moe-gates`](amdwin-big-moe-gates.md);
  [`amdwin-int8-decode-drift`](amdwin-int8-decode-drift.md);
  [`amdwin-rx9060xt-tuning-recheck`](amdwin-rx9060xt-tuning-recheck.md);
  `amdwin-deep-float-decode`; [`amdwin-sweep-owed`](amdwin-sweep-owed.md);
  [benchmark-standard](../plan/benchmark-standard.md)'s S4; the Bonsai models
  against the fork ([`bonsai-gpu-speed`](bonsai-gpu-speed.md), "Gaps on the RX
  9060 XT"); [`activation-retain-wddm`](activation-retain-wddm.md);
  [`wddm-video-memory-budget`](wddm-video-memory-budget.md) (the reservation
  fill); the Windows timing of `mla-sg-batch-order` and
  [retire-exact-tests](../plan/retire-exact-tests.md)'s S7 runs. The
  orchestrator owes the decision in
  [`amdwin-mrows-row-depth4096`](amdwin-mrows-row-depth4096.md).
- **Moved from infr-windows-9060xt** (2026-12-28), since another machine can do
  it: to infr-linux-9060xt, `mistral3`'s tolerance gate and speed and
  [retire-exact-tests](../plan/retire-exact-tests.md)'s S7 with its RADV runs;
  to mxaddict-pc, the server's backlog items,
  [`bonsai-gpu-speed`](bonsai-gpu-speed.md) on the RX 7900 XTX, step 4 of
  "Faster tests", and `windows-9060xt/refcache-floor-entries` (not on `main`;
  waits for S9).
- **infr-linux-9060xt:** the
  [latent attention's prefill](../plan/latent-attention-prefill.md); the submit
  limit for the kernels in [`work-bound-gaps`](work-bound-gaps.md); byte ranges
  in the precision log
  ([`precision-log-byte-ranges`](precision-log-byte-ranges.md));
  [retire-exact-tests](../plan/retire-exact-tests.md)'s S1, then S5;
  [gpu-order-emulation](../plan/gpu-order-emulation.md)'s S1 verification;
  [`float-prefill-tile-formats`](float-prefill-tile-formats.md) (the miss and
  the order A/B); [`rdna4-route-tests-rerun`](rdna4-route-tests-rerun.md);
  [`rdna4-flash-few-rows-row`](rdna4-flash-few-rows-row.md) with
  [`gqa-fold-rdna4`](gqa-fold-rdna4.md);
  [`rdna4-mrows-min-rows-row`](rdna4-mrows-min-rows-row.md);
  [`flash-fresh-acc-speed`](flash-fresh-acc-speed.md);
  [`deltanet-layer-major-untested`](deltanet-layer-major-untested.md); the
  Bonsai benchmark under RADV (its device page has no Bonsai cell); the RDNA4
  reruns in [`precision-s2-gaps`](precision-s2-gaps.md).
