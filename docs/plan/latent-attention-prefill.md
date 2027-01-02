# Latent attention's prefill, tiled over rows and keys

**Status:** in progress (2026-12-30). The kernels are built and pass their
parity tests (S0 to S5: `5838b6266`, `15abd56cb`, `9c661792d`, `318094514`), all
behind `mla.route`, which still defaults to the slow `single`. Left: the float
gate's two overshoots, an `infr tune check` that can pass on these models, the
timings, the default, what the fast route refuses today, and decode replay or a
dispatch cap in its place. The first work on the RX 9060 XT after v0.11.0.

Latent attention (`Op::Mla`: `deepseek2`, `deepseek32`, `mistral4`, and
GLM-4.7-Flash, which is a `deepseek2` file) is the largest gap to llama.cpp on
that card, and it grows with depth.

## What was measured

GLM-4.7-Flash `Q2_K` (`unsloth`), RX 9060 XT, Mesa RADV 26.3.1, 2026-12-27, t/s.
infr is `36863a1bf`, measured before it was rebased to land; llama.cpp is
`db11654`. `infr bench <gguf> --dev Vulkan0 <cell>` against
`llama-bench -ngl 99 -dev Vulkan0 <cell>`, `-r 3`, two runs a tool, alternated,
under `gatr perf` at a 1-minute load below 1.

| Cell                     | infr         | llama.cpp        | infr/llama |
| ------------------------ | ------------ | ---------------- | ---------- |
| `-p 512 -n 0`            | 65.29, 65.01 | 1906.77, 1906.19 | 0.034      |
| `-p 2048 -n 0`           | 91.45, 91.52 | 1899.09, 1898.64 | 0.048      |
| `-p 0 -n 128`            | 52.44, 52.73 | 116.40, 116.48   | 0.45       |
| `-p 512 -n 0 -d 16384` ¹ | 7.21         | 621.97           | 0.012      |

¹ one run a tool, infr with `-r 1`: its whole run took 831 s. Depth 32768 was
not run.

In a 512-row forward `mla_sg` was 7490 of 7940 ms (94.3%) and the experts 370;
llama.cpp's whole forward takes 269. **With attention free, the rest alone would
give about 1140 t/s**, 0.6 of llama.cpp. So this plan closes most of the gap at
depth 0, not all of it; the experts are the next one
([`latent-attention-experts-prefill`](../backlog/latent-attention-experts-prefill.md)).

## Why it was slow, and what was built

`mla.comp` gives one (row, head) a workgroup, so nothing is shared between rows
or heads although all 20 heads read the same keys, and it applies the two
matrices one row at a time. At depth 0 the matrices were nearly the whole cost
(7 of 156 ms a layer without them); at depth the core is.

Like llama.cpp, which treats the 576-wide latent cache as one key head under 20
query heads and runs its ordinary flash kernel on it, the new lowering has three
steps: absorb (`q_nope` times `wk_b`, with the query's rope), core, project
(output times `wv_b`).
[`kernel-tuning/attention.md`](../kernel-tuning/attention.md#multi-head-latent-attention-mla)
describes the three values of `mla.route` and the kernels behind them.

Decisions that still bind:

- **Expanding keys and values per head is out:** cached, GLM's cache grows from
  1.68 to 29.8 GiB at 32k keys; expanded a layer at a time it writes hundreds of
  MiB a layer at every chunk to save an eighth of the work.
- **The non-flash tier is no candidate:** its score matrix takes 660 MiB a layer
  at 16k.
- **The core's tile holds its query in registers or reloads it**, both without a
  spill at a `WARPS_N` of 4 (240 and 192 VGPRs on the RX 9060 XT). The two were
  never timed against each other. llama.cpp pads its shared memory on RDNA4 so
  that only 8 waves run at once; that padding is worth a parameter here.
- `mla.comp` stays as the reference and the fallback.

## What is left

- **The float gate.** With `mla.route = flash` on an Arc A770 (GLM-4.7-Flash
  `Q2_K`, `8990958`), `infr tune check` passes `gpu` and `gpu-ub32` (Int8) and
  fails `gpu-float` (`logit_dev_max` `0.001133` prefill and `9.267e-4` decode
  against `9.200e-4`) and `gpu-float-nocoopmat` (`kl_max` `1.56e-5` against
  `1.80e-6`, 2 route misses). Explain both before any row, then rerun the gates
  on Xe1; the check has not been recorded on another card.
- **`infr tune check` itself** cannot pass on a latent-attention model (read in
  the code). The run above also failed the greedy decode replay on `gpu` and
  `gpu-float`, the default arm too: "never reached a chained submit at
  `spec.decode_chain = 8`", "made 0 decode recordings". `tune_check.rs` builds
  its case with `gate::Case::of_model`, which leaves `decode_refusal` at `None`,
  `chains` at `true` and `emulated_prompts` at `All`: the check expects a
  replayed recording, which the backend refuses for `Op::Mla`, and a chained
  decode, and it emulates all three shared prompts (not GLM's own) without the
  reference cache, 4 to 5 hours a run by estimate. Give `Case::of_model` or the
  command the per-model facts that the tests' `support/forced.rs` holds, from
  one place both read, and check it with the synthetic latent-attention model.
- **Timing**, `pp512` at depth 0, 16,384 and 32,768 and `tg128`, `single`
  against `three_step` and `flash`: the RX 9060 XT and RX 7900 XTX under RADV,
  the RX 9060 XT under AMD's Windows driver, and without matrix units the
  Raphael, the Xe1 and the MX550. On the A770 (Mesa 26.2.4 ANV, `Q3_K_XL`,
  `mmq_lo` off; @netkid4ever, #208) `flash` beat `single` by 13.6x at `pp512`
  (43.28 to 589.43 t/s), 6.66x at `pp2048` (79.92 to 532.64) and 4.87x at
  `tg64_d2048` (1.37 to 6.67), its profiled kernel going from `mla_sg` 51,170 ms
  to `attn_nc_fa_hd576_512_g2` 3,779 ms. Then a row per card, or the default.
  For discrete Xe1 the row could take `three_step` if the float gates pass only
  there: 9.4x at `pp512` and 2.65x at `pp2048`.
- **What falls back to `single` or to the slower core:** matrices that are not
  `Q8_0` (DeepSeek-V2-Lite `Q4_K_M` has `Q5_0` and `Q4_K`), a key bias
  (`deepseek32`), sinks or a sliding window on a card with matrix units, and any
  widths but 576/512.
- **Decode replay for `Op::Mla`**, begun with the host time a decode step costs
  without one. GLM's shallow decode is faster with a cap of 64 dispatches a
  submit (now `submit.initial_dispatches`) than without one, 59.3 to 59.4
  against 54.6 to 57.0 t/s (`Q2_K`, RX 9060 XT, RADV, Mesa 26.3.1, 2026-12-27,
  `infr bench -p 0 -n 64 -d 0`, last of 6 reps, two runs on two builds). At
  4,096 keys the two are level (5.03 to 5.04 against 5.01 to 5.02), which says
  little, since a prefill that long arms the cap by itself. A guess: with
  several submits the GPU starts while the host still records. Since then a
  forward that is not replayed submits its open segment once at
  `submit.early_dispatches` (64); measure GLM with it first. If a cap still
  wins, take a stage profile (`INFR_PROF_STAGES=1`, which turns the early submit
  off) and caps of 16, 32, 64 and 128, then choose a lower early count or the
  replay. Try another model without a replay too.

**The gate.** The tolerance table holds `Op::Mla` on two models
([`gpu-tolerance.md`](../testing/gpu-tolerance.md#running-it)):

- `glm47-flash-q2k` for cards with the room, and `synthetic-mla` for every card,
  whose planted mistakes CI runs on the CPU.
- Their rows were set on 2026-12-28 from today's kernel by the table's rule,
  GLM's from the RX 9060 XT alone. The new routes are measured against them
  unchanged.

## Done when

`pp512` on the RX 9060 XT is at or above llama.cpp at 16,384 and 32,768 keys,
and at depth 0 no more than a tenth of the forward's device time is attention
(what is left there is the experts), the gate holds on a `deepseek2` model, and
no bound was widened. `infr tune check` can pass on a latent-attention model,
and decode has either a replay for `Op::Mla` or a dispatch cap chosen from the
measurements above. What this establishes then moves to
[`models/deepseek.md`](../models/deepseek.md) and
[`kernel-tuning.md`](../kernel-tuning.md). It replaces the prefill half of
[the occupancy item](../backlog/deepseek-mla-occupancy-arm.md).
