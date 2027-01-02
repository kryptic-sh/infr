# Mixed prefill phases block switching the AMD RADV cards to the new gate

2026-12-22.

**Blocked on** [tolerance-by-data-type](../plan/tolerance-by-data-type.md) S9's
rule for mixed phases: one passes when it is inside the strictest bound among
its types, and the mix is still printed (owner, 2026-12-22). It is being built
on `rdna4-linux/gate-switch`; on `main` the shadow gate still reports "mixed
Linear data types", which fails once a card is in `SWITCHED_DEVICES`.

Until then `scripts/score-gate-log.py` scores a saved gate log by that rule
(`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "In the gate").

- **RX 7900 XTX** (`d74f845f`, Mesa 26.3.2), prefill, F16-operand GEMMs beside
  F32 or Int8 tails: Qwen3-0.6B, ERNIE-0.3B Q4 and Ternary-Bonsai-2-2B `Q2_0`
  and `PQ2_0` (`gpu`, `gpu-ub32`; all but ERNIE also `gpu-float-ub32`),
  Ternary-Bonsai-2-2B `PTQ1_0` (`gpu-ub32`), Qwen3-1.7B (`gpu-float-ub32`), LFM3
  and Qwen3.5-0.8B (every int8 and float configuration with coopmat, on every
  prompt).
- **RX 7900 XTX, the Bonsai `Int8` rows' runs** (2026-12-27, Mesa 26.3.3),
  prefill lines logged `UNEXPECTED` for a mix: Bonsai-1.7B `Q1_0` `gpu-float`
  and `gpu-float-ub32` on all three prompts, and Ternary-Bonsai-2-2B `PTQ1_0`
  `gpu` 0, `gpu-ub32` 0 and 1, and `gpu-float-ub32` 1. `Q1_0`'s int8
  configurations log `F32` beside `Int8` there and on the Ryzen 9950X3D's
  integrated GPU.
- **RX 9060 XT** (2026-12-24, `70cb7b8e`, Mesa 26.3.1), cells logged
  `UNEXPECTED` for a mix, by prompt. Prefill:
  - ERNIE-0.3B Q4: `gpu` 0; `gpu-ub32` 0 and 1.
  - Qwen3-0.6B: `gpu` 0; `gpu-ub32` 0 and 1; `gpu-float-ub32` 1.
  - LFM3 Q4: `gpu-ub32` 0.
  - Qwen3-1.7B: `gpu-ub32` 1; `gpu-float-ub32` 1.
  - Ternary-Bonsai-2-2B `Q2_0` and `PQ2_0`: `gpu` 0; `gpu-ub32` 0 and 1;
    `gpu-float-ub32` 1. `PTQ1_0`: `gpu-ub32` 1.
  - Qwen3.5-0.8B: every int8 and float configuration, on every prompt.

  Decode: Qwen3.5-0.8B `gpu` and `gpu-ub32`, on every prompt. The cells that
  match a mixed-phase entry are not listed; the 2026-12-12 sweep's are in
  `docs/testing/gpu-tolerance/precision-and-op-tap.md`, "Mixed phases, by
  model".

  LFM3 Q4 `gpu` 0 prefill was logged there too and now has the entry
  `lfm3-q4-gpu-prefill-mixed-f16-int8-rdna4`. It is outside the F16-operand
  floor and is expected to fail the strictest-bound rule when that lands: the
  F16-operand offsets of the same prompt's `gpu-float` prefill (KL max
  3.2809e-6, mean 1.3930e-6, run of 2026-12-26) are small enough that the
  computed bound stays at the floor.

When the rule is on `main`: rerun both cards, enter what still fails as a known
defect or fix it, and score Gemma-3 and the MoE models on the XTX, which that
run left out. ERNIE's int8 decode, over its bound in that run, is inside it with
the GPU's sum order emulated (same doc, "What computing the int8 Linears in the
GPU's order moved").

Scored by that rule from a gate log of 2026-12-26, the RX 9060 XT keeps two
causes after the switch: gemma-3-1b's first tokens on the 12-token prompt
([`short-prompt-int8-accuracy`](short-prompt-int8-accuracy.md)), and
Ternary-Bonsai-2-2B `Q2_0` and `PQ2_0` on theirs, whose KL mean is 1.1 times the
limit in the first tokens (1.61e-4 against 1.47e-4) and in the prefill (7.46e-5
against 7.04e-5). ERNIE, Qwen3-1.7B, Qwen3.5-0.8B and the deep gates were not in
that log.

To check when `rdna4-linux/gate-switch` is finished: is a known-defect entry for
one card still applied to every card of its class? `d3cf69be2` ("scope known
defects by device id", on the branch `intel/exl3-emulated-graph`) has two tests
for it that are neither on `main` nor on that branch,
`an_unknown_device_fact_matches_no_scope_that_names_one` and
`the_narrowed_entries_leave_other_cards_in_the_bucket_alone`.
