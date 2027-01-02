# GPU tolerance bounds by data type, generated from the CPU

**Status:** in progress. Built: the precision report and the per-op descriptor
(S1, S2), the emulated CPU reference (S3), its CPU proving ground (S4), the
per-op GPU gate (S5), the offset report and its budgets (S6), the shadow
whole-model gate on every machine but one (S7), the known-defects list (S8) and
the per-row `kl_max` floor. How they work and what they measured is in
[`precision-and-op-tap.md`](../testing/gpu-tolerance/precision-and-op-tap.md),
[`findings.md`](../testing/gpu-tolerance/findings.md),
[`shadow-sweeps.md`](../testing/gpu-tolerance/shadow-sweeps.md) and
[`cpu-activations.md`](../internals/cpu-activations.md). On `main` the shadow
gate only advises; the old rows bind. Left: S7's run on the RX 7900 XTX under
AMD Windows, S9 (the switch-over) and S10. [computed-limits](computed-limits.md)
orders them.

**The owner's order (2026-12-06):** this plan lands before any work that
measures against tolerance, so that the work is judged by the new bounds. It
comes before [precision-by-model](precision-by-model.md), whose per-format and
per-model precision work it feeds.

## Why

The GPU tolerance gate (`crates/infr-llama/src/tolerance/table.rs`: `TABLE` and
`DEEP_TABLE`, documented in `docs/testing/gpu-tolerance/yarn-and-depth.md`)
holds every GPU run to a per-model, per-class row whose bounds were fitted to
whatever runs existed when the row was set. Each new device or driver then
reopens the question "is this a bug, or does the row need refitting?", which is
never a clean yes or no and costs time that fixes nothing. On 2026-12-01 the
RADV runs of the deep (16K) case did exactly that: two gemma-3 rows set from one
driver's runs were crossed by small, healthy values on another driver, while the
Qwen3-0.6B KvQ8 row was crossed by a real accuracy defect, and the rows alone
could not tell them apart.

The owner's decisions (2026-12-01):

- The CPU stays the only reference. Nothing is anchored on llama.cpp, whose own
  accuracy is not established.
- Bounds follow the data type a kernel computes in, not the model or the device.
  A data type that is less accurate by nature (int8 activations) gets a looser
  bound than float; a kernel past its data type's bound is a kernel defect to
  fix, never a reason to move the bound.
- Mixing data types inside one phase (int8 and float Linears in one prefill or
  decode) is a known defect: those runs fail until each path computes in one
  data type. No "mixed" class and no bound that lets them pass. Changed by the
  owner on 2026-12-22 for a switched card: see S9 and "Mixed phases" below.

## Design, as it binds the open slices

- **Classes by the math a run performed**, not by its configuration name: F32,
  F16 operand, BF16 operand, Int8, KV8 and FP8 (reserved until its kernels have
  a case: [`rdna4-matrix-units`](../backlog/rdna4-matrix-units.md)). A phase
  that mixes classes is judged by the strictest bound among them, and the mix is
  still printed (owner, 2026-12-22; S9 builds it). The KV format comes on top.
- **A run's bound comes from the CPU reference with the data type emulated,**
  times one fixed margin per metric, the same for every class. Nobody edits the
  figures, and adding a device never changes them. The same bound applies at
  every depth: error that grows with depth is a defect, not a looser deep row.
- **Metrics:** KL max and mean (with the `FIRST_ROWS` split), top-1 agreement
  with a fixed near-tie exemption, and MoE routing flips past a margin in units
  of the uniform share. Logit deviation, cosine and rank go with the old tables:
  they scale with the model and needed per-model fits.
- **Offsets have a budget per data type**, anchored on the f32 reference.
  Without one, any precision downgrade would arrive with its own emulation and
  pass.
- **Mixed phases.** A phase whose Linears compute in more than one data type is
  a defect of the path. Two exemptions by declaration, both the owner's: a
  routed-expert model's f32 router (2026-12-09), and a Linear over a weight the
  file stores as F32, on every device (2026-12-20), whose data type comes from
  the file and not from a choice of route. A quantized weight computed in f32
  because of a shape gate (`Weight::Widened`) still mixes.
- **The per-row floor** (owner, 2026-12-12 and 2026-12-13): a row passes
  `kl_max` at `max(bound, floor)`, where the floor is the largest KL between any
  two of the emulated summing orders. It applies to the float classes and to
  Int8 on a float KV cache, not to quantized KV or FP8. Its known cost: a defect
  smaller than that spread at a row is not seen at that row.
- **Known limit of the offset-scaled bound:** `SHADOW_KL_MULTIPLE` times the
  offset lets a bias smaller than the emulation's own offset at a prompt pass at
  that prompt. On LFM3-F16 the RDNA4 coopmat bias passes at prompts 1 and 2 and
  fails at prompt 0.
- **Metal records no precision**, so nothing is emulated for it and it keeps the
  old rows ([metal-parity-through-ci](metal-parity-through-ci.md) S8).

**What it cannot capture:** summation order where the kernel declares none
([gpu-order-emulation](gpu-order-emulation.md); inside a GEMM or GEMV and its
split-K partition, the open Bonsai first-row question; the subgroup sum behind a
softmax's row sum), shared-memory reductions, fma contraction, driver
transcendentals and divisions, f16 overflow and flushed subnormals in coopmat
GEMMs, the order of a flash kernel's online-softmax rescale, fused ops that do
not declare their intermediate precision (`QkNormRope`'s inside), and the RX
7900 XTX's cooperative-matrix GEMMs pulling a negative activation times a zero
weight one f32 step toward −∞
([findings](../testing/gpu-tolerance/findings.md#the-rx-7900-xtxs-negative-times-zero-product-on-the-amd-windows-driver)):
an emulation that rounds the operands exactly still differs from that path by
this bias. S5d2 fitted and models the accumulate per kernel
(`Order::CoopmatRdna3`); the whole-model emulation does not, and
[pq2_0m-kv-cache](pq2_0m-kv-cache.md) S2 decides with this plan whether it
should.

**Risks:** an emulator that shares a bug with the kernel (mitigated by the f32
anchor, emulators written from the spec, and known-answer tests); a kernel whose
precision changes while its descriptor does not (the per-op test makes that
fail); the CPU cost of a reference run per precision profile.

## Slices left

| #   | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Verified by                                                                                                                                                                                                                                  |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S7  | The RX 7900 XTX under AMD Windows has had no shadow run; the entries other runs still need are in [`shadow-gate-findings`](../backlog/shadow-gate-findings.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 0 unexpected and 0 stale lines, or entries that name their item                                                                                                                                                                              |
| S9  | Switch over, card by card or case by case: on a switched card or case only the new gate binds, and `TABLE` and `DEEP_TABLE` do not (owner, 2026-12-22). A case switched on its own names its runs itself, without `TABLE` rows. A mixed phase passes inside the strictest bound among its types (owner, 2026-12-22; see below). A phase the new gate cannot score there fails unless a known-defect entry names it; it never falls back to the old rows. A run in which no prompt was scored fails even when known defects account for every refusal, so EXL3's graph mismatch is fixed before the first card is switched. The greedy token check stays binding on every card, unless it is ever proven redundant (owner, 2026-12-22). Once every card is switched and Metal has its computed check ([metal-parity-through-ci](metal-parity-through-ci.md) S8), both tables go; a model registry replaces "which rows exist"; docs rewritten; planted bugs re-run on each device and still red | the full gate, every planted bug red on every device                                                                                                                                                                                         |
| S10 | Remove the old accuracy workarounds (owner's direction, 2026-12-09; the list, the rule and what each still owes are [`accuracy-workarounds`](../backlog/accuracy-workarounds.md)). The compensated sum and split-K reduce of the fp32 K-quant GEMM are gone (`docs/testing/gpu-tolerance/findings.md`, "The fp32 K-quant prefill GEMM in the float runs"); that reopens gemma-3's `FloatNoCoopmat` `TABLE` row with `gemm.kq_fma` on, until S9 retires the table                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | per workaround: its case (or S7) passing without it; where removal changes a declared data type, the f32-anchored offset within its budget or today's row on the model that motivated it; an A/B under `gatr perf` at shallow and deep cells |

### S9, built and left

It is built on the branch `rdna4-linux/gate-switch` (a list of switched cards,
empty, and the rule for mixed phases), which is not on `main`. On `main` the
shadow gate still reports "mixed Linear data types", which fails once a card is
in `SWITCHED_DEVICES`. Until then `scripts/score-gate-log.py` scores a saved
gate log by the rule (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "In
the gate"). Under the rule the mix is still printed.

**When it is on `main`:** rerun both RDNA cards below, enter what still fails as
a known defect or fix it, and score Gemma-3 and the MoE models on the XTX, which
the first run left out. ERNIE's int8 decode, over its bound in that run, is
inside it with the GPU's sum order emulated (same doc, "What computing the int8
Linears in the GPU's order moved"). The cells seen with a mix:

- **RX 7900 XTX** (`d74f845f`, Mesa 26.3.2), prefill, F16-operand GEMMs beside
  F32 or Int8 tails: Qwen3-0.6B, ERNIE-0.3B Q4 and Ternary-Bonsai-2-2B `Q2_0`
  and `PQ2_0` (`gpu`, `gpu-ub32`; all but ERNIE also `gpu-float-ub32`),
  Ternary-Bonsai-2-2B `PTQ1_0` (`gpu-ub32`), Qwen3-1.7B (`gpu-float-ub32`), LFM3
  and Qwen3.5-0.8B (every int8 and float configuration with coopmat, on every
  prompt).
- **RX 7900 XTX, the Bonsai `Int8` rows' runs** (2026-12-27, Mesa 26.3.3),
  prefill: Bonsai-1.7B `Q1_0` `gpu-float` and `gpu-float-ub32` on all three
  prompts, and Ternary-Bonsai-2-2B `PTQ1_0` `gpu` 0, `gpu-ub32` 0 and 1, and
  `gpu-float-ub32` 1. `Q1_0`'s int8 configurations log `F32` beside `Int8` there
  and on the Ryzen 9950X3D's integrated GPU.
- **RX 9060 XT** (2026-12-24, `70cb7b8e`, Mesa 26.3.1), by prompt, without the
  cells that match a mixed-phase entry (the 2026-12-12 sweep's are in the same
  doc, "Mixed phases, by model"). Prefill:
  - ERNIE-0.3B Q4: `gpu` 0; `gpu-ub32` 0 and 1.
  - Qwen3-0.6B: `gpu` 0; `gpu-ub32` 0 and 1; `gpu-float-ub32` 1.
  - LFM3 Q4: `gpu-ub32` 0.
  - Qwen3-1.7B: `gpu-ub32` 1; `gpu-float-ub32` 1.
  - Ternary-Bonsai-2-2B `Q2_0` and `PQ2_0`: `gpu` 0; `gpu-ub32` 0 and 1;
    `gpu-float-ub32` 1. `PTQ1_0`: `gpu-ub32` 1.
  - Qwen3.5-0.8B: every int8 and float configuration, on every prompt; also its
    decode under `gpu` and `gpu-ub32`.

**Off by default:** `gemm.float_cm8` mixes F32 and F16-operand prefill Linears
on an Arc A750
([`float-cm8-mixed-prefill`](../backlog/float-cm8-mixed-prefill.md)). Score that
run under the rule before a row turns the parameter on.

**What is expected to fail the rule on the RX 9060 XT:**

- LFM3 Q4 `gpu` 0 prefill, which has the entry
  `lfm3-q4-gpu-prefill-mixed-f16-int8-rdna4`: it is outside the F16-operand
  floor, and the F16-operand offsets of the same prompt's `gpu-float` prefill
  (KL max 3.2809e-6, mean 1.3930e-6, 2026-12-26) are small enough that the
  computed bound stays at the floor.
- From a gate log of 2026-12-26 (without ERNIE, Qwen3-1.7B, Qwen3.5-0.8B and the
  deep gates): gemma-3-1b's first tokens on the 12-token prompt
  ([`short-prompt-int8-accuracy`](../backlog/short-prompt-int8-accuracy.md)),
  and Ternary-Bonsai-2-2B `Q2_0` and `PQ2_0` on theirs, whose KL mean is 1.1
  times the limit in the first tokens (1.61e-4 against 1.47e-4) and in the
  prefill (7.46e-5 against 7.04e-5).

**To check when the branch is finished:** is a known-defect entry for one card
still applied to every card of its class? `d3cf69be2` ("scope known defects by
device id", on the branch `intel/exl3-emulated-graph`) has two tests for it that
are neither on `main` nor on that branch,
`an_unknown_device_fact_matches_no_scope_that_names_one` and
`the_narrowed_entries_leave_other_cards_in_the_bucket_alone`.

Work that measures against tolerance and lands before S9 is judged by the shadow
gate as well as today's rows.

## Not in this plan

- Choosing which data type each op, format or model should use:
  [precision-by-model](precision-by-model.md).
- Fixing the defects the gate files: GPU kernel work.
