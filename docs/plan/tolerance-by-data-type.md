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
  a case: [`rdna4-matrix-units`](../backlog/rdna4-matrix-units.md)). A phase is
  judged by its coarsest class, with the KV format on top.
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
([`coopmat-negative-zero-product`](../backlog/coopmat-negative-zero-product.md)):
an emulation that rounds the operands exactly still differs from that path by
this bias. S5d2 fitted and models the accumulate per kernel
(`Order::CoopmatRdna3`); the whole-model emulation does not, and
[pq2_0m-kv-cache](pq2_0m-kv-cache.md) S2 decides with this plan whether it
should
([`coopmat-negative-zero-product`](../backlog/coopmat-negative-zero-product.md)).

**Risks:** an emulator that shares a bug with the kernel (mitigated by the f32
anchor, emulators written from the spec, and known-answer tests); a kernel whose
precision changes while its descriptor does not (the per-op test makes that
fail); the CPU cost of a reference run per precision profile.

## Slices left

| #   | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Verified by                                                                                                                                                                                                                                  |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S7  | The RX 7900 XTX under AMD Windows has had no shadow run; the entries other runs still need are in [`shadow-gate-findings`](../backlog/shadow-gate-findings.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 0 unexpected and 0 stale lines, or entries that name their item                                                                                                                                                                              |
| S9  | Switch over, card by card or case by case: on a switched card or case only the new gate binds, and `TABLE` and `DEEP_TABLE` do not (owner, 2026-12-22). A case switched on its own names its runs itself, without `TABLE` rows. A mixed phase passes inside the strictest bound among its types ([`rdna-mixed-phase-switch`](../backlog/rdna-mixed-phase-switch.md)). A phase the new gate cannot score there fails unless a known-defect entry names it; it never falls back to the old rows. A run in which no prompt was scored fails even when known defects account for every refusal, so EXL3's graph mismatch is fixed before the first card is switched. The greedy token check stays binding on every card, unless it is ever proven redundant (owner, 2026-12-22). Once every card is switched, both tables go; a model registry replaces "which rows exist"; docs rewritten; planted bugs re-run on each device and still red | the full gate, every planted bug red on every device                                                                                                                                                                                         |
| S10 | Remove the old accuracy workarounds (owner's direction, 2026-12-09; the list, the rule and what each still owes are [`accuracy-workarounds`](../backlog/accuracy-workarounds.md)). The compensated sum and split-K reduce of the fp32 K-quant GEMM are gone (`docs/testing/gpu-tolerance/findings.md`, "The fp32 K-quant prefill GEMM in the float runs"); that reopens gemma-3's `FloatNoCoopmat` `TABLE` row with `gemm.kq_fma` on, until S9 retires the table                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | per workaround: its case (or S7) passing without it; where removal changes a declared data type, the f32-anchored offset within its budget or today's row on the model that motivated it; an A/B under `gatr perf` at shallow and deep cells |

S9 is built on the branch `rdna4-linux/gate-switch` (a list of switched cards,
empty, and the rule for mixed phases), which is not on `main`.

Work that measures against tolerance and lands before S9 is judged by the shadow
gate as well as today's rows.

## Not in this plan

- Choosing which data type each op, format or model should use:
  [precision-by-model](precision-by-model.md).
- Fixing the defects the gate files: GPU kernel work.
