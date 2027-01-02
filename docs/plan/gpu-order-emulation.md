# GPU-order emulation: the emulated reference sums in the GPU's own orders

**Status:** in progress; D1 to D3 decided by the owner 2026-12-21 (the
recommendations). The plan itself is the owner's decision of 2026-12-20, full
emulation in place of a wider floor or an advisory check ("Why"). S0a to S0c are
done, and S1's kernel side, the emulation's int8 arm and the op tap are in the
tree.

## Waiting on the owner

- **May a table of a GPU built-in's errors go into the repository?** (S2a) At 2
  bits an entry one binade is about 2 MB, `sqrt` and `inversesqrt` need two, and
  `exp2` may need another shape. Options: commit it; read the table from the GPU
  at test time instead, which follows the GPU's error by construction and so
  needs a limit of its own against the correctly rounded value; or a precise
  version of the built-in in the kernel (D1 (b)), which costs speed. Asked once
  S2a has, for each built-in, its error, its share of the gap and what the
  precise version costs.

## Why

The emulated reference (`infr_cpu::emulation`, `infr_cpu::attn_emu`) rounds what
each GPU kernel declares, but sums in the CPU's order. Since `8bef1c62`, two
Int8 shadow cells fail on the RX 7900 XTX and the Raphael iGPU under RADV, and
three lane layouts of `native_mmv_mrow` that the per-kernel harness proves
equivalent move the row alone. The diagnosis, the figures and the two declined
fixes (widening the floor with a GPU-side spread; keeping Int8 `kl_max` advisory
after S9) are in `docs/testing/gpu-tolerance/precision-and-op-tap.md`, "Where
the floor falls short: the int8 GEMV's own lane layouts", and here.

The failing cells, before S1 (main `55106490`, RADV 26.3.1,
`INFR_TOL_REFCACHE=on`); `8bef1c62` took `mmv_mw.min_elems` from 2M to 0,
`mmv_mrow.min_elems` from 8M to 0 and `mmv_mrow.min_m` from 3 to 2:

- `ernie-0.3b-q4` `gpu` and `gpu-ub32` prompt 0 decode [Int8]: kl_max 1.8416e-2
  at pos 36 over its row limit 1.7472e-2 (XTX), 1.9320e-2 (Raphael). Gone with
  `INFR_TUNE=mmv_mw.min_elems=2097152` alone.
- `gemma3-1b` `gpu` and `gpu-ub32` prompt 0 first [Int8]: kl_max 1.3625e-2 at
  pos 1 over 1.1065e-2, kl_mean 7.0127e-3 over 6.3370e-3 (XTX; Raphael 1.4158e-2
  and 7.3347e-3). Still there with only `mmv_mw` restored, gone with all three
  restored.
- A third, not diagnosed and not tried with the old tuning: `qwen3-0.6b`
  `gpu-ub32` prompt 2 decode [Int8] on Raphael (Mesa 26.3.1, `d74f845f`,
  2026-12-22), kl_max 1.4136e-2 at pos 195 over 1.3984e-2, emulated offset
  5.5935e-3. That it is the same noise is an assumption. It is not a binding
  cell, so it has its own item, with a Qwen3.5-0.8B cell of S0c's baseline:
  [`int8-shadow-cells-raphael`](../backlog/int8-shadow-cells-raphael.md).

The binding `TABLE` rows pass all three, so the defaults stay on.

Diagnosis (XTX, main `c6d83d49`): legitimate noise, not a kernel or emulation
defect. Decode and the rows with m <= 16 take `native_mmv_mrow` there, not
`native_mmv_mw`; the GPU's `quant_q8` is bit-equal to `emulate::quantize`, and
`int8_mmv_matches_its_emulation` and `mmv_mrow_legacy_formats` pass, as did
temporary m=12 cases. At ERNIE's pos 36 the floor (8.8077e-3) is under the
bound, so the bound alone decides; the GPU sits 7.8e-3 to 2.5e-2 from the six
emulated orders, whose own spread is 8.8e-3. The lane layouts move the row
alone: default 1.8416e-2, `mmv_mrow.o4_all_widths=true` 1.9320e-2 (the Raphael
figure exactly), `mmv_mrow.o4_max_in_f=0` 1.053e-2 at pos 36 (worst then
1.7921e-2 at pos 41). Transcribing only the GPU's Linear arithmetic did not
close the gap (ERNIE decode worst 1.46e-2, gemma3 first 1.48e-2), which puts the
cause in the ops outside the int8 Linears (attention, norms), whose last bits
flip int8 codes downstream. So the reference has to reproduce the GPU's orders
for every op of the phase, not for the Linears alone. That transcription's form
of the int8 block term is not recorded, RDNA3's was not known then, and an
uncontracted one did not reproduce a GPU whose driver contracts it (RADV does on
RDNA2, RDNA3 and RDNA4), so the conclusion is owed a re-check.

The owner's order: accuracy first, and fix the reference rather than loosen the
check. The bound rule does not move in this plan: the multiple, the class floors
and the order floor from the six runs stay. The offset the multiple applies to
is the distance of the modelled arithmetic from the plain CPU, so its value
follows the reference, and a cell that passes only because its offset grew is
reported to the owner, not counted as fixed. The gate's log prints both offsets
of a declared run for that, to the computed reference and to the f32 `Forward`.

## Goal and acceptance

**Binding condition.** On the RX 7900 XTX (`Vulkan0`) and the Raphael iGPU
(`Vulkan1`) under RADV, these four cells pass their shadow checks with every
bound unchanged, under each of the three lane layouts of the int8 GEMV, each
pinning both parameters: mixed (`mmv_mrow.o4_all_widths=false`,
`mmv_mrow.o4_max_in_f` at its default), all four-output (`o4_all_widths=true`)
and all two-output (`o4_all_widths=false`, `o4_max_in_f=0`). All four-output is
an integrated GPU's default, under which `o4_max_in_f` reads nothing, so one
parameter alone does not select a layout:

- `ernie-0.3b-q4` `gpu` and `gpu-ub32`, prompt 0, decode [Int8];
- `gemma3-1b` `gpu` and `gpu-ub32`, prompt 0, first [Int8].

**What governs S4 (the binding check).** No `KNOWN_DEFECTS` entry may be added
for those cells. The baseline is the default-tuning sweep S0c takes on both
machines (the full gate sweep, a run of its own beside the inventory), before
any slice changes what is computed; its `UNEXPECTED` lines are recorded with the
inventory. S4 lands only when both machines' sweeps print no `UNEXPECTED` line
that is new against that baseline, and when the four binding cells print none at
all. A new one is diagnosed and fixed in the plan, or S4 stops and goes to the
owner; it is not entered as a known defect. A baseline line outside the binding
cells keeps its own backlog entry and does not block S4. On the devices S6
brings in, which carry no binding condition, a new `UNEXPECTED` cell goes
through the usual route: fixed, or entered with its own backlog entry.

**What "reproduces the order" means.** For a kernel the plan models on a device
class, the emulation's output for that op equals the GPU's **bit for bit** on
the same inputs. Each modelled kernel has a per-kernel GPU test that shows it:

- inputs on which most sums round (the rule `measure_reduction_orders` already
  asserts), so a match says something;
- the host evaluator is the same code the emulation calls, driven by the same
  descriptor the dispatch filed;
- every output compared by bits, the first differing one printed;
- the test can fail: every other candidate in the kernel's enumerated set must
  differ from the GPU on at least one output, as `measure_reduction_orders`
  reports per class. The set is each `Form` the harness enumerates for the term
  (`int8::candidates`, which stays in `infr-vulkan`), each lane count, each tree
  (`adjacent_tree`, `halving_tree`, sequential), fused and unfused. A candidate
  that matches the GPU as well as the adopted one means the inputs do not
  discriminate, and the test fails until they do.

Where an op calls a GPU built-in that Vulkan holds only to a loose bound (`/`,
`inversesqrt`, `exp`, `tanh`; `docs/internals/math.md`, "On the GPU"), bit
identity of the whole op depends on decision D1 below. Until D1 is made, such a
test holds the op's reduction bit for bit (through a copy that writes the sum
out, as `elementwise::measure_elementwise_orders` already does for the norms and
the softmax) and states what it leaves out.

Where a kernel computes an op by another formula than the CPU reference (listed
in [`internals/math.md`](../internals/math.md), "Where the GPU computes by
another formula than the CPU"), the plain CPU stays the reference for what is
right, and it is the emulation that follows the GPU's formula.

**"Fully modelled"** is defined by the kernel inventory (S0c), not by this
plan's prose: a phase of a cell is fully modelled on a device when every kernel
the inventory lists for it has a measured descriptor on that device and its
built-ins are settled under D1.

## Architecture

### Where the order models live

In `infr_core::emulate::order`, the crate both `infr-vulkan` and `infr-cpu`
depend on. The `*_order_of` lookups stay in `kernel_precision`, which is
test-only.

The module holds:

- **descriptors** as plain data: `ReduceOrder`, with one variant per reduction
  shape (the lane tree, `Dot8`, the sequential and split-K fma, the coopmat
  units, the int8 lanes with their block term, the attention shape, the norm's
  row sum), added by the slice that first declares each; today only `Int8Lanes`;
- **evaluators**: the host f32 arithmetic of each descriptor, which the
  harness's floors and the emulation share, and the int8 weight-block decode
  they need.

`infr-core` is in the reference cache's code fingerprint
(`crates/infr-llama/build.rs`, `REFERENCE_CRATES`), so an edit to an evaluator
misses every cached reference.

### How a kernel declares its order

The order follows the precision declaration's pattern (`infr_core::precision`,
module doc: a backend tags a dispatch where it chooses the kernel, never from
the kernel's name after the fact):

- **The dispatch declares it.** The recorder marks a dispatch with its
  descriptor where it picks the kernel, beside its `Precision`
  (`Recorder::math_in`). `DispatchTag::order` and `OpEntry::orders` carry it;
  `PrecisionReport` files it per op and per forward as it files the precision.
  Kernels of one part that sum in different orders are not a conflict.
- **The table states it again, independently.** `precision_table::Row` gains the
  order column (`Row::orders`, by stem), read from the shader. `check_tag` holds
  every declared descriptor to it, as it holds the precision; no declared order
  passes, since an unmeasured device declares none. The recorder does not read
  the column, so the two stay independent statements.
- **The other reducing ops enter the report.** `infr_core::precision::classify`
  tags only `OpRole::Linear`, `Router`, `Attention` and `KvWrite`, so a norm's
  or an activation's dispatch is filed nowhere. S2b adds a role for the ops
  outside those, filed with a descriptor and no precision.

A new public field and a new `OpRole` variant are `Breaking` CHANGELOG entries;
there is no compatibility shim (pre-1.0).

### How the emulation picks the order

From the precision report, op by op: `Emulation::from_report` reads each op's
descriptor (per forward, where the report filed forwards differently), and the
emulating CPU backend evaluates that op in it. Nothing is guessed from the
device name or the configuration on the CPU side. The descriptor goes into
`Emulation::fingerprint`, so a different order is a different cache key.

A descriptor has two parts:

- **The kernel's part, fixed by its source:** lane count and stride, the
  per-block term, the tree written in the shader.
- **The driver's part, measured:** the subgroup size the kernel ran at (the
  `OUTS4` build reduces by `subgroupClusteredAdd(.., 16)` at 16 lanes or more
  and through `part4` on 8-wide subgroups), the order a `subgroupAdd` combines
  in (`adjacent_tree` is RADV's, measured), and the compiler's contraction and
  reassociation of the inner loop (the `Form` candidates: RADV on RDNA2, RDNA3
  and RDNA4 fuses every multiply-add of `native_mmv_mrow`'s accumulate, NVIDIA's
  driver keeps Q4_K's minimum term as written).

The backend resolves the driver's part once per device, in `infr-vulkan`, keyed
like the existing device scopes (architecture bucket, driver, subgroup size;
`CoopmatUnit::of` is the precedent). For the int8 lanes the rule is
`int8_reading` (`precision.rs`): RADV on RDNA2, RDNA3 and RDNA4, with the whole
pinnable subgroup range within 32 to 64 and not on the wave64 path, since the
`native_mmv_mrow` kernels pin no width. A device or kernel with no measured row
files `None`, and that op keeps today's behaviour: summed in the CPU's order. So
an unmodelled device loses nothing it has today.

### How lane layouts enter

Through the kernel name, with no extra mechanism. `mmv_mrow.o4_all_widths` and
`mmv_mrow.o4_max_in_f` choose between the four-output (`_o4`) and two-output
builds per op (the recorder's `mmv_mrow_variant`), and the dispatch tag carries
the build's stem. Each stem has one order, so each layout is a different set of
per-op descriptors in the report, a different emulation table, and its own cache
entries. The `_m16` builds share the two-output build's per-row order by
construction (`native_mmv_mrow.comp`'s header: a row's contribution does not
depend on `rows`); S1's test confirms it rather than assuming it.

### The floor

The S9 per-row floor (`tolerance::order_floor`, `SumOrder::ALL`) reorders the
emulated Linear dots only; attention, the norms and the rest keep their own
sums. So it cannot be narrowed op by op: once the Linears are modelled, a floor
over "the unmodelled ops" would vary nothing, while the norms and attention
would still be unmodelled. The rule is therefore per phase: **the six-order
floor stays, exactly as today, on every phase that is not fully modelled**
(S0c's definition, built-ins included under D1), varying every emulated Linear
dot, modelled ones included. A fully modelled phase drops it and is held to the
bound alone (D2). No slice before S4 changes a floor verdict.

## Slices, in build order

Each slice is one coder–reviewer loop with its own verification, and lands with
its docs (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The emulated
reference" and the floor section; `docs/internals/math.md` for S2a's
measurements).

| Slice | What                                                                                                                             | Hardware for the evidence                                                    |
| ----- | -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| S1    | The int8 `native_mmv_mrow` builds the inventory names, the quantizer's block sums, the emulation's int8 arm, and the op tap seam | XTX and Raphael, here                                                        |
| S2a   | Measure the built-ins the inventory's kernels call against correctly rounded host results (input to D1)                          | XTX and Raphael, here                                                        |
| S2b   | Norms: every `rmsnorm` build the inventory names, and `qk_norm_rope`'s norm and RoPE                                             | XTX and Raphael, here                                                        |
| S2c   | Attention: the kernels the inventory names, with their split-K and combine                                                       | XTX and Raphael, here                                                        |
| S2d   | Activations: the `silu_mul`, `silu_mul_fused` and `gelu_mul_fused` builds the inventory lists                                    | XTX and Raphael, here                                                        |
| S3    | The LM head, prefill and decode: whichever kernels the inventory names                                                           | XTX and Raphael, here                                                        |
| S4    | The binding check, and the floor dropped on fully modelled phases (D2)                                                           | XTX and Raphael, here                                                        |
| S5    | The float GEMV family `native_gemv` and the decode K-quant GEMV `native_gemv_kq_warp_*` on the devices whose rows take them      | Xe1 and MX550 on office-infr                                                 |
| S6    | Other device classes: the driver's part measured and filed per device, the per-kernel tests run there, the device's gate re-run  | RDNA4 on the 9060 XT machines (RADV and the AMD Windows driver); office-infr |

**S0a to S0c** (the order models in `infr_core::emulate::order`, the descriptor
in the report, the kernel inventory) are done:
`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report" and
"The kernel inventory".

What S0a leaves in `infr-vulkan`, and why:

- `floor_row` and its `Partial` (the attention floor's online softmax) call
  `f32::exp`, which the `no_platform_libm` scan refuses in `infr-core`
  production code, and `infr_core::math::exp` could change the harness's floors.
  They move with S2c, which emulates attention and settles the `exp` under D1.
- `CoopmatUnit` and `qk_f32`: `CoopmatUnit::of` reads `infr-vulkan`'s device
  types (`tuning::arch_name`, `caps::DeviceArch`), and an inherent `impl` cannot
  be split across crates, so `of` becomes a free function in `infr-vulkan` when
  the enum moves. S2c needs it, since `qk_f32` and `floor_row` take the unit.
- The `int8::candidates` form tables, `evaluate` and `Evaluated` use the
  harness's `Floors`, `WRITTEN` and `FUSED` and its bound code, so they are
  harness, not evaluator, and stay. The unit tests that need them, or the
  harness's inputs, stay with them.

**S1.** The kernel side, the emulation's int8 arm and the op tap are in the tree
(`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report"
and "The op tap"); the verification below is left.

The `native_mmv_mrow` builds over Q2_0, PQ2_0, Q4_0, Q5_0, Q8_0, Q4_K and Q6_K,
the 16-row and residual ones included, state their orders, and their per-kernel
tests and the quantizers' block-sum tests are in
`crates/infr-vulkan/src/kernel_precision/int8_order.rs`. The fused-quantizer
builds and the other GEMV formats state none and declare none. S0c's list names
no fused-quantizer build. If a later one does, S1 covers it too, holding its
block sums to `emulate::quantize`'s `ScaleType::F32` path (unrounded scale and
sum, element order).

- **The op tap,** so S1 to S3 each check their ops along a real run:
  `infr_vulkan::op_tap` captures an op's inputs and output by graph op index,
  and `crates/infr-llama/tests/gpu_op_tap.rs` runs each op alone on the CPU over
  those inputs. A slice that models another kernel adds its ops to the test's
  assertion.

Verified on both cards (RADV, Mesa 26.3.2, 2026-12-23): the per-kernel and
block-sum tests pass with each reading filed, `RAN 38 of 38` on each. RDNA4's
reading under RADV, S6's part for these GEMVs, is filed too; the per-kernel
tests pass with it filed on the RX 9060 XT, and its ERNIE and gemma3 gates ran
at `1013c600` (RADV, Mesa 26.3.1, 2026-12-23).

The Q2_0 and PQ2_0 builds' form is measured under RADV on RDNA2, RDNA3 and RDNA4
by the in-tree test, `RAN 52 of 52` on each at `45e1b02c`
(`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report").
The Ternary-Bonsai-2 gates, whose Linears are now computed in that order where a
device declares it, are owed. The op tap's Ternary-Bonsai-2 cells
(`gpu_op_tap.rs`, Q2_0 and PQ2_0 in `gpu`) ran on the RX 9060 XT with every int8
Linear bit-equal to the emulation
(`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The op tap").

The cells, re-measured at the default layout, are in
`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "What computing the int8
Linears in the GPU's order moved": ERNIE's decode is closer on the XTX; on
Raphael it passes only because the offset grew, so it is not fixed; gemma3's
first row is farther on all three cards and still fails, though the op tap shows
the emulated int8 Linears equal the GPU's along its run on the XTX and the RX
9060 XT (the int8 quantizer amplifies the other ops' differences enough to make
a distance of that size, `docs/testing/gpu-tolerance/precision-and-op-tap.md`,
"Int8 amplification of small differences"; that it does so on the GPU is not
shown); and gemma3 prompt 1 decode kl_mean on the XTX is newly over its bound
(5.1350e-3 over 4.9787e-3).

Verification still owed: the tap shows the int8 Linears bit-equal along the four
cells' runs (shown for gemma3 and ERNIE prompt 0, `gpu` and `gpu-ub32`, on the
XTX and the RX 9060 XT, for Ternary-Bonsai-2 prompt 0, `gpu`, on the RX 9060 XT,
and for every declared Linear of the four cells on the Raphael iGPU, where the
prefill LM head is an int8 GEMM with no declared order, S3's); the cells'
figures under the other two layouts recorded (they are not expected to pass yet:
the diagnosis says the Linears alone do not close the gap, a conclusion owed a
re-check, "Why"); the CPU proving ground (`tests/cpu_emulation.rs`) unchanged,
since its tables carry no descriptor.

**S2a.** For each built-in the inventory's kernels call (`inversesqrt`, `exp`,
`tanh` through `safe_tanh`, and `/` at the divisors the norms and `silu_mul`
use), compare RADV's results with correctly rounded host results over the inputs
those ops reach, exhaustively where the input space is one f32 (a unary
function, or `/` by a fixed divisor). The figures are in
`docs/internals/math.md`, "On the GPU".

Measured on RDNA4 and RDNA2 under RADV (Mesa 26.3.1, 2026-12-23), with the same
totals on both; the RX 7900 XTX is owed. D1's cheapest option, modelling a
built-in as correctly rounded, is refuted for these built-ins on RDNA4 and RDNA2
under RADV. What holds on every input run:

- `a / b` is `a * (1.0 / b)` with the driver's reciprocal (sampled pairs, and
  `x / d` at every fixed divisor measured). With the correctly rounded
  reciprocal it fails in general (five of the six classes of pairs).
- `exp(x)` is `exp2(x * log2(e))` with the driver's `exp2` (every binary32 but
  the NaNs).
- `log(x)` is `log2(x) * ln(2)` with the driver's `log2` (every binary32 in [1,
  2]).
- `safe_tanh(x)` is `(exp(x) - exp(-x)) / (exp(x) + exp(-x))` on [+0, 10] (the
  negative arguments are owed).
- `x / d` is `x *` the correctly rounded `1 / d` for `d` in 64, 80, 128, 256,
  512, 640, 1024, 1152, 1280, 2048, 2304, 2560, 2816, 4096, 4608, 5120, 5376,
  8192 and 50 (every mantissa of `x`, four binades), and not for the other fixed
  divisors measured.

**The next step of S2a** (the orchestrating session's decision). The int8
amplification it waited for is measured (2026-12-24,
`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "Int8 amplification of
small differences"): no single family of ops carries the distance, so modelling
one alone will not close a cell. Measure whether each primitive's offsets from
correct rounding repeat across binades, and whether RDNA2 and RDNA4 agree bit
for bit; then a table per primitive could model them. Two limits on such a
table:

- One goes into the repository only with
  [the owner's OK](#waiting-on-the-owner): at 2 bits an entry one binade is
  about 2 MB, `sqrt` and `inversesqrt` need two, and `exp2` is not periodic in
  the mantissa, so its table may have another shape.
- A table read from the GPU at test time follows the GPU's error by
  construction, so it needs its own limit against the correctly rounded value,
  or a wrong built-in would pass.

For each built-in the owner gets three figures: its error, its share of the gap,
and what a precise version in the kernel costs.

**S2b.** The norms. The CPU's `Op::RmsNorm` arm sums the squares sequentially
and takes `1.0 / (ss + eps).sqrt()`; `rmsnorm.comp` sums strided per thread, by
`subgroupAdd`, then the subgroup partials in order, and takes
`inversesqrt(tot / float(pc.dim) + pc.eps)`; the `WIDE` decode build sums vec4
`dot`s over 1024 threads; the `ADD`, `NO_WEIGHT`, `GATE` and `F16IO` builds
change what is done with the scale (and `GATE` calls `exp` and `/`). Model each
build the inventory names, and `qk_norm_rope`'s norm and its RoPE (whose sine
and cosine are the `precise` polynomial `rope_sincos`, transcribable), file
these ops in the report (the new role), and give the emulating backend arms that
follow the descriptor. Per-kernel test: bit identity of the row sum through the
existing sum-writing copies, and of the whole output where S2a and D1 allow it;
the tap along the real runs.

**S2c.** Attention. `attn_emu` reproduces the declared roundings and the flash
kernels' online-softmax blocks, but not "the order of every sum (a dot, the row
sum, P·V)", the split-K boundaries or the combine (`attn_emu.rs`, "Not
reproduced"). Model the kernels the inventory names, from their `AttnOrder`
shapes (`QkOrder`, `RowSum`, `PvOrder`, `Combine`, `Norm`; today floor models,
not shown bit for bit), carry the split each dispatch used in its descriptor,
and have `attn_emu` evaluate them. Per-kernel test as above, and the tap; the
`exp` in the softmax is under D1.

**S2d.** The activations: whichever builds the inventory lists (`silu_mul`,
`silu_mul_fused`, `gelu_mul_fused`, `silu_mul`'s GELU arm). None has a
reduction: one thread per element, `g / (1.0 + exp(-g))` for SiLU and
`safe_tanh` for GELU, then the product with `up`. What is left to model is the
order of that arithmetic (contraction, the association of the GELU polynomial)
and the built-ins under D1. Filed in the report under S2b's role; per-kernel
test and tap as above.

**S3.** The LM head, in prefill and decode, on both devices: the kernels S0c
found, each modelled and tested as above. If it is the float GEMV family
(`native_gemv`: `native_q4k`, `native_q6k`, `native_q5_0`, `native_q8_0`,
declared `F32_LINEAR`), that row has no precision case and no order class
(`precision_table/table.rs`, a row whose `reason` says so;
`SumOrder::LaneTree64` is its shape as a floor variant only): model it (64
lanes, 32-element sub-blocks strided by 64, each summed in order before it is
added, then the fixed halving tree; only the inner loop's association and fma
contraction are the driver's) and give the row its precision case. If it is the
F16-operand coopmat GEMM, its RDNA3 accumulate is `Order::CoopmatRdna3`, fitted
bit for bit on the XTX, and the inventory says what the Raphael iGPU takes
instead. Every binding phase ends in the LM head, so S4 cannot pass without it.

The int8 GEMMs' forms are not known: `measure_reduction_orders`' int8 classes
use inputs on which a contraction cannot show, so S3 measures them, on inputs
that round, before it declares any.

**S4.** The binding condition, run on both devices under the three layouts (both
parameters pinned, as in the goal) with `INFR_TOL_REFCACHE=on` (say so in the
record), plus each device's full default-tuning sweep, under the rule in "What
governs S4". First the tap over every op the inventory lists, so that each phase
is shown fully modelled before it is judged; then the floor dropped on fully
modelled phases (D2). If the cells still fail with every op of the phase
modelled and tapped equal, what is left is the built-ins (D1) or a real defect,
and the slice stops and reports which.

**S5.** The float and K-quant decode GEMVs on the office devices: `native_gemv`
(gemma3-1b's float prefill runs it there: the Xe1 `ub32` evidence in
`docs/testing/gpu-tolerance/precision-and-op-tap.md`) and
`native_gemv_kq_warp_*`, whose `subgroupAdd` order follows the subgroup size,
which the Xe1 and MX550 tuning rows turn on. The inventory is re-taken on those
devices first.

The int8 builds `exp_native_gemv_kq_warp_i8_*` and
`exp_native_gemv_kq_warp_mrow_i8_*` (`gemv.kq_warp_act = exp_int8`) are not
modelled: the order emulation has no entry for them, and
[`per-kernel-int8-cases`](../backlog/per-kernel-int8-cases.md) lists them as
having no case. `gemv.kq_warp_act = exp_int8` is experimental and no row selects
it. If it ever stops being experimental and a row selects it, S5 on that device
targets kernels the emulation does not cover. Closing it takes an
`int8_order_of` entry read from `exp_native_gemv_kq_warp_i8.glsl` (the per-lane
dp4a dots, the fma chain over a lane's four blocks, then the `subgroupAdd`
across lanes) and a per-kernel case in `kernel_precision/int8/cases.rs`.

**S6.** Per device class: re-take the inventory, run `measure_reduction_orders`
(under `INFR_MEASURE=1`) and the per-kernel bit-identity tests, fill the
driver's part for that device, re-run the device's gate. The Numeric known
defects a modelled device no longer needs are reported `STALE` by that run and
deleted then. Order: RDNA4 under RADV (linux-9060xt) and the AMD Windows driver
(windows-9060xt-infr: the RX 9060 XT and the Ryzen 5 7600 iGPU), then whatever
S5 left on the Intel Xe1 under ANV and the NVIDIA MX550 (office-infr). Each
machine runs its own slice. Under the AMD Windows driver every int8 GEMV build
on the iGPU computes the source's expression, while on the RX 9060 XT the form
depends on the build and, in some builds, on the output column
([the measurement](../testing/gpu-tolerance/precision-and-op-tap.md#the-precision-report),
on driver 26.11.2). No order is declared there yet, so the emulated reference
computes an Int8 Linear as an f32 dot over the decoded activations and the Int8
shadow verdicts do not test the GPU's lane order. Left under that driver:

- Declare the Raphael's readings: every build matched one candidate.
  `measures_subgroup_tree` admits RADV alone and `int8_reading` picks a reading
  by architecture alone, so both need the driver beside the generation.
- Declare RDNA4's. `Int8Reading` holds one symmetric, one with-minimum and one
  halves form per device. Over Q2_0, PQ2_0, Q4_0, Q5_0 and Q8_0 the `_m16` and
  `_o4*` builds are fma-contracted while plain, `_m4` and `_m4_res` are split,
  and `q4k_m16` differs from the other Q4_K builds. So the reading has to be
  chosen per build, also for the 29 builds that match one candidate, and per
  output column for the 15 split ones, which `ReduceOrder::Int8Lanes` and
  `Int8Arm` cannot express.
- Find the forms still unknown on RDNA4: the even outputs of `q4k_m16` and of
  the Q6_K two-output builds, and every output of the Q6_K four-output builds.
  Untried: Q6_K forms that distribute `dA` over the two halves.
- Run `int8_mmv_reproduces_its_order_bit_for_bit` there with the subgroup width
  pinned. A pipeline without a width lets the driver compile two builds of one
  shader at different widths, as ANV did with `native_mmv_mrow.comp`, and a
  float `subgroupAdd` then rounds differently. Every such kernel is pinned now
  (`unpinned_fp_subgroup_add_kernels_are_explicitly_listed`), and the test
  passed with the pin on the RX 7900 XTX, the RX 9060 XT and a Raphael under
  RADV; no run on AMD's Windows driver is recorded.
- Find out whether the fp32 K-quant GEMM's emulation needs this driver's sum
  order or the kernel is less accurate there. Under driver 26.12.1 (`6301e30b5`)
  `kq_fma_gemm_matches_its_emulation` fails 76 cases on both cards with the same
  figures, their RMS error 2.18 to 5.39 times the floor where 2 is allowed and
  no output past 0.027 of its own bound, and
  `a_planted_dropped_kq_fma_k_slice_exceeds_the_bound` fails on its unplanted
  half, at 2.48. `gemm.kq_fma` is off by default on both.

## What it unblocks

- **The shadow-gate switch-over** ([computed-limits](computed-limits.md) Step
  3), on RDNA2 and RDNA3 RADV: its blocker there is this cell pair. S4 makes the
  four binding cells pass and lets no new `UNEXPECTED` cell in, but the
  baseline's other lines may stay:
  [two Int8 cells on the Raphael](../backlog/int8-shadow-cells-raphael.md) and
  the mixed phases. Those have to be settled, or entered as known defects,
  before the shadow verdicts bind there.
- **The advisory `UNEXPECTED` cells**: the ERNIE decode and gemma3 first cells
  above stop printing `UNEXPECTED`, under each layout.
- **`KNOWN_DEFECTS`**: only `DefectMatch::Numeric` entries on a device the plan
  models can go, and only when that device's gate reports them `STALE`; none is
  deleted on a prediction. `MixedPhase` entries (which kernels a phase mixed),
  `NotEmulated` entries (a graph the emulation cannot build) and the
  [`emulation-attention-gaps`](../backlog/emulation-attention-gaps.md) `ub32`
  tail-chunk entries are about other things and this plan does not touch them.

## Risks and open questions

- **Cache cost.** Today a run with a floor-taking phase computes six emulated
  references per prompt where it computed one, and a full gate's entries already
  do not fit the cache's size cap ("The reference cache" in
  `docs/testing/gpu-tolerance/reference-cache.md` and the floor section's "Cost"
  paragraph in `docs/testing/gpu-tolerance/precision-and-op-tap.md` have the
  figures: five of the six orders, `Forward` 22.5 s among them, summing to 123.8
  s on gemma3-1b prompt 2, `Pairwise` not timed). A fully modelled phase needs
  one run (its floor is dropped), so S4 lowers the cost where it applies; a
  phase short of that costs what it does today. Until S4 drops a phase's floor,
  a run that declares an order (int8 on RADV RDNA2, RDNA3 and RDNA4 today) costs
  one emulated run more: the six of the floor, and the one computing in the
  order that the GPU is scored against. Without a floor it costs two, that one
  and the f32 `Forward` the log's second offset is taken from. Against that:
  each lane layout is its own table and its own entries; the int8 arm's
  per-block evaluation is slower than `Dots::dot` on batched prefill (one
  2304x2304 Linear at 64 rows, release build, median of 15, on a shared machine
  at a 1-minute load of 27 to 47, `6250fd53` with the arm added, by a temporary
  test that is not in the tree: Q4_K 18.6 ms against 10.2 ms, Q8_0 17 to 18 ms
  against 9.0 ms; at one row Q4_K took 0.4 to 0.6 ms against 1.2 ms); and every
  slice that edits a crate in `REFERENCE_CRATES` misses every cached reference
  cold.
- **Combinatorial growth.** Models are per stem and per driver part; layouts add
  no models (each layout is other stems), only gate runs and cache entries.
  Driver parts are one per device class and driver we run. A driver update can
  change contraction or a subgroup tree with no code change, which only the
  per-kernel tests see (D3).
- **Out of scope.** Metal, which records no precision
  ([metal-parity-through-ci](metal-parity-through-ci.md) S8); devices nobody
  here has, which keep the `SumOrder` floor; FP8, refused by the emulation
  today; the quantized-KV classes, which take no floor for their own reason
  ([`kv8-order-floor`](../backlog/kv8-order-floor.md)); the MoE expert GEMMs,
  the router, MLA, DeltaNet and the indexer until an inventory names them;
  prefill on 12-row prompts mixing the F16-operand LM-head GEMM with the int8
  `_m16` builds since `8bef1c62` (`ernie-0.3b-q4`, `qwen3-0.6b`, `lfm3-q4`,
  `qwen35-0.8b` prompt 0 on the XTX, unconfirmed against the old tuning), a
  kernel choice that the mixed-phase rule of
  [tolerance-by-data-type](tolerance-by-data-type.md) S9 judges (S0c and S3
  model whatever runs, they do not change what runs); and pinning the GPU's
  order to the CPU's (declined by the owner, 2026-12-12).

**Decisions** (the owner took each recommendation, 2026-12-21):

- **D1, the GPU built-ins inside modelled ops** (`/`, `inversesqrt`, `exp`,
  which Vulkan allows 2.5, 2 and 3 + 2|x| ulp, and `tanh` through
  `safe_tanh.glsl`; RADV's `/` was measured off the correctly rounded quotient,
  `docs/internals/math.md`). An op that calls one is bit-identical only if the
  emulation computes the function as the driver does.
  - (a) Model each driver's function from S2a's exhaustive measurement, where
    the input space allows it. Exact, no speed cost; a table per driver. S2a
    measured a binary `/` as a multiply by the driver's reciprocal, so the
    reciprocal is what would be tabulated.
  - (b) Use a correctly rounded version in those shaders, as `exact_div` is in
    the quantizers and RoPE's divide. Exact on every driver, removes the
    per-driver table; costs speed in the norms, the activations and the softmax,
    unmeasured. The 2026-12-08 rule ("if we pass the tolerance gates with the
    native math version, then we keep it") makes a failing cell the trigger.
  - (c) Leave them unmodelled: per-op identity covers the reductions only, and
    no phase that calls one is ever fully modelled, so under D2 it keeps the
    floor.
  - **Decided:** S2a first, then (a) where it is exact, and (b) for an op only
    if S4's cells still fail on it.
  - **S2a's result** (RDNA4 and RDNA2 under RADV; RDNA3 owed): no built-in it
    measured is correctly rounded, so none is modelled that way; which are a
    formula of another built-in, and the next step, are in S2a above.
- **D2, the floor on a fully modelled phase.**
  - (a) A phase drops the six-order floor only when every kernel the inventory
    lists for it is modelled on the device, built-ins included under D1; every
    other phase keeps the floor exactly as today. Gain: the fully modelled phase
    is held to the bound alone, and costs one emulated run instead of six. Cost:
    it can surface `UNEXPECTED` cells the floor hid, which S4's rule then
    requires fixing; phases short of fully modelled gain nothing in detection or
    cost.
  - (b) Keep the floor on every phase. Modelling then only moves the `Forward`
    reference onto the GPU's order; the floor's six runs and its spread stay, so
    a defect smaller than the spread at a row stays hidden there, and the cache
    cost stays.
  - **Decided:** (a), applied in S4.
- **D3, lane layouts in the standing gate.**
  - (a) The three-layout runs (mixed, all four-output, all two-output, both
    `mmv_mrow` parameters pinned) are S4's one-off verification, and the
    per-kernel tests cover every layout's stems afterwards. This holds only if
    each machine runs those `#[ignore]`d per-kernel tests with every gate sweep:
    they are the only check on a non-default layout, and on a driver update that
    changes an order (a changed result is then a new driver row, not a wider
    bound).
  - (b) Add non-default layouts to the gate's configurations, so every sweep
    exercises them end to end. Costs gate time and cache space per layout.
  - **Decided:** (a).
