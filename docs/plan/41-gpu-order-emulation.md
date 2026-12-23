# 41 — GPU-order emulation: the emulated reference sums in the GPU's own orders

**Status:** in progress; D1 to D3 decided by the owner 2026-12-21 (the
recommendations). The plan itself is the owner's decision of 2026-12-20, option
(c) of `docs/backlog.md` `B-INT8-FLOOR-GPU-SPREAD`; it builds what
`B-EMU-GPU-REDUCTION-ORDERS` describes. S0a to S0c are done, and S1's kernel
side, the emulation's int8 arm and the op tap are in the tree.

## Why

The emulated reference (`infr_cpu::emulation`, `infr_cpu::attn_emu`) rounds what
each GPU kernel declares, but sums in the CPU's order. Since `8bef1c62`, two
Int8 shadow cells fail on the RX 7900 XTX and the Raphael iGPU under RADV, and
three lane layouts of `native_mmv_mrow` that the per-kernel harness proves
equivalent move the row alone. The diagnosis, the figures and the two declined
fixes (widening the floor with a GPU-side spread; keeping Int8 `kl_max` advisory
after S9) are in `docs/testing/gpu-tolerance.md`, "Where the floor falls short:
the int8 GEMV's own lane layouts", and in `B-INT8-FLOOR-GPU-SPREAD`'s diagnosis,
which also records that transcribing only the GPU's Linear arithmetic did not
close the gap, and concludes that the ops outside the int8 Linears flip int8
codes downstream. So the reference has to reproduce the GPU's orders for every
op of the phase, not for the Linears alone. That transcription's form of the
int8 block term is not recorded, and RDNA3's was not known then, so the
conclusion is owed a re-check.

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

Where a kernel computes an op by another formula than the CPU reference
(`B-GPU-CPU-FORMULA-SPLITS`), the plain CPU stays the reference for what is
right, and it is the emulation that follows the GPU's formula.

**"Fully modelled"** is defined by the kernel inventory (S0c), not by this
plan's prose: a phase of a cell is fully modelled on a device when every kernel
the inventory lists for it has a measured descriptor on that device and its
built-ins are settled under D1.

## Architecture

### Where the order models live

After S0a the order models live in `infr-core`; before it they were private and
test-only in `infr-vulkan`: `kernel_precision` is `#[cfg(test)]` in `lib.rs`,
and the models were its `Order` and `order_of`, `int8::Int8Order`, `Lanes`,
`Term`, `Form` and `int8_order_of`, `attention::AttnOrder` and `attn_order_of`,
and the shared trees `halving_tree`, `adjacent_tree` and `DOT8_CHUNK_ORDER`. S0a
moved all of these but the `*_order_of` lookups into
`infr_core::emulate::order`. The CPU emulation could not call them from where
they were: `infr-cpu` depends on `infr-core`, `infr-gguf` and `infr-plat`, and
`infr-vulkan` on `infr-core`, `infr-gguf` and `heapr`; neither depends on the
other, and only `infr-llama` depends on both.

**The seam: `infr_core::emulate::order`.** `infr-core` is the crate both depend
on, and `infr_core::emulate` already holds the host roundings both sides share
(`emulate::quantize` is what the GPU harness and `infr_cpu::emulation` both
call). The new module holds:

- **descriptors** as plain data: `ReduceOrder`, with one variant per reduction
  shape (the lane tree, `Dot8`, the sequential and split-K fma, the coopmat
  units, the int8 lanes with their block term, the attention shape, the norm's
  row sum, the quantizer's block sum), added by the slice that first declares
  each; today only `Int8Lanes`;
- **evaluators**: the host f32 arithmetic of each descriptor, the code that is
  in the harness today, moved, not rewritten.

`kernel_precision` then calls the moved code, so the harness's floors and the
emulation share one implementation. A new crate was considered and is not
proposed: it would sit exactly where `infr-core` already sits in the graph.
`infr-core` is in the reference cache's code fingerprint
(`crates/infr-llama/build.rs`, `REFERENCE_CRATES`), so an edit to an evaluator
misses every cached reference.

The int8 weight-block decode the int8 evaluator needs
(`infr_core::emulate::order::decode`, `WBlock`) reads raw block bytes and moves
with it.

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
builds per op (the recorder's `mmv_o4`, `mmv_mrow_variant`), and the dispatch
tag carries the build's stem. Each stem has one order, so each layout is a
different set of per-op descriptors in the report, a different emulation table,
and its own cache entries. The `_m16` builds share the two-output build's
per-row order by construction (`native_mmv_mrow.comp`'s header: a row's
contribution does not depend on `rows`); S1's test confirms it rather than
assuming it.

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
its docs (`docs/testing/gpu-tolerance.md`, "The emulated reference" and the
floor section; `docs/internals/math.md` for S2a's measurements).

| Slice | What                                                                                                                                                                                                                                     | Hardware for the evidence                                                    |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| S0a   | Move the order models and evaluators into `infr_core::emulate::order`; the harness calls them. Move only, no behaviour change                                                                                                            | none (CPU tests); harness re-run on the XTX to show it unchanged             |
| S0b   | The descriptor in the report: the recorder declares it, `precision_table::Row` states it, the agreement test, `Emulation::fingerprint`. Filled for the int8 GEMV builds only; every other kernel files `None`                            | Raphael: a recorded report shows descriptors on the GEMVs; XTX owed          |
| S0c   | The kernel inventory of the four binding cells, both devices, three layouts, from the precision log's dispatch stream extended to unclassified ops, each kernel assigned a slice: the definition of "fully modelled"; the baseline sweep | XTX and Raphael, here                                                        |
| S1    | The int8 `native_mmv_mrow` builds the inventory names, the quantizer's block sums, the emulation's int8 arm, and the op tap seam                                                                                                         | XTX and Raphael, here                                                        |
| S2a   | Measure the built-ins the inventory's kernels call against correctly rounded host results (input to D1)                                                                                                                                  | XTX and Raphael, here                                                        |
| S2b   | Norms: every `rmsnorm` build the inventory names, and `qk_norm_rope`'s norm and RoPE                                                                                                                                                     | XTX and Raphael, here                                                        |
| S2c   | Attention: the kernels the inventory names, with their split-K and combine                                                                                                                                                               | XTX and Raphael, here                                                        |
| S2d   | Activations: the `silu_mul`, `silu_mul_fused` and `gelu_mul_fused` builds the inventory lists                                                                                                                                            | XTX and Raphael, here                                                        |
| S3    | The LM head, prefill and decode: whichever kernels the inventory names                                                                                                                                                                   | XTX and Raphael, here                                                        |
| S4    | The binding check, and the floor dropped on fully modelled phases (D2)                                                                                                                                                                   | XTX and Raphael, here                                                        |
| S5    | The float GEMV family `native_gemv` and the decode K-quant GEMV `native_gemv_kq_warp_*` on the devices whose rows take them                                                                                                              | Xe1 and MX550 on office-infr                                                 |
| S6    | Other device classes: the driver's part measured and filed per device, the per-kernel tests run there, the device's gate re-run                                                                                                          | RDNA4 on the 9060 XT machines (RADV and the AMD Windows driver); office-infr |

**S0a.** Move `Order`, `Int8Order`, `Lanes`, `Term`, `Form`, `AttnOrder` and
their evaluators, the trees, `DOT8_CHUNK_ORDER` and the int8 block decode out of
`kernel_precision` into `infr_core::emulate::order`, public to the workspace.
The `*_order_of(stem)` lookups stay in `infr-vulkan` (they name stems). The
verification is that nothing moved: the harness's printed floors are identical
before and after on one device, and the CPU unit tests of the trees move with
them. `infr-core` is in `REFERENCE_CRATES`, so every cached reference misses
after this slice: the first gate run on each machine pays a cold cache.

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

**S0b.** As "How a kernel declares its order" says, filled for the int8 GEMVs:
the rows-up-to-8 builds of Q4_0, Q8_0, Q4_K (packed header or not) and Q6_K,
their residual builds included. Done. It declared the source's form as the
driver's and declared it on RDNA3 too; S1's bit-identity test replaced the first
with a measured reading and dropped the second. The GPU report test,
`the_decode_report_of_a_gpu_run_files_the_int8_gemv_orders`
(`crates/infr-llama/tests/gpu_emulated_reference.rs`), checks a descriptor on
every `native_mmv_mrow` kernel of ERNIE's decode on RDNA2, RDNA3 and RDNA4. It
passes on Raphael and the XTX with their measured readings (RADV, Mesa 26.3.2,
2026-12-23); it passed on the RX 9060 XT, against RDNA4's, at `1013c600`. The
slice edits crates in `REFERENCE_CRATES` (`infr-core`, `infr-cpu`), so every
cached reference misses again.

**S0c, the kernel inventory.** Run the four binding cells on both devices under
the three layouts, each in its own mode, and list every kernel each phase
dispatches, by stem, with the slice that models it. The code is in the tree
(`docs/testing/gpu-tolerance.md`, "The kernel inventory") and so is the list,
from both devices. The source is the precision log's dispatch stream, not the
profiler:

- **Why not the profiler.** `INFR_PROF_OPS` reads nothing in decode by replay
  (`Recorder` sets `prof_ops = enabled && !persistent`, so a replay recorder
  stamps no timestamps); `INFR_SEAM_REPLAY=0` switches decode to the static
  `attn_decode` build where the binding cells decode by replay with
  `attn_decode_dynac`; `label_next` can replace a timestamp's label; and
  dispatches past the timestamp pool are dropped. So the binding cells are never
  run under `INFR_SEAM_REPLAY=0` for the inventory.
- **What the log sees.** Every dispatch of a forward, the replay recorder's
  included, goes through `Recorder::stamp`, which, with precision recording on,
  passes the kernel's own label (before any `label_next` override is applied) to
  `PrecisionLog::dispatched`. That files the precision of the dispatches of the
  ops `infr_core::precision::classify` names, and counts every dispatch: under
  its op, classified (`PhaseMath::dispatched`) or not (norms, activations, RoPE,
  the residual adds; `PhaseMath::unclassified`), and under no op of a phase
  (`PrecisionReport::unplaced`). The counts change no classified op's filing and
  no verdict.

The code edits `infr-core`, a crate in `REFERENCE_CRATES`, so every cached
reference misses once after it, as after S0a and S0b.

The baseline sweep of "What governs S4" is taken separately. The list is
recorded in `docs/testing/gpu-tolerance.md` beside the emulated reference and
linked from here; it is the definition of "fully modelled". It must place, at
least:

- the int8 GEMV builds and the quantizer (`quant_q8`): S1;
- every norm build: `rmsnorm`, `rmsnorm_wide`, `rmsnorm_add`, `rmsnorm_nw`,
  `rmsnorm_gate`, `rmsnorm_f16` (gemma3 runs sandwich norms), and
  `qk_norm_rope`: S2b;
- the attention kernels and their combines: S2c;
- the activations, whichever builds the inventory lists: `silu_mul` and
  `silu_mul_fused` (SiLU: native `exp` and `/`), `gelu_mul_fused` (`-DGELU` of
  `silu_mul_fused.comp`, gemma's GeGLU) and `silu_mul`'s `-DGELU` arm (both
  through `safe_tanh`), whose output feeds the down projection's int8 quantizer:
  S2d;
- the LM head in prefill and in decode: S3. `B-INT8-FLOOR-GPU-SPREAD` reports
  that a 12-row prefill on the XTX may mix in the F16-operand LM-head GEMM, so
  the inventory reads which kernel runs from the runs, per device and layout,
  and this plan does not assume it;
- the ops with no reduction (the residual adds, the KV stores, RoPE's angle):
  each marked order-free, with any built-in it calls placed under D1.

Every kernel the inventory found is on this list.

**S1.** The kernel side, the emulation's int8 arm and the op tap are in the tree
(`docs/testing/gpu-tolerance.md`, "The precision report" and "The op tap"); the
verification below is left.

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
(`docs/testing/gpu-tolerance.md`, "The precision report"). The Ternary-Bonsai-2
gates, whose Linears are now computed in that order where a device declares it,
are owed. The op tap's Ternary-Bonsai-2 cells (`gpu_op_tap.rs`, Q2_0 and PQ2_0
in `gpu`) ran on the RX 9060 XT with every int8 Linear bit-equal to the
emulation (`docs/testing/gpu-tolerance.md`, "The op tap").

The cells, re-measured at the default layout, are in
`docs/testing/gpu-tolerance.md`, "What computing the int8 Linears in the GPU's
order moved": ERNIE's decode is closer on the XTX; on Raphael it passes only
because the offset grew, so it is not fixed; gemma3's first row is farther on
all three cards and still fails, unexplained, though the op tap shows the
emulated int8 Linears equal the GPU's along its run on the XTX and the RX 9060
XT; and gemma3 prompt 1 decode kl_mean on the XTX is newly over its bound
(5.1350e-3 over 4.9787e-3).

Verification still owed: the tap shows the int8 Linears bit-equal along the four
cells' runs (shown for gemma3 and ERNIE prompt 0, `gpu` and `gpu-ub32`, on the
XTX and the RX 9060 XT, and for Ternary-Bonsai-2 prompt 0, `gpu`, on the RX 9060
XT; owed on the Raphael iGPU); a measurement of which of the other ops'
differences int8 quantization enlarges in the ops after them, and by how much;
the cells' figures under the other two layouts recorded (they are not expected
to pass yet: the diagnosis says the Linears alone do not close the gap, a
conclusion owed a re-check, "Why"); the CPU proving ground
(`tests/cpu_emulation.rs`) unchanged, since its tables carry no descriptor.

**S2a.** For each built-in the inventory's kernels call (`inversesqrt`, `exp`,
`tanh` through `safe_tanh`, and `/` at the divisors the norms and `silu_mul`
use), compare RADV's results with correctly rounded host results over the inputs
those ops reach, exhaustively where the input space is one f32 (a unary
function, or `/` by a fixed divisor), on both devices. The figures go to
`docs/internals/math.md`, "On the GPU". This settles whether D1's cheapest
option (model the function as correctly rounded) is exact on RADV.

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
`SumOrder::LaneTree64` is its shape as a floor variant only): model it per
`B-EMU-GPU-REDUCTION-ORDERS` (64 lanes, 32-element sub-blocks strided by 64,
each summed in order before it is added, then the fixed halving tree; only the
inner loop's association and fma contraction are the driver's) and give the row
its precision case. If it is the F16-operand coopmat GEMM, its RDNA3 accumulate
is `Order::CoopmatRdna3`, fitted bit for bit on the XTX, and the inventory says
what the Raphael iGPU takes instead. Every binding phase ends in the LM head, so
S4 cannot pass without it.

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
`docs/testing/gpu-tolerance.md`) and `native_gemv_kq_warp_*`, whose
`subgroupAdd` order follows the subgroup size (`B-EMU-GPU-REDUCTION-ORDERS`),
which the Xe1 and MX550 tuning rows turn on. The inventory is re-taken on those
devices first.

The int8 builds `exp_native_gemv_kq_warp_i8_*` and
`exp_native_gemv_kq_warp_mrow_i8_*` (`gemv.kq_warp_act = exp_int8`) are not
modelled: the order emulation has no entry for them, and `B-S5E-LEFT` lists them
as having no case. `gemv.kq_warp_act = exp_int8` is experimental and no row
selects it. If it ever stops being experimental and a row selects it, S5 on that
device targets kernels the emulation does not cover. Closing it takes an
`int8_order_of` entry read from `exp_native_gemv_kq_warp_i8.glsl` (the per-lane
dp4a dots, the fma chain over a lane's four blocks, then the `subgroupAdd`
across lanes) and a per-kernel case in `kernel_precision/int8/cases.rs`.

**S6.** Per device class: re-take the inventory, run `measure_reduction_orders`
and the per-kernel bit-identity tests, fill the driver's part for that device,
re-run the device's gate. The Numeric known defects a modelled device no longer
needs are reported `STALE` by that run and deleted then. Order: RDNA4 under RADV
(linux-9060xt) and the AMD Windows driver (windows-9060xt-infr: the RX 9060 XT
and the Ryzen 5 7600 iGPU), then whatever S5 left on the Intel Xe1 under ANV and
the NVIDIA MX550 (office-infr). Each machine runs its own slice. Under the AMD
Windows driver every int8 GEMV build on the iGPU computes the source's
expression, while on the RX 9060 XT the form depends on the build and, in some
builds, on the output column
([the measurement](../testing/gpu-tolerance.md#the-precision-report)).

## What it unblocks

- **`B-PLAN23-S9-SWITCH-OVER`**, on RDNA2 and RDNA3 RADV: its blocker there is
  this cell pair (`B-INT8-FLOOR-GPU-SPREAD` blocks it). Once S4 passes, those
  machines' default sweeps have no `UNEXPECTED` cell, and the switch-over can
  make the shadow verdicts binding there.
- **The advisory `UNEXPECTED` cells**: the ERNIE decode and gemma3 first cells
  above stop printing `UNEXPECTED`, under each layout.
- **`KNOWN_DEFECTS`**: only `DefectMatch::Numeric` entries on a device the plan
  models can go, and only when that device's gate reports them `STALE`; none is
  deleted on a prediction. `MixedPhase` entries (which kernels a phase mixed),
  `NotEmulated` entries (a graph the emulation cannot build) and the
  `B-EMULATION-S3B-GAPS` `ub32` tail-chunk entries are about other things and
  this plan does not touch them.

## Risks and open questions

- **Cache cost.** Today a run with a floor-taking phase computes six emulated
  references per prompt where it computed one, and a full gate's entries already
  do not fit the cache's size cap ("The reference cache" and the floor section's
  "Cost" paragraph in `docs/testing/gpu-tolerance.md` have the figures: five of
  the six orders, `Forward` 22.5 s among them, summing to 123.8 s on gemma3-1b
  prompt 2, `Pairwise` not timed). A fully modelled phase needs one run (its
  floor is dropped), so S4 lowers the cost where it applies; a phase short of
  that costs what it does today. Until S4 drops a phase's floor, a run that
  declares an order (int8 on RADV RDNA2, RDNA3 and RDNA4 today) costs one
  emulated run more: the six of the floor, and the one computing in the order
  that the GPU is scored against. Without a floor it costs two, that one and the
  f32 `Forward` the log's second offset is taken from. Against that: each lane
  layout is its own table and its own entries; the int8 arm's per-block
  evaluation is slower than `Dots::dot` on batched prefill (one 2304x2304 Linear
  at 64 rows, release build, median of 15, on a shared machine at a 1-minute
  load of 27 to 47, `6250fd53` with the arm added, by a temporary test that is
  not in the tree: Q4_K 18.6 ms against 10.2 ms, Q8_0 17 to 18 ms against 9.0
  ms; at one row Q4_K took 0.4 to 0.6 ms against 1.2 ms); and every slice that
  edits a crate in `REFERENCE_CRATES` misses every cached reference cold.
- **Combinatorial growth.** Models are per stem and per driver part; layouts add
  no models (each layout is other stems), only gate runs and cache entries.
  Driver parts are one per device class and driver we run. A driver update can
  change contraction or a subgroup tree with no code change, which only the
  per-kernel tests see (D3).
- **Out of scope.** Metal, which records no precision (`B-METAL-PRECISION`);
  devices nobody here has, which keep the `SumOrder` floor; FP8, refused by the
  emulation today; the quantized-KV classes, which take no floor for their own
  reason (`B-INT8-ORDER-FLOOR`); the MoE expert GEMMs, the router, MLA, DeltaNet
  and the indexer until an inventory names them; the 12-row prefill mixing
  finding in `B-INT8-FLOOR-GPU-SPREAD` as a kernel-choice question (S0c and S3
  model whatever runs, they do not change what runs); and pinning the GPU's
  order to the CPU's (declined by the owner, 2026-12-12).

**Decisions** (the owner took each recommendation, 2026-12-21):

- **D1, the GPU built-ins inside modelled ops** (`/`, `inversesqrt`, `exp`,
  which Vulkan allows 2.5, 2 and 3 + 2|x| ulp, and `tanh` through
  `safe_tanh.glsl`; RADV's `/` was measured off the correctly rounded quotient,
  `docs/internals/math.md`). An op that calls one is bit-identical only if the
  emulation computes the function as the driver does.
  - (a) Model each driver's function from S2a's exhaustive measurement, where
    the input space allows it. Exact, no speed cost; a table per driver, and a
    binary `/` with a varying divisor cannot be tabulated.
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
