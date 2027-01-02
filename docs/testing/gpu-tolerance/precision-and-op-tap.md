# GPU tolerance: precision report and op tap

Per-op data-type reporting, the emulated reference, the op tap, int8
amplification, the kernel inventory, and the data-type offset report. See
[`../gpu-tolerance.md`](../gpu-tolerance.md) for the gate overview, path
classes, table, and run commands.

## The precision report

For every Vulkan run the gate scores, which data type each phase actually
computed in: [tolerance-by-data-type](../../plan/tolerance-by-data-type.md)'s
first slice, the ground the data-type bounds stand on.
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S7's shadow
whole-model gate (`tolerance::shadow`, below) reads the report to classify each
phase and check `mixed()`, alongside today's `TABLE` rows (and gates opt-in YaRN
float runs directly).

**Where the tags come from.** The Vulkan backend tags a dispatch where it
chooses the kernel, never from a kernel name afterwards. The adapter opens each
graph op before lowering it, with the op's role (a projection: `Linear` and a
routed-expert FFN's expert GEMMs in `MoeFfn`; a router: `Part::Router` of
`MoeFfn`, or a router lowered on its own in `MoeRoute`; attention: `Attention`,
`Mla`; a KV store: `WriteKv`) and the KV cache formats it touches. Every
recorder dispatch is marked where its kernel is chosen: one of matrix or
attention arithmetic with its precision (`Recorder::math`), one that only rounds
what it writes with that rounding (`Recorder::rounds`, or
`Recorder::rounds_tail` where it writes several buffers: an activation quantize,
an f16 store, a KV store or dequantize), any other as neutral
(`Recorder::neutral`: a split-K reduce, a softmax combine, a router's top-k).
The recorder's dispatch chokepoint files each dispatch under the open op and the
phase the runner last marked (`Backend::op_phase`, which the dense runner calls
before the batched prefill, before the per-token forwards, and around a
DiffusionGemma canvas denoise step, `Phase::Denoise`; it is backend state, so a
forward recorded on another path, an MTP verify say, is filed under the phase
set last). A producer that writes the KV cache itself, absorbing the `WriteKv`
after it (`Rope`/`QkNormRope → WriteKv`, `QkNorm → WriteKv`, or the
`Rope → QkNorm → WriteKv` chain; `infr_core::fusion`'s `kv_write` peephole), is
filed as that `WriteKv`, under its index: the graph still holds the store, and
an emulated reference (below) has to find it. Every other op is not filed at
all: norms, RoPE, activations, residual adds, sampling; the recurrent ops
(DeltaNet, short convolutions); DeepSeek's lightning indexer and compressed
pooling, whose scores only select keys and pool rows; and the hyper-connection
mixes, small weighted sums of the residual streams. Their dispatches are only
counted ("The kernel inventory", below). A dispatch of a Linear or attention op
that carried neither mark is kept as **untagged** with its kernel, also beside
tagged dispatches of the same op, and so is such an op none of whose dispatches
carried a data type: a kernel added without its mark shows instead of reading as
one without arithmetic.

**The summing order.** A dispatch may also declare the order its kernel sums in
(`DispatchTag::order`, `infr_core::emulate::order::ReduceOrder`), filed beside
the precision per op, part and forward (`OpEntry::orders`). Kernels of one part
that sum in different orders are not a conflict. It has two parts:

- **The kernel's**, read from the shader: the lane count and the block term
  (`Int8Order`). `precision_table::Row::orders` states it per stem, the recorder
  states it again (`mmv_mrow_order`), and `check_tag` refuses a declared order
  whose kernel part its row does not state.
- **The driver's**, measured: the `Form` each block term is computed in, since
  no sum in these shaders is `precise` (`Int8Reading`, `precision.rs`). RADV on
  RDNA2, RDNA3 and RDNA4 fuses every multiply-add of the accumulate:
  `fma(s·dA, I, acc)` for a format with no minimum,
  `fma(−m, sA, fma(s·dA, I, acc))` for Q4_K, and
  `fma(dA, fma(s₁, I₁, s₀·I₀), acc)` for Q6_K's two scales.

Only the int8 `native_mmv_mrow` builds over Q2_0, PQ2_0, Q4_0, Q5_0, Q8_0, Q4_K
and Q6_K declare one, and only on a device with a measured reading
(`int8_reading`): RDNA2, RDNA3 and RDNA4 under RADV, at 32- or 64-wide
subgroups, not on the wave64 path. Every other dispatch and device files none.

**What the emulated reference computes in it**
([gpu-order-emulation](../../plan/gpu-order-emulation.md) S1,
`crates/infr-cpu/src/emulation/int8_arm.rs`). A dense Linear whose kernels all
declared one order is computed as they compute it, by the evaluators the
per-kernel tests hold the GPU to: the quantizer's codes, scales and block sums,
the weight's codes, the exact integer dot of each block, the block term in the
declared `Form` with a Q4_K minimum against the stored sum, over the declared
lanes and tree. A Linear with a kernel that declared no order, kernels that
declared two, a routed-expert FFN, its router and a lone router keep the f32 dot
over the decoded activations. So do all the floor's runs: the gate computes in
the declared orders in one run of its own, the one the GPU is scored against
("The per-row `kl_max` floor", below).

**The orders bit for bit**
([gpu-order-emulation](../../plan/gpu-order-emulation.md) S1,
`crates/infr-vulkan/src/kernel_precision/int8_order.rs`):

- `int8_mmv_reproduces_its_order_bit_for_bit` runs every `native_mmv_mrow` build
  whose row states an order, on what the real `quant_q8` makes of activations
  that are not its fixed points, and holds each output to the host evaluator in
  the lanes and form the dispatch filed, from the codes, scales and sums read
  back from that run. On each input set by itself, every other enumerated form,
  lane count and tree must differ from the GPU on some output, except, for Q2_0
  and PQ2_0, the form that is the filed computation written another way (below).
  A failure names the candidates that match every output. On a device whose
  subgroup tree is measured but whose form is not, it prints those candidates
  per build as `UNMEASURED` and counts no build as run, so its last line reads
  `RAN 0 of` the builds. The Q4_0 and Q5_0 inputs align some blocks' activations
  and weight codes: with random codes their integer dots are small enough that
  `s·(dA·I)` and `(s·dA)·I` are the same f32 on every output. For Q2_0 and PQ2_0
  the two are one computation on any input, so they are not held apart: `s` and
  `dA` are f16, so `s·dA` is exact (at most 22 significant bits), and a dot is
  under 2^13 in magnitude, so `dA·I` is exact too; each form rounds once, the
  same exact product. Every format also runs an input set with an outlier in
  each activation row (`INPUT_SETS`), and a weight code shifted by one in the
  weight's bytes, at the smallest nonzero product, must change some output.
- `quant_q8_block_sums_are_the_code_sums` and
  `quant_q8_lo_block_sums_equal_the_emulation` hold `sact` to the sum of the
  block's codes, and `slo` to the emulation. A quantizer stores a block's sum as
  that integer (int16), and a reader multiplies it by the block's f16 scale,
  exact in f32: no summation order shows, and a block whose sum of elements is
  far past f16's range stores it like any other. The inputs include such blocks.

The GEMV test needs a measured subgroup tree (`measures_subgroup_tree`). If it
checked or read nothing it skips or fails by what there was to measure
(`on_nothing_checked`). It prints `SKIPPED` with no device, where nothing
consumes the output (no accelerated packed int8 dot), on the wave64 path and
under any driver whose tree is not modelled. It fails under RADV on a generation
`measures_subgroup_tree` lists, and on an AMD generation it does not list that
has the dot. The GEMV builds pin no subgroup width, so a pass holds at the width
the driver picks, which each line prints from a probe of an unpinned pipeline of
the same workgroup size.

**The measured reading: RADV on RDNA2.** Raphael iGPU (Ryzen 9 9950X3D), RADV
Mesa 26.3.2, 2026-12-23, `a4b7e8cd` plus the change that added these tests:

```bash
INFR_DEV=Vulkan1 cargo nextest run -p infr-vulkan --lib --release --locked \
  --run-ignored only --test-threads 1 --no-capture --no-fail-fast \
  -E 'test(kernel_precision::int8_order)'
```

- GEMVs: `RAN 38 of 38 int8 GEMV builds`. Every build printed a 64-wide subgroup
  and no output differing from the filed order; over every build, the other
  candidate closest to the GPU differed on 26 outputs at the fewest.

**The measured reading: RADV on RDNA3.** RX 7900 XTX, RADV Mesa 26.3.2,
2026-12-23, the tree of `422446bf`, whose code is that of `6250fd53`, by the
command above with `INFR_DEV=Vulkan0`:

- GEMVs: every output of all 38 builds matched exactly one candidate, at a
  64-wide subgroup, and the forms are RDNA2's: `fma(s·dA, I, acc)` for Q4_0,
  Q5_0 and Q8_0, the minimum taken after with both multiply-adds fused for Q4_K,
  and the outer and second-half multiply-adds fused for Q6_K.

As for RDNA2, that other RDNA3 parts, other Mesa versions and the other subgroup
width compute the same is assumed, not measured.

**The measured reading: RADV on RDNA4.** RX 9060 XT, RADV Mesa 26.3.1,
2026-12-23, main at `59082488` with `AmdRdna4` added to `measures_subgroup_tree`
alone, at a 64-wide subgroup:

- GEMVs: every output of all 38 builds matched exactly one candidate, and the
  forms are RDNA2's.

That run was made before the reading was filed. With it filed (`1013c600`, the
same card and day), the GEMV test checked all 38 builds, none differing, and
`gpu_emulated_reference` passed. As for RDNA2, that other RDNA4 parts, other
Mesa versions and the other subgroup width compute the same is assumed, not
measured.

**With the 2-bit formats: RADV on RDNA2, RDNA3 and RDNA4.**
`kernel_precision::int8_order` at `45e1b02c`, 2026-12-23, at a 64-wide subgroup,
3 tests passed on every card: the RX 7900 XTX (Mesa 26.3.2), the Raphael iGPU on
two machines (26.3.2 and 26.3.1) and the RX 9060 XT (26.3.1).

- GEMVs: `RAN 52 of 52 int8 GEMV builds` on each.
- Every `native_mmv_mrow_{q2_0,pq2_0}` build (plain, `_m4`, `_m16`, `_m4_res`,
  `_o4`, `_o4_m4`, `_o4_m4_res`): no output differs from the filed order, on the
  `rounding` input set or on the `outlier` one, on any card. For example,
  `native_mmv_mrow_pq2_0_m16` on `rounding`, identical on the RX 7900 XTX, the
  RX 9060 XT and the Mesa 26.3.1 Raphael: 0 of 6450 outputs differ, 6450 sums
  round, and every other candidate differs on at least 1253.
- The thinnest margin, `native_mmv_mrow_q8_0_m4_res` on `outlier`: 0 of 258
  outputs differ, and every other candidate differs on at least 3 (RX 7900 XTX,
  RX 9060 XT and the Mesa 26.3.1 Raphael; not reported for the other).
- `int8_min_sum_parity`, with its pin, passes on all of them. On the RX 9060 XT
  each format is compared at m=1, on `native_mmv_mrow_*_m4`; m=64 takes a float
  GEMM there and is not compared.

A test-only probe, since removed, run on main at `59082488` on the RX 9060 XT
and a Raphael iGPU (Mesa 26.3.1), also put the worst 2-bit output 0.046 of the
per-op bound from the exact value, which the test does not measure.

**Measured, not declared: AMD's Windows driver on RDNA2 and RDNA4.** Driver
26.11.2 (`AMD_PROPRIETARY`), 2026-12-23: the RX 9060 XT (`Vulkan0`, `AmdRdna4`;
`vulkaninfo` gives its `driverInfo` as "26.11.2 (LLPC)") and the Ryzen 5 7600's
Raphael iGPU (`Vulkan1`, `AmdRdna2`; "26.11.2 (AMD proprietary shader
compiler)"). `vulkaninfo` gives `driverVersion` 2.0.416 on the RX 9060 XT and
2.0.353 on the iGPU. One card per generation, one driver version each, a 64-wide
subgroup: that other parts, driver versions and the other width compute the same
is assumed, not measured.

The tree was main at `a9c56510` with that driver added to
`measures_subgroup_tree` alone, so the test ran instead of skipping, and
`int8_reading` still `None` for it: no order was declared, the GEMV test scored
its default form, printed the candidates that match and counted no build as run
(`RAN 0 of 52`).
`cargo test -p infr-vulkan --lib -- --ignored --nocapture --test-threads 1 kernel_precision::int8_order`
passed 3 tests on each GPU, with 94 `UNMEASURED` lines over the 52 builds on
each.

The forms, by the test's names:

- "as written" is the shader's own expression: `acc + s·dA·I` for Q2_0, PQ2_0,
  Q4_0, Q5_0 and Q8_0, `acc + (s·dA·I − m·sA)` for Q4_K and
  `acc + dA·(s₀·I₀ + s₁·I₁)` for Q6_K. The test's default is that, except for
  Q4_K, where it takes the minimum term off after the add,
  `(acc + s·dA·I) − m·sA`.
- "fma-contracted" is `fma(s·dA, I, acc)`, and "outer and second half fused" is
  `fma(dA, fma(s₁, I₁, s₀·I₀), acc)`: RADV's forms for their formats.
- "as written, dot fused" is `acc + fma(s·dA, I, −m·sA)`, which is not RADV's
  Q4_K form.

For Q2_0 and PQ2_0 the reassociated `s·(dA·I)` is the same computation as
`(s·dA)·I` (above), so the two are not told apart.

On the Raphael iGPU all 52 builds are "as written", each on every output and
input set, and match no other candidate. The first run prints its default form
as "the source's form", so that is what the 42 builds other than Q4_K's show
there.

On the RX 9060 XT, 29 builds match one candidate on every output and input set,
and 23 match none. `_o4*` builds write four outputs per workgroup, over 16
lanes; the rest write two, over 64.

| Formats                       | Builds                                     | Matches               |
| ----------------------------- | ------------------------------------------ | --------------------- |
| Q2_0, PQ2_0, Q4_0, Q5_0, Q8_0 | `_m16`, `_o4`, `_o4_m4`, `_o4_m4_res` (20) | fma-contracted        |
| Q2_0, PQ2_0, Q4_0, Q5_0, Q8_0 | plain, `_m4`, `_m4_res` (15)               | none                  |
| Q4_K                          | every build but `_m16` (9)                 | as written, dot fused |
| Q4_K                          | `_m16` (1)                                 | none                  |
| Q6_K                          | all (7)                                    | none                  |

The test's candidates are each enumerated form of the term (`int8::candidates`)
at the lanes the kernel files, in the adjacent tree; its default form alone at
16, 32 and 64 lanes, in the adjacent, halving and in-turn trees; and the default
form in one accumulator. A second run of the same tree, with a temporary
printing for the unmatched builds, crossed every enumerated form with those lane
counts, trees and the one accumulator. Its `UNMEASURED` lines were the first
run's. What it showed:

- **The 15 builds over Q2_0, PQ2_0, Q4_0, Q5_0 and Q8_0: a form per output.**
  Every even output column is "as written", every odd one "fma-contracted", both
  at 64 lanes in the adjacent tree, on every input set, with no output left
  over. The even column is the workgroup's first accumulator (`acc0` in
  `native_mmv_mrow.comp`), the odd one its second (`acc1`).
- **`q4k_m16`:** every odd column is "as written, dot fused". The even columns
  are nearest that form too, and miss it on 783 of 3250, by at most 64 ulps; 15
  outputs are matched by no crossed candidate.
- **Q6_K, two-output builds:** every odd column is "outer and second half
  fused". The even columns match no candidate, and which one is nearest changes
  with the build and input set.
- **Q6_K, four-output builds:** no output position of the four matches a
  candidate.

The Q6_K figures, `rounding` then `outlier` input set, over all of a build's
outputs. "Misses" counts the outputs the nearest single candidate does not give
and "ulps" is its largest distance. That candidate is "outer and second half
fused" on every two-output row, and differs between the `_o4*` rows and input
sets. "Matched by none" counts the outputs that none of the 60 crossed
candidates gives; it is a lower bound on the unexplained ones, since a candidate
may equal an output by chance.

| `native_mmv_mrow_q6k` | Outputs | Misses     | Ulps      | Matched by none |
| --------------------- | ------- | ---------- | --------- | --------------- |
| plain                 | 3354    | 1042, 509  | 5120, 256 | 96, 93          |
| `_m16`                | 6450    | 1922, 969  | 1024, 512 | 193, 144        |
| `_m4`                 | 1290    | 389, 183   | 512, 64   | 38, 30          |
| `_m4_res`             | 258     | 72, 42     | 224, 34   | 7, 7            |
| `_o4`                 | 3354    | 1963, 1030 | 2048, 512 | 157, 134        |
| `_o4_m4`              | 1290    | 713, 317   | 256, 96   | 72, 47          |
| `_o4_m4_res`          | 258     | 143, 66    | 96, 96    | 14, 11          |

The Q6_K candidates fuse within `dA·(s₀·I₀ + s₁·I₁)` only: forms that distribute
`dA` over the two halves were not tried.

**Why the int8 family's own cases do not see the contraction.**
`int8_mmv_matches_its_emulation` holds an output to an f64 reference within a
bound, and its RMS to a multiple of a floor's: it compares no bits, and a fused
and an unfused sum differ in the last ones. `measure_reduction_orders`' int8
classes compare bits, but on inputs where every leaf is exact, where a fused and
an unfused multiply-add give one sum. Those cases' floors are the source's form
(`Term::form`), which RADV on RDNA2, RDNA3 and RDNA4 does not compute for these
GEMVs; `every_enumerated_int8_form_stays_within_the_multiple_of_the_floor` holds
the fused forms to the same multiple, and no floor or bound was changed. The
other int8 kernel families' forms have not been measured on inputs that round.

**The data types** (`infr_core::precision::Math`), by the shaders that compute
in them:

| Tag                 | What computes in it                                                                                                                                                                                                                                                                                      |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `F32`               | f32 arithmetic, activations not rounded on the way in: the dequantizing GEMVs (`native_gemv*`), the fp32 GEMMs (`native_gemm_fma`, `native_gemm_kq_fma`), the scalar attention kernels (`attn_kv`, `attn_partial*`, `attn_decode`, `attn_nc_fa`), `mla`                                                  |
| `F16-operand`       | f16 operands, f32 accumulation: the cooperative-matrix GEMMs (`native_gemm_f16*`, `native_gemm`, `native_gemm_warp`, bf16 weights included, whose operands are f16) and attention tiles (`attn_qk*`, `attn_pv`, `attn_pv_warp`, `attn_flash`, `attn_flash_partial`, `attn_flash_warp`, `attn_flash_reg`) |
| `BF16-operand`      | bf16 operands, f32 accumulation: the opt-in bf16 cooperative-matrix GEMM (`gemm_bf16cm.enabled`) and native bf16 dot-product decode GEMV (`gemv.bf16_dot`)                                                                                                                                               |
| `Int8/b32`          | activations quantized in 32-element blocks: `native_mmv*`, `native_gemm_mmq_*`, `native_gemm_dp4a_kq`, `native_gemm_i8cm_*`                                                                                                                                                                              |
| `Int8/b32-outlier`  | the outlier quantizer's expert GEMMs (`quant_q8.experts_hi`)                                                                                                                                                                                                                                             |
| `Int8/b32-two-code` | the two-code tiles (`gemm.mmq_lo`)                                                                                                                                                                                                                                                                       |
| `Int8/row`          | the per-row-scale int8 cooperative-matrix GEMM (`kernels.vulkan.i8_row_scale`)                                                                                                                                                                                                                           |
| `FP8`               | the opt-in FP8 cooperative-matrix GEMMs (`native_gemm_f8cm_q8_0`, `gemm_f8cm.enabled`)                                                                                                                                                                                                                   |

A weight stored narrower than f32 and widened exactly (a dequantized block, an
f16 weight) is `F32`. Attention's operands are not all f32 even there: every
attention kernel but MLA's reads an f16 Q (the runner stores the RoPE output in
f16) and the KV cache in its storage format; the tag says what the kernel's own
arithmetic rounds, and each kernel's precision (below) declares those inputs.
Every Vulkan activation quantizer works on 32-element blocks or whole rows; the
CPU's 256-element blocks have no GPU kernel.

**The precision of each op**
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S2). Each kernel
of matrix or attention arithmetic declares its full precision where it is chosen
(`infr_core::precision::Precision`, passed to `Recorder::math`), and the data
type above is derived from it. A Linear declares what its activations were
rounded to (`Act`: f32, f16, bf16, FP8, or int8 with its quantizer: the block of
a scale, 32 elements or a whole row; the variant, plain, outlier or two-code;
the type the scale is stored in; the rounding rule, ties to even; and whether
the GEMV quantizes its own input), what its weights became (`Weight`: native f32
stored and read directly without widening (`Weight::F32`), decoded exactly to
f32 (`Weight::Widened`), staged as f16 or bf16 and whether that is exact, the
int8 codes, FP8; for int8 codes, where the kernel takes the activation sum the
weight's minimum multiplies, `MinSum`: a declaration of the kernel whatever
format it runs on, so that a routed-expert FFN's split gate and up GEMMs of two
formats declare alike. Every int8 kernel over a 32-block quantizer declares the
quantizer's stored block sum, the integer code sum on the block's scale, which
for the plain quantizer is the decoded activations' own sum, so `MinSum` moves
nothing there (beside an outlier's remainder or the second codes' sum the two
can differ by f32 rounding; [`min-sum-axis`](../../backlog/min-sum-axis.md));
Q4_K, Q5_K, Q4_1 and Q5_1, with a minimum per 32-element block, are the formats
whose kernels read it. Q2_K's minimum changes every 16 elements and its kernels
sum the codes, the activations' decoded sum, which the declaration leaves alone;
the row quantizer stores no sum, and its GEMM declares none) and what it
accumulates in (`Acc`). An attention kernel declares the type of its Q (f16, as
the RoPE that writes it stores it, except MLA's f32), how it reads K and V (as
stored, or decoded from a quantized cache and rounded to f16 in registers as the
dequantize prepass would), whether it rounds its scores and probabilities to
f16, whether it scales Q and rounds it to f16 again before the product
(`q_scaled`: `attn_qk`, `attn_qk_warp`, whose stored score is then already
scaled), and the keys per block of its online softmax (`kv_tile`:
`FLASH_KV_TILE`, the width every other flash kernel that includes
`attn_flash_softmax.glsl` has, held by a shader scan; 32 or 64 in
`attn_flash_cm8`, by head dim; `None` for a softmax over a whole row), and
whether those blocks lie on a fixed grid of key positions (`kv_tile_aligned`,
`attn_flash_cm8`). A dispatch that does no arithmetic but rounds what it writes
declares that rounding instead (`Rounds`, through `Recorder::rounds` or
`Recorder::rounds_tail`): an activation quantize with its quantizer, an FP8
activation or weight repack, an f32 value stored as f16 (a cast, RoPE, an f16
norm), a KV store with its source rounding and cache format, a quantized KV
cache expanded into an f16 scratch, and the f16 probabilities between the
softmax and P·V. `neutral` is left for dispatches that round nothing.

The rounding belongs to what is written. A dispatch that writes one buffer is
marked with `Recorder::rounds`; one that writes several names them with
`Recorder::rounds_tail`: how many of its outputs, in binding order, keep full
precision and how many after them it rounds (a fused producer's f32 result, then
its int8 codes, scales and sums). The log refuses a mark whose counts are not
the dispatch's outputs. An output kept in full precision puts no constraint on
what reads it, so a Linear reading a fused producer's f32 result is consistent,
except an int8 GEMM that needs a quantizer's codes and finds none, which is
reported; a GEMV that quantizes its own input reads that result rightly.

Each tag carries its graph (`precision::graph_id`: the graph's op kinds in order
and whether it is an MTP verify forward, so the chunks of one prefill share it
and a verify forward does not) and the op index in it, and for a routed-expert
FFN the part of the op it lowered (`Part`: the router, the experts' gate and up,
their down; `Recorder::op_part`), so a run reports the precision of every op
(`PhaseMath::ops`, by graph and index). Each tag is also filed with the forward
it ran in: the Vulkan backend numbers each execute of a graph in a phase,
recorded or replayed (`PrecisionLog::begin_forward`,
`PrecisionLog::forwards_ran`), and the report carries the numbered tags and, per
graph, how many forwards ran and which of them replayed a recording, filing
nothing (`PrecisionReport::from_forward_tags`, `PhaseMath::graph_forwards`). An
op whose forwards filed anything differently (a precision, a rounding such as a
dequantizing prepass, a KV format) is kept forward by forward
(`PhaseMath::forwards`, by graph, index and forward): the chunks of one prefill
share a graph id, and a short last chunk can take another kernel for the same
op. An op whose kernels declared more than one precision for one part in one
forward, or that violated the router precision contract (a router op declaring
non-f32 arithmetic, or a dispatch claiming a router-marked row with anything
other than f32 activations and f32 weights), is a **conflict**
(`PhaseMath::conflicts`), refused whole and not kept by forward:
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md)'s emulation
cannot reproduce it op by op and refuses it. The emulation reproduces an op kept
forward by forward with each forward's own entry: the emulating CPU backend
numbers the forwards of each graph and phase as the log did, and a forward the
report names as replayed takes the last forward before it that filed the op; any
other forward without an entry is refused. The two counts are held equal: a CPU
forward past the GPU run's count for its graph is an error as it runs, and an
emulated run that ends with another count than the GPU run's for any graph whose
ops the report filed is an error (`CpuBackend::emulated_forwards_check`, called
by `forced_run_cpu`). A report merged over runs keeps each run's conflicts and
adds none across runs, since a short and a long prompt legitimately take
different kernels; its forwards are merged by number, its counts summed, and
both describe no one run.

**Checked against the buffers.** The recorder's dispatch chokepoint passes the
buffers each dispatch binds (handle and offset) to the log, which keeps, per
buffer, the rounding its last writer declared, and forgets it when the buffer is
freed (a later buffer may reuse the handle), the host uploads or fills it, or a
buffer copy overwrites it. Each dispatch of arithmetic is held to what wrote its
inputs (`Precision::accepts`, `Precision::needs`): int8 codes must be read by an
int8 kernel declaring the quantizer that wrote them, a non-fused int8 or FP8
kernel must read some quantizer's output, f16-cast activations must be read by a
kernel declaring f16 activations, f16 probabilities by attention declaring them,
and a dequantized KV scratch by attention that reads it as stored. A Linear
dispatch declaring its weight read as stored in F32 (`Weight::F32`) is also held
to the weight the graph declares for the part of the op it runs in (the Linear's
weight, the router's, the experts' gate and up banks, or their down bank): over
a weight of another type it is inconsistent, naming that type
(`Inconsistent::weight`; "read an F32 weight stored Q4K" in the line). A
disagreement is kept as **inconsistent** (`PhaseMath::inconsistent`,
`; INCONSISTENT …` in the line): a mis-tag, or a kernel that does not read what
its declaration says. Matching by buffer rather than by the last quantizer that
ran keeps interleaved plain and outlier quantizers in one forward apart. An
attention kernel that rounds a quantized KV cache to f16 inside itself (the
`-DDEQUANT` flash builds, `attn_partial`'s mainline formats) reads no buffer
that says so, so a source test holds those instead: every shader that does it is
listed, and the recorder methods that build them must declare K and V
`F16Inline`.

**Metal** records no precision: a Metal run reports `precision: None`, and plan
23's emulated reference treats that as no emulation, keeping today's rows (plan
39, S8).

**The emulated reference**
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S3b and S3c; the
gate reports it, below). A Vulkan run's report becomes a table of roundings
(`infr_cpu::emulation::Emulation::from_report`), and the CPU reference applies
them op by op (`CpuBackend::reference_emulating`, through
`SeamModel::forced_logits_emulated`): each Linear's activations rounded to f16
or bf16 or through the GPU's int8 quantizer, its weights to the operand its
kernel staged, a min-carrying weight's term against the quantizer's stored block
sum where the kernel reads it (`MinSum::Stored`, on a format with a minimum per
32-element block: the dot over the decoded weight, plus each block's minimum
times the stored sum less the decoded activations' sum), a routed-expert FFN's
router, gate/up and down inputs each as declared, each KV store's source before
the cache's quantizer, and each attention op's Q, K, V, scores and probabilities
as its kernel declared them (below). A dense int8 Linear with a declared summing
order is computed in that order, in the kernel's integer arithmetic ("The
summing order", above). The f32 reference's distance to that run is what the
shadow bounds are a multiple of. The rule does not move with a declared order
(the multiple, the class floors, the floor from the six runs), but the offset is
the distance of the modelled arithmetic from the plain CPU, so its value follows
the reference: where a run declares an order (int8 on RADV RDNA2, RDNA3 and
RDNA4) those bounds can move either way, to no lower than the class floors. A
cell that passes only because its offset grew is reported to the owner, not
counted as fixed, and for that the log of a declared run sets both offsets side
by side: to the run computed in the order and to the f32 `Forward`. The run is
built to the GPU run's graph shape (`ForcedLogits::shape`: `combined_gu`,
whether the run fused qwen35's silu-gated RMSNorm into `Op::GatedRmsNorm`
(`gated_rmsnorm`), whether a DiffusionGemma canvas step held its norm and
self-conditioning in the graph (`canvas_in_graph`; the CPU otherwise computes
them on the host, and the step's graph would have other ops), and the prefill
chunk height), since the report's ops are indexed in the GPU's graphs, and a
graph, op or part of an op the report did not file is refused when it executes.
A run whose ops declared two precisions in one forward, a dispatch that is
inconsistent or untagged, and FP8 are refused whole.

**Forced routing: refused, and the refusal stands (2026-12-07).** The CPU
computes a routed-expert FFN's router logits even when the selection is supplied
(`Op::MoeFfn::expert_ids`), since the routing weights come from them, and the
emulated run refuses a part the report did not file. By reading
`infr-vulkan/src/adapter.rs` on 2026-12-07: the resident `MoeFfn` arms dispatch
the router under a forced selection too (`moe_topk` only copies the ids) and
file `Part::Router`, and the paged arm refuses `expert_ids` outright, so no
Vulkan run files a forced `MoeFfn` without its router. A fallback that emulated
an unfiled router as f32 was written and dropped: no backend produces the case,
it would also fire for DeepSeek V4's hash-routed layers, and it would turn a
report gap into a number.

**The CPU proving ground**
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S4). The same
machinery runs on the CPU's own int8 path, in CI with no GPU:
`Emulation::cpu_production_int8()` declares production's activation quantizers,
and `crates/infr-llama/tests/cpu_emulation.rs` holds production to the reference
emulating them on a synthetic quantized llama. Production is the same bits at
every thread count and SIMD tier. Its distance from the emulated reference is
1.2e-3 or less in logits of 2e3 to 3e3 (Q4_K, Q6_K), against 3 to 2e3 from the
f32 reference: 2.5e3 times closer or more, and within a bound of a measured
per-op figure (3.3e-7) times the 15 Linears of a pass times the largest logit.
Four different quantizers, run in the reference mode as proxies for a production
bug, are 265 to 630 times over the emulated bound; the gate's own logit
deviation scores each inside a stand-in for a table row built by the rule above
(worst clean value times 1.5). The figures, and what the emulation does not
reproduce (the order of each dot's sum; a flipped quantizer code, which the
other formats' whole-model distances show), are in
`docs/internals/cpu-activations.md`, "The emulated reference of production".

**In the gate** ([tolerance-by-data-type](../../plan/tolerance-by-data-type.md)
S3d and S7). `gate::check_cached` (so the `gpu_seam_tolerance_*` tests and
`infr tune check`) sets `Comparison::emulated`, and for each GPU run it makes
the emulated reference of that run's own report (`Reference::emulated_outcome`),
forced along the same tokens, routing and KV format pair as the f32 reference
and built to the run's graph shape. It scores two pairs: the GPU against the
emulated reference (`EmulatedOutcome::Scored::scored`) and the emulated
reference against the f32 reference (`EmulatedOutcome::Scored::offset`, the
emulated noise floor on that prompt), plus MoE routing
(`EmulatedOutcome::Scored::routing`) when the model is routed, using per-phase
fixed near-tie margins derived from the run's `PrecisionReport`. The log gets,
per configuration, prompt and phase, one block headed
`distance from the GPU, f32 reference against emulated reference:` with the KL
divergence and the logit deviation, worst and mean, of each side by side,
followed by the S7 shadow verdict block (`shadow: PASS`, `shadow: FAIL`, or
`shadow: NOT_EMULATED`), or by `shadow: LEFT_OUT` for a prompt its case does not
emulate.

`python3 scripts/score-gate-log.py <log>` scores a saved log again by the rule
for phases that mix data types (each metric held to the strictest bound among
the phase's types), which the harness does not yet apply. It applies no
known-defect entry and not the run-level vacuity checks. It reads the log of one
uninterrupted run of the short-prompt gate: an interrupted run stays in the file
and keeps it at 2 whatever is rerun after it, and a deep or `INFR_TOL_HEAD=last`
log has no `first` line, so it exits 2. It exits:

- **0** when every shadow verdict in the log passes and nothing shows that
  evidence is missing.
- **1** when a phase or a routing check fails, or a prompt was not emulated.
- **2** when no verdict can be given, which wins over 1: nothing to score, a
  line it cannot parse, a block that is not whole, a run with a precision block
  and no verdict, a test aborted, not run or left without its `test result:`
  line, a nextest run without its `Summary` line, a failed test in which nothing
  fails by this rule (a lost device or another harness fault, but also a failure
  of a table row or a stale known-defect entry alone: read its panic), or a
  phase or routing that is `undecided`. A mixed phase is undecided when its
  worst row is over the strict bound but under its order floor (the log holds no
  other row's floor), and its routing when a flip is over the strict near tie
  (the log does not say in which phase).

A model the harness skipped is listed in the summary and is outside the verdict.
So is a run without a verdict whose test then passed, which was scored against
its table only. The script's test is
`python3 -B -m unittest scripts/score_gate_log_test.py`, which CI does not run.

**The shadow whole-model gate**
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S7,
`crates/infr-llama/src/tolerance/shadow.rs`). On every emulated GPU run,
`tolerance::shadow::evaluate_prompt` judges the GPU's distance from its emulated
reference strictly by the data type the run actually computed in — derived from
its `PrecisionReport` (`ShadowClass::for_phase`), never from its configuration
name or model name:

- `first` and `prefill` take `report.prefill`'s coarsest `MathClass` and whether
  `report.prefill.kv` touched a quantized KV cache.
- `decode` takes the coarsest `MathClass` across `report.prefill` and
  `report.decode` (and whether either touched a quantized KV cache), because
  decode reads the KV cache written during prefill.
- `PhaseMath::mixed()` is checked strictly per phase (honoring S5i's declared
  f32-router exemption and the F32-stored-weight exemption): mixing Linear data
  types inside one phase is a shadow failure (`mixed=true`).

For each phase (`first`, `prefill`, `decode`), the KL bounds are the emulated
noise floor times a single fixed multiple (`SHADOW_KL_MULTIPLE = 2.5`), clamped
below by a device- and model-independent per-class floor (`SHADOW_FLOORS`):

- `kl_max_bound = (offset_kl_max * 2.5).max(floor.kl_max)`
- `kl_mean_bound = (offset_kl_mean * 2.5).max(floor.kl_mean)`

| Class          | Phase   | `kl_max` floor | `kl_mean` floor | Top-1 near tie (nats) | MoE route margin (`× 1/n_experts`) |
| -------------- | ------- | -------------- | --------------- | --------------------- | ---------------------------------- |
| `F32`          | all     | `5.0e-5`       | `1.0e-5`        | `0.25`                | `0.10`                             |
| `F16-operand`  | all     | `1.0e-4`       | `2.0e-5`        | `0.25`                | `0.25`                             |
| `BF16-operand` | all     | `1.0e-3`       | `2.0e-4`        | `1.00`                | `0.50`                             |
| `KV8`          | `first` | `1.0e-3`       | `5.0e-4`        | `1.00`                | `0.50`                             |
| `KV8`          | steady  | `5.0e-3`       | `1.0e-3`        | `1.00`                | `0.50`                             |
| `Int8`         | `first` | `1.0e-2`       | `5.0e-3`        | `1.50`                | `0.50`                             |
| `Int8`         | steady  | `1.0e-2`       | `2.0e-3`        | `1.50`                | `0.50`                             |
| `FP8` (resv.)  | `first` | `1.0e-2`       | `5.0e-3`        | `1.50`                | `0.50`                             |
| `FP8` (resv.)  | steady  | `1.0e-2`       | `2.0e-3`        | `1.50`                | `0.50`                             |

**The per-row `kl_max` floor**
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S9). A GPU
accumulates each Linear's dot over K in an order of its own, and its compiler
may or may not contract each multiply-add into an FMA (GLSL contracts
`a * b + c` unless the variable is `precise`). Both are freedoms a valid kernel
has, on the same rounded operands. At an ill-conditioned row the last f32 bits
of a Linear output decide an f16 rounding downstream, so two valid choices land
a row that far apart, and one emulated order cannot predict where the GPU's
will. So the emulated reference is run once in each order of
`infr_cpu::emulation::SumOrder::ALL`, each cached under its own key and none
computing in a declared order (`Emulation::without_declared_orders`):

- `Forward`, the CPU's default, which the GPU run is scored against unless the
  run declared a summing order: for a quantized dtype or a table that rounds
  anything, the reference arm's `Dots::dot` (eight accumulators over K, each
  product fused into its add); for F32, F16 and BF16 weights under an identity
  table, the production float arm;
- `Reversed`, the same `Dots::dot` over operands reversed along K;
- four unfused orders that round each product to f32 before adding it:
  `Pairwise` (aligned balanced trees, smallest block added first), `LaneTree64`
  (the `native_gemv` shape), `Blocked32` and `Strided8`.

The set therefore spans accumulation orders and product contraction, not
summation order alone. Compensated (Kahan) summation is not in it: no GPU kernel
here uses it. The floor at row `r` is the largest KL between any two of the runs
at `r`, by the gate's own KL metric, phase by phase (each pair scored in one
direction, the earlier order as the reference). A row passes the `kl_max` check
when

- `kl_r <= max(kl_max_bound, floor_r)`.

A GPU row may sit as far from the emulation as the farthest pair of valid
emulated choices at that row, and no further. There is no multiple and no fitted
constant: `SHADOW_KL_MULTIPLE` stays on the bound only. The orders apply to the
emulated Linear dots the emulating CPU backend computes through its reference
arm; attention, the norms, the MoE router Linear (`moe_router_emu`), the
routed-expert Linears and the MLA, DeltaNet and indexer dots keep their own
sums. That is enough to move f16 roundings downstream.

Where the GPU run declared a summing order, the GPU is scored against a seventh
run that computes in it, and the offsets, bounds, top-1 and routing are taken
from that run. The floor is still the spread of the six, so it is what it is
with no order declared and never spans the distance from the kernel's arithmetic
to the f32 dot. A run with no floor-taking phase makes the seventh run and, for
the log's second offset, `Forward`.

On the RX 9060 XT under RADV the floor is a no-op for ERNIE-Q4's Int8 decode:
`kl_max` `8.3e-4` to `1.5e-3`, floor `9e-4` to `1.1e-3`, bound `1.0e-2` to
`2.6e-2`, `lifted=0` (2026-12-13). The RX 7900 XTX is where it lifts a row.

**Where the floor falls short: the int8 GEMV's own lane layouts.** On RADV the
Int8 decode and first-token rows of `ernie-0.3b-q4` and `gemma3-1b` land outside
both the bound and the floor, and three lane layouts the per-kernel harness
proves equivalent move the row alone (the diagnosis and its figures are in
[gpu-order-emulation](../../plan/gpu-order-emulation.md#why)). Two fixes were
declined on 2026-12-20: widening the floor with a GPU-side spread (rerunning the
Int8 cell in each valid layout), and keeping these Int8 checks advisory after
S9. The fix taken is full GPU-order emulation
([`gpu-order-emulation`](../../plan/gpu-order-emulation.md)).

**What computing the int8 Linears in the GPU's order moved**
([gpu-order-emulation](../../plan/gpu-order-emulation.md) S1, RDNA2 and RDNA3
under RADV Mesa 26.3.2, 2026-12-23; after is the change that computes them;
`gpu` and `gpu-ub32` are equal on the XTX and Raphael; the XTX is the RX 7900
XTX). Before is main at `60907984`: every XTX cell from the full gate there, the
Raphael cells from its kernel inventory run in the all four-output layout, its
default. The RX 9060 XT (RDNA4, RADV Mesa 26.3.1, 2026-12-23) cells are its
gates at `1013c600`. Its before trees differ from that by more than this change,
so its moves are not attributed to it alone: for gemma3 the float tile before it
landed as `60b4e837a` (with `gemm.kq_fma` on) and `d60f5658` for ERNIE.

| Cell                                | Device     | Before                  | After                   | Bound, before to after                        |
| ----------------------------------- | ---------- | ----------------------- | ----------------------- | --------------------------------------------- |
| ERNIE prompt 0 decode, kl_max       | XTX        | 1.8416e-2               | 1.2587e-2               | 1.7472e-2 to 3.0332e-2                        |
| ERNIE prompt 0 decode, kl_max       | Raphael    | 1.9320e-2               | 1.8597e-2               | 1.7472e-2 to 1.8631e-2                        |
| ERNIE prompt 0 decode, kl_max       | RX 9060 XT | 3.355e-3                | 2.741e-3                | 2.260e-2 to 2.827e-2                          |
| gemma3 prompt 0 first, kl_max, mean | XTX        | 1.3625e-2 and 7.0127e-3 | 2.2326e-2 and 1.1457e-2 | 1.1065e-2 and 6.3370e-3 to 1.0000e-2 and 5e-3 |
| gemma3 prompt 0 first, kl_max, mean | Raphael    | 1.4158e-2 and 7.3347e-3 | 2.1135e-2 and 1.0836e-2 | 1.2146e-2 and 7.2357e-3 to 1.0000e-2 and 5e-3 |
| gemma3 prompt 0 first, kl_max, mean | RX 9060 XT | 1.3626e-2 and 7.0127e-3 | 2.2326e-2 and 1.1457e-2 | 1.1065e-2 and 6.3370e-3 to 1.0000e-2 and 5e-3 |
| gemma3 prompt 1 decode, kl_mean     | XTX        | 5.6900e-3               | 5.1350e-3               | 7.1117e-3 to 4.9787e-3                        |
| gemma3 prompt 1 decode, kl_mean     | RX 9060 XT | 1.9680e-2               | 2.9046e-3               | 6.0982e-2 to 1.1956e-2                        |

- ERNIE on the XTX is closer: it is under the old bound too.
- ERNIE on the Raphael iGPU is closer, but it **passes only because the offset
  grew**: 1.8597e-2 is over the old bound. It is not fixed.
- gemma3's first row is farther from the GPU on all three cards and still fails,
  and its bounds shrank while the distance grew. The RX 9060 XT's figures after
  are the XTX's to every printed digit. On the XTX, by kl_mean, the computed run
  is barely closer to the GPU than the f32 reference is (1.1457e-2 against
  1.1656e-2); the rest is not an emulated int8 Linear disagreeing with its
  kernel ("The op tap").
- On the RX 9060 XT, ERNIE has no phase over its bound before or after (its
  prompt 0 decode is under the old bound too), and gemma3 prompt 1 decode is
  closer.
- gemma3 prompt 1 decode on the XTX is closer, and now over a bound that shrank.

This shows that computing the Linears this way did not close the gemma3 cell.
The emulated Linear does equal the GPU's along gemma3's run on the XTX ("The op
tap"). The int8 quantizer amplifies the other ops' small differences enough to
make a distance of this size ("Int8 amplification of small differences"); why
the first row moved away is not shown.

**The Raphael baseline**
([gpu-order-emulation](../../plan/gpu-order-emulation.md) S0c, all of
`gpu_seam_tolerance_*` at `60907984`, RADV Mesa 26.3.2, 2026-12-23, default
tuning): 26 of 26 pass. `bonsai2` passed in a rerun; its first run hit the
watchdog under other builds' load. The shadow gate, which only reports there,
has these cells over their limits, besides phases it marks as mixed data types
(ERNIE, LFM3 and Qwen3.5 prefills):

| Cell                                 | Config            | Measured  | Limit     |
| ------------------------------------ | ----------------- | --------- | --------- |
| ERNIE prompt 0 decode, kl_max        | `gpu`, `gpu-ub32` | 1.9320e-2 | 1.7472e-2 |
| gemma3 prompt 0 first, kl_max        | `gpu`, `gpu-ub32` | 1.4158e-2 | 1.2146e-2 |
| gemma3 prompt 0 first, kl_mean       | `gpu`, `gpu-ub32` | 7.3347e-3 | 7.2357e-3 |
| Qwen3-0.6B prompt 2 decode, kl_max   | `gpu-ub32`        | 1.4136e-2 | 1.3984e-2 |
| Qwen3.5-0.8B prompt 1 decode, kl_max | `gpu`             | 1.0597e-2 | 1.0000e-2 |

**The Xe1 float `ub32` miss, localised per op** (recorded 2026-12-12, as the
evidence for reproducing the GPU's reduction orders in the emulated reference;
the former Xe1 ub32 float-prefill miss, fixed by the S9 floor): gemma3-1b
`gpu-float-ub32` and `gpu-float-nocoopmat-ub32` prompt 2 prefill missed at
kl_max `7.7389e-5` at position 115 over the `6.3913e-5` bound (2.5 x the F32
offset `2.5565e-5`); it is not ANV-specific (the MX550 one-chunk run sat at
99.2% of the same bound at the same position). The emulation is chunking-blind,
and the one-chunk attention kernel computes what its inputs say (an f64
recompute from its own tapped f16 Q, K, V matches to `1.27e-6`). Drift builds
through layers 0 to 10 (row 115, GPU vs emulated relative distance `3.05e-6` at
layer 0 to about `1.07e-4` at layer 10), and layer 11's attention amplifies it
at some rows (5 to 6 times its input gap on the Xe1, about 9 times on the
MX550).

**Per-op localization, measured** (Xe1, gemma3-1b `gpu-float`, prompt 2;
relative gaps, GPU vs emulated, with the emulation's own order noise, `Forward`
vs `Reversed`, beside them):

- Layer 0, row 115: attention rmsnorm `7.95e-8` (its input is exact); the q/k/v
  projections about `1.7` to `2.0e-7` against order noise `2.0` to `2.3e-7`;
  `qk_norm_rope`'s Q after the f16 rounding `3.8e-6` against `9.3e-7` (about one
  flipped f16 element of 1024); the ffn steps carry their input gap at 2 to 5
  times the residual's order noise and add nothing of their own.
- Layer 0 attention output: `1.33e-5` against order noise `2.34e-6` (5.7 x). The
  GPU attention kernel is exact on its own inputs: `1.8e-7` against an f64
  recompute.
- Swap attribution (f64 attention on mixed inputs against all-emulated, row
  115): GPU V alone `1.34e-5` (the reversed-order emulation's V: `2.2e-6`), GPU
  K `1.0e-6` (`8.2e-7`), GPU Q `3.8e-7` (`1.7e-7`). V carries it. But V's f32
  values sit at order-noise level: GPU vs emulated `2.0e-7` (row 115) and
  `4.4e-7` (row 91), against forward vs reversed emulation `2.3e-7` and
  `2.7e-7`. The f16-rounded V over rows 0 to pos flips more (`2.08e-5` against
  `9.7e-6`).
- Layer 1: `qk_norm_rope`'s Q `6.2e-5` (order noise `1.09e-5`), attention output
  `5.5e-5` (order noise `2.67e-5`).
- RoPE's sin and cos are the precise Cephes polynomial (`rope_angle.glsl`,
  `rope_sincos`), not native built-ins.

Reading, a guess and not a proof: consistent with f32 accumulation-order noise
quantized by the f16 stores; the six-order floor spans it at row 115. No native
math function measurably adds error at layers 0 and 1. Two emulated orders
`1.375e-6` apart did not span the effect; six (accumulation order and product
contraction) do (`docs/plan/tolerance-by-data-type.md`, S9). The probe was never
on `main`; `infr_vulkan::op_tap` ("The op tap") does its job now.

The floor applies to the float classes and to `Int8` on a float KV cache: a
phase whose shadow class is `F32`, `F16-operand` or `BF16-operand`, or is `Int8`
with no quantized KV cache (`ShadowClass::takes_order_floor`, applied per phase
by `ShadowClass::phase_takes_order_floor`; the no-coopmat and other kernel
variants of them included). The quantized-KV and `FP8` classes are held to the
bound alone, and so is an `Int8` phase that touched a quantized (`q8_0`, q4 or
turbo) KV cache: its class stays `Int8`, with its own bounds, but a quantized KV
cache's codes flip on rounding boundaries, the reason the `KV8` class takes none
(owner decision, 2026-12-13). Their verdict line reads `floor=n/a`, and a run
none of whose phases takes the floor computes the `Forward` reference only, so
it costs nothing extra. Decode takes the coarser class of the prefill and decode
math and of a quantized KV cache in either (`ShadowClass::for_phase`), so a
float decode after a q8-KV prefill has the `KV8` class, gets no floor and prints
`floor=n/a`, while one after an Int8 prefill on a float KV cache is `Int8` and
takes it.

**`Int8` takes the floor (owner decision, 2026-12-13; this reverses the earlier
decision that `Int8` takes none).** The first version left `Int8` out because
its emulated reference moves under order flips: the dot is f32 over decoded
values, and a reorder moves quantized activations across code boundaries (on the
Xe1, with a seventh, compensated order in the set, gemma3-1b's Int8 decode floor
reached 8.61 times the bound, and without it prompt 1 position 53 still failed
at `3.6062e-2` against a row limit of `3.2494e-2`). The owner reversed that on
2026-12-13 on this evidence, from the RX 7900 XTX (`Vulkan0`, RADV),
ERNIE-4.5-0.3B Q4_K_M `gpu` decode, prompt 0, position 36: the GPU sits
`2.6301e-2` from the `Forward` emulation against a `1.6860e-2` limit, its
distance to the f32 reference is `1.0125e-2` (the emulated reference's,
`6.7440e-3`), and there is no kernel defect: the emulated reference's own choice
of order moves that row by up to `4.8e-2` (`Forward` against `Blocked32`;
against `Forward`: `Reversed` `5.39e-3`, `Pairwise` `1.13e-2`, `LaneTree64`
`1.29e-2`, `Strided8` `7.07e-3`), and reordering only the GPU's f32 work moves
the GPU by `1e-2`. On the Raphael iGPU the same row sits at `1.00e-2` against
`1.19e-2` under `Forward`, and moves to `5.19e-2` against the `Strided8`
emulation (its floor there is not measured); AMD Windows reads `3.15e-2`. The
Int8 `kl_max` limit therefore includes the emulated reference's own order
spread, as the float classes' does. The orders reorder the f32 dot over the
decoded Int8 activations (the emulated Linears' reference arm); the GPU's
integer dot is exact inside a block and is not reordered.

What the Int8 floor costs in detection is that a defect smaller than the spread
at a row is not seen at that row, and the spread there can be larger than the
bound (the XTX's `4.8e-2` against `1.69e-2`). Measured on the RX 9060 XT (RDNA4,
RADV, `Vulkan0`, 2026-12-13) with a fault planted in a weight the int8 mmq and
mmv kernels read (`planted::shadow`, `--features mutations`): one layer's
`ffn_down` scaled by a factor, the shadow verdict judged from the same scored
runs with the floor on and with it off (the floor is an argument of
`shadow::evaluate_prompt`, so the second needs no switch), and a fault counted
as caught when an `Int8` phase fails `kl_max`:

| Model         | `ffn_down` | Floor on | Floor off | Int8 rows over the bound | Int8 rows over their limit |
| ------------- | ---------- | -------- | --------- | ------------------------ | -------------------------- |
| llama32-1b    | x2.0       | caught   | caught    | 89 of 107                | 89 of 107                  |
| llama32-1b    | x1.5       | caught   | caught    | 78 of 107                | 78 of 107                  |
| llama32-1b    | x1.25      | caught   | caught    | 35 of 107                | 35 of 107                  |
| llama32-1b    | x1.10      | caught   | caught    | 1 of 107                 | 1 of 107                   |
| llama32-1b    | x1.05      | missed   | missed    | 0 of 107                 | 0 of 107                   |
| llama32-1b    | x1.01      | missed   | missed    | 0 of 107                 | 0 of 107                   |
| ernie-0.3b-q4 | x2.0       | caught   | caught    | 80 of 96                 | 80 of 96                   |
| ernie-0.3b-q4 | x1.5       | caught   | caught    | 58 of 96                 | 58 of 96                   |
| ernie-0.3b-q4 | x1.25      | caught   | caught    | 28 of 96                 | 28 of 96                   |
| ernie-0.3b-q4 | x1.10      | caught   | caught    | 2 of 96                  | 2 of 96                    |
| ernie-0.3b-q4 | x1.05      | missed   | missed    | 0 of 96                  | 0 of 96                    |
| ernie-0.3b-q4 | x1.01      | missed   | missed    | 0 of 96                  | 0 of 96                    |
| qwen3-0.6b    | x2.0       | caught   | caught    | 76 of 96                 | 76 of 96                   |
| qwen3-0.6b    | x1.5       | caught   | caught    | 61 of 96                 | 61 of 96                   |
| qwen3-0.6b    | x1.25      | caught   | caught    | 21 of 96                 | 21 of 96                   |
| qwen3-0.6b    | x1.10      | caught   | caught    | 1 of 96                  | 1 of 96                    |
| qwen3-0.6b    | x1.05      | caught   | caught    | 1 of 96                  | 1 of 96                    |
| qwen3-0.6b    | x1.01      | missed   | missed    | 0 of 96                  | 0 of 96                    |

Clean copies: 0 of 107, 0 of 96 and 0 of 96 rows over either, and in each Int8
phase the largest floor over bound is at most `0.15` (llama32-1b), `0.22`
(ernie-0.3b-q4) and `0.21` (qwen3-0.6b).

The smallest fault caught is `ffn_down` x1.10 on llama32-1b and ernie-0.3b-q4,
and x1.05 on qwen3-0.6b, with the floor on and with it off, and no fault was
lost to the floor. On the 9060 XT that agreement is a given, not a finding: the
floor lifted no row (`lifted=0` in every Int8 phase; its largest value over the
bound in any phase is `0.05` to `0.22`), so the verdict with the floor and
without it cannot differ there.

**The masking case, on the RX 7900 XTX and the Raphael iGPU
(`gpu_planted_shadow_int8_ernie_q4`, 2026-12-13, RADV 26.3.1, logs of the first
version of the test).** A fault counts as detected at a row only where that row
(prompt, phase, position) passes in the clean copy under the same setting, and
the test prints, per phase, how many failing rows were discounted as the clean
copy's own failures.

- The Raphael iGPU (`Vulkan1`) passes with the floor on and off agreeing: x2.0,
  x1.5, x1.25 and x1.10 caught, x1.05 and x1.01 missed by both.
- On the RX 7900 XTX (`Vulkan0`) the clean copy already fails the floor-off
  verdict at prompt 0 decode position 36 (`2.6301e-2` against a bound of
  `1.6860e-2`): the overrun the floor exists to absorb. The floor there is
  `4.8013e-2` (`Forward`/`Blocked32`, `max_floor/bound` `2.85`). Position 36 is
  the over-bound row in every arm (clean `2.6301e-2`, x1.10 `2.8090e-2`, x1.05
  `1.9956e-2`, x1.01 `2.6040e-2`), so the floor-off arm "caught" x1.05 and x1.01
  only through that row, which the clean copy fails too. Counting it as a
  detection made the first version of the loss assertion fail. Those are the
  logged figures (the first version of the test, on `6c09eae1`); that the floor
  hid no detection and that the smallest fault caught with the floor on is x1.10
  on the XTX too (as on the 9060 XT and the Raphael iGPU) is derived by applying
  the per-row rule to them. The corrected test was re-run:
  `gpu_planted_shadow_int8_ernie_q4` passed on the RX 7900 XTX (`Vulkan0`) and
  the Raphael iGPU (`Vulkan1`) on the branch tip `3939df77`, RADV 26.3.1,
  `INFR_TOL_REFCACHE=on`.
- A fault under the floor's KL at a row is hidden at that row only, and one is
  still caught at any other row it pushes past its limit. `rows_hidden_by_floor`
  counts the detections the floor removes: the rows that detect the fault with
  the floor off (failing there, passing in the clean copy) and not with it on. A
  fault that worsens a row the clean copy already overruns, but stays under the
  floor, is not seen at that row; that is the floor's documented cost, not
  something the clean-copy rule adds.

Both arms miss the sizes below the Int8 `kl_max` bound (`1.0e-2`;
`ernie-0.3b-q4` prompt 0: `2.56e-2`, from its offset): x1.05 and x1.01 on
llama32-1b and ernie-0.3b-q4, x1.01 on qwen3-0.6b, whose x1.05 fault crosses it
in one row (prompt 1 decode, position 39, `2.0963e-2` against `1.0e-2`, about
2.1 times). The run's F16-operand `first` and prefill phases (bound `1.0e-4`)
are tighter: from x1.05 up every one of them fails, on ernie-0.3b-q4 and
qwen3-0.6b for every prompt, on llama32-1b for prompts 1 and 2 (its prompt 0 is
Int8 in every phase). At x1.01 no `first` phase catches it; only prefills do:
prompt 2 on ernie-0.3b-q4 and qwen3-0.6b (3 rows each), and prompt 1 (1 row) and
prompt 2 (3 rows) on llama32-1b.

The floor depends on the emulated runs alone, never the GPU run, so a GPU defect
cannot raise its own limit; it only raises a row's limit, never lowers the
bound. `kl_mean`, top-1, mixed phases and routing are not changed. A known
defect's `max_measured` is held to the largest KL among the failing rows.

Recorded 2026-12-13, as each machine re-judged its Int8 `kl_max` known-defect
entries once the Int8 floor landed:

**The two pruned `-rdna3` `kl_max` entries:** the `gpu` entry
(`ernie-0.3b-q4-gpu-decode-kl-max-rdna3`) rests on the XTX planted clean arm,
which runs the `gpu` configuration. The `gpu-ub32` entry
(`ernie-0.3b-q4-gpu-ub32-decode-kl-max-rdna3`) has its own precision report,
reference and floor; its prune is confirmed by the XTX
`gpu_seam_tolerance_ernie` run, both configurations, passing on the landing tree
`d8c11a26` (RADV 26.3.1, `INFR_TOL_REFCACHE=on`).

Each machine re-judged its Int8 `kl_max` entries on its own hardware after this
floor landed: an entry the floor passes goes stale and `forced::settle` fails
the gate, and one it does not pass stays. Nothing was verified for them on the
RDNA4 RADV machine (none is in its scope). They are `kl_max` entries on Int8
cells (`KNOWN_DEFECTS`, `known_defects/defects.rs`); every one has now been
re-judged:

- Intel Xe1, Mesa ANV (`arch IntelXe1`), re-judged on office-infr (Mesa ANV
  26.3.1, `Vulkan0`) with `gpu_seam_tolerance_gemma3` on tree `a2615032` (main
  plus the bit-identical `attn_nc_fa` f16 K/V staging change, later landed on
  `main` as `e3157fa9`), `INFR_TOL_REFCACHE=on`:
  `1 test run: 1 passed (1 slow), 59 skipped`.
  `gemma3-1b-gpu-int8-decode-kl-max-xe1` and
  `gemma3-1b-gpu-ub32-int8-decode-kl-max-xe1` stayed (prompt 1, decode, kl_max
  `3.6062e-2` at pos 53, over its row limit `3.2494e-2`). Both are removed:
  `gpu_seam_tolerance_gemma3` on main `c04bf9276` (2026-12-26, integrated Xe1,
  Mesa 26.3.1, `INFR_TOL_REFCACHE=on`) failed only through `forced::settle`
  naming them stale. On `gpu` and `gpu-ub32` alike, prompt 1, decode, Int8, no
  row is over its limit; the largest is kl_max `5.0563e-2` at pos 62, inside
  that row's floor `9.6837e-2`. kl_mean is `5.9520e-3`, still over its shadow
  bound `3.7666e-3`, so the `kl-mean` and `mixed` entries stayed (the `kl-mean`
  ones until 2026-12-27,
  [`shadow-sweeps.md`](shadow-sweeps.md#entries-that-did-not-fire-on-dbc3dd9a1-2026-12-27)).
  The run on main `70cb7b8e` (2026-12-24, same card and driver) still had kl_max
  `3.6062e-2` at pos 53, over its row limit, and printed identical CPU reference
  offsets and floors, so the GPU's result moved between `70cb7b8e` and
  `c04bf9276`; the commit was not isolated. No run on the pruned tree has
  confirmed the removal yet.
- NVIDIA MX550, proprietary (`arch NvidiaPreTuring`), re-judged on office-infr
  (driver 620.85.02, `Vulkan1`) with `gpu_seam_tolerance_gemma3` on tree
  `a2615032` (landed on `main` as `e3157fa9`), `INFR_TOL_REFCACHE=on`, a
  separate run from the Xe1's. It failed only through `forced::settle` naming
  two stale entries: `gemma3-1b-gpu-int8-first-kl-max-mx550` and
  `gemma3-1b-gpu-ub32-int8-first-kl-max-mx550` (the floor passes those cells),
  which are pruned. `gemma3-1b-gpu-int8-decode-kl-max-mx550` and
  `gemma3-1b-gpu-ub32-int8-decode-kl-max-mx550` stayed (prompt 0, decode, kl_max
  `1.5125e-2` at pos 11, over its row limit `1.2035e-2`) until 2026-12-27
  ([`shadow-sweeps.md`](shadow-sweeps.md#entries-that-did-not-fire-on-dbc3dd9a1-2026-12-27)).
  The confirming run on the pruned tree (main `a991dc33` plus the prune) passed
  with no `STALE` line:
  `Summary [650.656s] 1 test run: 1 passed (1 slow), 59 skipped`. Every MX550
  entry is a `gemma3-1b` Int8 entry, so this re-judged all of them.
- AMD Windows RDNA4 (`RDNA4_QUANT`, `AMD_PROPRIETARY`), re-judged on
  windows-9060xt-infr (AMD Windows driver 26.11.2, RX 9060 XT, `Vulkan0`) with
  `gpu_seam_tolerance_ernie` on main `fde40810`, `INFR_TOL_REFCACHE=on`. It
  failed only through `forced::settle` naming two stale entries:
  `ernie-0.3b-q4-gpu-decode-kl-max-rdna4-win` and
  `ernie-0.3b-q4-gpu-ub32-decode-kl-max-rdna4-win` (the floor passes the ERNIE
  position-36 row), which are pruned:
  `1 test run: 0 passed, 1 failed, 59 skipped` (`469.709s`). The ERNIE
  mixed-math and `ub32` conflict entries stay. The confirming run on the pruned
  tree (main `80b9b612` plus the prune, `Vulkan0`, `INFR_TOL_REFCACHE=on`)
  passed with no `STALE` line:
  `Summary [1107.079s] 1 test run: 1 passed (1 slow), 59 skipped`.
- AMD Windows RDNA2 (`RDNA2_QUANT`, `AMD_PROPRIETARY`), re-judged on
  windows-9060xt-infr (driver 26.11.2, Raphael iGPU, `Vulkan1`) with
  `gpu_seam_tolerance_gemma3` and `gpu_seam_tolerance_qwen3_1_7b` on main
  `fde40810`, `INFR_TOL_REFCACHE=on`:
  `2 tests run: 2 passed (2 slow), 58 skipped` (`4311.919s`), with no `STALE`
  line. All three entries stay, since each still matches a real failure:
  `gemma3-1b-gpu-first-kl-max-rdna2-win`,
  `gemma3-1b-gpu-ub32-first-kl-max-rdna2-win`,
  `qwen3-1.7b-gpu-ub32-decode-kl-max-rdna2-win`. All three were later reported
  stale and removed
  ([The stale AMD Windows entries](shadow-sweeps.md#the-stale-amd-windows-entries)).

Each phase that takes the floor shows `floor=` at its worst row and
`floor_rows: lifted=L/N saved=S max_floor/bound=R worst_lifted=pos P floor=F set_by=A/B`:
`L` of the `N` scored rows had a floor above the bound, `S` rows passed only
because of it, `R` is the largest floor over bound, and `worst_lifted` names the
lifted row with the largest floor and the pair of orders that set it. A floor
that does the passing is visible in the log.

Real-data check (RX 9060 XT, RDNA4 RADV, LFM3-F16, `gemm.float_coopmat=true`
forced with the coopmat GEMMs confirmed dispatched, on the S9 floor slice): the
floor does not hide the coopmat accumulate bias. Every `first` and prefill row
has `lifted=0 saved=0`; prompt 0 `first` fails `UNEXPECTED` (the shadow verdict,
advisory under `TableWithShadow`) `kl_max` `1.9181e-4` over a row limit of
`1.0e-4` (floor `5.3089e-5`) and `kl_mean` `1.0126e-4` over `2.3032e-5`, and
prefill reports `UNEXPECTED` mixed. Known limit, the bound's and not the
floor's: on prompts 1 and 2 `first` the bias passes `kl_max` because the
emulated offset there is about as large as the GPU's distance (prompt 1: offset
`1.8629e-4` lifts the bound to `4.6573e-4`), so a bias smaller than the
emulation's own offset at a prompt is not seen there; it is seen at prompt 0.

Cost. The orders are part of each emulated run's cache key (`Forward` keeps its
table's fingerprint), but `infr-cpu` and `infr-llama` are in the reference
cache's code fingerprint (`crates/infr-llama/build.rs`, `REFERENCE_CRATES`), so
this change makes every cached reference a new entry, and a cold cache then
costs six emulated runs per prompt where it cost one (for a run with a
float-class or Int8 phase; a run with none computes `Forward` alone), and one
more of each where the GPU run declared a summing order: seven, or two. With
`Int8` in, the whole gate's cold cache pays it too: the `gpu` and `gpu-ub32`
Int8 configurations of every Q4 model now run five more emulated orders each per
prompt (the Q4 gemma3-1b prompt-2 figures below are the order of it). Measured
on one prompt (gemma3-1b, prompt 2): `Forward` 22.5 s, `Reversed` 22.5 s,
`LaneTree64` 28.8 s, `Blocked32` 20.1 s, `Strided8` 29.9 s, five summing to
123.8 s. `Pairwise` is the iterative aligned-block form (no allocation); its
recursive form took 138 s against `Forward`'s 22 s, and the iterative one has
not been timed. A warm cache reads six entries and scores 15 pairs (for such a
run; seven entries where an order is declared). Memory: all six runs' logits are
held while the pairs are scored, one run being rows x vocab x 4 bytes (about 210
MB at ~200 rows of gemma3's 262k vocabulary, so about 1.3 GB for six; computed
from that product, not measured), and one more run's where the GPU run declared
a summing order. Disk: each order is its own refcache entry, so the emulated
references take up to six times the room they did, seven where an order is
declared. The test watchdog (`GATE_TIMEOUT`, `DEEP_GATE_TIMEOUT`) does not count
the time spent computing CPU reference runs, so a cold cache does not trip it.

Alongside `kl_max`, `kl_mean`, and `PhaseMath::mixed()`, the shadow gate checks
zero top-1 disagreements above the fixed per-class near-tie margin (with
`MIN_TOP1_SCORED` anti-vacuity across emulated prompts on `prefill` and
`decode`), and on routed-expert models zero routing flips above the uniform
share margin `route_near_tie_share / n_experts` (also held to `MIN_TOP1_SCORED`
anti-vacuity). Structured results live on `RunOutcome::shadow`
(`Option<ShadowRunOutcome>`).

Two gate modes (`gate::GateMode`) control whether shadow failures affect the
test verdict:

- `GateMode::TableWithShadow` (normal runs, until
  [tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S9): evaluates
  and logs every shadow check beside today's `TABLE` rows without failing
  `Evaluation::failures`. Real shadow failures and `NotEmulated` gaps on RX 7900
  XTX and Raphael iGPU under RADV, and on the Intel Xe1 (ANV) and NVIDIA MX550,
  are recorded in [`shadow-sweeps.md`](shadow-sweeps.md).
- `GateMode::Emulated` (selected automatically by `gate::check_cached` when
  `rope.scaling != RopeScaling::File`, i.e., opt-in YaRN): holds the run
  directly to the S7 shadow gate instead of `TABLE` rows. Any unexpected KL,
  top-1, routing, mixing, or `MIN_TOP1_SCORED` violation, or any stale
  known-defect entry, fails the verdict; failures matched by an applicable
  known-defect entry are reported as `known, B-…` and do not fail the run. A
  `NotEmulated` prompt whose precision report had inconsistent or untagged
  dispatches fails immediately, as does a Vulkan run where zero prompts were
  emulated (unless all `NotEmulated` prompts matched a known defect, or the run
  is Metal `precision: None` or a deep case); Metal (`precision: None`), deep
  cases (which do not run emulation), and an isolated conflicted prompt when
  other prompts clear `MIN_TOP1_SCORED` are recorded in `not_exercised` rather
  than crashing.

**Known defects and staleness enforcement**
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S8,
`crates/infr-llama/src/tolerance/known_defects.rs`; the table is `defects.rs`
beside it). `KNOWN_DEFECTS` lists observed shadow failures and `NotEmulated`
gaps keyed by exact `TABLE` model name, exact `GPU_CONFIGS` configuration name,
device/capability scope (`DeviceScope`: `Any`, `CoopmatOnly`, `NoCoopmatOnly`,
or `Targeted` on capability/architecture/driver facts, integrated or discrete,
the PCI device id, and the resolved `gemm.float_coopmat`, `gemm.quant_coopmat`
and `gemm.coopmat_fresh_acc` tuning values from `RunEnv`), and a narrow
`DefectMatch` predicate naming its open item in `docs/backlog/`. An entry that a
tuning row causes, or that was measured on that row's device only, takes the
row's match as its scope, `integrated` and `device_id` included: a wider scope
goes stale, and fails the gate, on every device of the architecture bucket that
does not run the row
(`the_kq_warp_entries_apply_exactly_where_a_row_turns_it_on` holds the
`gemv.kq_warp` entries to the table).

- `DefectMatch::MixedPhase { phase, linear_math }` matches only when `phase`
  (`"prefill"` or `"decode"`) is mixed **and** its sorted canonical
  `PhaseMath::linear` math names equal `linear_math` exactly (a new or wider mix
  never matches).
- `DefectMatch::Numeric { prompts, phase, metric, max_measured }` matches only
  when `prompts` contains the prompt index, the named phase and metric
  (`"kl_max"`, `"kl_mean"`, `"top1"` widest miss in nats, or `"route_flips"`)
  failed shadow **and** the measured value stays finite and `<= max_measured`
  (worse regressions still fail loudly); staleness is checked per scoped prompt.
- `DefectMatch::NotEmulated { reason_contains }` matches only when a
  `NotEmulated` refusal contains the exact `reason_contains` substring (never
  broken `inconsistent` or `untagged` precision reports).

Under `GateMode::TableWithShadow` the shadow verdicts are advisory:
`forced::settle` fails on harness, bound and stale known-defect failures only,
and an `UNEXPECTED` line is logged, not failed. It becomes binding at the
switch-over, a later slice.

Every run's `ShadowRunOutcome::known_defects` (`KnownDefectReport`) partitions
shadow findings into `matched_known` (logged as `known, <backlog> (<id>)`),
`unexpected_failures` (logged as `UNEXPECTED: …`), and `stale_defects` (logged
as `STALE: …`). Any entry applicable to `(model, config, env)` that matched zero
times during a run which could have shown it is reported stale and fails both
`GateMode::Emulated` and `forced::settle` on live GPU runs, so entries are
removed as soon as a path stops mixing or stops failing.

Every entry states its route (`KnownDefect::route`, which has no default).
`DefectRoute::Int8` is a defect of the int8-activation Linear kernels: every
`MixedPhase` entry naming an `Int8` data type, and a `Numeric` entry measured on
those kernels. Every other entry is `DefectRoute::Other` and goes stale on any
run it applies to.

An `Int8` entry is excused only where both hold:

- the settings under test have a `kernels.vulkan` section other than the shipped
  one (`--set`, `INFR_TUNE`, a tuning file, a kernel switch such as
  `INFR_COOPMAT=0`), whatever that change was. The edit a gate configuration
  makes is no such setting. Under the shipped settings an int8 phase that became
  float is the defect gone, and the entry is stale.
- the precision report rules int8 out where the defect shows. A `MixedPhase`
  entry asks its own phase. A `Numeric` one asks the prefill for the first and
  prefill rows, and either phase for the decode rows, which read the KV cache
  the prefill wrote. A `routing` or `NotEmulated` matcher takes any phase. A
  `Numeric` entry is judged prompt by prompt, a run-wide one by all of the run's
  prompts.

These rule nothing out: a prefill or decode that records no Linear, a phase
holding an untagged op or an inconsistent dispatch, and a prompt with no report.
A kernel dispatched outside every classified op, or marked neutral beside a
tagged one, is not looked at.

An excused entry, or that prompt of it, is logged as `NOT_EXERCISED: …`, listed
in the verdict's `not_exercised` and fails nothing. A saved run carries the
report, and the score step holds the settings to the ones the run was saved
under, so the gate in three steps decides it the same way. A failure that
matches an entry is a known defect, and one that matches none is unexpected,
whatever ran; an `Int8` entry matched by a prompt whose report rules int8 out is
logged as `WRONG_ROUTE: …`, its route being wrong. Runs with `precision: None`
(Metal) and deep cases (`Case::tail.is_some()`) skip Vulkan known-defect
staleness cleanly. CI tests
(`known_defects_table_is_valid_and_references_open_backlog_entries` and its
unit/integration companions) hold every entry to valid `TABLE`/`GPU_CONFIGS`
names, canonical sorted math signatures, positive numeric ceilings, and an open
item in `docs/backlog/`.

Any failure of the emulated run that is not an `EmulatedOutcome::NotEmulated`
refusal still fails the evaluation, `gate::check_cached` and `infr tune check`
(exit status 1, nothing scored): a cache I/O error, a `verify` or canary
mismatch on an emulated entry, a defect in the CPU run, or a run that cannot be
scored. A run the emulation cannot reproduce keeps today's rows (in
`TableWithShadow`) and logs
`no emulated reference, the f32 reference's rows above stand alone: <why>`, held
in `RunOutcome::emulated` as `EmulatedOutcome::NotEmulated`: no report (Metal),
a report `Emulation::from_report` refuses (an op declaring two precisions in one
forward, FP8), a deep case, or an op the table refuses when the CPU reaches it
(`EmulationRefused`, which the CPU backend records and the run returns as that
type — for example EXL3 where Vulkan `Native` builds a Hadamard-rotated graph
and the CPU reference builds `DenseF32`). The emulated run goes through the
reference cache like any other (`Oracle::run_emulated`), its key holding a
digest of the table (`Emulation::fingerprint`, sorted entries as text, whose
graph ids hash through `DefaultHasher`, which std does not keep stable across
Rust releases: a toolchain change only misses the cache cold; an `order` line
per op and part that declared a summing order, marked `computed` where the
emulation computes in it, so a table with none keeps the text it had) and the
graph shape, and nothing the plain reference's keys hold changing, so another
table or shape misses and the plain entries are not touched; it has its own
first-served canary. With the cache on, the first run pays one extra CPU
reference run per configuration and prompt, and the cache gains one entry per
prompt, configuration and table (tables differ by device and driver, so they are
not shared across them). An entry holds every scored position's logits,
positions times vocabulary times four bytes, against the cache's size cap
(`Limits::DEFAULT`, evicting the least recently used past it, and entries unused
for three days): a full gate's entries do not fit (more than twice the cap;
"Measured: the S9 order floor overflows the size cap", below). Without a cache
(`infr tune check`, which does not use one) every configuration and prompt costs
one more CPU run, whose distances `infr tune check` logs at debug level only,
with the other per-prompt values, and does not put in its `--json`.

The GPU's distance from the f32 reference and its distance from the emulated
reference normally differ by a factor of one to three, in either direction (one
run sat at KL 6.8e-6 from the f32 reference and 3.2e-6 from the emulated one,
another at 1.05e-1 and 2.6e-1), and a gap of that size is not a defect signal:
the emulation models the declared precision only, not the order of a sum, nor
the GPU's `exp` and `sin`/`cos`, so what those leave out stays in the distance.

Recorded 2026-12-07, when
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S3d put the
emulated reference in the gate:

- **S3d's measurement, taken 2026-12-07.** `gpu_seam_tolerance_qwen3` and
  `gpu_seam_tolerance_gemma3` on `Vulkan0`, the RX 7900 XTX under RADV (Mesa
  26.3.1, Linux), release build of `7aa9925e`, reference cache `on` (the
  emulated runs computed and stored on this run). The worst value over the
  gate's three prompts per configuration and phase, f32 reference against the
  emulated one, each the distance from the GPU (KL; logit deviation):

  | Model, configuration             | Phase   | KL f32  | KL emulated | dev f32 | dev emulated |
  | -------------------------------- | ------- | ------- | ----------- | ------- | ------------ |
  | Qwen3-0.6B `gpu`                 | prefill | 3.11e-5 | 3.07e-5     | 8.47e-4 | 8.56e-4      |
  | Qwen3-0.6B `gpu`                 | decode  | 7.23e-3 | 6.58e-3     | 1.65e-2 | 1.41e-2      |
  | Qwen3-0.6B `gpu-ub32`            | prefill | 8.72e-5 | 3.54e-5     | 1.26e-3 | 1.03e-3      |
  | Qwen3-0.6B `gpu-ub32`            | decode  | 1.02e-2 | 6.70e-3     | 1.41e-2 | 1.74e-2      |
  | Qwen3-0.6B `gpu-float`           | prefill | 3.11e-5 | 3.07e-5     | 8.47e-4 | 8.56e-4      |
  | Qwen3-0.6B `gpu-float`           | decode  | 1.63e-5 | 1.70e-5     | 7.34e-4 | 5.87e-4      |
  | Qwen3-0.6B `gpu-kv-q8-float`     | prefill | 2.24e-2 | 9.44e-3     | 1.94e-2 | 1.62e-2      |
  | Qwen3-0.6B `gpu-kv-q8-float`     | decode  | 1.46e-2 | 5.16e-3     | 1.40e-2 | 1.21e-2      |
  | gemma-3-1b `gpu`                 | prefill | 5.73e-3 | 8.13e-3     | 1.32e-2 | 1.82e-2      |
  | gemma-3-1b `gpu`                 | decode  | 2.84e-2 | 7.95e-3     | 2.68e-2 | 1.50e-2      |
  | gemma-3-1b `gpu-float`           | prefill | 5.73e-3 | 2.58e-4     | 8.15e-3 | 3.92e-3      |
  | gemma-3-1b `gpu-float`           | decode  | 4.94e-3 | 7.95e-4     | 2.14e-2 | 8.18e-3      |
  | gemma-3-1b `gpu-float-nocoopmat` | prefill | 6.37e-4 | 2.70e-4     | 2.61e-3 | 1.46e-3      |
  | gemma-3-1b `gpu-float-nocoopmat` | decode  | 3.62e-4 | 1.32e-4     | 5.93e-3 | 3.77e-3      |

  (`-static` and `-ub32` measure as their base configuration except where
  listed. Two runs were refused, as designed: Qwen3-0.6B `gpu-ub32` and
  `gpu-float-ub32` on prompt 1, whose report has 169 ops that declared two
  precisions in one run, the short last chunk of a 32-row prefill.) Read: on the
  float configurations and the q8_0 KV cache the emulated reference is the
  closer one at the worst position, by up to 22× (gemma-3-1b `gpu-float`
  prefill), so the declared roundings explain most of the f32 distance there. On
  the shipped int8 configurations it is not reliably closer: gemma-3-1b `gpu`
  prefill moves away (5.73e-3 to 8.13e-3) and its decode toward (2.84e-2 to
  7.95e-3); Qwen3-0.6B's int8 decode barely moves. What stays unexplained on the
  int8 paths is still unattributed;
  [tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5's per-op
  comparison is the tool that would say. The XTX's cooperative-matrix bias
  ([pq2_0m-kv-cache](../../plan/pq2_0m-kv-cache.md) S2) was not separated from
  these figures: no run here took a non-coopmat int8 path on the same device.
  Not taken: `Vulkan1`, any other driver, the deep case, and
  `gpu_emulated_reference`'s whole-model rms.

**Attention** ([tolerance-by-data-type](../../plan/tolerance-by-data-type.md)
S3c2, `infr_cpu::attn_emu`). Q is rounded to f16 where the declaration says so
(every kernel but MLA's). K and V are rounded to f16 when the kernel reads them
`F16Inline`, or from an f16 scratch the op itself wrote (a dequantize prepass,
or the cast of an f32 cache: `Rounds::KvDequantF16`, `Rounds::F16` under the
attention op); which side a scratch holds is not filed, so an op whose K and V
are in different formats and wrote one is refused. A kernel that rounds nothing
else takes the reference's own arithmetic over the rounded Q, K and V, bit for
bit. The other two shapes take rows of their own:

- The three-pass cooperative-matrix attention (`attn_qk`, `attn_softmax`,
  `attn_pv`; `q_scaled`, f32 scores, f16 probabilities): Q scaled and rounded to
  f16 again, the score the dot left in f32 (no rounding after the Q scale), the
  softmax over those scores in f32, and the probabilities
  `exp(s - max) · (1 / sum)` rounded to f16 into P·V. A sliding window is read
  as the reference reads it. `attn_softmax` has no bidirectional (canvas) range
  and the adapter keeps canvas off this tier, so none is claimed.
- The flash kernels (`kv_tile`, f16 probabilities): f32 scores, then per block
  of `kv_tile` keys from key 0 the running max, each probability rounded to f16
  against it into P·V, the row sum over the probabilities before they round, and
  the sum and the output rescaled by `exp(old max - new max)` when the max
  moves; the output is divided by the sum at the end. `attn_flash_cm8` rounds
  each probability scaled by 2^15 and scales it back (`Round::F16Exp15`), which
  keeps f16's precision down to about 2^-29. A bidirectional mask is refused,
  and so is a window, unless the blocks lie on a fixed grid of key positions
  (`kv_tile_aligned`): then a windowed row's blocks follow from its first key,
  and it is emulated.

Sinks, a compressed segment and a key bias have no kernel that rounds scores or
probabilities, so a table that does refuses them, and so it does K or V rounding
over a compressed segment. MLA declares f32 throughout, which is the only
declaration its op accepts; `attn.comp` declares an f32 Q and needs nothing.
**Not reproduced:** the order of every sum (a dot, the row sum, P·V; the
cooperative matrix, a subgroup reduction and a split-K partition each have their
own), the flash kernels' split-K boundaries (each split restarts its running max
and the combine merges them), the GPU's `exp` and reciprocal (the emulation's
are correctly rounded), and a multiply and add the driver contracts into an fma.

**Attention over a whole model**
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S3c2; RX 7900
XTX as `Vulkan0`, RADV NAVI31, Mesa 26.3.2, Linux, 2026-12-20, a release build
of 1f858fd2 with the `pad_kv_rows` pin; `gpu_emulated_reference`'s
`the_emulated_flash_attention_of_a_gpu_run` and
`the_emulated_three_pass_attention_of_a_gpu_run`; the gate's third prompt (180
tokens), four decode steps, one run each under `gatr job`, not under the perf
lock, the machine's other load not recorded; every CPU run computed fresh, no
reference cache). Method: each GPU run pins `attn_flash.min_kv_deep` to 0, so
its KV cache is padded to the attention tile and the prefill takes the
cooperative-matrix kernel under test (Qwen3-0.6B the flash kernels, gemma-3-1b
the three-pass ones, f32 scores at this tile size); a device without f16
cooperative matrices skips both tests. The logit deviation of three CPU runs of
the GPU's own tokens from the GPU's, largest and rms: the emulated reference,
the same report with every attention declared f32 and read as stored, and the
plain f32 reference:

| Model, configuration | Emulated            | Attention declared f32 | f32 reference       |
| -------------------- | ------------------- | ---------------------- | ------------------- |
| Qwen3-0.6B `gpu`     | 3.560e-1 / 1.183e-2 | 3.149e-1 / 1.000e-2    | 2.816e-1 / 9.391e-3 |
| Qwen3-0.6B float     | 3.734e-2 / 3.355e-3 | 3.459e-2 / 3.223e-3    | 3.738e-2 / 3.853e-3 |
| gemma-3-1b `gpu`     | 3.725e-1 / 1.107e-2 | 3.218e-1 / 1.107e-2    | 2.976e-1 / 1.008e-2 |
| gemma-3-1b float     | 1.367e-1 / 5.551e-3 | 1.367e-1 / 5.560e-3    | 2.279e-1 / 6.017e-3 |

The shipped runs' int8 Linears dominate the whole-model distance, so the float
configuration, whose Linears are f16 operands, is the one to read, and even
there the attention's roundings barely show against the order of every sum: the
emulated rms is 4.1% above the declared-f32 one on Qwen3 (3.355e-3 against
3.223e-3) and 0.2% below it on gemma-3 (5.551e-3 against 5.560e-3). What does
show is a wrong score declaration: with the scores declared rounded to f16 as
well (neither kernel rounds them here) Qwen3's rms goes to 5.115e-3 (+52%) and
gemma-3's to 6.212e-3 (+12%). The rest move the float rms by under 10% either
way, four of them closer: Qwen3's Q left unrounded (3.195e-3, -4.8%), gemma-3's
Q left unrounded (5.516e-3, -0.6%), gemma-3's re-rounding of the scaled Q
undeclared (5.512e-3, -0.7%) and, the most, gemma-3's f16 probabilities left
unrounded (5.081e-3, -8.5%). The test holds that each flip moves the output,
except the scaled Q's where the model's score scale is a power of two (gemma-3's
1/16): an f16 Q scales exactly there unless the product is an f16 subnormal, so
the test holds instead that the flip moves the output with Q undeclared. Per op
is what resolves attention's rounding, which is
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5's tool.

gemma-3's head dim is 256, so its full-attention layers can take the
head-dim-256 flash build, and the three-pass test pins `attn_flash.hd256` off to
cover the three-pass kernels on every layer.
`the_emulated_hd256_flash_attention_of_a_gpu_run` covers the other route: the
full-attention layers' flash kernel, beside the sliding-window layers'
three-pass ones (the flash kernels mask causally only).

**Per phase** (`PhaseMath`): the data types of the Linears, the kernels of the
Linears over F32-stored weights (`f32_weight`), the data types of the exempt
routers (`router`) and of the attention, the KV formats read and written, the
**effective class** (the coarsest the phase ran, Linears, routers and attention
together: FP8 over Int8 over BF16-operand over F16-operand over F32; the places
of bf16 and FP8 are provisional until a simulation of each says where they
belong) and **`mixed`**: the phase's non-exempt Linears computed in more than
one class (int8 beside float, or f16 operands beside f32; int8 Linears with
different activation quantizers are one class). A model whose prompt takes no
batched prefill feeds it through per-token forwards, which report as decode. A
routed-expert model's f32 router is exempt from `mixed` (and filed under
`router`, not `linear`) only when all three
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5i conditions
hold: its precision-table row marks it the router, its kernel allows only f32
activations with f32 weights (`Weight::F32`), and its `OpRole` is
`OpRole::Router`. A router declared non-f32 (such as int8) is recorded as a
conflict.

**A Linear over an F32-stored weight is exempt from `mixed` too** (the owner's
decision of 2026-12-20, on every device). A dispatch of a Linear or router op
that declares f32 activations over the weight read as stored in F32
(`Weight::F32`, f32 accumulation; `DispatchTag::is_f32_weight_exempt`) and is
not the S5i router is filed under `f32_weight`, not `linear`: the weight's data
type comes from the file, not from a choice of route. Bonsai-2's `ssm_alpha` /
`ssm_beta`, which the publisher stores F32 and which have no int8 form, are the
case. A kernel declares `Weight::F32` only over a weight the graph declares F32
(the precision log files any other as inconsistent; "Checked against the
buffers", above), which is the dtype the file stores it in: the loader widens no
Linear weight to F32 on a GPU backend (it widens norms, biases, convolution
weights and MLA's `attn_k_b` / `attn_v_b`, which no Linear reads, and EXL3's f32
dense mode is the CPU reference's only). The exempt Linear is still emulated and
scored as F32, its op keeps its precision in `ops`, and it counts toward the
effective class, so a phase whose only Linears are F32-stored ones classifies as
F32 (or coarser, from its attention). Not exempt: a quantized weight a kernel
decodes to f32 (`Weight::Widened`, such as Qwen3.5's Q8_0 `ssm_alpha` on a shape
gate or a route), and an F32 weight computed in a narrower type (f16 operands).

**Where it shows.** `ForcedLogits::precision` and `GreedyTail::precision` carry
each run's report, and `RunOutcome::precision` and `GreedyRun::precision` the
union over a configuration's prompts. The gate logs one block per run and prompt
(`… precision:`); `infr tune check` prints `precision  prefill: …` and
`precision  decode: …` under each configuration, and `precision  denoise: …`
when a canvas step ran, with the Linear kernels of each data type under a mixed
phase. Its `--json` has a `precision` object per configuration, with a member
for every phase. `scripts/score-gate-log.py` refuses a `denoise:` line, which it
cannot score. A mixed phase reads, for instance:

```text
decode: Int8 MIXED; linear F32 Int8/b32; attention F32; KV F16
  decode linear kernels: <kernel>=F32 … <kernel>=Int8/b32
```

**Tests.** `gpu_seam_tolerance_precision_float_runs_compute_in_no_int8`
(Qwen3-0.6B): the Float run reports no int8 in either phase, the shipped run
reports int8 exactly where it built an int8-activation kernel, and neither has
an untagged op. `gpu_seam_tolerance_precision_reports_a_mixed_decode`
(gemma-3-1b, `gemv.kq_fma` forced on): the decode Linears are int8 and f32, and
the decode reports mixed. `measure_precision` (`INFR_PRECISION_MODELS`, keys of
the tests' model list) prints the report of every configuration the gate runs.
The aggregation's own tests are unit tests in `infr_core::precision` and
`infr_vulkan`'s `precision` (a dispatch left unmarked beside a tagged one is
reported; a mark still pending at an op boundary is dropped; an int8 GEMM
declared with another quantizer than wrote its input, or reading no quantizer's
output, is inconsistent; parts keep an op's precisions apart; every dispatch in
the recorder's source is marked, and marked as rounding where its kernel stores
narrower than f32, which a test reads off the source since no device reaches
them all; and every shader that writes narrower than f32 is listed with where
its rounding is declared, which a test reads off the shaders). Which outputs a
mark rounds is held by
`a_fused_producers_full_precision_output_is_not_recorded_as_rounded`,
`an_int8_gemm_reading_a_fused_producers_full_precision_output_is_inconsistent`
and `a_one_output_rounding_mark_on_several_outputs_is_refused`, the counts by
`every_recorder_dispatch_is_marked` where the source gives them as literals, and
each producer's own split by the GPU test
`multi_output_producers_round_only_what_they_quantize`. The GPU tests above also
assert that no dispatch was inconsistent.
`gpu_seam_tolerance_precision_nocoopmat_reports_no_f16_operand` (gemma-3-1b):
the FloatNoCoopmat run reports no F16-operand dispatch, and the Float run does
on a device with the cooperative-matrix tier. What the gate's configurations
computed in on the RX 7900 XTX and the Raphael iGPU under the AMD Windows driver
on 2026-12-01 is the table below; the mixed phases of later sweeps are under
[`shadow-sweeps.md`](shadow-sweeps.md), and those still open are in
[`mixed-precision-phases`](../../backlog/mixed-precision-phases.md).

Recorded 2026-12-01, on the Windows box (Vulkan0 RX 7900 XTX and Vulkan1 Raphael
iGPU, both on the AMD Windows driver), the first precision report over the
gate's configurations, short prompts only:

| Model, configuration (class)                       | RX 7900 XTX prefill   | RX 7900 XTX decode | Raphael prefill | Raphael decode |
| -------------------------------------------------- | --------------------- | ------------------ | --------------- | -------------- |
| Qwen3-0.6B `gpu` (Int8)                            | Int8                  | Int8 **mixed**     | Int8            | Int8 **mixed** |
| Qwen3-0.6B `gpu-ub32` (Int8)                       | Int8 **mixed**        | Int8 **mixed**     | Int8 **mixed**  | Int8 **mixed** |
| Qwen3-0.6B `gpu-float` (Float)                     | F16-operand           | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-float-ub32` (Float)                | F16-operand **mixed** | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-float-static` (Float)              | F16-operand           | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-kv-q8-float` (KvQ8)                | F16-operand, KV q8_0  | F32, KV q8_0       | F32, KV q8_0    | F32, KV q8_0   |
| gemma-3-1b `gpu` (Int8)                            | Int8 **mixed**        | Int8 **mixed**     | Int8            | Int8 **mixed** |
| gemma-3-1b `gpu-ub32` (Int8)                       | Int8 **mixed**        | Int8 **mixed**     | Int8            | Int8 **mixed** |
| gemma-3-1b `gpu-float`, `-ub32`, `-static`         | F16-operand           | F32                | F32             | F32            |
| gemma-3-1b `gpu-float-nocoopmat*` (FloatNoCoopmat) | F32                   | F32                | F32             | F32            |

Attention computed in F32 in every phase of every run here (short prompts: no
cooperative-matrix attention tile ran), and the KV format was f16 except in
`gpu-kv-q8-float`. No dispatch went untagged under the per-dispatch check (a
dispatch carrying neither a data type nor a neutral mark): the table is from the
runs re-taken under it, which reproduced the first runs' report line for line.

**The stored shader tokens.** `crates/infr-vulkan/src/precision_tokens/*.snap`
holds each built kernel's precision-bearing tokens (narrow types, casts to them,
`precise`, `exact_div`, top-level integer constants), split by shader build
family, and the test `every_stems_precision_tokens_are_the_stored_ones` fails
with the per-stem diff when a shader's source no longer matches. After reading
the diff, regenerate the snapshots with
`INFR_TEST_TOKENS_UPDATE=1 cargo nextest run -p infr-vulkan -E 'test(every_stems_precision_tokens)'`
and review the diff.

## The op tap

The per-kernel tests hold a kernel to its order on synthetic inputs. The op tap
holds each op of a real run to the emulated reference on the inputs the GPU
itself read there ([gpu-order-emulation](../../plan/gpu-order-emulation.md) S1).

```bash
INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --locked \
  --test gpu_op_tap --run-ignored all --test-threads 1 --no-capture
```

**What it does.** `infr_vulkan::op_tap` is off unless a test starts it on the
thread that executes the graphs; no config, variable or flag reaches it.
Started, the forward's own command buffer copies what each op's kernels read
ahead of them and what they wrote behind them into host buffers, on the static
recording and on the decode replay's (read back after each replay). A replay
tape recorded with the tap in another state is recorded again. The graph gains
no output, so fusion and kernel choice are the untapped run's. A fused run of
ops (`Rope` or `QkNormRope` with its `WriteKv`, `Linear` with its `Add`, the MLA
key write, a folded EXL3 projection) is one unit.

The test then rebuilds each unit as a graph of its own and runs it twice on the
CPU over the captured bytes: emulating, from the entry the gate's emulation
takes for that op in that forward, and on the plain f32 reference. A replayed
tape's cache ops do not hold their position and depth in the graph, so they come
from the replay's `params`; a RoPE reads its position from the `positions`
input, which has to match. No error carries from one unit into the next.

A scratch tensor is as wide as its widest user, so before a unit is rebuilt the
`x` and `dst` of each of its `Linear`s and `Hadamard`s, and the `dst` of each of
its `CopyStrided`s, are cut to the prefix the op uses (no other op's tensors are
cut), and a strided copy counts the elements it writes. A recurrent state (the
convolution's history, DeltaNet's `S`) is read and written by one op: it is
captured on both sides of the op, and its figures are listed apart from the
outputs', since its rows are history slots or value heads and not tokens.

Only the projections, the attention and the KV stores have entries in the run's
report, and a KV store's entry is a rounding, not arithmetic: an op can be
rebuilt on the CPU in the same code for the emulation as for the f32 reference.
So the output marks what it observes, `(emulation = f32 here)` on a unit whose
emulated output is byte-equal to its f32 output on the captured inputs, and "in
part" on a table row of which only some units are. A state and the outputs are
each marked by their own bytes.

One ignored test per cell runs prompt 0 along the CPU reference's tokens, as the
gate does, the prefill and every decode step: gemma3-1b and `ernie-0.3b-q4`,
each in the `gpu` and `gpu-ub32` configurations, and Ternary-Bonsai-2 2B as
`bonsai2-2b` (Q2_0) and `bonsai2-2b-pq2_0` in `gpu`. Where
`VulkanBackend::declares_int8_order` is false they skip before the run: int8 sum
orders are measured under RADV only, so on another driver (AMD's on Windows,
with the RX 9060 XT and the Raphael iGPU, is one) they check nothing. Each
asserts that:

- the tapped run's tokens, logits bit for bit, precision report and built
  kernels are the untapped run's;
- every op of every forward was captured once;
- what a unit read of a tensor an earlier unit of its forward wrote is what that
  unit was captured leaving there;
- a recurrent state is zeros for the run's first forward, is for each later one
  what the forward before it left, and is changed by its op;
- a Ternary-Bonsai-2 cell compared every op family of that model (Hadamard,
  DeltaNet, convolution, Linear, attention, norm, activation, RoPE, embedding)
  in the prefill and in decode;
- every int8 Linear of every forward has a declared order, is among the tapped,
  and is bit-equal to the emulation; the one kind accepted without an order is a
  prefill Linear computed by the int8 GEMM (`native_gemm_mmq_*`), which the test
  prints and does not compare;
- where the GPU stored an output as f16, each op reading it declared that it
  reads f16, which is what rounds it in an emulated run.

It prints every unit of the prefill and of the first decode step, then per phase
the units farthest from the emulation, the worst unit of each op family, and the
worst figures of each op family and of each kind of unit, ranked by the worst
block. For each of the first two rows of the prefill's first forward it prints
the worst figures by kind of unit alone, ranked by that row's worst block, with
no states. The figures, for the emulation and for the f32 reference, are the
elements equal bit for bit, the largest difference, and the RMS difference over
the RMS of the GPU's output: over the whole tensor, over its worst row, and over
its worst block of 32 elements (the int8 quantizer's), by which the units are
ranked.

**What it does not show.**

- Weights and host inputs are read back from the GPU's buffers, so a wrong
  upload is the same on both sides and invisible.
- The copies sit between full barriers, which would also order two dispatches
  that lack a barrier of their own: a tapped run cannot show such a race.
- A CPU output is f32; for an f16 output of the GPU it is rounded to f16 before
  the two are compared.
- An intermediate a fused kernel never writes is not read: the unit's output is.
- Reported as untapped, and failing the test, not silently dropped: a paged
  `MoeFfn`, a streamed weight, the replay's `e2b_gate` pair, and a chained
  decode, whose steps overwrite one recording's copies. Metal has no tap.
- A cache written in place counts only the elements some run changed.
- A strided copy that wrote outside its own elements is not seen in its own
  figures, and nothing past the prefix an op uses of a wider scratch is
  compared.
- It measures each op alone, not how the differences compound through later ops.

**gemma3-1b and `ernie-0.3b-q4` on the RX 7900 XTX** (RADV, Mesa 26.3.2,
2026-12-23, `1013c600` plus the change that added the tap):

- Every int8 Linear with a declared order is bit-equal to the emulation on the
  GPU's inputs, in all four cells: in the prefill 156 (gemma3) and 108 (ERNIE),
  over the decode steps 5024 and 3488. None lacks a declared order.
- Prompt 0 is shorter than a `gpu-ub32` chunk, so each model's `gpu-ub32`
  figures equal its `gpu` ones: these cells do not exercise a chunked prefill.
- Worst 32-element block's relative RMS difference from the emulation, and the
  worst whole tensor's, each as prefill / decode:

  | Unit                                 | gemma3 block    | gemma3 tensor   | ERNIE block     | ERNIE tensor    |
  | ------------------------------------ | --------------- | --------------- | --------------- | --------------- |
  | RoPE (`qk_norm_rope`, `rope_f16`)    | 4.1e-4 / 5.5e-4 | 4.8e-5 / 2.1e-4 | 4.8e-4 / 4.7e-4 | 1.5e-5 / 9.3e-5 |
  | attention                            | 3.9e-6 / 4.7e-6 | 6.5e-7 / 1.5e-6 | 8.7e-6 / 1.0e-5 | 1.2e-6 / 3.4e-6 |
  | `gelu_mul_fused`, `silu_mul_fused`   | 3.9e-6 / 4.0e-6 | 1.9e-7 / 2.2e-7 | 2.8e-7 / 2.3e-7 | 7.1e-8 / 1.7e-7 |
  | `rmsnorm`                            | 9.3e-7 / 1.0e-6 | 5.1e-7 / 9.8e-7 | 1.1e-6 / 1.2e-6 | 4.4e-7 / 1.1e-6 |
  | prefill LM head (`native_gemm_warp`) | 4.8e-6 / -      | 2.4e-6 / -      | 1.1e-5 / -      | 4.1e-6 / -      |

  The RoPE differences are a few f16 elements per unit, at most 7.8e-3 in size.
  For the first four rows the emulation's figures are the f32 reference's; the
  LM head, whose activations are f16, is farther from the f32 reference in its
  worst block: 9.7e-4 (gemma3) and 1.7e-3 (ERNIE).

- For scale, the int8 Linears, bit-equal to the emulation, are up to 5.7e-2
  (gemma3) and 3.0e-1 (ERNIE) from the f32 reference in their worst block.
- In the first two rows of the prefill, the worst block is: gemma3,
  `qk_norm_rope`'s, 2.2e-4 in row 0 and 4.1e-4 in row 1; ERNIE, the LM head's
  5.5e-6 in row 0 and `rope_f16`'s 7.6e-5 in row 1.

**The same cells on the Raphael iGPU** (RADV, Mesa 26.3.2, 2026-12-23,
`0a37b7bd`): every int8 Linear with a declared order is bit-equal to the
emulation, in the prefill 156 of 156 (gemma3) and 108 of 108 (ERNIE), over the
decode steps 5024 of 5024 and 3488 of 3488. The prefill LM head is an int8 GEMM
there (`native_gemm_mmq_*`) with no declared order, which is open.

So the distance between the gate's emulated run and its GPU run on gemma3's
first row ("What computing the int8 Linears in the GPU's order moved") is not an
emulated int8 Linear disagreeing with its kernel. How far the int8 quantizer
amplifies differences of this size is in "Int8 amplification of small
differences".

**gemma3-1b and `ernie-0.3b-q4` on the RX 9060 XT** (RADV, Mesa 26.3.1,
2026-12-23, `45e1b02c` plus the change that added the Ternary-Bonsai-2 cells):

- Every int8 Linear with a declared order is bit-equal to the emulation in all
  four cells: in the prefill 156 (gemma3) and 108 (ERNIE), over the decode steps
  3776 and 608. None lacks a declared order. Decode has fewer int8 Linears than
  on the XTX: this card runs the Q4_K GEMVs of decode in f32
  (`native_q4k_rm2_reg`).
- Each model's `gpu-ub32` output equals its `gpu` output, line for line.
- Worst 32-element block and worst whole tensor, against the emulation, as
  prefill / decode. Of these rows, only the prefill's LM head has emulation
  figures that are not the f32 reference's:

  | Unit                                   | gemma3 block    | gemma3 tensor   | ERNIE block     | ERNIE tensor    |
  | -------------------------------------- | --------------- | --------------- | --------------- | --------------- |
  | RoPE                                   | 4.1e-4 / 4.2e-4 | 4.8e-5 / 8.4e-5 | 4.8e-4 / 3.6e-4 | 1.5e-5 / 1.9e-4 |
  | attention                              | 3.9e-6 / 3.1e-6 | 6.5e-7 / 9.7e-7 | 8.7e-6 / 8.6e-6 | 1.2e-6 / 3.0e-6 |
  | `gelu_mul_fused`, `silu_mul_fused`     | 3.9e-6 / 4.2e-6 | 1.9e-7 / 2.0e-7 | 2.8e-7 / 2.7e-7 | 7.1e-8 / 9.6e-8 |
  | `rmsnorm`                              | 9.3e-7 / 1.4e-6 | 5.1e-7 / 1.3e-6 | 1.1e-6 / 1.1e-6 | 4.4e-7 / 1.1e-6 |
  | prefill LM head (`native_gemm_warp`)   | 1.7e-6 / -      | 9.7e-7 / -      | 1.4e-6 / -      | 4.4e-7 / -      |
  | decode f32 GEMV (`native_q4k_rm2_reg`) | - / 1.7e-6      | - / 8.7e-7      | - / 2.5e-6      | - / 4.2e-7      |

- From the f32 reference, the int8 Linears' worst block is 5.6e-2 / 5.4e-2
  (gemma3) and 3.0e-1 / 2.5e-1 (ERNIE), and the prefill LM head's 9.7e-4 and
  1.7e-3.
- In the first two rows of the prefill, the worst block is: gemma3,
  `qk_norm_rope`'s, 2.2e-4 in row 0 and 4.1e-4 in row 1; ERNIE, the LM head's
  6.7e-7 in row 0 and `rope_f16_bda`'s (the RoPE fused with the KV store) 7.6e-5
  in row 1.

**Ternary-Bonsai-2 2B on the RX 9060 XT** (the same run), `bonsai2-2b` (Q2_0)
and `bonsai2-2b-pq2_0` in `gpu`:

- Every int8 Linear with a declared order is bit-equal to the emulation, in each
  cell: 126 in the prefill and 4064 over the decode steps. None lacks a declared
  order.
- 336 of the prefill's 521 units and 9659 of decode's 15168 are bit-equal to the
  emulation.
- PQ2_0's output equals Q2_0's line for line, the kernels' names aside, so the
  figures below are both formats'.
- The emulation is the f32 reference's for every unit but the int8 Linears and
  the prefill's `native_gemm_q2_0`.
- By op family, against the emulation, as prefill / decode. A recurrent state is
  listed apart:

  | Unit                                   | Worst block     | Worst tensor    |
  | -------------------------------------- | --------------- | --------------- |
  | RoPE (`qk_norm_rope`)                  | 3.4e-4 / 2.9e-4 | 9.0e-6 / 6.1e-5 |
  | DeltaNet, state                        | 5.2e-5 / 5.8e-6 | 2.3e-7 / 1.3e-7 |
  | DeltaNet, output                       | 3.0e-5 / 4.8e-6 | 2.9e-7 / 3.6e-7 |
  | attention                              | 8.8e-6 / 5.3e-6 | 1.2e-6 / 2.1e-6 |
  | prefill LM head (`native_gemm_q2_0`)   | 2.2e-6 / -      | 9.3e-7 / -      |
  | norms, the gated norm included         | 1.0e-6 / 1.5e-6 | 5.0e-7 / 1.5e-6 |
  | F32-weight Linears (`native_gemv_f32`) | 7.2e-7 / 5.4e-7 | 2.9e-7 / 5.4e-7 |
  | convolution, output                    | 3.8e-7 / 4.4e-7 | 7.9e-8 / 1.1e-7 |
  | activations                            | 2.5e-7 / 2.8e-7 | 6.4e-8 / 1.4e-7 |

  No difference in any unit: the int8 Linears, the embedding gather, the
  Hadamard transforms, the strided copies, the residual adds, the KV stores, the
  convolution's state and decode's argmax. The int8 Linears are bit-equal in
  every step, which the test asserts; the others are shown bit for bit for the
  prefill and the first decode step, and as a zero difference for the later
  steps.

- From the f32 reference, the int8 Linears' worst block is 1.7e-2 / 1.5e-2, and
  the prefill LM head's 3.9e-4.
- The worst block against the emulation in each of the prefill's first two rows,
  by unit:

  | Unit                                          | Row 0         | Row 1     |
  | --------------------------------------------- | ------------- | --------- |
  | RoPE                                          | no difference | 1.9e-4    |
  | attention                                     | no difference | 4.4e-6    |
  | int8 Linears                                  | bit-equal     | bit-equal |
  | DeltaNet                                      | 3.0e-5        | 1.1e-5    |
  | LM head (`native_gemm_q2_0`)                  | 1.7e-6        | 2.2e-6    |
  | `rmsnorm`                                     | 9.5e-7        | 8.0e-7    |
  | gated norm (`rmsnorm_gate`)                   | 3.3e-7        | 3.1e-7    |
  | F32-weight Linears (`native_gemv_f32`)        | 3.2e-7        | 7.2e-7    |
  | activations (`silu_mul_fused`, `mul_sigmoid`) | 2.0e-7        | 2.5e-7    |
  | convolution                                   | 1.9e-7        | 2.3e-7    |

So in this run a difference of the logits at row 0 does not come from RoPE or
attention, which show no difference there. Which of the differences above int8
quantization enlarges in the ops after them, and by how much, is not measured.

## Int8 amplification of small differences

The op tap shows the emulated int8 Linears equal to the GPU's on the GPU's own
inputs, and the other ops within about `1e-5`, RoPE within a few f16 elements
("The op tap"). This measures whether differences of that size, carried through
the int8 activation quantizer, can make a distance as large as the GPU's.

```bash
INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --locked \
  --test gpu_int8_amplification --run-ignored all --test-threads 1 --no-capture
```

**Method** (`crates/infr-llama/tests/gpu_int8_amplification.rs`, prompt 0, `gpu`
configuration). The GPU run is tapped. The emulated reference then runs as the
gate's scored run does (the same report, the declared orders, the same forced
tokens), and again with seeded noise added to what chosen families of ops wrote:
RoPE, attention, norms, activations and the LM head. `infr_cpu::op_probe` is the
hook, and the families are a list (`support/amplification.rs`, `FAMILIES`), so
another model's op takes an entry.

The noise is the tap's own differences on the same run, taken per op, forward
and row. In each row as many elements move as differed there, each by one of the
measured differences, landing on a seeded element within the same block of the
row's elements ranked by magnitude (`RANK_BLOCK`) and the same exponent binade.
A difference under the type's resolution on its new element moves it one value.
A bit-equal op or row takes none. Each run is asserted to move the tap's share
of elements and its relative RMS, within `SHARE_WITHIN` and `RMS_WITHIN`, and
prints both.

The sets are each family alone; all together; all together on row 0 or row 1 of
the prefill only; all without the norms, then without norms and attention, then
without those and RoPE (what stays if ops are modelled exactly, one family after
another); and the norms alone at a tenth and at ten times their differences. The
first three kinds run in two arms: the int8 Linears as the GPU runs them, and
the same graphs with f32 activations. The others run int8 only. Each figure is
the KL of a perturbed run from the unperturbed run of its own arm. A run with
the differences scaled to zero gives the unperturbed logits bit for bit, and one
seed gives the same bits twice.

**Figures** (RX 7900 XTX, RADV Mesa 26.3.3, 2026-12-24, `a5c79748` plus the
change that added the test), as median (minimum to maximum) over the seeds. The
families' rows are the int8 arm.

`gemma3-1b`, kl_mean:

| Perturbed                              | first                        | prefill                      | decode                    |
| -------------------------------------- | ---------------------------- | ---------------------------- | ------------------------- |
| RoPE                                   | 2.8e-3 (0 to 6.1e-3)         | 3.6e-3 (6.5e-4 to 4.4e-3)    | 1.4e-3 (9.3e-4 to 1.9e-3) |
| attention                              | 0 (0 to 0)                   | 3.0e-4 (8.0e-5 to 1.8e-3)    | 1.1e-3 (8.9e-4 to 1.6e-3) |
| norms (16 seeds)                       | 3.5e-3 (1.3e-3 to 1.5e-2)    | 9.2e-3 (4.2e-3 to 1.5e-2)    | 2.4e-3 (1.7e-3 to 3.4e-3) |
| activations                            | 6.8e-4 (0 to 2.6e-3)         | 1.7e-3 (9.5e-4 to 2.8e-3)    | 1.3e-3 (1.1e-3 to 1.7e-3) |
| LM head                                | 1.5e-11 (6.4e-12 to 3.4e-11) | 1.3e-10 (1.2e-10 to 1.7e-10) | 0 (0 to 0)                |
| all five (32 seeds)                    | 3.6e-3 (1.2e-3 to 2.1e-2)    | 7.5e-3 (2.1e-3 to 1.9e-2)    | 2.3e-3 (1.3e-3 to 3.9e-3) |
| without norms (16 seeds)               | 2.8e-3 (6.4e-12 to 9.2e-3)   | 3.3e-3 (9.9e-4 to 6.7e-3)    | 1.6e-3 (9.2e-4 to 2.0e-3) |
| without norms, attention (16 seeds)    | 2.6e-3 (6.4e-12 to 9.2e-3)   | 3.1e-3 (1.0e-3 to 6.9e-3)    | 1.3e-3 (8.7e-4 to 3.7e-3) |
| without norms, attn, RoPE (16 seeds)   | 1.6e-3 (6.4e-12 to 3.9e-3)   | 2.1e-3 (9.5e-4 to 6.6e-3)    | 1.3e-3 (9.3e-4 to 3.8e-3) |
| norms x0.1 (16 seeds)                  | 3.3e-5 (0 to 5.7e-3)         | 1.6e-3 (2.1e-4 to 6.2e-3)    | 1.7e-3 (9.0e-4 to 4.4e-3) |
| norms x10 (16 seeds)                   | 4.9e-3 (1.7e-3 to 8.9e-3)    | 7.5e-3 (3.8e-3 to 1.8e-2)    | 2.3e-3 (1.4e-3 to 5.5e-3) |
| float arm: largest of any seed and set | 4.2e-7                       | 8.2e-7                       | 4.0e-7                    |
| GPU against the unperturbed run        | 1.1e-2                       | 7.5e-3                       | 2.5e-3                    |

`gemma3-1b`, kl_max:

| Perturbed                              | first                        | prefill                      | decode                    |
| -------------------------------------- | ---------------------------- | ---------------------------- | ------------------------- |
| RoPE                                   | 5.6e-3 (0 to 1.2e-2)         | 1.2e-2 (1.3e-3 to 1.4e-2)    | 4.2e-3 (3.0e-3 to 6.5e-3) |
| attention                              | 0 (0 to 0)                   | 1.5e-3 (2.8e-4 to 8.4e-3)    | 4.4e-3 (2.6e-3 to 5.6e-3) |
| norms (16 seeds)                       | 5.4e-3 (2.3e-3 to 2.8e-2)    | 3.7e-2 (1.1e-2 to 7.3e-2)    | 9.4e-3 (5.1e-3 to 1.7e-2) |
| activations                            | 1.1e-3 (0 to 5.1e-3)         | 5.1e-3 (2.7e-3 to 8.6e-3)    | 5.4e-3 (2.7e-3 to 7.0e-3) |
| LM head                                | 1.9e-11 (8.9e-12 to 4.9e-11) | 3.4e-10 (3.0e-10 to 3.6e-10) | 0 (0 to 0)                |
| all five (32 seeds)                    | 6.0e-3 (2.0e-3 to 4.0e-2)    | 2.4e-2 (4.9e-3 to 1.1e-1)    | 7.6e-3 (3.5e-3 to 1.8e-2) |
| without norms (16 seeds)               | 4.5e-3 (8.9e-12 to 1.8e-2)   | 9.7e-3 (2.5e-3 to 2.1e-2)    | 7.1e-3 (2.6e-3 to 1.2e-2) |
| without norms, attention (16 seeds)    | 4.6e-3 (8.9e-12 to 1.7e-2)   | 1.0e-2 (2.5e-3 to 2.8e-2)    | 4.1e-3 (2.5e-3 to 1.7e-2) |
| without norms, attn, RoPE (16 seeds)   | 2.1e-3 (8.9e-12 to 7.4e-3)   | 6.3e-3 (2.7e-3 to 2.2e-2)    | 5.4e-3 (2.7e-3 to 1.3e-2) |
| norms x0.1 (16 seeds)                  | 6.5e-5 (0 to 9.4e-3)         | 6.9e-3 (8.0e-4 to 2.6e-2)    | 5.6e-3 (2.7e-3 to 1.4e-2) |
| norms x10 (16 seeds)                   | 9.0e-3 (2.8e-3 to 1.7e-2)    | 2.6e-2 (8.2e-3 to 9.5e-2)    | 8.5e-3 (3.7e-3 to 2.9e-2) |
| float arm: largest of any seed and set | 7.8e-7                       | 4.1e-6                       | 2.0e-6                    |
| GPU against the unperturbed run        | 2.2e-2                       | 2.2e-2                       | 8.5e-3                    |

`ernie-0.3b-q4`, kl_mean:

| Perturbed                              | first                        | prefill                      | decode                    |
| -------------------------------------- | ---------------------------- | ---------------------------- | ------------------------- |
| RoPE                                   | 3.8e-4 (0 to 9.3e-4)         | 1.0e-3 (6.0e-4 to 1.4e-3)    | 1.6e-3 (1.5e-3 to 1.8e-3) |
| attention                              | 5.5e-4 (0 to 7.3e-4)         | 1.1e-3 (7.9e-4 to 1.4e-3)    | 1.8e-3 (1.6e-3 to 1.9e-3) |
| norms (16 seeds)                       | 6.5e-4 (2.7e-4 to 7.7e-4)    | 1.1e-3 (7.0e-4 to 1.5e-3)    | 1.8e-3 (1.5e-3 to 2.4e-3) |
| activations                            | 0 (0 to 7.9e-4)              | 6.5e-4 (0 to 8.6e-4)         | 1.2e-3 (9.0e-4 to 1.4e-3) |
| LM head                                | 8.0e-11 (7.7e-11 to 1.0e-10) | 1.7e-10 (1.2e-10 to 2.5e-10) | 0 (0 to 0)                |
| all five (32 seeds)                    | 7.2e-4 (4.1e-4 to 1.6e-3)    | 1.1e-3 (7.5e-4 to 1.5e-3)    | 1.8e-3 (1.5e-3 to 2.8e-3) |
| without norms (16 seeds)               | 7.0e-4 (3.4e-5 to 1.1e-3)    | 1.1e-3 (7.4e-4 to 1.4e-3)    | 1.9e-3 (1.4e-3 to 2.3e-3) |
| without norms, attention (16 seeds)    | 6.9e-5 (8.1e-11 to 1.6e-3)   | 1.0e-3 (7.0e-4 to 1.4e-3)    | 1.6e-3 (1.5e-3 to 2.4e-3) |
| without norms, attn, RoPE (16 seeds)   | 7.9e-11 (7.6e-11 to 7.9e-4)  | 1.7e-4 (1.2e-10 to 9.1e-4)   | 1.2e-3 (7.8e-4 to 1.4e-3) |
| norms x0.1 (16 seeds)                  | 2.5e-4 (0 to 6.5e-4)         | 1.3e-4 (0 to 5.2e-4)         | 1.2e-3 (6.6e-5 to 2.0e-3) |
| norms x10 (16 seeds)                   | 8.6e-4 (6.5e-4 to 2.6e-3)    | 1.3e-3 (9.4e-4 to 1.9e-3)    | 1.8e-3 (1.5e-3 to 2.4e-3) |
| float arm: largest of any seed and set | 8.9e-7                       | 1.3e-6                       | 8.2e-7                    |
| GPU against the unperturbed run        | 6.5e-4                       | 1.1e-3                       | 1.9e-3                    |

`ernie-0.3b-q4`, kl_max:

| Perturbed                              | first                        | prefill                     | decode                    |
| -------------------------------------- | ---------------------------- | --------------------------- | ------------------------- |
| RoPE                                   | 7.7e-4 (0 to 1.9e-3)         | 2.4e-3 (1.2e-3 to 3.8e-3)   | 7.7e-3 (5.3e-3 to 1.0e-2) |
| attention                              | 1.1e-3 (0 to 1.5e-3)         | 2.5e-3 (1.6e-3 to 4.4e-3)   | 7.5e-3 (5.8e-3 to 1.4e-2) |
| norms (16 seeds)                       | 1.3e-3 (5.4e-4 to 1.5e-3)    | 2.3e-3 (1.2e-3 to 3.5e-3)   | 8.5e-3 (5.8e-3 to 1.8e-2) |
| activations                            | 0 (0 to 1.6e-3)              | 1.5e-3 (0 to 2.5e-3)        | 5.4e-3 (4.0e-3 to 8.7e-3) |
| LM head                                | 1.3e-10 (1.3e-10 to 1.8e-10) | 7.8e-10 (2.4e-10 to 1.2e-9) | 0 (0 to 0)                |
| all five (32 seeds)                    | 1.4e-3 (8.3e-4 to 3.2e-3)    | 2.5e-3 (1.1e-3 to 4.3e-3)   | 9.2e-3 (5.1e-3 to 2.6e-2) |
| without norms (16 seeds)               | 1.4e-3 (6.8e-5 to 2.3e-3)    | 2.3e-3 (1.6e-3 to 3.7e-3)   | 8.9e-3 (5.0e-3 to 1.9e-2) |
| without norms, attention (16 seeds)    | 1.4e-4 (1.4e-10 to 3.2e-3)   | 2.3e-3 (1.2e-3 to 3.8e-3)   | 8.2e-3 (5.6e-3 to 1.1e-2) |
| without norms, attn, RoPE (16 seeds)   | 1.3e-10 (1.3e-10 to 1.6e-3)  | 3.5e-4 (2.4e-10 to 2.5e-3)  | 5.7e-3 (4.0e-3 to 8.7e-3) |
| norms x0.1 (16 seeds)                  | 4.9e-4 (0 to 1.3e-3)         | 2.7e-4 (0 to 1.6e-3)        | 6.2e-3 (5.0e-4 to 1.4e-2) |
| norms x10 (16 seeds)                   | 1.7e-3 (1.3e-3 to 5.2e-3)    | 2.5e-3 (1.8e-3 to 4.2e-3)   | 8.5e-3 (6.2e-3 to 1.7e-2) |
| float arm: largest of any seed and set | 1.8e-6                       | 6.1e-6                      | 5.3e-6                    |
| GPU against the unperturbed run        | 1.3e-3                       | 2.0e-3                      | 1.3e-2                    |

- The LM head's noise reaches no later op, and moves nothing to speak of.
- gemma3 embeddings are bit-equal to the emulation; ERNIE's differ in the sign
  of some zeros only. No noise is added to them.

**One row's noise.** All five families were also run with the noise on one row
of the prefill only, row 0 or row 1 (the prompt's position), sized from the
tap's figures for that row, 8 seeds each; a run holds every other row of each
perturbed tensor to its bits. Attention is bit-equal to the emulation on row 0
in both models, and so is ERNIE's RoPE, so those take no noise there. The KL at
positions 0 and 1 alone, as median (minimum to maximum), int8 arm:

| Model     | Noise on | position 0                 | position 1                |
| --------- | -------- | -------------------------- | ------------------------- |
| gemma3-1b | row 0    | 1.2e-3 (8.3e-4 to 2.4e-3)  | 3.4e-3 (2.4e-3 to 1.6e-2) |
| gemma3-1b | row 1    | 0                          | 4.3e-3 (1.9e-3 to 1.3e-2) |
| gemma3-1b | GPU      | 5.9e-4                     | 2.2e-2                    |
| ERNIE     | row 0    | 1.7e-5 (2.6e-11 to 1.7e-5) | 1.5e-3 (4.9e-4 to 1.5e-3) |
| ERNIE     | row 1    | 0                          | 1.4e-3 (5.8e-4 to 1.7e-3) |
| ERNIE     | GPU      | 1.7e-5                     | 1.3e-3                    |

The float arm's figures for the same noise are at most `1.3e-6`. So on gemma3 it
is position 1 that the GPU is far off at, not position 0, and noise on either
row 0 or row 1 alone reaches `1e-2` at position 1 (row 0 feeds row 1 through
attention; noise on row 1 cannot reach position 0).

**Where the emulated run parts from the GPU.** The same test compares the
emulated prefill, on its own inputs, with the GPU's captures of the same ops.
gemma3's embedding is bit-equal, and the first norm differs by a relative RMS of
`3.2e-7`. At the first int8 Linear that flips 7 of 12672 activation codes and no
scale, and the output differs by `3.7e-4`. Per layer, over the int8 Linears
(codes and scales that differ) and the worst unit's relative RMS difference. Q,
K and V read one input, so its codes and scales count three times; "RoPE out"
covers the query's RoPE only, since the key's is fused into the cache write:

| Model, layer | codes differ  | scales differ | Linear in | attention out | RoPE out | norm out |
| ------------ | ------------- | ------------- | --------- | ------------- | -------- | -------- |
| gemma3, 0    | 11233/137984  | 2593/4312     | 5.18e-03  | 1.27e-03      | 5.33e-04 | 4.61e-03 |
| gemma3, 1    | 48030/137984  | 4064/4312     | 1.81e-02  | 1.31e-02      | 8.59e-03 | 1.40e-02 |
| gemma3, 2    | 61424/137984  | 4170/4312     | 2.47e-02  | 1.70e-02      | 1.32e-02 | 2.10e-02 |
| gemma3, 4    | 82506/137984  | 4223/4312     | 3.63e-02  | 2.72e-02      | 1.74e-02 | 2.98e-02 |
| gemma3, 8    | 98914/137984  | 4270/4312     | 7.46e-02  | 5.27e-02      | 3.81e-02 | 8.63e-02 |
| gemma3, 13   | 108425/137984 | 4269/4312     | 8.18e-02  | 8.18e-02      | 6.64e-02 | 9.45e-02 |
| gemma3, 20   | 106922/137984 | 4256/4312     | 6.09e-02  | 6.09e-02      | 4.80e-02 | 7.03e-02 |
| gemma3, 25   | 98638/137984  | 4260/4312     | 6.79e-02  | 6.79e-02      | 4.71e-02 | 7.37e-02 |
| ERNIE, 0     | 5827/101376   | 945/3168      | 3.17e-03  | 3.91e-04      | 1.57e-04 | 1.45e-03 |
| ERNIE, 1     | 35354/101376  | 2370/3168     | 9.76e-03  | 7.89e-03      | 4.68e-03 | 9.76e-03 |
| ERNIE, 2     | 42495/101376  | 2588/3168     | 2.16e-02  | 1.79e-02      | 7.33e-03 | 1.35e-02 |
| ERNIE, 4     | 50111/101376  | 2769/3168     | 2.31e-02  | 2.31e-02      | 9.78e-03 | 1.88e-02 |
| ERNIE, 8     | 53132/101376  | 2764/3168     | 3.58e-02  | 3.58e-02      | 1.68e-02 | 2.26e-02 |
| ERNIE, 13    | 52198/101376  | 2859/3168     | 3.10e-02  | 3.10e-02      | 1.58e-02 | 2.20e-02 |
| ERNIE, 17    | 51629/101376  | 2892/3168     | 3.90e-02  | 3.90e-02      | 1.24e-02 | 1.54e-02 |

The difference is there from layer 0 and grows at the Linears and through the
layers, then holds level.

**What this shows.** With int8 Linears, noise of the size the tap measured moves
the emulated run by a KL of the same order as the GPU's distance, in all five
families together and in several alone (not in every one: attention alone stays
at 0 on gemma3's first rows, and activations alone stay at 0 in the median on
ERNIE's first rows). Removing one family at a time confirms no single family
carries the whole distance: on gemma3, even with norms, attention and RoPE
exact, activations alone still give a median `1.6e-3` on first and `2.1e-3` on
prefill; on ERNIE, removing norms, attention and RoPE drops first to `7.9e-11`
and prefill to `1.7e-4`, while decode stays at `1.2e-3`. Scaling norms by 0.1
drops gemma3's first median to `3.3e-5` (still `5.7e-3` max when a code flips),
while scaling by 10 saturates near the 1x level. With float Linears the same
noise gives, in the median over the seeds of each whole-run set, a KL about
three orders of magnitude smaller or more; the KL goes about as the square of
the logit change, so the logits move by less than that ratio. So the int8
quantizer amplifies these differences, far enough to produce the GPU's distance.

gemma3's first rows are the cell that fails, and there the GPU is farther than
the typical perturbed run: its kl_mean `1.1e-2` is reached by 3 of the 32 seeds
of all five families (median `3.6e-3`, largest `2.1e-2`). Its kl_max `2.2e-2` is
reached by 3 (median `6.0e-3`, largest `4.0e-2`). These are one observation, not
two: the first rows are two, position 1 carries almost all of the distance, so
kl_mean is about half of kl_max. Its prefill and decode figures, and ERNIE's,
lie inside the seeds' range (19 of 32 seeds reach ERNIE's first kl_max and
kl_mean).

**What it does not show.** That the GPU's distance does arise this way: the
noise is random and independent from element to element, the GPU's differences
are not. Nor was any one op shown to start it: the per-layer comparison is of a
whole run, so it cannot separate the norm's first difference from what RoPE,
attention and the activations add later. The float arm is not what the GPU runs.
Only prompt 0, the `gpu` configuration, two models and one card were measured,
and on one row only rows 0 and 1.

## The kernel inventory

[gpu-order-emulation](../../plan/gpu-order-emulation.md)'s slice S0c defines a
fully modelled phase by the list of every kernel the binding cells dispatch:
`ernie-0.3b-q4` decode and `gemma3-1b`'s first phase, each on `gpu` and
`gpu-ub32` over prompt 0. The precision log gives it: beside what each
classified op computed in, it counts every dispatch by graph, op index, op name
and kernel (`PhaseMath::dispatched`), and under the same key the dispatches of
the ops it does not classify (`PhaseMath::unclassified`). A dispatch under no op
of a phase is counted apart (`PrecisionReport::unplaced`): the decode replay's
`params_advance`, before the first op, and `id_log`, after the last, under the
open forward's phase, and likewise the `bw_sweep` that measures the cache size
when `attn_split.decode_gqa_heads` is `auto` and no size is known. So every
dispatch the recorder makes while the log is on is listed. An op is the one the
adapter opened: a kernel that does a fused op's work too is listed under it, and
a RoPE that writes the KV cache itself is listed as that `WriteKv`, among the
classified ops. The counts are of dispatches recorded: a replayed decode records
each forward the gate's forced run makes, and a chain that replays one recording
adds none. None of these counts changes a verdict, a score, a refusal or a cache
key.

`list_the_kernels_of_the_binding_cells`
(`crates/infr-llama/tests/gpu_kernel_inventory.rs`) makes the cells' runs
through the gate (`gate::evaluate_with`, so through the reference cache and the
replayed decode; it never sets `INFR_SEAM_REPLAY=0`), once per lane layout of
the int8 GEMV. Each layout pins both `mmv_mrow` parameters, above any setting,
environment variable or tuning file:

| Layout          | `mmv_mrow.o4_all_widths` | `mmv_mrow.o4_max_in_f` |
| --------------- | ------------------------ | ---------------------- |
| mixed           | `false`                  | its generic default    |
| all four-output | `true`                   | its generic default    |
| all two-output  | `false`                  | `0`                    |

The test prints which of them the device runs with nothing pinned (all
four-output on an integrated GPU), and fails when the user's tuning sets either
parameter, since that print would then not be the device's. It fails unless the
three layouts dispatched different `native_mmv_mrow` builds in decode. That is
not asked of the prefill: past 8 rows the GEMV takes its `_m16` build before
either parameter is read.

It also fails where a model or device is missing, where a run's rows could not
be scored or the run was not emulated, and where a report lacks what a replayed
run records, a `params_advance` in decode for every step among it. A watchdog
(`GATE_TIMEOUT`, credited with CPU reference compute) stops a hung layout. Run
it on one device at a time:

```text
INFR_DEV=Vulkan0 gatr job --what "kernel inventory" -- \
  cargo nextest run -p infr-llama --release --test gpu_kernel_inventory \
  --run-ignored all --test-threads 1 --no-capture
```

Per device, layout, run and phase it prints each kernel with its dispatch count
and the ops that dispatched it, `classified` or `unclassified`, the phase's
shadow class, the kernels under no op, and each run's `UNEXPECTED` shadow lines.
The run-level near-tie minimum, which one prompt cannot meet, is printed apart
as no verdict on the cell; the gate's own known-defect lines above the summary
still count it as `UNEXPECTED`. These lines cover the cells and prompt 0 only; a
device's default-tuning baseline is its full gate sweep
([Running it](../gpu-tolerance.md#running-it)).

**The list** (2026-12-23, RX 7900 XTX at `422446bf` and Raphael at the change
that landed as `a4b7e8cd`, RADV, Mesa 26.3.2). `gpu` and `gpu-ub32` dispatch the
same kernels in every cell, and both cards the same ones except in the prefill's
LM head. The last column is the
[gpu-order-emulation](../../plan/gpu-order-emulation.md) slice that models the
kernel; the binding phases are `ernie-0.3b-q4`'s decode and `gemma3-1b`'s first
token, which its prefill kernels compute.

| Kernels                                                                                                                                      | Cells and phases           | Slice      |
| -------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ---------- |
| `native_mmv_mrow_{q4k,q6k}_m16`                                                                                                              | both, prefill              | S1         |
| `native_mmv_mrow_{q5_0,q8_0}_m16`                                                                                                            | gemma3, prefill            | S1         |
| `native_mmv_mrow_{q4k,q6k}`: `_m4`, `_o4_m4` (`_packed_meta` on q4k)                                                                         | both, decode, by layout    | S1         |
| the same with `_res`                                                                                                                         | ERNIE, decode, by layout   | S1         |
| `native_mmv_mrow_{q5_0,q8_0}`: `_m4`, `_o4_m4`                                                                                               | gemma3, decode, by layout  | S1         |
| `quant_q8`                                                                                                                                   | both, prefill and decode   | S1         |
| `rmsnorm`                                                                                                                                    | both, prefill and decode   | S2b        |
| `qk_norm_rope`, `qk_norm_rope_bda`; `_dyn`, `_dyn_bda` in decode                                                                             | gemma3, prefill and decode | S2b        |
| `attn_kv_bda`; `attn_kv_dyn_bda` in decode                                                                                                   | both, prefill and decode   | S2c        |
| `silu_mul_fused`                                                                                                                             | ERNIE, prefill and decode  | S2d        |
| `gelu_mul_fused`                                                                                                                             | gemma3, prefill and decode | S2d        |
| XTX: `native_gemm_warp_q6k_n128_ag_bm16` (ERNIE), `native_gemm_warp_q8_0_n128_ag_bm16` (gemma3)                                              | prefill's LM head          | S3         |
| Raphael: `native_gemm_mmq_q6k_streamed` (ERNIE), `native_gemm_mmq_q8_0` (gemma3)                                                             | prefill's LM head          | S3         |
| `add`, `rope_f16`, `rope_f16_bda` and their `_dyn` twins                                                                                     | see the note               | order-free |
| `embed_gather_q6k`, `embed_gather_q8_0`, `store_f16_bda`, `store_f16_dyn_bda`, `copy_buffer`, the XTX's `store_f16`, `argmax_part`, `argmax` | both                       | order-free |
| `params_advance`, `id_log`                                                                                                                   | both, decode, under no op  | no float   |

`add` runs in both models' prefill and gemma3's decode (ERNIE's decode fuses it
into the `_res` GEMVs); `rope_f16*` runs in ERNIE only. RoPE's sine and cosine
are `rope_sincos`, not built-ins. The decode's LM head is an int8 GEMV above, so
S1 covers it. No fused-quantizer build and no split attention or combine ran.
Decode took the replay path in every run.

## Data-type offset report

Independent of any GPU or driver, `infr_llama::tolerance::offsets` measures the
inherent accuracy cost — the **offset** — of each canonical data-type class by
running the emulated CPU reference (`infr_cpu::CpuBackend::reference_emulating`)
along the f32 CPU reference's greedy tokens (and expert selections on MoE
models) and scoring it against the f32 CPU reference itself.

**Canonical data-type profiles** (`infr_cpu::emulation::DataTypeProfile`, built
via `Emulation::for_profile`; every profile keeps `Part::Router` and lone
`Op::MoeRoute` routers in f32 per S5i):

| Profile        | Linear emulation                                                      | Attention emulation             | KV cache & source rounding                  |
| -------------- | --------------------------------------------------------------------- | ------------------------------- | ------------------------------------------- |
| `f32`          | f32 activations, f32 weights (`LinearEmu::F32`)                       | `AttnEmu::F32`                  | default f16 KV, `Round::None` (exact `0.0`) |
| `f16-operand`  | f16 activations, f16 dense weights (f32 accumulation)                 | f16 Q and f16 P (`AttnEmu`)     | default f16 KV, `Round::None`               |
| `bf16-operand` | bf16 activations, bf16 dense weights (f32 accumulation)               | f16 Q                           | default f16 KV, `Round::None`               |
| `int8`         | 32-element block plain int8 (`Q8_PLAIN`, f16 scale, `MinSum::Stored`) | f16 Q                           | default f16 KV, `Round::None`               |
| `kv8`          | f32 compute (`LinearEmu::F32`)                                        | f16 Q, f16 K, f16 V (`AttnEmu`) | `q8_0`/`q8_0` KV, `kv_source = Round::F16`  |

FP8 is omitted until `infr_core::emulate` emulates FP8 operands
([`rdna4-matrix-units`](../../backlog/rdna4-matrix-units.md)).

**Depth-invariant per-data-type budgets**
(`infr_llama::tolerance::offsets::BUDGETS`): keyed strictly by
`(DataTypeProfile, OffsetPhase)` (`first`, `prefill`, `decode`), never by model,
device, or prompt depth. The exact same budget governs both the three short
prompts (`short`) and the frozen 16K prompt (`deep-16k`, `DEEP_DEPTH = 16384`),
so error that grows past budget at depth fails. Budgeted metrics follow
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md): `kl_max`,
`kl_mean`, zero top-1 disagreements above a fixed per-profile near-tie exemption
(in nats), and zero MoE routing flips above a fixed multiple of the uniform
expert share (`1 / n_experts`). Logit deviation, top-k cosine, and rank are not
budgeted.

| Profile        | Phase   | `kl_max` | `kl_mean` | `near_tie` (nats) | MoE `route_near_tie_share` |
| -------------- | ------- | -------- | --------- | ----------------- | -------------------------- |
| `f32`          | all     | `0.0`    | `0.0`     | `0.0`             | `0.0`                      |
| `f16-operand`  | first   | `2.5e-3` | `5.0e-4`  | `0.25`            | `0.25`                     |
| `f16-operand`  | prefill | `1.5e-2` | `5.0e-4`  | `0.25`            | `0.25`                     |
| `f16-operand`  | decode  | `1.5e-2` | `5.0e-4`  | `0.25`            | `0.25`                     |
| `bf16-operand` | first   | `5.0e-2` | `1.5e-2`  | `1.00`            | `0.50`                     |
| `bf16-operand` | prefill | `3.0e-1` | `2.0e-2`  | `1.00`            | `0.50`                     |
| `bf16-operand` | decode  | `3.0e-1` | `2.0e-2`  | `1.00`            | `0.50`                     |
| `int8`         | first   | `1.5`    | `2.5e-1`  | `2.50`            | `0.50`                     |
| `int8`         | prefill | `1.5`    | `1.5e-1`  | `2.50`            | `0.50`                     |
| `int8`         | decode  | `1.0`    | `1.0e-1`  | `2.50`            | `0.50`                     |
| `kv8`          | first   | `1.5e-1` | `5.0e-2`  | `2.50`            | `0.25`                     |
| `kv8`          | prefill | `2.5`    | `1.0e-1`  | `2.50`            | `0.25`                     |
| `kv8`          | decode  | `2.0`    | `1.0e-1`  | `2.50`            | `0.25`                     |

Budgets are anchored with ~2× headroom above the worst measured offsets across
the checked-in models (`Qwen3-0.6B-Q4_K_M.gguf` short + 16K,
`gemma-3-1b-it-Q4_K_M.gguf` short + 16K, `Qwen3-1.7B-Q4_K_M.gguf` short, and
`Bonsai-1.7B-Q1_0.gguf` short). `gemma-3-1b` sets the `f16-operand`
(`kl_max 6.50e-3`), `bf16-operand` (`1.23e-1`), and `int8` (`7.53e-1`,
`widest_miss 2.026` nats) ceilings; `Qwen3-1.7B` sets `kv8` prefill `kl_max`
(`1.14e0`) and `Qwen3-0.6B` sets `kv8` `widest_miss` (`1.627` nats).

**Generated report and CI verification.** The generated report lives at
`crates/infr-llama/src/tolerance/offsets.toml`. Its `[inputs]` section records
`schema_version`, `first_rows`, `n_decode`, `deep_depth`, `deep_tail`,
`prompts_digest` (SHA-256 over `PROMPTS`, `DEEP_TEXT_SHA256`, the scalar
constants, and every budget's near-tie margin), every profile's `fingerprint`
and sorted human-readable `spec` lines, and each included model's `FileIdentity`
(never local paths). Normal CI runs
(`crates/infr-llama/tests/tolerance_offsets.rs`, requiring no GPU and no
downloaded models) verify that:

- `checked_in_offset_report_matches_inputs_and_budgets`: the checked-in file
  matches every live input, covers the complete
  `(model, prompt, profile, phase)` matrix across both `short` and `deep-16k`,
  holds every `f32` row to exact `0.0`, and passes every budget.
- `offset_report_input_mismatch_is_refused`: stale `prompts_digest`, profile
  `fingerprint`/`spec`, schema constants, or missing rows are refused.
- `offset_over_budget_fails`: planted `kl_max`, `kl_mean`, top-1 disagreement,
  non-zero `f32`, near-tie mismatch, and MoE `route_flips` each fail.
- `synthetic_model_generates_deterministic_offset_report_within_budgets`: the
  generator runs end-to-end on synthetic quantized (`Q8_0`) and MoE models,
  producing byte-identical TOML across runs with non-zero finite offsets for
  every non-`f32` profile.

**Regenerating `offsets.toml`.** When prompts, the deep fixture, a profile's
emulation, or the near-tie margins change, regenerate the file with cached
models on disk (using `INFR_TOL_REFCACHE=on` to reuse/cache CPU references):

```bash
INFR_UPDATE_OFFSETS=1 INFR_TOL_REFCACHE=on gatr job -- \
  cargo nextest run -p infr-llama --release --test tolerance_offsets \
  --run-ignored all --no-capture -E 'test(=generate_tolerance_offsets)'
```
