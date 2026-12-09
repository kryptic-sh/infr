# 23 — GPU tolerance bounds by data type, generated from the CPU

**Status:** in progress: S1 (the precision report), S2 (the per-op precision
descriptor), S3a (the host roundings), S3b (the emulated reference's Linears,
MoE parts and KV stores), S3c1 (the min term against the stored block sum) and
S3c2 (attention and MLA) are done, S3d is done (its measurement taken on the RX
7900 XTX under RADV on 2026-12-07, `docs/backlog.md` B-EMULATION-S3B-GAPS) and
S4 is done (the CPU proving ground, `docs/internals/cpu-activations.md`). S1's
inventory in `docs/backlog.md` B-PRECISION-MIXED. Extended on 2026-12-06 with
per-op precision descriptors and an emulated CPU reference (below). **The
owner's order (2026-12-06): this plan lands before any work that measures
against tolerance**, so that work is judged by the new bounds: it is second in
the priority queue, after the rope refusal (shipped) and ahead of YaRN, Gemma 3
linear rope, Bonsai, Qwen3.8 and the optimisation items. It comes before plan
22, whose per-format and per-model precision work it feeds.

## Why

The GPU tolerance gate (`crates/infr-llama/src/tolerance/table.rs`: `TABLE` and
`DEEP_TABLE`, documented in `docs/testing/gpu-tolerance.md`) holds every GPU run
to a per-model, per-class row whose bounds were fitted to whatever runs existed
when the row was set. Each new device or driver then reopens the question "is
this a bug, or does the row need refitting?", which is never a clean yes or no
and costs time that fixes nothing. On 2026-12-01 the RADV runs of the deep (16K)
case did exactly that: two gemma-3 rows set from one driver's runs were crossed
by small, healthy values on another driver, while the Qwen3-0.6B KvQ8 row was
crossed by a real accuracy defect, and the rows alone could not tell them apart.

The owner's decisions (2026-12-01):

- The CPU stays the only reference. Nothing is anchored on llama.cpp, whose own
  accuracy is not established.
- Bounds follow the data type a kernel computes in, not the model or the device.
  A data type that is less accurate by nature (int8 activations) gets a looser
  bound than float; a kernel past its data type's bound is a kernel defect to
  fix, never a reason to move the bound.
- Mixing data types inside one phase (int8 and float Linears in one prefill or
  decode) is a known defect: those runs fail until each path computes in one
  data type. No "mixed" class and no bound that lets them pass.

## Design

**Classes by the math a run actually performed**, not by its configuration name:

| Class       | What it covers                                                                                  |
| ----------- | ----------------------------------------------------------------------------------------------- |
| F32         | f32 operands, f32 accumulation (`attn_nc_fa`, the fp32 GEMVs and GEMMs)                         |
| F16 operand | f16 or bf16 operands, f32 accumulation (the cooperative-matrix paths)                           |
| Int8        | activations quantized to 8 bits (MMQ / packed-dot GEMMs and GEMVs)                              |
| KV8         | K and V stored as q8_0 (an add-on to whichever compute class runs)                              |
| FP8         | FP8 operands or storage (RDNA4's `VK_EXT_shader_float8` kernels, being built: B-RDNA4-NEW-MATH) |

A phase (prefill, decode) is judged by its coarsest class (Int8 over F16 operand
over F32), with the KV format applied on top.

**Bounds generated from the CPU reference with the data type simulated.** For
each gated model, prompt and phase, the CPU reference runs once in f32 (the
reference, as today) and once per class with that class's rounding simulated
exactly as the GPU kernels apply it:

- Int8: activations quantized per 32-element block, as the GPU int8 kernels do
  (`infr_cpu::linear_tap`'s `ActSim` already simulates this).
- F16 operand: GEMM and attention operands rounded to f16 (to add).
- KV8: K and V quantized to q8_0 as they are written to the cache, from the same
  source values the GPU quantizes (to add).
- Attention's own inputs, whatever the class: every Vulkan attention kernel
  reads an f16 Q (the RoPE output is stored in f16) and the KV cache in its
  storage format, so even an `F32`-tagged attention rounds Q and K/V on the way
  in; the simulation rounds them the same way.
- bf16 operands have their own tag (`BF16-operand`: the opt-in bf16
  cooperative-matrix GEMM) and need their own rounding; the bf16-weight warptile
  GEMM computes in f16 operands and is `F16-operand`.
- FP8: the FP8 rounding of whatever the FP8 kernels store or multiply in FP8 (to
  add once those kernels exist).

The simulated run's distance from the f32 reference is that data type's inherent
error for that model and prompt. A GPU run's bound is that distance times one
fixed margin per metric, the same margin for every class. The figures are
written to a generated file by a tool; nobody edits them, and adding a device
never changes them. They change only when a model, a prompt or the simulation
changes. Because the simulated error is per model, a sensitive model (gemma-3's
activation outliers) gets its natural error and a quiet one (Qwen3) keeps a
tight bound, so the fine planted bugs stay caught.

**Metrics kept:** KL max and KL mean (with the `FIRST_ROWS` split kept as two
bounds per class: int8's first positions are about three times noisier), and
top-1 agreement with a fixed near-tie exemption. Logit deviation, cosine and
rank are dropped: they scale with the model and needed per-model fits. MoE
routing flips count only past a margin stated in units of the uniform share
(1/n_experts). The same bound applies at every depth: error that grows with
depth is a defect, not a looser deep row.

**Known defects:** a list keyed by configuration and the op report's mixing
signature, each entry naming its `docs/backlog.md` item. Open question for S5: a
routed-expert model's router is an f32 Linear, so every phase whose experts run
int8 reads as mixed by construction; S5 decides whether the router counts toward
`mixed`. A match is reported as "known, B-…" and does not block unrelated work;
a test fails any entry whose run no longer mixes or no longer fails, so entries
leave when the path is fixed.

## Extension (2026-12-06): per-op precision and an emulated reference

The owner asked for tolerance measured as offsets: how far each kernel's own
data types put it from the CPU reference. A review of the gates on 2026-12-06
found where today's rows are weak:

- **A regression inside the margin is invisible.** One device or configuration
  sets a row, so the others get up to about 19× headroom (Qwen3-1.7B's Int8 KL
  bound 0.16 was set by an `INFR_NO_COOPMAT=1` run at 7.99e-2; the Intel iGPU
  measures 8.55e-3).
- **Coarse rows catch only gross bugs:** the Int8 rows are "gross bugs only",
  gemma-3's rows are smoke checks, and planted bugs (c), (d) and (d1) are
  recorded misses.
- **Data-type changes are unnamed.** The GPU int8 quantizer stores its block
  scale and sum in f16 (`quant_q8.comp`), attention reads an f16 Q, coopmat
  attention stores scores in f16, and KvQ8 quantizes the f16 RoPE output on the
  GPU but f32 on the CPU; each moves a measurement inside "Float" or "Int8" with
  nothing naming why.
- **The existing simulation is too coarse:** `linear_tap::ActSim` uses an f32
  scale, is per dtype rather than per op, is a thread-local, and runs only for
  quantized-weight Linears.

**The design:**

1. **Each kernel declares its precision** where it is chosen (`Recorder::math`):
   activation rounding (none, f16, bf16, or int8 with its block size, f16 scale,
   rounding rule and variant), weight operand, accumulator, intermediate stores
   (S/P in f16, `store_f16`), attention inputs (f16 Q) and KV format. The
   precision report carries the graph and the op index in it, so a run reports
   the precision of every op. S2 built this (`docs/testing/gpu-tolerance.md`,
   "The precision report"): `infr_core::precision::Precision` per kernel of
   arithmetic, `Rounds` per dispatch that only rounds what it writes, the graph,
   the op index and the part of a routed-expert FFN on every tag, a conflict
   record for an op whose kernels declared two precisions in one run (S3 refuses
   to emulate it), and each dispatch held to the roundings that wrote the
   buffers it reads. **Metal records no precision**: a Metal run reports
   `precision: None`, and S3 and S7 treat that as no emulation, keeping today's
   rows for it (`docs/backlog.md` B-METAL-PRECISION).
2. **The CPU reference emulates it per op**, keyed by graph and op index from
   the GPU run's report. The int8 emulation is the GPU quantizer with a
   correctly rounded division and ties to even (f16 `dact`/`sact`,
   `f16_read_ceil`, the HI/LO variants). Every divide that sets a scale or a
   reciprocal in the shaders is `exact_div` (plan 24, 2026-12-08), correctly
   rounded like the emulation's, so the GPU's scales and codes equal the
   emulation's (`quant_emulation_parity.rs` holds them to equality).
3. **Two measurements:**
   - **GPU against the emulated reference.** Per op this is gated near-ulp and
     catches kernel bugs that hide inside today's wide rows. Per whole model it
     is not near-ulp (a last-bit difference flips quantizer codes and expert
     choices, and flips grow with depth), so it is bounded by the emulated
     reference's own noise floor times a fixed multiple, the general form of the
     path-precision floor decided for the 2-bit KV cache on 2026-12-06
     (`B-PQ2_0M-BOUNDS`).
   - **The emulated reference against the f32 reference:** the offset, the
     accuracy cost of each data type, reported per op, model and path.
4. **Offsets have a budget per data type**, anchored on the f32 reference.
   Without one, any precision downgrade would arrive with its own emulation and
   pass. The rule that a mixed phase fails stays.
5. **The CPU fast paths use the same mechanism.** CPU production int8 against
   the reference emulating its quantizer is near-ulp per op (3.3e-7 measured,
   `docs/internals/cpu-activations.md`) and fully deterministic at model level,
   so the machinery is proven there first, in CI, without a GPU.

**What it cannot capture:** summation order (inside a GEMM or GEMV and its
split-K partition, the open Bonsai first-row question; the subgroup sums behind
a quantizer's `sact` and a softmax's row sum), shared-memory reductions, fma
contraction, driver transcendentals and divisions, f16 overflow and flushed
subnormals in coopmat GEMMs, the order of a flash kernel's online-softmax
rescale, fused ops that do not declare their intermediate precision
(`QkNormRope`'s inside), and the RX 7900 XTX's cooperative-matrix GEMMs pulling
a negative activation times a zero weight one f32 step toward −∞
(`docs/backlog.md` B-COOPMAT-F16-RTZ): an emulation that rounds the operands
exactly still differs from that path by this bias, and whether to model it waits
on a measurement of its effect.

**Risks:** an emulator that shares a bug with the kernel (mitigated by the f32
anchor, emulators written from the spec, and known-answer tests); a kernel whose
precision changes while its descriptor does not (S4's per-op near-ulp test makes
that fail); the CPU cost of a reference run per precision profile (the refcache
key gains the profile).

### S3, the emulated reference, in four slices (2026-12-06)

- **Graph shape.** The CPU and the GPU do not run the same graph: Vulkan fuses
  QKV and gate/up (`fuse_qkv_decision`, `fuse_gu_decision` on `combined_gu`),
  the CPU does not, so a GPU op index names another op on the CPU. A GPU forced
  run returns the graph shape it ran (`combined_gu` and the prefill chunk
  height) beside its precision report, and the emulated CPU run builds that
  shape through the same `forced_run`. Every classified CPU op must find its
  `(phase, graph, op, part)` in the report under the same op name, or the run is
  refused loudly.
- **Where it runs.** The pure transforms live in `infr_core::emulate`, where the
  CPU backend and the GPU parity tests both reach them. The CPU backend gains a
  reference mode that emulates (`CpuBackend::reference_emulating`), at the spot
  the reference `Op::Linear` arm took `linear_tap::ActSim` before it, reusing
  the CPU's weight decode, dots, attention and `kvquant`; it keys lookups by the
  phase the runner sets (`Backend::op_phase`), since a prefill and a decode
  graph can share a graph id.
- **Selection.** `Emulation::from_report` builds the table from a GPU run's
  report. It refuses a run whose report is `None` (Metal: no emulation, today's
  rows), a run with any conflicted op (the short last chunk of a ub32 prefill:
  the whole run is refused, since everything after the op depends on it), and a
  graph-shape mismatch. The reference cache key gains the table's hash.
- **Transforms.** Activations rounded to f16 or bf16; the GPU int8 quantizers
  bit for bit (block or row, plain, outlier, two-code, the fused GEMV's f32
  scale), with the dot taken per block against the stored scale, and a
  min-carrying weight's term against the stored `sact` where the kernel reads
  it; weights rounded to the operand type unless exact; a KV store's source
  rounded before `kvquant` quantizes it; attention's Q, its K and V (f16 when
  read `F16Inline` or from a `KvDequantF16` scratch), its f16 scores and its f16
  probabilities. `ActSim` becomes a candidate-quantizer kind inside the
  emulation and its thread-local goes.

| #    | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Verified by                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S3a  | `infr_core::emulate`: f16/bf16 rounding, `f16_ceil`/`f16_read_ceil`, every GPU int8 quantizer. Pure functions, no integration. **Done.**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | hand-computed known answers; the GPU's `quant_q8` (plain, outlier, two-code) and `quant_q8_row` outputs equal the emulation on Vulkan0, sums within a reordered sum's rounding; the fused GEMV's quantizer writes no output of its own, so S5's per-kernel test holds it                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| S3b  | The table and its refusals, graph-shape pinning, the CPU reference emulating Linear (float weights too), MoE parts and `WriteKv`; `ActSim` folded in, `cpu_act_quant` migrated; `quant_kv` codes held to `kvquant` on the f16-rounded source. **Done** (`docs/backlog.md`, B-EMULATION-S3B-GAPS, says what it leaves)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | emulation off and an all-F32 table bit-identical to today's reference; the fused-shape reference bit-identical to the unfused one; a planted descriptor flip moves the output                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| S3c1 | The min term against `sact`: `Weight::Int8Codes { min: MinSum }`, `Stored` for every int8 kernel whatever its format, `Quantized::min_sum`, and the emulated Linear and MoE arms adding each block's minimum times the stored sum less the decoded one. **Done** (`docs/backlog.md`, B-EMULATION-S3B-GAPS, says what it leaves)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | known answers; `Stored` against `None` moves the output, dense and per MoE part, and runs a split gate/up of two formats; `int8_min_sum_parity` on Vulkan0: the declared source is closer to the GPU than the decoded sum                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| S3c2 | Attention and MLA. Q rounded to f16; K and V to f16 when read `F16Inline` or from an f16 scratch the op itself wrote (`KvDequantF16`, or `Rounds::F16`, the cast of an f32 cache), with mixed K/V formats refused since the scratch's side is not filed; `attn_qk`/`attn_qk_warp`'s Q scaled then rounded to f16 again, f16 scores and normalised f16 P (`ATTN_SPLIT_F16`); the flash kernels' f16 P against each 64-key block's running max with the row sum over unrounded P (`attn_flash_softmax.glsl`). Two descriptor fields: `kv_tile` (from `FLASH_KV_TILE`, with a shader scan that every kernel including `attn_flash_softmax.glsl` has that block width) and `q_scaled`. MLA and `attn.comp` declare all f32 and need nothing; another declaration there is refused. Not reproduced: split-K boundaries (the running max restarts per split), `exp` and the reciprocal. The tiled path lives in its own `infr-cpu` module, not in `lib.rs`. **Done** (`docs/backlog.md`, B-EMULATION-S3B-GAPS, says what it leaves) | known answers for a two-block online row; each rounding's planted flip moves the output; F32 attention bit-identical; on Vulkan0 a ≥64-token prompt (flash) and gemma-3-1b (nonfa) measured                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| S3d  | The seam and the gate: an emulated reference from a GPU run's report, the reference cache key, and a measurement on Qwen3-0.6B and gemma-3-1b of emulated-vs-GPU against f32-vs-GPU, raw figures recorded. **Done**; the measurement was taken on the RX 7900 XTX under RADV on 2026-12-07 (`docs/backlog.md`, B-EMULATION-S3B-GAPS, has the figures). Built: `Emulation::from_report` and `forced_logits_emulated` (S3b); the cache key (`Emulation::fingerprint` and the graph shape, `Oracle::run_emulated`); `Reference::emulated_outcome` and `gate::Comparison::emulated`, which log the emulated distance beside the f32 one for every `check_cached` run, report only. Left for S7 and S9: a verdict or bound on the emulated distance                                                                                                                                                                                                                                                                                | the recorded figures; the XTX coopmat bias named beside them. Built and held by CPU tests: another table or graph shape misses the cache and an equal table hits; an f32 table scores as the reference and an f16 one moves the distance; no report, a conflicted report and a deep case are `NotEmulated` with the verdict unchanged; an op the table refuses is `NotEmulated` while a cache `verify` mismatch fails the run. The call from `evaluate_with` into the emulated reference took the `Scored` arm on the GPU run of 2026-12-07 (a CPU-only run has no report, so no CPU test reaches it). The measurement: the gate's log on Vulkan0 for Qwen3-0.6B and gemma-3-1b (figures in B-EMULATION-S3B-GAPS) |

## Gaps found since (2026-12-01)

- **The F32 class needs a floor.** It has no rounding to simulate, so its
  simulated distance is zero and "distance × margin" gives a zero bound. The
  floor must absorb what still differs between correct drivers: reduction order,
  contraction into fma, and the driver's own math (plan 24).
- **The int8 simulation assumes the GPU's int8 codes are the CPU's.** They are
  on the devices tested: the scale and reciprocal divides are `exact_div` and
  `roundEven` is exact (plan 24, 2026-12-08), and the parity tests hold the
  codes and scales to equality. A device whose multiplies and adds round
  differently from the host's would break that, and those tests would say so.

### S5, the per-op GPU gate, in sub-slices (planned 2026-12-09)

**The table.** `crates/infr-vulkan/src/precision_table.rs`, test-only, is a
second, independent statement of what each kernel computes in; production keeps
declaring at the dispatch site (`Recorder::math`, `rounds`). A row is a family
of build output stems (the names `built_kernel_names()` returns and
`DispatchTag::kernel` carries): `Exact`, `Prefix` or a set. Each row has the
kernel's compute unit (`Coopmat`, `Int8Coopmat`, `Fp8Coopmat`, `CoopVec`,
`Bf16Dot`, `Fma`, `Dp4a`, `Scalar`, or none for a kernel that only moves data),
the set of `Precision` descriptors it may run under, the narrow stores it makes,
and exactly one of a harness case or a reason (a reason that is a gap names its
backlog id).

**The per-kernel bound.** The GPU kernel runs on its own inputs, and the
reference is f64 over the operands rounded as the dispatch tag's descriptor says
(`infr_core::emulate`). An int8 case uploads the host quantizer's codes, so the
GEMM is held apart from the quantizer, which `quant_emulation_parity` already
holds to equality. Each output is held to `2·γ(k)·Σ|t_i|` (Higham's γ, the rule
`quant_emulation_parity` uses, any summation order against any other), plus one
ulp of the emulated value where the kernel stores narrow, plus the Vulkan spec's
ulp for a transcendental. A second check holds the RMS of the error in units of
`u·Σ|t_i|` to at most `RMS_MULTIPLE` (`infr_testkit::bound`) times a floor: the
same RMS measured for a host f32 sum of the same rounded products taken in the
kernel's own reduction order (sequential, a lane tree, or the bf16 dot's
pairing). The worst-case bound is loose by about √k and would not see a dropped
rounding or a bias; a fixed absolute limit would fail a correct sequential
kernel and miss a 20-fold regression in a tree-reducing one, which is why the
floor follows the kernel's order (decided 2026-12-09 in S5d). A kernel with a
narrow store is held by the worst-case bound alone, since one ulp of slack hides
f32 accumulation error. Cases keep k at 512 or under, with one long case.

**The XTX's cooperative-matrix GEMMs** measure 4 to 12 times their sequential
floor at k = 512 and 4096 (S5d, 2026-12-09), with a mean near zero. The owner
decided on 2026-12-09 to model that unit's accumulate rounding in the emulation
and hold the coopmat kernels to their own emulation, not to give the class a
wider multiple. S5d2 did: RDNA3's WMMA accumulate (`Order::CoopmatRdna3`,
`coopmat_rdna3_dot` in `kernel_precision.rs`) is the floor of a coopmat case on
an `AmdRdna3` device, at the same `RMS_MULTIPLE`; any other coopmat device keeps
the sequential placeholder and prints that its unit is unmodelled.

**The source guards.** The shader scan classifies each stem's compute unit from
its source and defines (cooperative-matrix calls, `dotPacked4x8`), and the row
must agree. A row whose descriptor says f32 activations on a coopmat kernel
fails. Each row stores the precision-bearing tokens of its stems (the narrow
types, casts to them, `precise`, `exact_div`, literal tile widths), and a test
recomputes them from the preprocessed source and fails with the diff. The tokens
are stored as a list, not a hash, so a change reads as a diff and nothing in the
repository is a digest.

| #    | Sub-slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Needs                                | Verified by                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S5a  | **Done.** The table's types and `precision_table.rs` with a reason on every stem; `every_built_kernel_has_a_row` over the built `.spv` stems, failing on an unmatched stem, a row matching nothing, and a row with both or neither of a case and a reason                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | CPU                                  | each of the three planted faults goes red; the stem count is asserted non-trivial                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| S5b  | **Done** (the scan runs `glslc -E` at test time). The shader scan that derives each stem's compute unit, the rule tying it to the allowed descriptors, and the check of a dispatch tag against its row                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | CPU                                  | an f32 row on a coopmat stem fails; a coopmat shader whose row says `Fma` fails; a synthetic tag (coopmat kernel, f32 activations) fails                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| S5c  | **Done.** The stored precision tokens per stem and the check that recomputes them                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | CPU                                  | an edited copy of a shader (`float` to `float16_t` on the accumulator) fails with the token diff                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| S5d  | **Done.** The harness (`src/kernel_precision.rs`, in-crate so it can read the test-only table), the bound and the RMS check; the float GEMM and GEMV families and the f16-operand coopmat tile. Replaces the mirrors in `kq_fma_gemv.rs`, `nc_gemm_parity.rs` and `KQ_FMA_BOUND`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | GPU: RX 7900 XTX first (f16 coopmat) | an f16 store planted in a copy of an f32 kernel and a dropped K slice exceed the bound; every case asserts the dispatched stem                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| S5d2 | **Done** (2026-12-09). The RX 7900 XTX's cooperative-matrix accumulate, fitted bit for bit and emulated as `Order::CoopmatRdna3` (`coopmat_rdna3_dot`, split-K included); the coopmat cases on an `AmdRdna3` device are held to it at the same `RMS_MULTIPLE`, and `measure_reduction_orders` runs it on the coopmat stems. What is untested is in `B-XTX-COOPMAT-ACCUM-NOISE`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | GPU: RX 7900 XTX                     | the coopmat cases pass against the modelled rounding and still fail against plain f32 accumulation; a planted round-to-nearest model fails on the XTX. Met on Vulkan0: every coopmat case sits at 1.00x its emulation's floor, where its RMS is 4.0 to 11.6 times the sequential f32 floor, except the split-K case at 1.5 times, which would pass against plain f32 accumulation: that case is held to the unit by `measure_reduction_orders` (bit for bit), not by the RMS. `a_planted_round_to_nearest_model_disagrees_with_the_rdna3_coopmat_unit` gates the plain f32 model of `gemm_proj` at `MIN_COOPMAT_RNE_DISAGREEMENT_PERCENT` (7964 of 8192 outputs differ, on the GPU and in its host margin test) |
| S5e  | **Done** (2026-12-09). The int8 families (`src/kernel_precision/int8.rs`): the dp4a GEMVs (`native_mmv_mrow`, both builds, 1 to 8 rows), the dense `mmq` GEMM, the dp4a K-quant GEMM and the RDNA3 int8 coopmat GEMM (both tiles), over Q4_0, Q8_0, Q4_K and Q6_K, on activations the plain quantizer leaves as they are. The bound is `γ` of the per-block leaves (the integer dots are exact; the scale multiplies and the accumulate across blocks round), the floor each kernel's own term and lane order, measured: RADV adds the minimum term after the scaled dot, not as written. Replaces the decomposition mirrors for those formats in `kq_gemm_tests.rs` (except on RDNA4) and `mmv_mrow_legacy_formats.rs`; what is left is in `B-S5E-LEFT`, including the runs owed on Xe-LP and the MX550, where the int8 tier failed before, and the GEMV's unmodelled reductions on subgroups narrower than 32 (`part4`) | GPU                                  | a wrong activation scale and a swapped block order exceed the bound. Met on Vulkan0 (RX 7900 XTX, all four families, 62 cases) and Vulkan1 (Raphael iGPU, 46 cases; no int8 coopmat there, printed as skipped): every case asserts its dispatched stem and passes, worst 0.178 of its bound, RMS at most 1.005 times its floor. The planted wrong scale lands at 641010 times the bound and the swapped blocks at 1780633 times, on the GPU on both devices, while the same outputs pass against the inputs they ran on. `measure_reduction_orders`' int8 classes, the Q4_K minimum term among them, match the modelled order bit for bit on both devices. Not run: Xe-LP, the MX550 and RDNA4                  |
| S5f  | Attention: decode partial and combine, flash, nc_fa, MLA. Replaces `host_attention` and `mla_ref`; the online-softmax rescale's bound is derived here                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | GPU                                  | a dropped f16 P rounding, a wrong KV tile and a missing Q scale exceed the bound                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| S5g  | Norms, activations, rope, softcap, argmax and plumbing, with the spec's ulp. Replaces `layernorm_ref`, `softmax_ref` and `logits_tail.rs`'s bound                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | GPU                                  | `rsqrt` replaced by `1/sqrt` in a copy exceeds the spec ulp                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| S5h  | MoE routing and accumulate, EXL3 and the recurrent ops. Replaces `moe_ref` and the MoE width mirror                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | GPU                                  | as above; no reason in the table is a gap without a backlog id                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| S5i  | The router question (below) and its tests; S5 marked done                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | CPU and one GPU run                  | an int8-expert phase with an f32 router is not mixed; an f32 dense Linear in an int8 phase still is; a router declared int8 conflicts                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

Every GPU sub-slice checks its families on the RX 7900 XTX (f16 coopmat), the
Raphael iGPU (no coopmat, so the fma tier), and the Xe-LP and MX550 (the other
two vendors, on the second machine). A coopmat case on a device without
cooperative matrices skips with its reason printed and listed, never passes
silently. A migrated test deletes its host reference and its bound in the same
change; a test whose subject is not precision (a pager, bit identity, thread
counts) keeps its own check.

**The router question, recommended answer (decided in S5i).** The router is an
f32 part by declaration: `mixed` is judged over the parts that carry the phase's
activations (dense Linears and expert GEMMs), and a part is exempt only where
its row marks it the router, its kernel allows only f32 activations with f32
weights, and its `OpRole` is the router's. That keeps "mixing data types inside
one phase is a defect" and puts the one deliberate exception in the table, not
in a flag. The alternative, counting the router and naming it per model in the
known-defects list, makes every routed model a permanent entry.

**Known risks.** At large k, γ(k) nears half an f16 ulp, which is why the RMS
check exists and why cases keep k small. The XTX's coopmat GEMMs pull a negative
activation times a zero weight one f32 step toward −∞ (the bias under S3,
above), so their RMS ratio may read above 1; the coopmat rows carry that as a
measured, stated bias note rather than a looser constant for everyone. The flash
kernels' online rescale is not a plain sum, so S5f derives its bound before
using it. A refactor that renames a type alias moves many stems' tokens at once,
which the diff message makes reviewable.

## Slices, in order

| #   | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Verified by                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S1  | Precision report: every Vulkan dispatch tagged with the data type it computed in; per phase the tags, effective class and `mixed` flag. Report only. **Done.**                                                                                                                                                                                                                                                                                                              | a float run reports no int8; a known mixed config reports mixed; a planted mis-tag goes red                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| S2  | Per-op precision descriptor in `infr_core::precision` (activation rounding, weight operand, accumulator, stores, attention inputs, KV format) and the op index in the dispatch tag. **Done.**                                                                                                                                                                                                                                                                               | a planted mis-tag goes red; the `untagged` lint covers the descriptor                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| S3  | CPU emulation per op in reference mode, in four slices (S3a to S3d, above): f16 / bf16 operands, the exact GPU int8 quantizer, f16 Q, KV rounding before quantizing, attention S/P; replaces the thread-local `ActSim`                                                                                                                                                                                                                                                      | per slice, above                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| S4  | CPU proving ground in CI: CPU production int8 against the reference emulating it, on a synthetic quantized model. **Done** 2026-12-08: `Emulation::cpu_production_int8`, `ActSim::CPU_Q8` and `CPU_Q8_32`, and the tests from `production_int8_is_the_same_bits_at_every_thread_count_and_simd_tier` on in `crates/infr-llama/tests/cpu_emulation.rs`; figures in `docs/internals/cpu-activations.md`                                                                       | Q4_K and Q6_K production from the emulated reference 4.9e-4 to 1.2e-3 against 3.0 to 1.9e3 from f32 (2.5e3 times or more), within a bound of 1.1e-2 to 1.6e-2 (a measured per-op figure times the Linear count); four different quantizers run in the reference mode as proxies for a production bug (not edits to production) are 4.4 to 10 from the emulation, over its bound by 265 to 630, and inside a stand-in for a table row by the gate's own logit deviation; production bit-identical over 4 thread counts and every host SIMD tier |
| S5  | Per-op GPU gate: a kernel → descriptor table, each GPU kernel held near-ulp to its emulation on its own inputs, and a test that every kernel has a case; replaces the ad hoc host mirrors (in nine sub-slices, S5a to S5i, above)                                                                                                                                                                                                                                           | a kernel declared F32 that runs coopmat fails; a shader precision change without a descriptor change fails                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| S6  | Offset report per model, prompt (short and 16K), phase and data type, written to a generated file with its inputs recorded, and checked against per-data-type budgets                                                                                                                                                                                                                                                                                                       | a test that the file matches its inputs; an offset over budget fails                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| S7  | Shadow whole-model gate: GPU against the emulated reference, bound = emulated noise floor × a fixed multiple, beside today's rows on every device; every failure filed as a ranked defect; it also gates YaRN's float runs, which are report-only until then (`docs/backlog.md`, B-YARN-REPORT-ONLY)                                                                                                                                                                        | runs on the RX 7900 XTX, the Raphael iGPU (both drivers), the RX 9060 XT, the Xe1 and the MX550                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| S8  | Known-defects list                                                                                                                                                                                                                                                                                                                                                                                                                                                          | its staleness test                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| S9  | Switch over: the new gate replaces `TABLE` and `DEEP_TABLE`; a model registry replaces "which rows exist"; docs rewritten; planted bugs re-run on each device and still red                                                                                                                                                                                                                                                                                                 | the full gate, every planted bug red on every device                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| S10 | Remove the old accuracy workarounds (owner's direction, 2026-12-09; the list is `docs/backlog.md`, B-ACCURACY-HACKS-AFTER-PLAN-23). Removal is the default: each goes once its kernel passes its own bound without it (the S5 case, or S7 for what no case reaches), with an A/B for the speed at shallow and deep cells; one is kept only where its kernel fails its own bound without it. Each is judged as soon as the sub-slice covering its kernel lands, not after S9 |

S7 needs the other machines; the slices before it run here. Work that measures
against tolerance and lands before S9 is judged by the shadow gate as well as
today's rows.

## Expected findings (to confirm in S4)

- Qwen3-0.6B KvQ8 at depth (KL 0.189 on the Raphael iGPU under RADV, 0.073 on
  the RX 7900 XTX): likely the GPU quantizing the f16 RoPE output where the CPU
  quantizes f32; S2's simulation decides.
- Mixed configurations on by default: `gemv.kq_fma` decode on devices without an
  accelerated int8 dot, the RX 9060 XT RADV Q4_K float-decode row, possibly the
  RDNA4 Windows int8 cooperative-matrix row; `gemm.kq_fma` with int8 arms when
  forced. On the RX 9060 XT under RADV the `gpu` (Int8) prefill equals the float
  prefill, so int8 prefill may never run there.

## Not in this plan

- Choosing which data type each op, format or model should use: plan 22.
- Fixing the defects S4 files: GPU kernel work, after S4 lists them.
