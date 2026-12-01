# 23 — GPU tolerance bounds by data type, generated from the CPU

**Status:** in progress: S1 (the op-math report) is done, its inventory in
`docs/backlog.md` B-OPMATH-MIXED. Started after plan 21 (the CPU perf pass), as
the owner ordered on 2026-12-01; it comes before plan 22, whose per-format and
per-model precision work it feeds.

## Why

The GPU tolerance gate (`crates/infr-llama/src/tolerance/table.rs`: `TABLE` and
`DEEP_TABLE`, documented in `docs/gpu-tolerance.md`) holds every GPU run to a
per-model, per-class row whose bounds were fitted to whatever runs existed when
the row was set. Each new device or driver then reopens the question "is this a
bug, or does the row need refitting?", which is never a clean yes or no and
costs time that fixes nothing. On 2026-12-01 the RADV runs of the deep (16K)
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

## Gaps found since (2026-12-01)

- **The F32 class needs a floor.** It has no rounding to simulate, so its
  simulated distance is zero and "distance × margin" gives a zero bound. The
  floor must absorb what still differs between correct drivers: reduction order,
  contraction into fma, and the driver math plan 24 replaces.
- **The int8 simulation assumes the GPU's int8 codes are the CPU's.** Today the
  GPU quantizers' `round()` tie direction and their 2.5-ulp scale divides can
  differ; plan 24 S4 makes them the CPU's and comes before S2 here.

## Slices, in order

| #   | Slice                                                                                                                                                                                                                                                        | Verified by                                                                                      |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| S1  | Op-math report: tag every Vulkan dispatch with the data type it computed in where the kernel is chosen; per phase, the set of tags, the effective class and a `mixed` flag, on the run results and in the gate's and `infr tune check`'s output. Report only | a float run reports no int8; a known mixed config reports mixed; a planted mis-tag goes red      |
| S2  | CPU simulation of each class: f16 operand rounding and KV8 quantization beside the existing int8 activation simulation                                                                                                                                       | unit tests against hand-computed roundings; the simulation off is bit-identical to the reference |
| S3  | The bound generator: per model, prompt (short and 16K) and phase, the simulated distance per class, written to the generated bounds file with its inputs recorded                                                                                            | a test that the file matches its recorded inputs                                                 |
| S4  | Shadow pass: class verdicts beside today's rows on every device we have; every failure filed in the backlog as a ranked defect (by ratio over the bound, deep first, by device count, consistent paths before known mixed ones)                              | runs on the RX 7900 XTX, the Raphael iGPU (both drivers), the RX 9060 XT, the Xe1 and the MX550  |
| S5  | Known-defects list                                                                                                                                                                                                                                           | its staleness test                                                                               |
| S6  | Switch over: the class bounds become the gate; `TABLE`, `DEEP_TABLE` and their per-row fields go, a model registry replaces "which rows exist"; docs rewritten; planted bugs re-run on each device and still red                                             | the full gate, every planted bug red on every device                                             |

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
