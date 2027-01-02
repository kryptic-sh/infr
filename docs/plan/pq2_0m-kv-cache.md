# The `PQ2_0M` KV cache

**Status:** planned. Owner, 2026-12-13: "Schedule the PQ2_0M work after the
accuracy fixes." Code slices start only once the accuracy fixes are done: the
shadow-gate switch-over ([computed-limits](computed-limits.md) Step 3,
[tolerance-by-data-type](tolerance-by-data-type.md) S8 is already done), and the
cells in [`shadow-gate-findings`](../backlog/shadow-gate-findings.md) are fixed
or entered as known defects. Until then this plan is read, not built. S0 below
is a measurement and may run earlier only if the owner says so.

Closes S6 of the Bonsai support plan (closed 2026-12-15, its record
`docs/models/bonsai.md`).

## Waiting on the owner

- **The rule for the bound** (S2, which does not land before the answer). The
  ruling of 2026-12-06, the model's Float row plus 4 times the CPU reference's
  floor, needs hand-set rows, and the switch-over ends those. Proposed: the
  shadow gate's bound, the emulated noise floor times the fixed multiple.
- **Metal** (S4, decided after S2): build a write and a read for `pq2_0m`, or
  keep refusing it and say why in the docs.
- **The parked branch** `xtx-win/s6-pq2_0m-kv-parked`: may it be deleted when
  the plan ships?

Two more come up only on a result: what to do for `qwen3` if S0 shows
Bonsai-1.7B garbling too (refuse, warn, or leave it as the fork behaves), and
each known defect or `NotEmulated` case that S2 would need.

## Goal

`infr` stores the KV cache as `PQ2_0M` (`kv.type_k` / `kv.type_v` = `"pq2_0m"`),
the 2-bit KV format the Prism ML fork offers for Bonsai models, on the CPU and
Vulkan, with a tolerance bound that can fail, and with Metal either running it
or refusing it on purpose. Accuracy comes first: a speed slice (S5) lands only
within the bound.

## What the fork does

Read from `ref/llama.cpp-bonsai` (branch `prism`, `ba8becb`) on 2026-12-13, by
grep for `pq2_0m` under `ggml/src`:

- **CPU:** the type and its codec (`ggml-quants.c`, `ggml-cpu`).
- **CUDA:** conversion, set-rows, and flash-attention vec instances for `pq2_0m`
  against f16, bf16, q4_0, q4_1, q5_0, q5_1, q8_0 and `pq2_0m`.
- **Vulkan:** `dequant_pq2_0m.comp`, `copy_to_quant.comp` and
  `flash_attn_dequant.glsl`.
- **Metal:** refused. `ggml-metal-device.m` excludes the type in two places (no
  mat-mul kernel, no `kernel_get_rows_pq2_0m`).
- **SYCL:** no hit.

The format is `PQ2_0M` (type id 145; `m + q·d`, 128-element blocks, 36 B), per
`docs/models/bonsai.md`. The fork rotates every quantized KV side by an
orthonormal Sylvester Hadamard matrix when the head width is a multiple of 64
(`attn_rot_k` / `attn_rot_v` in `llama-kv-cache.cpp`). infr rotates only a
session that names pq2_0m; widening that is
[`kv-hadamard-rotation`](../backlog/kv-hadamard-rotation.md), an accuracy lever
outside this plan. The fork's full rule is in
[`models/bonsai.md`](../models/bonsai.md), "The fork's KV rotation".

## What already exists

The remote branch `origin/xtx-win/s6-pq2_0m-kv-parked` holds three commits on
top of an old `main`: `5f00a01c` (the slice), `15671b8f` (review round 2, WIP)
and `cbba26b7` (temporary `INFR_DIAG_*` diagnostics, to be dropped). Its changes
to `tolerance/gate.rs` now belong in `tolerance/gate/configs.rs` and
`gate/runs.rs`. The branch's Bonsai S6 text and its backlog entries are the
evidence; read them there, this plan only points at them. Its figures were taken
on Windows with the AMD proprietary driver 2.0.353 (the RX 7900 XTX as
`Vulkan0`, the integrated RDNA2 GPU as `Vulkan1`).

What the branch built, from its Bonsai S6:

- `DType::Pq2_0m`, the CPU codec in `kvquant`, the Vulkan write (`quant_kv.comp`
  with the `dequant_kv_f16` prepass, under `FMT_PQ2_0M`), and a refusal on Metal
  and on DeepSeek models.
- The codec is the fork's, bit for bit
  (`pq2_0m_matches_the_bonsai_fork_on_real_values`).
- The attention rotation, `infr_llama::seam::attn_rot`, one `Op::Hadamard` per
  site, per layer at its own head width. Held by
  `pq2_0m_rotates_each_layer_at_its_own_head_width`, which goes red with the
  rotation off.
- Against the fork on Ternary-Bonsai-2-2B (`Q2_0`), KL from the fork's pq2_0m
  row: 6.07e-4 on the CPU, 5.87e-4 on the RX 7900 XTX, 1.16e-4 on the iGPU,
  under a ceiling of 1.11e-3.
- The same check on Qwen3.5-0.8B (`Q4_K_M`): 0.196 on the CPU, 0.075 on the RX
  7900 XTX, 0.921 on the iGPU, against a ceiling of 0.404. The iGPU fails it,
  and a last-bit change before the cache write moves the CPU's own row about as
  far, so the test runs on Ternary-Bonsai-2-2B only (the owner, 2026-12-06;
  `B-PQ2_0M-BOUNDS`).
- Two backends at the same cache agree op for op
  (`pq2_0m_rotated_attention_vulkan_tracks_cpu`, within 1.1e-3).

What is not done, from the branch: the tolerance rows, the gemma4 two-width
Vulkan defect, and Metal.

**The branch is old.** On 2026-12-13, `origin/main` is 348 commits ahead of its
merge base. The branch changed 609 lines of
`crates/infr-llama/src/seam/runner.rs` and 294 of `seam/mod.rs` (changed lines,
from `git diff --stat`), and `main` has 30 commits on each of those files since,
so S1 is a port, not a rebase. The tolerance code moved far
(`tolerance/shadow.rs`, `known_defects.rs` and `offsets.rs` are new on `main`),
`docs/gpu-tolerance.md` is now `docs/testing/gpu-tolerance.md`, `docs/metal.md`
is now `docs/backends/metal.md`, and `quant_kv.comp` changed on `main`.

## Open problems

Backlog entries that exist only on the branch's `docs/backlog.md`. **S1 brings
them onto `main`** with the parked work, since they are part of it; this plan
does not copy them:

- `B-PQ2_0M-QWEN3-K`: a pq2_0m K cache garbles Qwen3-0.6B, in the fork too.
- `B-PQ2_0M-VULKAN-TWO-WIDTHS`: gemma4's rotated pq2_0m is wrong on Vulkan when
  both layer kinds rotate.
- `B-PQ2_0M-BOUNDS`: what a GPU run may be held to. Its measurements are the
  input to S2.
- The RX 7900 XTX's coopmat multiply (AMD Windows driver 2.0.353) biases a sum
  with a negative-times-zero product toward -inf. Not specific to pq2_0m, but it
  is the candidate for the first-row gap there (S2).
  [tolerance-by-data-type](tolerance-by-data-type.md) owns whether the emulation
  models it.

Also relevant: [`kv-hadamard-rotation`](../backlog/kv-hadamard-rotation.md),
already on `main` (the fork's measurements are in
[`models/bonsai.md`](../models/bonsai.md); S1 does not bring the branch's copy
over again, and updates the entry where pq2_0m changes what is true);
[`bonsai-fork-parity`](../backlog/bonsai-fork-parity.md) (this plan closes its
KV item) and [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md) (the GPU speed
work for Bonsai formats; S5 is the KV part).

**Which K/V pairs the branch supports with pq2_0m**, read from its `attn_rot` in
`seam.rs`: pq2_0m on either side names the rotation. The other side may be f32,
f16 or bf16 (not rotated), another quantized type such as q8_0 (rotated), or a
turbo type (not rotated: TurboQuant has its own rotation and no reference). The
branch tests only pq2_0m on both sides and pq2_0m on V only. The other pairs are
reachable by config but untested; S1 either tests the ones it keeps or refuses
the rest.

## Slices, in build order

### S0 — Qwen3 K-side measurement (first, no code)

`B-PQ2_0M-QWEN3-K`: the fork's pq2_0m K cache lands far from its f16 run on
Qwen3-0.6B `Q8_0` (probability cosine 0.0013, KL 9.48, per the branch), and is
coherent on Ternary-Bonsai-2-2B (`qwen35`). Whether `Bonsai-1.7B` is affected is
not known: `docs/models/bonsai.md` (S5) says that file is `qwen3` arch, the same
arch as the garbled model. Measure it before S1 decides what to refuse or warn
about.

- **Does:** run the fork (CPU) on `Bonsai-1.7B-Q1_0.gguf` with `-ctk pq2_0m` and
  `-ctv pq2_0m`, f16 against pq2_0m, rotation on, KL of the next-token
  distribution on a 1258-token prompt as the branch did. Then the same with K
  only and V only. `B-PQ2_0M-QWEN3-K` is not on `main` until S1, so the figures
  go in this section for now, and S1 moves them into the entry.
- **Verified by:** a figure for each of the three cases beside the f16 row, and
  Qwen3-0.6B re-run in the same session as the control (it must reproduce the
  garbling, or the setup is wrong).
- **If Bonsai-1.7B garbles:** the entry gets a decision for the owner (refuse or
  warn for `qwen3` K, or leave as the fork behaves). The entry already says no
  signal predicts which models break.
- **Machine:** the Linux XTX and Raphael box, or any box with the fork built.

### S1 — land the parked work on current `main`

- **Does:** port `5f00a01c` and the sound part of `15671b8f` onto current `main`
  as a fresh slice (a new branch from `origin/main`, not a rebase of the old
  one). Drop `cbba26b7`. Bring the branch-only backlog entries over, rewritten
  to what is still true.
  - **Kept from `15671b8f`:** the first-layer head-width gating of the rotation,
    a rotated Q kept f32 and cast to f16 once after the rotation,
    `infr_testkit::gguf::gemma4` (the synthetic gemma4 builder), and the
    per-layer rotation test.
  - **Caveat on Q kept f32:** on gemma4 it hurt on the GPU. KL from the fork's
    f16 row with both layer kinds rotated: 2.84e-2 (Q rounded to f16, the old
    build) against 0.281 (Q f32) on the RX 7900 XTX, and 3.71e-3 against 1.62e-2
    on the iGPU (`B-PQ2_0M-VULKAN-TWO-WIDTHS`). The branch's text records the
    rotated-K f32 choice helping Ternary-Bonsai-2-2B (1.39e-3 from the fork
    written from the f16 scratch, 5.87e-4 written from f32). S3 may revisit the
    Q choice; S1 ports it as the branch had it.
  - **Scope:** CPU and Vulkan run it. On Vulkan, a model with mixed head widths
    (gemma4) is refused at load with a clear message naming
    `B-PQ2_0M-VULKAN-TWO-WIDTHS`; the CPU runs it (the branch measured the CPU
    at KL 2.97e-3 on gemma-4-E2B with both widths rotated). Metal and DeepSeek
    models refuse pq2_0m. Update `docs/config.md`, `infr.example.toml`,
    `docs/backends/metal.md`, the changelog, and `docs/models/bonsai.md`,
    against the docs layout on `main`.
- **Tests ported now:** `pq2_0m_matches_the_bonsai_fork_on_real_values`, the
  rotation test, `cpu_kv_pq2_0m_coherent` (Ternary-Bonsai-2-2B),
  `pq2_0m_kv_prefill_tracks_the_fork_on_{cpu,vulkan}`,
  `pq2_0m_kv_prefill_with_two_head_widths_stays_near_f16_on_cpu` (the CPU
  two-width test), `pq2_0m_rotated_attention_vulkan_tracks_cpu`, and a new test
  that the gemma4 refusal fires on Vulkan and not on the CPU. Each is shown red
  by breaking what it guards, once.
- **Tests that wait:** `gpu_seam_kv_pq2_0m_v_tracks_cpu` (a GPU-against-CPU
  whole-model check with a hand-set 0.93 floor) waits for S2, which replaces it
  with a shadow case. The Vulkan two-width test
  (`pq2_0m_kv_prefill_with_two_head_widths_stays_near_f16_on_vulkan`) waits for
  S3.
- **Conflict risk:** `seam/` (the branch predates the split of `runner.rs` and
  `mod.rs`), the tolerance files and `quant_kv.comp`. Port by reading `main`'s
  current shape first; the branch's diff is a guide, not a patch.
- **Machine:** the Linux XTX and Raphael box. Metal's refusal is checked by CI.

### S2 — the tolerance bound

The branch's whole-model GPU runs sat far from the CPU: worst KL 0.428
(Ternary-Bonsai-2-2B) and 1.057 (Qwen3.5-0.8B) on the RX 7900 XTX at its
defaults (`B-PQ2_0M-BOUNDS`). That is mostly the format's sensitivity: scaling K
and V by `1 + 2^-20` before the write moved the CPU's own last row by KL 4.6e-4
and 0.375 at pq2_0m, against 6.9e-7 and 1.5e-4 at f16. The coopmat first-row gap
may be a device effect on top: the negative-times-zero product, below. A bound
taken from f32 would be meaningless, so the bound is taken from the emulated
reference.

**The rule changes, and the owner confirms it** ([open](#waiting-on-the-owner)).
The owner's 2026-12-06 ruling (`B-PQ2_0M-BOUNDS`: a quantized-KV row is the
model's Float row plus 4 times the CPU reference's floor) assumed hand-set
`TABLE` rows. After the shadow-gate switch-over
([computed-limits](computed-limits.md) Step 3), the shadow gate replaces `TABLE`
and `DEEP_TABLE`, so that rule cannot apply. The bound is the shadow gate's: the
emulated noise floor times the fixed multiple. S2 takes this change of rule to
the owner and does not land until the owner confirms. The ruling's floor
measurements stay as the expectations to compare with.

**The code S2 adds**, named from `crates/infr-llama/src/tolerance/shadow.rs` and
`shadow/`, `offsets.rs` and `offsets.toml` as on `main` today:

- A `ShadowClass` variant for the pq2_0m KV write beside `Kv8`, derived from the
  `PrecisionReport`'s `WriteKv` format. Today `ShadowClass::from_math_and_kv`
  takes a `kv_quant: bool` and maps every quantized cache to `Kv8`, so it takes
  the format instead, or the class is split by it. `ShadowClass::ALL`, its name
  table and `SHADOW_FLOORS` get the new rows, per `OffsetPhase` (`First`,
  `Prefill`, `Decode`).
- A `DataTypeProfile` variant in `infr_cpu::emulation` beside `Kv8` (its
  `kv_dtype` pair, its name string, its emulation: the write quantizes with the
  `kvquant` codec, from the K and V the emulated path produces). Its
  `[[inputs.profile]]` fingerprint and `[[entry]]` rows in `offsets.toml`, and
  its `BUDGETS` rows in `offsets/budgets.rs`, come from measuring it on the
  cases below.
- The profile's attention input precision: a rotated K stays f32 up to the
  write; a rotated Q is rounded to f16 once, after the rotation (both as the
  branch does).
- **Models:** Ternary-Bonsai-2-2B and Qwen3.5-0.8B, both K and V at pq2_0m (the
  branch's two measured models). Qwen3-0.6B is covered V-only, since its K side
  garbles (`B-PQ2_0M-QWEN3-K`), and only if S0 does not show a reason to drop
  it. `offsets.toml`'s registry today names Bonsai-1.7B, Qwen3-0.6B, Qwen3-1.7B
  and Gemma-3-1B, so S2 also adds the cases that are missing.
- The test `gpu_seam_kv_pq2_0m_v_tracks_cpu` is replaced by the V-only shadow
  case.

**Verified by:** the shadow gate itself, with a planted fault that lands outside
the bound. A `1 + 2^-20` scaling lands inside it by design, so it is the wrong
fault. The plant is a corrupted block scale or `m` in the write (for example one
f16 ulp wrong on every block, or the wrong rounding of `d`), chosen and shown,
before it is trusted, to exceed the derived limit by a stated factor on every
model; a plant that lands inside is changed, not the bound. A second plant: the
rotation off on one side. The profile must also shrink the emulated distance
from the GPU, against the f32 distance, on the coopmat float path's first rows,
or it is wrong.

**If a run cannot be held to a bound:** each `KNOWN_DEFECTS` entry or
`NotEmulated` case needs the owner's OK and an open backlog id. S2 does not land
while a gap is unexplained. Never a widened bound.

**The negative-times-zero product.** The XTX's cooperative matrices move a sum
with a negative activation times a zero weight one f32 step toward minus
infinity
([findings](../testing/gpu-tolerance/findings.md#the-rx-7900-xtxs-negative-times-zero-product-on-the-amd-windows-driver)).
Under RADV the fitted accumulate explains it (`coopmat_rdna3_step`,
`Order::CoopmatRdna3`), per kernel. S2 decides with
[tolerance-by-data-type](tolerance-by-data-type.md) whether the whole-model
emulation (`CpuBackend::reference_emulating`) models it, and answers what is
still open:

- whether AMD's Windows driver follows the same rule (not tested);
- weights of -0;
- whether this is the first-row gap on Bonsai.

S2 ports the parked branch's test file to `main` whether or not the emulation
models the bias: `crates/infr-vulkan/tests/f16_operand_rounding.rs` on
`xtx-win/coopmat-neg-zero-parked` (`9ca40627`), with `probe_wmma`,
`probe_subnormals` and the two `prefill_gemm_*` tests. It exists nowhere else,
and the findings section above cites it. The WMMA probe then confirms the bias,
weights of -0 included. The answers go into that section, which from then on
cites `main`.

- **Machine:** every device, each its own run, as
  [tolerance-by-data-type](tolerance-by-data-type.md) S7 did: the RX 7900 XTX
  and Raphael on the Linux box (RADV), the same two under AMD Windows (the
  driver the branch's figures come from), the RX 9060 XT on Linux and on
  Windows, and the Xe1 and MX550 box. Which device a result came from is stated
  with it.

### S3 — the two-width Vulkan fix, lifting the refusal

S1 refuses gemma4 on Vulkan, and the gate has no gemma4 model, so S3 also gives
it one.

- **Does:** find and fix `B-PQ2_0M-VULKAN-TWO-WIDTHS` (gemma-4-E2B, head widths
  256 and 512; Vulkan wrong when the rotation runs on some layers and not
  others), then lift S1's refusal. Add gemma-4-E2B to the gate's models and
  create its pq2_0m shadow case. Every other Vulkan device then runs it.
- **Diagnosis so far** (first recorded in `main`'s backlog in commit `637c0348`;
  runs made with the `INFR_DIAG_*` probes of the dropped commit `cbba26b7`;
  KL(CPU against Vulkan) on the RX 7900 XTX unless stated):
  - 0.29 with both layer kinds rotated, 1.37 with Q and K rotated and V not;
    smaller, 2e-2, on the iGPU. (`B-PQ2_0M-VULKAN-TWO-WIDTHS` measures the same
    setup differently: KL from the fork's f16 row, 0.281 on Vulkan against
    2.97e-3 on the CPU, with Q kept f32.)
  - V alone is clean, 7.5e-4.
  - Perturbing the CPU reference never passes 3e-2, so it is not rounding
    sensitivity.
  - **Suspect:** the rotated `QkNorm`, `Rope`, `Hadamard`, `Copy`-to-f16 path
    shares scratch (`q`, `q16`, `k`, `k16`) with the unrotated `QkNormRope`
    layers in one graph.
- **Start from, in order:** a one-op red test of that sequence against the CPU;
  the run with `INFR_COOPMAT=0`; K-only and Q-only rotation; `quant_kv_pq2_0m`
  from f32 against the f16-source build. Then what `B-PQ2_0M-VULKAN-TWO-WIDTHS`
  says is not tried: a per-layer dump of the hidden state, CPU against Vulkan,
  to find the first layer that moves; the K and V sides; the window ring's
  wrapped write; and the Q-f32 choice above. Rerun both GPUs after the fix.
- **Verified by:** a one-op red test of the failing sequence against the CPU
  first (it must fail before the fix), then
  `pq2_0m_kv_prefill_with_two_head_widths_stays_near_f16_on_vulkan` and the new
  gemma4 shadow case, on both GPUs here and the other devices.
- **Machine:** the Linux XTX and Raphael box for the fix; the other devices run
  the shadow case.

### S4 — Metal

The fork has no Metal support to compare with, so the reference is infr's CPU.
The shadow gate skips Metal (`precision: None`), so it cannot be the check.

- **Does:** a Metal write and read for pq2_0m, then lift the refusal. Or, if the
  owner decides [against it](#waiting-on-the-owner), the refusal stays and the
  docs say why. S4 is decided after S2.
- **Verified by:** an op-level Metal version of
  `pq2_0m_rotated_attention_vulkan_tracks_cpu` (the CPU's codes in both caches,
  attention within a bound), run in CI's macOS job. The alternative is a Metal
  precision report first, so the shadow gate covers it; that is a larger change
  and not recommended for this plan. The refusal path stays tested either way.
- **Machine:** Metal through CI only; nothing here can run it.
- **Depends on:** may depend on
  [metal-parity-through-ci](metal-parity-through-ci.md)'s S2 and S8, pending its
  open question 4.

### S5 — speed

- **Does:** measure first, against the fork's Vulkan build (same device, same
  `-ctk/-ctv`), at shallow (`pp512`, `tg128`) and deep (16k and 32k) cells, with
  the raw `t/s` of both tools beside every ratio. The fork's Linux Vulkan build
  already exists at `ref/llama.cpp-bonsai/build` (`libggml-vulkan.so`,
  `llama-bench`, `llama-debug`); on the Windows box the Bonsai work
  (`docs/models/bonsai.md`) built its own. Then, if the data supports it,
  attention that reads pq2_0m directly instead of the `dequant_kv_f16` prepass
  (the fork's `flash_attn_dequant.glsl` is the reference for the idea). The new
  variant is a tuning parameter in `crates/infr-vulkan/src/tuning/`
  (`families/`, `table.toml`, the fixtures, `docs/config.md`,
  `docs/kernel-tuning.md`, `infr.example.toml`), off where it does not win, per
  `AGENTS.md`.
- **Verified by:** the S2 shadow cases pass with the variant on, and an A/B
  under `gatr perf`, builds alternated, shallow and deep both recorded. A
  variant that wins shallow and loses deep is judged by the depth rule in
  `AGENTS.md`. Bit identity against the prepass path counts only where the
  direct read rounds through f16 the same way; where it does not, the S2 shadow
  case is the check.
- **Machine:** the Linux RX 7900 XTX box for the first numbers. The RX 9060 XT
  and Xe1/MX550 boxes run their own tuning rows.
- **Folds into:** [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md), whose KV
  part this is.

## When it ships

Close out as `AGENTS.md` says: leftovers to the backlog, this file deleted, this
plan's line in the index (`docs/plan/README.md`) marked done, and the branch
`xtx-win/s6-pq2_0m-kv-parked` deleted after the owner agrees. The branch
`xtx-win/coopmat-neg-zero-parked` is deleted once its probe and tests are on
`main`, and stays until then. What S2 left open of the three questions on the
negative-times-zero product becomes a backlog item.
