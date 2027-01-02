# Reference kernels: the most accurate path is the default for an untested GPU

**Why.** The owner asked on 2026-11-29 for "a reference set of shaders that are
most accurate on any GPU no matter how slow, and are set as the default path for
GPUs with no tuning yet. Then we move all the current paths that are known (on
the GPUs that have already been tested) into the tuning table."

Today the opposite holds. A GPU that matches no tuning row gets the fastest
kernels its capabilities allow: int8 activations wherever the packed dot exists,
and f16 cooperative-matrix GEMMs and attention wherever the unit is enumerated.
Those are the Int8 and Float classes of `docs/testing/gpu-tolerance.md`, both
known to sit far from the CPU reference (gemma-3's Int8 row reaches a worst KL
of 0.52, its Float row 2.1e-2 against 1.8e-3 with the cooperative-matrix tier
off), and both were held to the tolerance gate only on the hardware in §3.1.

This plan makes three changes:

- the generic default of every kernel choice becomes the most accurate kernel
  that exists for that op;
- the paths measured on tested hardware become table rows, with their
  provenance;
- new kernels close the places where no fully accurate kernel exists yet.

It replaces [tunable-kernels](tunable-kernels.md)'s S10 ("split today's tuned
values from the generic defaults") and its former §6 table (see git history),
which aimed at correctness-neutral defaults; this plan aims at the most accurate
ones.

Tags: **[R]** read in code or docs, **[I]** inferred, **[U]** unknown until
measured. S0 (docs) and S1 (the fixtures: `rx7900xtx-radv` and
`raphael-igpu-radv` dumped from real devices, `tested` on every fixture,
`crates/infr-vulkan/src/tuning/fixtures.toml`) shipped; nothing else here is
built.

## Decisions (owner, 2026-11-29)

1. **A tested row is an arch + driver class**, for example any RDNA3 discrete
   card on RADV, naming the device actually measured in its `source`. Siblings
   share the shader compiler; their own accuracy was not gated.
2. **An opt-in fast profile for untested GPUs**:
   `kernels.vulkan.tuning.untested = "reference" | "fast"`, default `reference`.
   `fast` applies today's capability-derived defaults, kept as a second rule on
   each choice parameter, with a startup warning that nothing has held them to
   the gate on that device (S13 below).
3. **The RX 580 goes to the reference tier.** Its speed comes back through plan
   16 and a contributor row measured on the card (issue #124).
4. **The first flip ships as soon as it is safe**: once the rows for tested
   classes exist and the watchdog check (S5) passes, without waiting for the
   f32-Q attention (S11) or the float tile fix (S10), which tighten the
   reference after.

Taken as recommended, open to revisit: the A770 and RTX 2080 Ti fixtures count
as untested; the existing driver-wide rows (`amd-proprietary-split-k`,
`amd-proprietary-i8cm-kq`) stay as they are so no tested hash moves; the
model-level "reference is closest" comparison is reported, not a gate failure,
since the per-op f64 ranking (S2) is the proof; "most accurate" is per op, the
smallest measured error against f64 with ties to the faster kernel;
FloatNoCoopmat stays beside the new Reference class until S12's rows exist.

## 1. Op-by-op inventory

The reference columns assume the per-route tuning parameters that turn int8 and
coopmat routes off (owner decision 2026-12-11,
[tunable-kernels](tunable-kernels.md) S13k: `i8_dot` and `coopmat` stay config
masks for hardware simulation rather than `device.*` tuning parameters; the
reference tier disables int8 routes through S13d/S13k's `gemm.mmq`,
`mmv_mrow.*`, `mmv_mw.decode_int8@dtype`, and `moe.int8_experts`, and coopmat
routes through the per-tier coopmat switches (true runs the coopmat tier)
S13f/S13g add). "Needs" lists what the reference kernel requires beyond what the
backend already requires of every device (§1.9).

### 1.1 Prefill Linear (m > 1), by weight format

Candidates, in `quant_linear` / `nc_gemm_choice` / `float_linear` order:

- **Int8, one code:** the int8 coopmat GEMMs (`native_gemm_i8cm_kq`,
  `native_gemm_i8cm_q8_0`), the dp4a `mmq` and `native_gemm_dp4a_kq` tiles, and
  the int8 multi-row GEMV (`native_mmv_mrow`, m = 3..16).
- **Int8, two codes** (`gemm.mmq_lo`, non-coopmat tier only): prefill mean KL at
  the float runs' order (gemma-3 1e-6 to 3e-5), but still int8.
- **f16 coopmat:** `native_gemm_warp*` and `native_gemm_f16*`, with activations
  and weights in f16. bf16 weights are cast to f16 with nothing to saturate them
  (`native_gemm_warp.comp`, `CMTYPE(v[kk])` after the exact bf16 `dqblk`), so
  they lose bf16's range beyond f16's (a value from 65520 up becomes inf under
  round-to-nearest; the cast's rounding mode is the driver's); the f16
  activation cast in `store_f16.comp` does not saturate either.
- **f32:** the fp32 K-quant tile (`native_gemm_kq_fma`, `gemm.kq_fma`,
  uncompensated FMA sums of 32-element runs added in order + plain
  `splitk_reduce`); the per-row f32 dequant GEMV (`native_gemv`, through
  `Recorder::linear_native_routed_at` at rows = m); the f32 dequant multi-row
  GEMV (`native_gemv_mrow`); for float weights the fma tile (`native_gemm_fma`)
  and the reduction GEMVs (`native_gemv_f16_anyk`, `native_gemv_f16_anyk_noext`,
  `native_gemv_f32`, `native_gemv_f32_mo`).

| Formats                                                                                                                         | Most accurate today, measured                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Reference pick                                                          | Gap                                                                                                                                   |
| ------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Q4_K, Q6_K (`in_f`, `w_off` % 256); Q4_0, Q5_0, Q8_0, Q4_1, Q5_1, IQ4_NL (% 32); Q2_0 (% 64) and PQ2_0 (% 128), both unmeasured | `native_gemm_kq_fma` sums each 32-element run with FMAs from zero and adds the run sums in order, per split-K slice, uncompensated (`Order::BlockedFma`). With its earlier single running sum per slice it measured `7.85e-7` RMS on gemma-3 vs `native_gemv`'s `1.10e-7` (~7.1×; `1.00e-5` vs `8.02e-7`, ~12.5× on Qwen3-0.6B), passed its S5d bound and S7 shadow (`gemma3-1b` `gpu-float-nocoopmat` `4.67e-4` Vulkan1 / `8.62e-5` Vulkan0 vs `4.34e-3`) and reopened the pre-plan-23 `FloatNoCoopmat` `TABLE` gap on gemma-3 (`4.01e-3` Vulkan1 / `2.56e-3` Vulkan0 vs `1.8e-3`); the current order's per-Linear RMS and full gate have not been measured **[R]** | decided in S2; `native_gemv` was closer per op than the single-sum tile | full-gate verdict for the current order; Kahan inf-to-NaN edge closed in S10                                                          |
| Q5_0, Q8_0, Q4_1, Q5_1, IQ4_NL                                                                                                  | `native_gemv` per row: f32, 32-element partials and a tree, uncompensated **[R]**; assumed as accurate as on Q4_K **[I]**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | `native_gemv`                                                           | speed only (the tile has these since [float-lineup](float-lineup.md) S3, off behind `gemm.kq_fma`)                                    |
| Q5_K, Q3_K, Q2_K, IQ4_XS, other IQ/TQ/fp4                                                                                       | `native_gemv` per row **[R]**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | `native_gemv`                                                           | speed only ([float-lineup](float-lineup.md) S5)                                                                                       |
| F16, BF16, F32 weights                                                                                                          | `native_gemm_fma` keeps one f32 running sum per output over the whole `k` range, the summation that made the contributed K-quant tile 7 to 12 times the GEMV's error; it runs float-weight prefill on every non-coopmat device today, unmeasured **[R]**                                                                                                                                                                                                                                                                                                                                                                                                             | the reduction GEMVs, until the fma tile is fixed                        | its own `Order` bound already passes ([tolerance-by-data-type](tolerance-by-data-type.md) S5d); a closer order is this plan's S10 gap |

### 1.2 Decode GEMV (m = 1) and MTP verify

In precedence order: `native_gemv_kq_fma` and its verify twin (`gemv.kq_fma`,
Q4_K/Q6_K, `precise` products and subgroup sums); `native_mmv_mrow` at rows = 1
(int8); `native_gemv_sg`; `native_gemv_rm_v2` (`gemv.variant = reg`) and
`native_gemv_rm`; `native_gemv`; for float weights the bf16 reduction GEMV,
`native_gemv_f32_mo`, `native_gemv_f16_anyk` and `native_gemv_f32`. Only
`native_gemv` has a figure against an f64 reference, and none of the f32
variants is compensated; `mmv_mw.moe_float` already keeps MoE graphs off int8 at
decode.

- **Reference pick:** `native_gemv`, with `gemv.kq_fma`, `gemv_sg.enabled`,
  `gemv.variant` and `gemv_rm.enabled` off, until S2 ranks the variants.
- **Gap:** no per-op ranking of the decode variants.

### 1.3 Attention, prefill and decode

**Every attention kernel but MLA reads Q in f16** (`mla.comp` binds Q as f32).
`attn_kv`, `attn_partial`, `attn_decode`, `attn_nc_fa`, `attn_flash*` and
`attn_qk*` declare `float16_t` or `f16vec4` Q bindings, and `rope.comp` /
`qk_norm_rope.comp` write f16 **[R]**. The CPU reference keeps Q in f32 and
widens the f16 KV cache exactly, inside the dot and the weighted sum
(`infr_cpu::attn_kv::KvRows`; `kv_prefix_f32` for the emulated paths) **[R]**.
The f32 `attn.comp` exists, but only the op tests call it, with one thread per
(token, head) and `hd <= 128`.

- **Prefill ladder** (adapter `Op::Attention` arm): coopmat flash `attn_flash*`
  and non-flash coopmat `attn_qk` / `softmax` / `attn_pv`; `attn_nc_fa`; the
  rows-batched split (`attn_partial_mrows`); split-K `attn_partial` +
  `attn_combine`; `attn_kv`. **Decode:** `attn_decode`, or split-K.
- **f32 scores, f16 probabilities in the non-flash coopmat path:**
  `attn_qk.comp` writes S to global memory as f32, and `attn_softmax.comp`
  overwrites each row of them with its f16 P, which `attn_pv` reads (the scores
  were f16 before the tier was fixed for a deep-tail accuracy regression). This
  path serves every prefill at `hd != 128` with at least 64 rows on a coopmat
  device (gemma-3, Qwen3.5), and no switch isolates it from the coopmat GEMMs.
- **Measured:** only through model runs (gemma-3 FloatNoCoopmat 8.8e-4 against
  1.03e-2 with coopmat, coopmat attention and GEMMs not separated).
- **Reference pick:** the non-coopmat ladder as FloatNoCoopmat runs it today,
  until S2 ranks `attn_kv`, `attn_partial` per split count, `attn_nc_fa` and
  `attn_decode` against an f64 host attention.
- **Gap:** f32-Q builds of the reference attention kernels and an f32-out RoPE
  for Q (S11); MLA's subgroup tier against its two-pass builds is unranked.

### 1.4 Norms, RoPE, softmax

- **Norms:** `rmsnorm` (narrow, or `_wide` through `rmsnorm.wide`) and
  `layernorm` sum in f32 with a subgroup and shared tree, uncompensated; the
  wide build regroups the reduction. Pick decided in S2; candidate: narrow.
- **RoPE:** f32 with `precise` angles (`rope_angle.glsl`); its f16 output is the
  Q gap above.
- **Softmax:** `softmax.comp`, f32 with subgroup reductions, the only choice.

### 1.5 MoE experts

The batched dp4a expert GEMMs (`moe_mmq`) need `caps.i8_dot`; with it off the
seam caps the chunk (`moe_small_m_chunk_cap`) and every row takes the f32 id
GEMVs (`native_gemv_id`, `_id_multi`, `_id_multi_sg`). Decode is f32 through
`mmv_mw.moe_float`. Pick: the plain `native_gemv_id` until S2 ranks the subgroup
twin. With `i8_dot` on, batched expert prefill is int8 on every device, coopmat
devices included, where the dense Linears run f16. Paged experts, and every
format but resident Q4_K and Q6_K, get the plain int8 quantizer, not the outlier
one (`quant_q8.experts_hi`). Gap: speed (no batched f32 expert GEMM,
[float-lineup](float-lineup.md) S4) and the int8 accuracy of batched experts,
which no class isolates.

### 1.6 DeltaNet

Prefill takes `deltanet_seq` (serial, `kd == 128` only) or the chunked forms
(`deltanet_chunked`, or the split with `deltanet_prep`, which uses coopmat);
decode takes the sequential `deltanet`. The CPU reference (`deltanet_scan`) is
the serial recurrence; the chunked forms are a different algorithm. Pick: serial
(`deltanet_seq` where `kd == 128`, else `deltanet`). Gap: for `kd != 128` the
serial prefill is the single-row kernel per token **[I: slow]**.

### 1.7 Logits head

A `Linear` like any other. At vocabulary width the int8 multi-row tier (m =
3..16) declines, and a weight past 2^32 elements takes the chunked
`native_gemv`; but at decode a Q4_K or Q6_K head takes the int8 decode GEMV like
any other Linear, since the decode tier has no width cap. Pick: `native_gemv`
(chunked). No gap for the reference pick; the shipped default runs the head int8
at decode.

### 1.8 Where no fully accurate kernel exists

| Gap                                                           | What has to be built                                                                                                                                                                                                                                                          |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Q in f16 in every attention kernel                            | f32-Q builds of `attn_kv`, `attn_partial`, `attn_decode`, `attn_nc_fa`, and an f32-out Q RoPE (new work, not [float-lineup](float-lineup.md))                                                                                                                                 |
| `native_gemm_fma` summation                                   | Its own `Order` bound already passes ([tolerance-by-data-type](tolerance-by-data-type.md) S5d); a closer order is this plan's S10 gap. [tolerance-by-data-type](tolerance-by-data-type.md) S10 removed the K-quant tile's Kahan sum as unnecessary against a per-kernel bound |
| No f64 ranking of decode GEMV variants, attention, norms, MoE | The S2 ranking tests                                                                                                                                                                                                                                                          |
| Speed: per-row prefill for most formats, per-row MoE prefill  | [float-lineup](float-lineup.md) S3 to S5, joining the reference only by S12's rule                                                                                                                                                                                            |

### 1.9 What the reference needs from a device

The backend refuses any device without Vulkan `bufferDeviceAddress`,
`shaderInt8`, `computeFullSubgroups` (`check_required_features`) and the
subgroup widths, stages and operations `caps::subgroup_mode` checks (wave64-only
parts run the emulation). Every reference kernel runs within that set: no
coopmat, no int8 dot, no int8 coopmat. The attention and RoPE kernels also need
`shaderFloat16` and 16-bit storage, which nothing refuses up front **[I:
pipeline creation would fail]**, so the reference is no weaker than the
backend's real floor.

## 2. What the reference tier is

1. **A set of parameter values, not a separate build.** The generic default
   (`families::Param::default`) of every parameter that chooses a kernel selects
   the reference kernel for its op. A device no row matches runs those defaults,
   and so does `kernels.vulkan.tuning.rows = false`, which becomes the way to
   run the reference on a tested device. Capability facts stay derived (§3). The
   new kernels of §1.8 join the set through S2's ranking like any kernel.
2. **Prerequisite:** only a tuning parameter can be both a generic default and a
   row value, so every kernel choice the reference changes must first be a
   parameter. Under the 2026-12-11 owner decision
   ([tunable-kernels](tunable-kernels.md) S13k), `coopmat` and `i8_dot` stay
   config masks rather than `device.*` tuning parameters;
   [tunable-kernels](tunable-kernels.md)'s S13 converts the config switches into
   per-route tuning parameters (S13d/S13k's `gemm.mmq`, `mmv_mrow.*`,
   `mmv_mw.decode_int8@dtype`, and `moe.int8_experts` for int8, plus S13f/S13g's
   per-tier coopmat switches (true runs the coopmat tier) for prefill GEMM and
   attention), alongside [float-lineup](float-lineup.md)'s `linear.lineup`.
3. **Relation to the classes:** the reference builds a subset of the
   FloatNoCoopmat run's kernels. It also turns off the f32 GEMV variants and
   `gemm.kq_fma` unless S2 ranks them first, forces the serial DeltaNet, and
   later takes f32-Q attention. It gets its own class, `PathClass::Reference`,
   with a row for every gated model, set by the table's rule; a table test holds
   each model's Reference bounds no wider than its Float and FloatNoCoopmat
   bounds.
4. **The gate:** a `gpu-reference` entry in `GPU_CONFIGS` (rows off, with
   `-static` and `-ub32` variants), scored against the Reference row on every
   gated model. The harness scores a run against the class the backend reports,
   so `infr tune check` on an untested device holds its `gpu` run to the
   Reference row.
5. **Shown to be the most accurate:**
   - per op (the proof): `crates/infr-vulkan/tests/reference_ranking.rs`, in the
     `nc_gemm_parity` pattern, runs every kernel the backend can choose for an
     op on the same seeded inputs and requires the reference kernel's RMS error
     against an f64 host reference to be no larger than any other's, and under
     an absolute bound in units of `f32::EPSILON` times the output RMS;
   - the kernel list: a gate test holds every kernel a reference run builds to
     an allow-list per op;
   - model level (reported, not a failure): each gated model's reference run
     beside the other runs of the same gate;
   - bit identity: twice in a row, streamed against resident, decode against its
     verify twin, replayed against static.

## 3. Moving today's defaults into rows

### 3.1 Tested device classes (the fixtures)

| Fixture               | Hardware, driver                                   | Evidence                                                                                                                               | Status                                                      |
| --------------------- | -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `rx7900xtx-amdwin`    | RX 7900 XTX, AMD Windows driver                    | tolerance table provenance, table.toml rows, CHANGELOG                                                                                 | maintainer, measured fixture                                |
| `rx7900xtx-radv`      | the same card, RADV                                | gemma-3 rows (2026-11-23), the kq_fma figures (2026-11-26)                                                                             | maintainer; the fixture is `measured=true` since 2026-12-02 |
| `raphael-igpu-amdwin` | Ryzen RDNA2 iGPU, AMD Windows                      | tolerance table, four table.toml rows                                                                                                  | maintainer, measured fixture                                |
| `raphael-igpu-radv`   | the same iGPU, RADV                                | gemma-3 rows, the kq_fma figures, contributor row `radv-rdna2-integrated-*`                                                            | maintainer, contributor; measured fixture                   |
| `rx9060xt-radv`       | RX 9060 XT (RDNA4), RADV                           | gfx12 layout readback, RADV `gpu_seam_tolerance` run ([`rdna4-unmeasured`](../backlog/rdna4-unmeasured.md))                            | maintainer, measured fixture                                |
| `rx9060xt-amdwin`     | the same card, AMD Windows                         | tolerance gate run in `docs/testing/gpu-tolerance/shadow-sweeps.md` ("windows-9060xt-infr: the 2026-11-28/29 bring-up gate runs")      | maintainer, measured fixture                                |
| `intel-rplu-igpu-anv` | RPL-U Xe-LP iGPU, ANV                              | `intel-xe-lp-anv-integrated-*` rows ([`intel-igpu-performance`](../backlog/intel-igpu-performance.md))                                 | maintainer, measured fixture                                |
| `mx550-nvidia`        | MX550 (TU117, no tensor cores), NVIDIA proprietary | `gpu_seam_tolerance` and `infr tune check` runs on the laptop (2026-11-30), [`mx550-float-forward`](../backlog/mx550-float-forward.md) | maintainer, measured fixture                                |
| `rx580-gcn-radv`      | RX 580, RADV                                       | contributor speed figures, no tolerance run                                                                                            | goes to the reference (decision 3)                          |
| `intel-arc-a770-anv`  | Arc A770, ANV                                      | code comments, older field figures, no gate run                                                                                        | untested                                                    |
| `nvidia-rtx2080ti`    | RTX 2080 Ti                                        | `mmv_mw` notes in `adapter/choose.rs`, no gate run                                                                                     | untested                                                    |
| `unknown`             | –                                                  | –                                                                                                                                      | untested                                                    |

Each fixture's `tested` field in `fixtures.toml` carries the first word of its
Status: `maintainer` for every class a maintainer runs (the RADV iGPU too, which
also has a contributor row), `no` for the four untested ones.

Metal has no tuning layer, so it is out of scope.

### 3.2 Every default that depends on a device fact

Capability facts stay derived: `device.sg_pref`; wave64 emulation and coopmat
off on wave64 (`caps::subgroup_mode`); `caps::coopmat_trust`; the int8 coopmat
layout probe; `rte_f16` arming; shared-memory and grid limits; the ANV budget
probe; `queue.family` for integrated GPUs (the watchdog). The submit parameters
(`submit.initial_dispatches`, `budget_ms`, `prior_gflops`) stay derived but must
read what runs, not only the hardware (S4).

Choices that become rows plus a reference default:

- f16 coopmat prefill GEMM and attention: per-tier coopmat switches (true runs
  the coopmat tier; [tunable-kernels](tunable-kernels.md) S13f/S13g), reference
  false, rows true for both RX 7900 XTX classes (`coopmat` itself stays a config
  mask);
- int8 activation routes (`gemm.mmq`, `mmv_mrow.*`, `mmv_mw.decode_int8@dtype`,
  `moe.int8_experts`, [tunable-kernels](tunable-kernels.md) S13d/S13k):
  reference false, rows true for every maintainer class (`i8_dot` itself stays a
  config mask);
- `gemv.kq_fma = !dot_accelerated`, `attn_split.decode_min_chunk` (16 on a
  discrete slow-class device), `mmv_mrow.o4_all_widths = integrated`, the int8
  dtype sets (`mmv_mw.decode_int8@dtype`, which the RDNA4 RADV row
  `radv-rdna4-q4k-decode-float` already sets, and `mrow_int8_prefill_dtypes`),
  `gemv.variant`, `gemv_rm.*`, `gemv_sg.*`, `gemv_id_sg.enabled`,
  `rmsnorm.wide`: reference per S2, rows with today's values for the tested
  classes;
- the attention ladder (`nc_fa`, now `attn_nc_fa.enabled`, `mrows_attn`, now
  `attn_mrows.mode`, `mla_sg`, now `mla.sg_enabled`), DeltaNet (now
  `deltanet.prefill_mode`) and the f32 `mrow`: converted by S13, then the same;
- already rows: `split_k.scale_by_cu`, `gemm_i8cm_kq.enabled`, `gemm.mmq_lo`,
  `gemm.dp4a_kq` (off by the Xe1 row), the amdwin integrated queue,
  `attn_flash.force_bm32` (on by the RDNA4 RADV row).

`gemm.kq_fma` is safe to rank for the reference tier, where the per-route int8
tuning parameters are off and every prefill Linear runs f32, but must never be
turned on in a tier or row that keeps int8 arms for some formats: with that mix
gemma-3-1b-it Q4_K_M fails its rows (prefill KL 1.19 against 0.52 on the NVIDIA
MX550, 2026-11-30; [`kq-fma-gemm-default`](../backlog/kq-fma-gemm-default.md)),
while its float configurations pass with it on.

A parameter whose tested value equals the reference value needs no row (today
`mmv_mw.moe_float`, `quant_q8.experts_hi`, the coopmat-only attention policy
constants, `attn_nc_fa.pv_unroll8`, `attn_nc_fa.gqa_heads`).

### 3.3 What must hold

- **Tested fixtures keep every value.** The tuning hash covers keys and values
  only (`TuningReport::hash`); a slice may change only a tested snapshot's
  `rows:` block and source column. A slice that adds a parameter changes every
  hash once and shows with a default-and-override test that the new value equals
  today's behaviour.
- **Untested fixtures** (`unknown`, `intel-arc-a770-anv`, `nvidia-rtx2080ti`,
  `rx580-gcn-radv`) move to the reference values.
- `fixtures.toml` gains `tested = "maintainer" | "contributor" | "no"`, and a
  `reference_defaults` test requires every untested fixture, and every fixture
  with rows off, to resolve every choice parameter to its reference value
  (printing the reason where a capability makes that impossible), and every
  tested fixture to match at least one row that names a choice parameter.

## 4. Cost and risk

**Expected speed**, from the "int8 off" columns of
`docs/internals/int8-activations.md`, "Two int8 codes per activation" (AMD
Windows driver, coopmat masked or absent):

| Device                   | Model             | pp512 today → int8 off | tg128 today → int8 off |
| ------------------------ | ----------------- | ---------------------- | ---------------------- |
| Ryzen iGPU               | Qwen3-1.7B Q4_K_M | 229.6 → 10.2 (−95.6%)  | 26.8 → 8.4 (−68.8%)    |
| Ryzen iGPU               | gemma-3-1b Q4_K_M | 234.8 → 15.6 (−93.4%)  | 20.2 → 11.1 (−45.2%)   |
| RX 7900 XTX, coopmat off | Qwen3-1.7B Q4_K_M | 9586 → 601 (−93.7%)    | 457.8 → 332.2 (−27.4%) |
| RX 7900 XTX, coopmat off | gemma-3-1b Q4_K_M | 11814 → 826 (−93.0%)   | 420.9 → 365.8 (−13.1%) |

On a coopmat device the loss is larger; turning off the f32 GEMV variants costs
decode more on top **[U]**; the RX 580's per-row prefill was never measured
**[U]**.

**The user-facing risk:** an untested GPU becomes 15 to 25 times slower at
prefill and looks broken; long per-row dispatches also raise the watchdog risk
on a device whose `slow_class` calls it fast. Mitigations:

1. one warning per backend when no row sets a choice parameter, naming the
   device and pointing at `infr tune check` and `docs/kernel-tuning.md`;
   `infr tune show` adds a `tier: reference | tuned | custom` line;
2. a documented way to contribute a row ([tunable-kernels](tunable-kernels.md)
   S2: `docs/kernel-tuning.md` and a tuning-report issue form), landing as
   `verified = "contributor"`;
3. the opt-in fast profile (decision 2, S13 below);
4. the watchdog check first (S5).

**S13 of [tunable-kernels](tunable-kernels.md)** comes first for each switch it
converts. **[float-lineup](float-lineup.md)** is the fast Float lineup; its
`linear.lineup` takes the generic default `float`, and its tiles enter the
reference only by S12's rule. [float-lineup](float-lineup.md)'s "Found on the
way" bullet that the MoE chunk cap never asks about the int8 dot is stale
(`moe_small_m_chunk_cap` checks `!caps.i8_dot` since fe3555b5); S0 fixes it.

## 5. Slices

Each ships alone through coder then reviewer. Until S6 nothing changes behaviour
on any device; after S6 a tested device changes only where a user setting asks.

| #   | Slice                                                                                                                                                                                                                                                                                                                                                                   | Verification                                                                                                                                  |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| S2  | `reference_ranking.rs`: f64 host references and every candidate per op (§1.1 to §1.6); figures in `docs/testing/gpu-tolerance.md`, "The reference kernels", per device and driver                                                                                                                                                                                       | each test seen to fail against a planted worse kernel; run on both GPUs under both AMD drivers and on Intel                                   |
| S3  | The tier line in `infr tune show` and the startup warning behind a flag still off (coopmat stays a config mask; per-tier coopmat switches (true runs the coopmat tier) come from [tunable-kernels](tunable-kernels.md) S13f/S13g rather than a `device.coopmat` parameter)                                                                                              | default-and-override test; kernel lists identical on both GPUs; snapshots unchanged except the new tier line                                  |
| S4  | Safety parameters derive from what runs: `submit.*` and `queue.family`'s rule read whether the coopmat and int8 routes are enabled (the per-tier coopmat switches from S13f/S13g and per-route int8 parameters from S13d/S13k, gated on `matrix_units` / `dot_accelerated`)                                                                                             | the XTX fixture with the coopmat and int8 routes off gets the slow-class submit values; no fixture's snapshot changes at defaults             |
| S5  | Watchdog check of the reference on the forced tier: every gated model, a 3B dense, an MoE, full chunk height, the integrated GPU under both drivers                                                                                                                                                                                                                     | completes without device loss; blocks S6                                                                                                      |
| S6  | `docs/kernel-tuning.md` and the issue form; rows enabling the per-route int8 tuning parameters (`gemm.mmq`, `mmv_mrow.*`, `mmv_mw.decode_int8@dtype`, `moe.int8_experts` from [tunable-kernels](tunable-kernels.md) S13d/S13k) for every maintainer class; flip their generic defaults to false; the startup warning on; `gpu-reference` held to the Float rows for now | tested hashes byte-unchanged; untested snapshots move; the whole gate on both GPUs under both drivers with `gpu-reference`; a `Changed` entry |
| S7  | Rows setting the per-tier coopmat switches ([tunable-kernels](tunable-kernels.md) S13f/S13g) true for both RX 7900 XTX classes; flip their generic defaults to false; `gpu-reference` held to FloatNoCoopmat where a model has that row                                                                                                                                 | as S6                                                                                                                                         |
| S8  | Each existing choice parameter in turn (`gemv.kq_fma`, `gemv.variant`, `gemv_rm.enabled`, `gemv_sg.enabled`, `gemv_id_sg.enabled`, `gemm.kq_fma`, `rmsnorm.wide`, `mmv_mrow.o4_all_widths`): rows with today's values, then the flip                                                                                                                                    | as S6; a flip moves a parameter only to a value S2 measured at least as accurate                                                              |
| S9  | The same for each S13 conversion as it lands (`attn_nc_fa.enabled`, `attn_split.mrows`, `mla.sg`, `deltanet.*`, the f32 `mrow`, `linear.lineup`)                                                                                                                                                                                                                        | as S8                                                                                                                                         |
| S11 | f32-Q attention: f32 Q bindings for the reference attention kernels and an f32-out Q RoPE                                                                                                                                                                                                                                                                               | f64 attention test; Reference runs closer than the f16-Q ones on every gated model                                                            |
| S12 | `PathClass::Reference` with rows for every gated model; the table test; the allow-list kernel test; scoring by the class the backend reports; faster kernels join the reference only by `reference_ranking`                                                                                                                                                             | planted bugs re-run against the new rows                                                                                                      |
| S13 | The opt-in fast profile, `kernels.vulkan.tuning.untested = "fast"`                                                                                                                                                                                                                                                                                                      | on an untested fixture it resolves to today's values (a snapshot per untested fixture under it)                                               |

The order keeps three rules: no flip before its rows (rows and flip in one
commit, tested hashes unmoved); no flip before S4 and S5; no flip to a value S2
has not ranked. Every intermediate state of an untested device is a class the
gate already measures (S6 Float, S7 FloatNoCoopmat, S8 on inside
FloatNoCoopmat), so no state mixes int8 and f32.

## 6. Must not change, non-goals

- Must not change: any value on a tested fixture; the tolerance rows of the
  existing classes; the decode-equals-verify contract; the `wave64.glsl`
  emulation as the fallback, until [tunable-kernels](tunable-kernels.md)'s S17
  replaces it with native 64-lane kernels.
- Non-goals: Metal and CPU (no tuning layer; the CPU is the reference); auto-q8
  KV under memory pressure; lowering the backend's admission floor.
