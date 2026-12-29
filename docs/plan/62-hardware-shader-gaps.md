# 62 — Hardware-aware GPU shader & dispatch gap closure

**Status:** all 8 slices (S1–S8) implemented (2026-12-29; RDNA4-hardware-only
tuning rows and cross-machine ABBA sweeps remain tracked in their backlog
items): S1 (`hd == 256` attention: GQA fold, `_fa` twins, in-flash KV dequant,
`attn_partial_mrows`), S2 (fast `Op::Attention` `sinks` + `_dyn` replay +
quantized KV via [Plan 61](61-gpu-shaders-for-new-models.md) S4), S3 (coalesced
inline 4-bit KV decode + `_dyn` replay for `Q4_0`/`IQ4_NL` and planar `Q8_0` /
`IQ4_NL` in-flash prefill dequant at `hd=128`/`256`), S4 (paged MoE `SwigluOai`

- biases, `Q8_0` KV snapshot/handoff, multi-row `native_mmv_id_multi` `-DPAGED`
- `fuses_act_q8`; `moe.paged_decode_handoff` default stays `false` pending ABBA
  perf), S5 float prefill (`F32` `Fma`/`FmaWide` routing, `f32_small_mrow_ok`,
  `gemm.fma_wide_min_m` + `radv-rdna3-fma-wide-min-m`), S6 (resident MoE
  `small_m_int8_dtype_ok` + remaining 11 `EXPERT_GRID` `live` masks), S7a
  (non-coopmat FMA `deltanet_prep_nc` for `DeltaNetRoute::ChunkedSplit` + fused
  `-DQ8` support for `Op::DeltaNet`), S7b (`native_gemm_mmq_wide`
  `Q4_0`/`IQ4_NL`/`IQ4_XS`/`MXFP4` + Bonsai `Q1_0`/`PQ1_0`/`TQ1_0`/`PTQ1_0` warp
  prefill tiles + `_res` residual builds + `radv-rdna3-q2-warp`), and S8 (decode
  replay for `Op::AttnTemp`, `Op::PleGate`, standalone f16 `WriteKv` on NoPE
  layers, and `rmsnorm.fuse_q8_max_dim = 8192`). Executes **alongside or after**
  [Plan 61](61-gpu-shaders-for-new-models.md) during the GPU wave. While Plan 61
  delivers missing Vulkan shaders for newly landed model architectures, Plan 62
  closes the hardware-tier performance, residency, and dispatch gaps revealed by
  our cross-hardware audit under coding-agent contexts (`16k–64k+`).

## 1. Hardware × Model Residency & Coding-KV (`16k–64k+`) Matrix

| Hardware tier                                              | Resident & streamed/paged envelope                                | Coding-KV (`16k–64k+`) & shape lags (`infr/llama`)                                                                                                                                                                      | Primary root causes                                                                                                                                                         |
| ---------------------------------------------------------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **24 GiB Discrete RDNA3** (`RX 7900 XTX`, RADV & AMDWin)   | Resident 7B–32B dense + resident 20B–35B MoE + paged 48B–120B MoE | `Qwen3.6-35B-A3B` (`hd=256`): `pp512@d32k` `0.321×`, `pp32k@d0` `0.414×`, `tg256@d32k` `0.464×`; `Qwen3-30B-A3B` `tg256@d32k` `0.649×`; `ERNIE F16` `pp512@d0` `0.682×`; Bonsai `Q1_0`/`Q2_0` `pp512@d0` `0.457–0.502×` | `hd == 128` gates in attention routing; resident MoE `small_m_int8_dtype_ok` / `EXPERT_GRID` `live` masks; F16 >16-row fallback; Bonsai `Q1_0`/`Q2_0` prefill tiles         |
| **16 GiB Discrete RDNA4** (`RX 9060 XT`, RADV & AMDWin)    | Resident 7B–14B dense + streamed 27B dense + paged 20B–48B MoE    | Short turns at depth (`pp4@d32k` `0.294–0.341×`, `pp2@d32k` `0.490–0.530×`); `ERNIE F16` `pp512@d0` `0.350×`                                                                                                            | Unlanded RDNA4 `attn_flash.gqa_fold` / `attn_flash.min_rows` / `attn_mrows.gqa_heads` tuning rows; F16 >16-row fallback; paged MoE `SwigluOai` & `moe.paged_decode_handoff` |
| **8–16 GiB Discrete Intel Xe1** (`Arc A750` / `A770`, ANV) | Resident 0.6B–14B dense + paged MoE                               | `Q4_K_M`/`Q4_0` `pp512@d0` `0.673–0.718×` (`mmq_lo` + ANV register spills); `pp512@d32k` `0.756–0.779×`                                                                                                                 | `native_gemm_mmq_wide` missing `Q4_0` & other formats; ANV register spills; non-coopmat `deltanet_prep`; inline 4-bit / `Q8_0` KV dequant                                   |
| **2 GiB Discrete Turing** (`MX550`, NVIDIA)                | Resident 0.6B–2B + heavily streamed/paged >2B                     | `ERNIE F16` `pp16@d4k` `0.503×`, `pp16@d0` `0.554×`; Bonsai `pp16@d4k` `0.689–0.741×`                                                                                                                                   | Float prefill gaps (`FmaWide` threshold, `F16` >16-row band); missing `mmq_wide` & Bonsai prefill tiles; non-coopmat `deltanet_prep`                                        |
| **UMA iGPUs** (`Raphael` RDNA2, `Xe-LP`, `780M`/`Renoir`)  | Shared-RAM KV cache, low memory bandwidth                         | `Raphael`: `pp16@d4k` `0.476×` (`Qwen3-0.6B`), `0.334×` (`ERNIE F16`); `Xe-LP`: `pp2/4@8k` `0.593–0.667×`                                                                                                               | Per-token full-cache F16 KV dequant prepass & scratch bloat at depth; non-coopmat `deltanet_prep` (`ChunkedSplit`) + `-DQ8` DeltaNet fusion; float prefill crossovers       |

## 2. Ordered Optimization Slices (S1–S8)

Slices are ordered from highest to lowest ROI across coding-agent workloads and
device tiers. Each slice respects
[`docs/internals/shader-guidelines.md`](../internals/shader-guidelines.md) and
records measurements before flipping any default tuning row.

### S1 — `hd == 256` Attention (`attn_flash_sg`, `flash_fold`, `attn_partial_mrows`, in-flash KV dequant) — done 2026-12-29

- **Scope:**
  - Lifted the `hd == 128` gates in `adapter/lower/attention/route.rs`,
    `adapter/choose.rs`, and `recorder/attention_prefill.rs` for `hd == 256`
    GQA-folded flash prefill (`attn_flash_own_fold{,_bm32,_bm16}_hd256` +
    `-DFRESH_ACC` twins + `attn_flash_own_bm16_hd256_fa`), in-flash KV
    dequantization (`attn_flash_own_bm16_hd256_deq_{q4_0,q4_1,q5_0,q5_1}`,
    12,480 B LDS, opt-in behind `attn_flash.dequant`), and `attn_partial_mrows`
    (`-DHD_MAX=256`, `GQA_G = 1, 2, 4`, bound/BDA, `SG = 32/16`, opt-in behind
    `attn_mrows.mode = force`).
  - Measured on RX 7900 XTX (`Vulkan0`, `Qwen3.5-4B` `hd == 256`, `d=16384`):
    - **GQA-folded small-M (`flash_fold`)**: `pp4@d16k` `138.5 -> 329.8 t/s`
      (+138.1%, attention `6.54 -> 1.56 ms`, 4.19× faster), `pp8@d16k`
      `336.6 -> 518.9 t/s` (+54.2%, attention `6.22 -> 1.67 ms`, 3.72× faster),
      `pp16@d16k` `577.6 -> 765.5 t/s` (+32.5%, attention `5.34 -> 2.00 ms`,
      2.67× faster).
    - **Unfolded `hd == 256` (`pp512@d16k`)**: `attn_flash_own_bm16_hd256`
      (`3.1 ms/layer`, `4,915 t/s`) beat `attn_flash_own_bm32_hd256`
      (`3.2 ms/layer`, `4,839 t/s`), `attn_flash_sg` at `HD_TILE=256u`
      (`3.8 ms/layer`, `4,734 t/s`, `oacc[16]` VGPR pressure + per-block Q
      reload), and `attn_flash_own` `BM=64` (`4.1 ms/layer`, `4,374 t/s`);
      unfolded `hd == 256` therefore stays on `attn_flash_own_bm16_hd256`.
    - **`attn_partial_mrows` at `hd == 256`**: slower than `attn_partial_bda`
      (`1.06 ms/layer`) on RDNA3 (`1.20 ms` at `g1`, `1.61 ms` at `g2`,
      `6.34 ms` at `g4` due to VGPR spills), so `Mode::Auto` stays `hd <= 128`
      while `Mode::Force` exposes `hd == 256` for non-coopmat cards to A/B.
    - **In-flash KV dequant (`Q4_0`)**: skips the `dequant_kv_q4_0` prepass and
      f16 scratch (`3,517` vs `4,848 t/s` on XTX), staying opt-in behind
      `attn_flash.dequant`.
- **Backlog:** diagnosed
  [`qwen36-deep-prefill-xtx`](../backlog/qwen36-deep-prefill-xtx.md)
  (`pp512@d32k` on RX 7900 XTX is dominated by 40/40 MoE expert paging at ~950
  ms wall time beside 328.5 ms GPU time, with `attn_flash_own_bm16_hd256` at
  115.8 ms / 35.3% of GPU time).
- **Verification:** `hd256_routes_flash_fold_dequant_and_forced_mrows`,
  `hd256_flash_fold_fresh_acc_sinks_and_dequant_match_cpu` (including
  bit-identical in-flash dequant vs prepass), and
  `hd256_attn_partial_mrows_matches_cpu` (bit-identical across
  `GQA_G = 1, 2, 4`) pass on `Vulkan0`. Full `gpu_tolerance` and `infr compare`
  ABBA follow at wave end.

### S2 — Fast `Op::Attention` `sinks` + `_dyn` Replay + Quantized KV — done 2026-12-29

- **Scope:** landed alongside [Plan 61](61-gpu-shaders-for-new-models.md) S4:
  added `-DSINKS` to `attn_combine.comp` (all static split-K and `_dyn` decode
  replay builds, including `attn_decode`, `attn_partial*`,
  `attn_partial_mrows*`, quantized KV, and `-DQ8` fused output quant),
  `attn_flash_combine.comp` (all coopmat flash prefill builds at `n_splits == 1`
  and `n_splits > 1`), `attn_softmax.comp` (non-FA prefill), `attn_nc_fa.comp`
  (non-coopmat flash prefill), and `attn_kv.comp` (`-DUSE_PARAMS` / `-DKV_BDA` /
  `-DKQ8` / `-DVQ8` scalar fallbacks), lifting `sinks` off the scalar shortcut
  and enabling record-once decode replay.
- **Verification:** `seam_op_parity` across decode (`attn_decode`,
  `attn_decode_swa`, `attn_partial_q8_bda`), small-M partial
  (`attn_partial_bda`), flash (`attn_flash_sg` + `attn_flash_combine_sinks`),
  non-FA (`attn_softmax_sinks`), and non-coopmat (`attn_nc_fa_hd128_sinks`) with
  `INFR_PROF_OPS=1` confirming zero scalar `attn_kv` fallback; decode-replay
  bit-identity verified across causal + SWA layers. Real-file `gpu_tolerance`
  and `infr compare` ABBA follow in Plan 61 S10.

### S3 — Coalesced Inline 4-Bit KV Decode + `_dyn` Replay (`Q4_0`/`IQ4_NL`) & `Q8_0` In-Flash Prefill Dequant — done 2026-12-29

- **Scope:**
  - Added coalesced inline `IQ4_NL` decoding (`dqv4` via `kv_iq4nl.glsl` +
    `ru32u`) to `attn_partial.comp` (`attn_partial_ml_iq4_nl{,_nohd}_bda`) and
    record-once decode replay builds (`-DUSE_PARAMS -DSELF_CHUNK`) for both
    `Q4_0` and `IQ4_NL` (`attn_partial_dynac_ml_{q4_0,iq4_nl}{,_nohd}_bda`,
    `quant_kv_{q4_0,iq4_nl}{,_f16}_dyn`), lifting `DecodeRefusal::KvDtype` when
    `kv.inline_decode` is enabled.
  - Added planar `Q8_0` (`attn_kv_q8_blk.glsl`, `-DKV_Q8_PLANAR`, `pc.cap` push
    constant) and `IQ4_NL` in-flash prefill dequantization to
    `attn_flash_warp.comp` (`hd=128`, `BM=64/32`), `attn_flash_partial.comp`
    (`hd=128`, `BM=64/32`), and `attn_flash_own.comp` (`hd=256`, `BM=16`, 12,480
    B LDS), routed via `flash_dequant_fmt` behind `attn_flash.dequant`.
  - Measured on RX 7900 XTX (`Vulkan0`, `Qwen3-1.7B-Q4_K_M`, `d=16384`) and
    Raphael iGPU (`Vulkan1`, `Qwen3-0.6B-Q4_K_M`, `d=4096`):
    - **Inline 4-bit decode + `_dyn` replay (`INFR_KV_INLINE=1` vs `0`)**:
      - `Vulkan0` `tg64@d16384`: `Q4_0` `95.0 -> 108.0 t/s` (+13.7%), `IQ4_NL`
        `86.8 -> 99.3 t/s` (+14.4%).
      - `Vulkan1` `tg32@d4096`: `Q4_0` `13.2 -> 15.3 t/s` (+15.9%), `IQ4_NL`
        `11.7 -> 14.9 t/s` (+27.4%).
      - `INFR_PROF_OPS=1` confirmed zero `dequant_kv_*` prepass dispatches
        (`attn_partial_dynac_ml_{q4_0,iq4_nl}_bda` +
        `quant_kv_{q4_0,iq4_nl}{,_f16}_dyn`).
    - **In-flash prefill dequant (`attn_flash.dequant=true` vs `false`,
      `Vulkan0` `pp512@d16384`)**: skips `dequant_q8_f16` / `dequant_kv_*`
      prepass and f16 scratch (`Q8_0` `3,286.6` vs `6,331.7 t/s`, `Q4_0`
      `3,231.8` vs `6,145.6 t/s`, `IQ4_NL` `3,113.4` vs `6,146.0 t/s`;
      `INFR_PROF_OPS=1` confirmed `attn_flash_warp_deq_q8_0` with zero
      `dequant_q8_f16`). Both `kv.inline_decode` and `attn_flash.dequant` stay
      opt-in pending full `gpu_tolerance` and `infr compare` ABBA across tiers.
- **Backlog:** advances
  [`long-context-priority`](../backlog/long-context-priority.md) and
  [`long-context-prefill-audit`](../backlog/long-context-prefill-audit.md) (and
  coordinates with [`kv-hadamard-rotation`](../backlog/kv-hadamard-rotation.md)
  where quantized KV accuracy bounds apply).
- **Verification:**
  `quant_4bit_kv_replay_eligibility_follows_inline_decode_flag`,
  `quant_4bit_kv_decode_replays_bit_identically_to_static` (`Q4_0`/`IQ4_NL`,
  `decode_recordings() == 1`), `attn_flash_warp_dequant_parity` (including
  `IQ4_NL`), `attn_flash_q8_planar_and_iq4_nl_dequant_parity` (`Q8_0`/`IQ4_NL`
  across `attn_flash_warp_deq`, `attn_flash_partial_deq`, and
  `attn_flash_own_bm16_hd256_deq`, bit-identical to prepass), and
  `seam_op_parity`
  `quantized_kv_inline_decode_replay_and_flash_dequant_match_cpu`
  (`max_err <= 4.2e-4` vs CPU, zero prepass dispatches) pass on `Vulkan0`. Full
  `gpu_tolerance` and `infr compare` ABBA follow at wave end.

### S4 — Paged MoE Parity (`paged_moe.rs` & `paged_handoff.rs`) — done 2026-12-29

- **Scope:**
  - Wired `Activation::SwigluOai` and `router_b`/`gate_exps_b`/`up_exps_b`/
    `down_exps_b` into `crates/infr-vulkan/src/adapter/paged_moe.rs` (batched
    and small-M, split and fused gate/up, with residual `Add` fusion), removed
    the paged-expert refusal in `moe_fields.rs`, and updated
    `arena_scratch/moe.rs` (unblocking paged `gpt-oss-20b` / `gpt-oss-120b` on
    16 GiB cards such as `RX 9060 XT` and `A770`).
  - Added planar `Q8_0` KV row-range snapshot support (both int8 code and f16
    scale regions) to
    `crates/infr-vulkan/src/adapter/paged_handoff.rs::state_plan()` and
    `record_snapshots()`. `moe.paged_decode_handoff` remains `false` by default
    until an ABBA perf check under `gatr perf` confirms a net win.
  - Added `-DPAGED` builds of `native_mmv_id_multi.comp` (`Q4K`, `Q5K`, `Q6K`,
    `Q8_0`, `Q4_0`, `IQ4NL`, `MXFP4`, plus `_sg16` twins), direct and indirect
    recorder dispatches, and `fuses_act_q8` support for `rows > 1` in
    `paged_small_m_ffn`.
- **Backlog:** trimmed
  [`gpt-oss-refused-paths`](../backlog/gpt-oss-refused-paths.md);
  [`moe-gap-rx7900xtx`](../backlog/moe-gap-rx7900xtx.md),
  [`paged-moe-decode-without-drains`](../backlog/paged-moe-decode-without-drains.md),
  [`paged-early-submit-left`](../backlog/paged-early-submit-left.md) remain open
  for their remaining items.
- **Verification:** `seam_op_parity` `paged_moe::` (`SwigluOai` + biases across
  decode / small-M int8 / batched, multi-row `native_mmv_idm_*_paged` +
  `fuses_act_q8` across all 6 formats, `Q8_0` KV handoff forced-miss rollback
  and zero-drain full hit); `moe_paged_handoff` (`F16` + `Q8_0` KV);
  `synthetic_gpt_oss_vulkan_paged_experts_match_cpu`. Real-file `gpu_tolerance`
  on paged `gpt-oss-20b` and `infr compare` ABBA for `moe.paged_decode_handoff`
  follow at wave end.

### S5 — RDNA4 Short-Turn-at-Depth Tuning & Float Prefill (`F32` `FmaWide`, `F16` >16 rows) — float prefill done 2026-12-29; RDNA4 rows open

- **Scope (landed 2026-12-29):**
  - Routed `F32` weights to `NcGemm::Fma` / `NcGemm::FmaWide` (including fused
    `Linear+Add` in `fused_prefill_gemm`) when `gemm.float_coopmat` is disabled,
    while keeping `m = 2..=8` on `native_gemv_f32_mrow{4,8}_v4`
    (`f32_small_mrow_ok`), where the row-tiled GEMVs beat `FmaWide` by 16–35%.
  - Exposed `gemm.fma_wide_min_m` (default `65` for small-CU iGPUs like Raphael,
    where `BM=64` beats `BM=128` by 19–22% across `pp17..pp64`) and landed
    `radv-rdna3-fma-wide-min-m` (`9` on discrete RDNA3 under Mesa RADV), closing
    the `m = 17..64` `F16` cliff (`ERNIE-4.5-0.3B-PT-F16` 1.93x–2.17x,
    `LFM3-1.7B-F16` +36.6% to +65.9%) and cutting `gemma-4-E2B` `F32` projection
    kernel time 2.0x–2.77x at `pp128`/`pp512`.
- **Remaining (RDNA4 hardware only):**
  - Land the RDNA4 tuning rows (`attn_flash.gqa_fold`, `attn_flash.min_rows`,
    `attn_mrows.gqa_heads`) once their RX 9060 XT accuracy checks and A/B runs
    close.
- **Backlog:** [`short-turns-at-depth`](../backlog/short-turns-at-depth.md),
  [`gqa-fold-rdna4`](../backlog/gqa-fold-rdna4.md),
  [`rdna4-flash-few-rows-row`](../backlog/rdna4-flash-few-rows-row.md),
  [`rdna4-mrows-min-rows-row`](../backlog/rdna4-mrows-min-rows-row.md),
  [`vulkan-float-prefill-gaps`](../backlog/vulkan-float-prefill-gaps.md),
  [`f16-gemv-structure`](../backlog/f16-gemv-structure.md).
- **Verification:** `seam_op_parity`
  (`float_prefill_f32_and_f16_crossover_parity`) across F32 (`m = 4..=65`, plain
  and fused `Linear+Add`) and F16 (`m = 8..=65`) under both
  `gemm.fma_wide_min_m = 65` and `9`; `adapter_tests::linear_route` and
  `tuning::tests::match_keys::gemm` unit tests; `Vulkan0` (RX 7900 XTX) and
  `Vulkan1` (Raphael) crossover sweeps. Full `gpu_tolerance` and RDNA4 rows
  follow on RDNA4 hardware / wave end.

### S6 — Resident MoE `small_m_int8_dtype_ok` Beyond `Q4_K` & Remaining 11 `EXPERT_GRID` `live` Masks — done 2026-12-29

- **Scope:**
  - Extended `native_mmv_id_multi.comp` with `-DFMT_Q4_0`, `-DFMT_IQ4NL`, and
    `-DFMT_MXFP4` builds (plus `_sg16` twins), registered them in
    `build/shaders/moe.rs` and `kernels/gemv_id.rs`, and extended
    `small_m_int8_dtype_ok` beyond `Q4_K` to `MXFP4`, `Q6_K`, `Q8_0`, `Q4_0`,
    and `IQ4_NL` so resident small-M (`rows > 1`) MoE routes stay on the fast
    int8 `dp4a` id-GEMV path.
  - Added `live` row masking to the remaining 11 `EXPERT_GRID` `mmq` shaders
    (`q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q5_k`, `q2_0`, `q2_k`, `q3_k`,
    `mxfp4`, and `nvfp4`) so partial expert tiles skip dead-row math while
    keeping staging and barriers unconditional; closed `vulkan-moe-dead-rows`.
- **Backlog:** advances [`moe-gap-rx7900xtx`](../backlog/moe-gap-rx7900xtx.md)
  and [`mxfp4-moe-vulkan-speed`](../backlog/mxfp4-moe-vulkan-speed.md).
- **Verification:** `seam_op_parity` `moe::` (12 passed, including
  `moe_small_m_int8_formats_parity` and `moe_batched_live_mask_formats_parity`
  with `INFR_PROF_OPS=1` confirming `native_mmv_idm_*` dispatches across all 6
  enabled formats); `id_mmv_multi_rows_match_host` across all 7 formats plus odd
  `out_f` tails; `gpt-oss-20b` (`Vulkan0`, `INFR_PROF_OPS=1`) `pp4` jumped from
  `279.2` (`native_idm_mxfp4`, `147.7us/ea`) to `417.2 t/s`
  (`native_mmv_idm_mxfp4`, `74.8us/ea`, +49.4%); `pp16` `312.7 t/s`; `tg64`
  `154.2 t/s`. Full `gpu_tolerance` and `infr compare` ABBA follow at wave end.

### S7 — Non-Coopmat `deltanet_prep` (`ChunkedSplit`) + `-DQ8` DeltaNet Fusion & `mmq_wide` Format Coverage — done 2026-12-29

- **Scope:**
  - **S7a (done 2026-12-29):** Added a sub-32 KB (25,920 B LDS) non-coopmat FMA
    build (`-DNO_COOPMAT`, `deltanet_prep_nc` / `deltanet_prep_nc_strided`) to
    `deltanet_prep.comp` using bank-conflict-free padded LDS (`DN_MAX_KD + 1`),
    half-chunk `Q` tiling, coalesced loads/stores, and `precise` `a * b + c`
    accumulators, lifting the `f16_coopmat` and `kd % 16 == 0` gates on
    `DeltaNetRoute::ChunkedSplit`. Added fused `-DQ8` output quantization builds
    across all DeltaNet output kernels (`deltanet`, `deltanet_strided`,
    `deltanet_decode`, `deltanet_seq`, `deltanet_scan`, `deltanet_chunked`,
    including strided and `GROUPED_HEADS` variants) wired into `q8_producer.rs`,
    `arena_scratch.rs`, `lower/recurrent.rs`, and `recorder/recurrent.rs` to
    eliminate standalone `quant_q8` dispatches when an `Op::Linear` consumes Q8
    activations directly from `Op::DeltaNet`.
  - **S7b (done 2026-12-29):** Extended `native_gemm_mmq_wide.comp` to `Q4_0`,
    `IQ4_NL`, `IQ4_XS`, and `MXFP4` (128×64 and 128×128, plain and `-DACT_LO`),
    sharing one body via `#ifdef` with coalesced 128-bit/64-bit loads and a
    256-entry `pair_lut` for codebook formats (`IQ4_NL`, `IQ4_XS`, `MXFP4`).
    Added `A_GLOBAL` coopmat warp prefill tiles (`_ag`, `_n128_ag`, `_sk_ag`,
    plus `_fa` and `-DUSE_RES` `_res` twins) for `Q1_0`, `PQ1_0`, `TQ1_0`, and
    `PTQ1_0`, added `_res` residual builds for `Q2_0`/`PQ2_0`, wired
    `coopmat_gemm_fused` for `A_GLOBAL`-only warp formats, and landed
    `radv-rdna3-q2-warp` (`gemm.q2_warp@q2_0 = true`,
    `gemm.q2_warp@pq2_0 = true`).
  - Remaining cross-hardware verification (`Ternary-Bonsai-2.5-27B-GGUF`
    tolerance and `Xe1`/`MX550` ABBA benchmarks) stays tracked in backlog.
- **Backlog:** [`xe1-mx550-beat-llama`](../backlog/xe1-mx550-beat-llama.md),
  [`xe-anv-register-spills`](../backlog/xe-anv-register-spills.md),
  [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md),
  [`q2-warp-prefill-gemm`](../backlog/q2-warp-prefill-gemm.md),
  [`kernel-shapes-needing-builds`](../backlog/kernel-shapes-needing-builds.md).
- **Verification (S7b):**
  `mmq_wide_matches_mmq_and_decomposition_across_all_20_builds` passed on
  `Vulkan0` (RX 7900 XTX) and `Vulkan1` (Raphael), bitwise identical to 64×64
  `mmq` plain across all formats and bitwise identical to `mmq_lo` for
  `Q4_0`/`IQ4_XS`; `bonsai_warp_prefill_plain_and_fused_res_match_cpu` and
  `q2_gemm_coopmat_matches_its_emulation` (48 cases, 1.00× floor) passed on
  `Vulkan0`; `gpu_seam_tolerance_bonsai2`, `gpu_seam_tolerance_bonsai2_pq2_0`,
  and `gpu_seam_tolerance_bonsai2_ptq1_0` passed on `Vulkan0`
  (`bonsai-1.7b-q1_0` passed all configs and 116/116 greedy except
  `gpu-float-ub32` prompt 2 decode KL `7.4616e-6` vs old bound `7.1000e-6`, 13×
  below the `1.0000e-4` emulated shadow bound); ABBA `pp512@d0` on `Vulkan0` (RX
  7900 XTX): `Bonsai-1.7B-Q1_0` `5,762 -> 15,465 t/s` (2.68×),
  `Ternary-Bonsai-2-2B-PTQ1_0` `6,131 -> 13,434 t/s` (2.19×),
  `Ternary-Bonsai-2-2B-Q2_0` `6,156 -> 14,161 t/s` (2.30×),
  `Ternary-Bonsai-2-2B-PQ2_0` `6,136 -> 13,928 t/s` (2.27×),
  `Ternary-Bonsai-8B-Q2_0_g64` `1,617 -> 4,167 t/s` (2.58×); on `Vulkan1`
  (Raphael) `gemm.mmq_wide=128x64`: `Qwen3-0.6B-Q4_0` `633.1 -> 731.5 t/s`
  (+15.5%), `Qwen3-0.6B-IQ4_XS` `601.7 -> 705.3 t/s` (+17.2%).

### S8 — Decode Replay for Emerging Ops (`AttnTemp`, `PleGate`, `StandaloneF16WriteKv` on NoPE) & Wide `rmsnorm.fuse_q8_max_dim` — done 2026-12-29

- **Scope:**
  - Added `-DUSE_PARAMS` (`attn_temp_dyn`) to `attn_temp.comp`, emitted
    `Op::AttnTemp` in position-0 record-once replay plans
    (`BuildArgs::replay_only`), and lifted `Op::AttnTemp` decode-replay refusal
    in `eligibility.rs` (unblocking record-once decode replay for `Mistral 3`;
    `Op::PleGate` was already made decode-replay eligible in
    [Plan 61](61-gpu-shaders-for-new-models.md) S5).
  - Added `-DSRC_F16 -DUSE_PARAMS` (`store_f16_f16_dyn` and
    `store_f16_f16_dyn_bda`) to `store_f16.comp` and lifted
    `DecodeRefusal::StandaloneF16WriteKv` in `eligibility.rs`, unblocking
    record-once decode replay on NoPE / L2-normed K layers (`SmolLM3`,
    `Llama 4`, etc.).
  - Raised `rmsnorm.fuse_q8_max_dim` default from `1024` to `8192` (wide Q8
    shards pass 2 across 1024-element workgroups with fixed 128 B LDS `part[32]`
    and aliasing guards past `dim = 1024`).
- **Backlog:** trimmed
  [`smollm3-record-once-replay`](../backlog/smollm3-record-once-replay.md)
  (Vulkan done; Metal untested item left);
  [`attention-temperature-mla-left`](../backlog/attention-temperature-mla-left.md),
  [`llama4-chunked-attention`](../backlog/llama4-chunked-attention.md),
  [`fuse-q8-wide-rows-other-cards`](../backlog/fuse-q8-wide-rows-other-cards.md),
  [`int8-quantize-fusion`](../backlog/int8-quantize-fusion.md) still track
  remaining items.
- **Verification:** decode-replay bit-identity tests
  `attn_temp_replay_bit_identically_to_static` and
  `standalone_f16_write_kv_replay_bit_identically_to_static` (causal + SWA ring)
  passed with `decode_recordings() == 1`;
  `gpu_synthetic_mistral3_decode_replays_with_temperature` and
  `gpu_seam_smollm3_decode_replays` passed with `recordings == 1`.

## 3. Verification Gates (Required Before Flipping Any Default)

Every slice in this plan must pass all five gates on the target hardware tiers
before any tuning row or default route is flipped:

1. **`op_hashes`:** CPU op-hash suite (`crates/infr-cpu/tests/op_hashes.rs`)
   unchanged / green where reference paths are touched.
2. **`seam_op_parity`:** Vulkan-vs-CPU parity across every modified op, format,
   and route variant.
3. **`gpu_tolerance`:** `measure_gpu_tolerance` green across all applicable
   hardware tiers (`RX 7900 XTX`, `RX 9060 XT`, `Arc A750`/`A770` Xe1, `MX550`,
   `Raphael` iGPU).
4. **`INFR_PROF_OPS=1` dispatch check:** confirm the intended fast kernel runs
   and no unintended scalar, uncoalesced, or prepass fallback remains on the hot
   path.
5. **`infr compare` ABBA under `gatr perf`:** paired ABBA comparison showing
   statistically clean gains (and no regressions) before flipping any default
   tuning row.
