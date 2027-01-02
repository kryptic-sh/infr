# Attention and DeltaNet

Vulkan tuning parameters for flash prefill, non-flash coopmat prefill,
non-coopmat flash prefill, canvas split-K, rows-batched split-K, decode split-K,
Multi-Head Latent Attention (MLA), and DeltaNet (`attn_flash.*`, `attn_pv.*`,
`attn_nonfa.*`, `attn_canvas.*`, `attn_nc_fa.*`, `attn_split.*`,
`attn_decode.*`, `attn_mrows.*`, `mla.*`, `kv.*`, `deltanet.*`,
`deltanet_seq.*`). See [`../kernel-tuning.md`](../kernel-tuning.md) for
resolution levels, CLI inspection, and overrides.

## Cooperative-matrix flash prefill entry and variants (`attn_flash.*`)

### `attn_flash.min_rows`, `min_head_rows`, `min_kv_deep`

These three set the small-`m` deep-KV entry floors for flash prefill (64+ query
rows take flash at any depth):

- **`attn_flash.min_rows`:** `0..=usize::MAX`, default `8`; lowered to `4` for
  discrete AMD RDNA3 under Mesa RADV (`radv-rdna3-flash-few-rows`). Fewest query
  rows that take flash attention (and the non-coopmat flash tier) at
  `attn_flash.min_kv_deep+` keys.
- **`attn_flash.min_head_rows`:** `0..=usize::MAX`, default `64` (measured on RX
  7900 XTX at 32k depth: `8` rows x `8` KV heads wins, `8` x `4` loses); lowered
  to `16` for discrete AMD RDNA3 under Mesa RADV (`radv-rdna3-flash-few-rows`).
  Fewest `query rows * KV heads` tiles that take coopmat flash attention below
  64 query rows (also the ceiling below which `attn_mrows` widens to 8 rows at
  `hd == 128`).
- **`attn_flash.min_kv_deep`:** `0..=usize::MAX`, default `8192`; lowered to
  `1024` for integrated Intel Xe1 under Mesa ANV
  (`intel-xe-lp-anv-integrated-attn-depth-short`) and integrated AMD RDNA2 under
  AMD Windows (`amd-proprietary-rdna2-integrated-attn-depth-short`). Fewest
  cached keys for the small-`m` flash tier across coopmat flash, GQA-folded
  flash (`flash_fold_plan`), and non-coopmat flash (`attn_nc_fa`).

### `attn_flash.force_bm32`

- **Type / default:** `bool`, default `false`; a built-in row turns it on for
  AMD RDNA4 under RADV (`radv-rdna4-flash-bm32`).

Always takes the 32-row flash tile (`_bm32`) instead of 64 rows when shared
memory allows and the tile is full.

### `attn_flash.row_own`

- **Type / default:** `bool`, default `false`; built-in rows turn it on for
  discrete AMD RDNA3 (`radv-rdna3-flash-row-own` under RADV and
  `amd-proprietary-rdna3-flash-row-own` under AMD Windows).

Puts the cooperative-matrix flash prefill's `O` tile in loop-carried
accumulators (`attn_flash_own`) instead of the shared `Os` slab. The
online-softmax rescale goes through a 1 KB per-subgroup scratch, dropping shared
memory from 62,208 to 37,632 bytes at 64 query rows so another workgroup fits a
WGP. Output is bit-identical to `attn_flash_warp` at the same split boundaries.

### `attn_flash.hd256`

- **Type / default:** `bool`, default `true`.

Serves a head-dim-256 causal prefill on the bound direct-read path from the
dedicated `attn_flash_own_bm16_hd256` build (`BM=16`, `HD_TILE=256`, 588 B/row =
9,408 B shared memory; `attn_flash.stage`, `dequant`, and `kv_bda` stay
`hd=128`-only), with f16 K/V (a quantized cache goes through `dequant_kv_f16`),
padded scratch, and a 64-key tile-padded K read within cache capacity;
`attn_flash_combine` loops over the head when `hd > 128`. Off, the flash gate
refuses `hd=256` and takes the non-FA coopmat path (`attn_qk_warp`,
`attn_softmax`, `attn_pv_warp`) from 64 rows, else split-K or `attn_kv`.

**RX 9060 XT measurement (RADV, Mesa 26.3.1, 2026-12-26, `33035fedb` + local
gate patch):** Qwen3.5-0.8B `Q4_K_M`, `infr bench -p 512 -n 0 -d D -r 8` (mean
of last 6 reps, two runs per arm):

| KV cache | Depth | on (`t/s`)       | off (`t/s`)    |
| -------- | ----- | ---------------- | -------------- |
| f16      | 16384 | 11816.4, 11740.9 | 7014.6, 7013.6 |
| f16      | 32768 | 8980.0, 8964.6   | 3500.6, 3495.5 |
| q8_0     | 16384 | 11331.8, 11250.8 | 6846.6, 6837.2 |
| q8_0     | 32768 | 8548.1, 8533.6   | 3427.2, 3422.4 |

Per-op relative L2 against f64 host attention (8 Q heads, 2 KV heads, `hd=256`):
at 180 / 1900 keys, f16 `flash` `1.05e-5` / `2.25e-5`, `non-FA` `1.69e-4` /
`2.12e-4`, `attn_kv` `3.3e-7` (180), `split-K` `4.4e-7` (1900); q8_0 `flash`
`2.13e-4` / `2.54e-4`, `non-FA` `2.72e-4` / `3.31e-4`.

### `attn_flash.sg_rows`

- **Type / default:** `bool`, default `false`; on for AMD RDNA4 under RADV
  (`radv-rdna4-flash-sg-rows`) and discrete AMD RDNA3
  (`radv-rdna3-flash-sg-rows` and `amd-proprietary-rdna3-flash-sg-rows`)
  ([`perf/vulkan-long-context.md`](../perf/vulkan-long-context.md)).

Sends coopmat flash prefill (`hd=128`, bound f16 KV cache) to `attn_flash_sg`,
in which each of a workgroup's four subgroups owns 16 query rows outright (4 KB
score slab each, `O` in accumulators, no workgroup barrier; 16 KB shared vs 31
KB in `attn_flash_warp_bm32`). Bit-identical to `attn_flash_warp` / `_bm32` at
one split and several. Replaces warp and `attn_flash.row_own` kernels; devices
without subgroup shuffle and vote keep it off.

### `attn_flash.coopmat2`

- **Type / default:** `bool`, default `false`.

Opt-in `VK_NV_cooperative_matrix2` builds (`attn_flash_cm2` at `hd` 64, 128, 256
and 512 with a bound f16 KV cache, and the 576/512 MLA flash), keeping
`S`/`P`/`O` as workgroup-scope matrices with in-fragment online softmax
(`coopMatPerElementNV`, `coopMatReduceNV`). Requires `cm2:y`, 16x16x16 f16
coopmat, and `attn_flash.warp`; takes precedence over `gqa_fold`, `sg_rows`, and
`row_own`, always taking the 64-row tile (32 rows at `hd=512` and for MLA).
Output bits move against warp builds within CPU bounds. Unvalidated on hardware
(compile-checked and `spirv-val`-validated;
`attention_prefill_flash_coopmat2_matches_cpu` is the parity test, at `hd=128`
only).

### `attn_flash.cm8`

- **Type / default:** `bool`, default `false`; on for discrete Intel Xe1 under
  Mesa ANV (`intel-xe1-discrete-attn-flash-cm8`).

Runs the prefill attention of head dims 128 and 256 on 8x8x16 f16 cooperative
matrices (`attn_flash_cm8`), written for the XMX of Intel's DG2 cards, which has
that tile and no 16x16x16 one. It takes what `attn_nc_fa` would take, sliding
windows and wrapped ring caches included, and shares its `attn_nc_fa.gqa_heads`,
which changes no value. It needs a pinnable subgroup of 8, and a probe at
startup checks how the driver lays an 8x8 accumulator out; where either is
missing, where the shared memory is too small or the driver refuses the kernel's
pipeline, at any other head dim, under a bidirectional mask, on a layer with
attention sinks, and with `INFR_COOPMAT=0`, `attn_nc_fa` runs. With
`attn_nc_fa.enabled=false` the parameter is accepted and never reached. Unlike
`attn_nc_fa` it rounds probabilities to f16, scaled by 2^15 first so that a long
tail of small ones is kept, which moves an output by at most about 5e-4 of the
largest value; and a non-finite V masked for only part of a tile makes those
rows NaN, as in the other coopmat flash kernels. Its loops fold on multiples of
32 keys (64 at head dim 256). On an Arc A750 (Mesa 26.3.3, `INTEL_DEBUG=cs`,
2026-12-25) all six builds compile without register spills.

On an Arc A770 (Mesa 26.2.4 ANV, Qwen3-1.7B `Q4_K_M`) `pp512` gains `+2.3%` at
`d0`, `+17.9%` at `pp8192@d0`, `+63.4%` at `d16384` (`738.2 -> 1206.3 t/s`) and
`+79.0%` at `d32768` (`421.9 -> 755.2 t/s`) in an ABBA, the same on
`gemma-4-E4B-it` (`+1.1%` to `+2.1%`), and `pp16`–`pp64` at `d16384` gain
`+21.7%` to `+26.4%` in a single A/B; an Arc A750 (Mesa 26.3.3 ANV, Qwen3-0.6B)
gains `1.27x` at `d16384` and `1.46x` at `d32768`. Its output is not
`attn_nc_fa`'s bit for bit: greedy text changes on gemma-3-1b (not on
Qwen3-0.6B), and on the Arc A750 `gpu_deep_tolerance_gemma3` failed with it on
at `c5cc15aec` and fails both ways at `49f3b1020`, the known miss at position
8275 ([`backlog/a750-deep-context.md`](../backlog/a750-deep-context.md)).
`gpu_seam_tolerance_gemma3` passed on both arms at `c5cc15aec` only through the
test's order floor (one int8 decode row at KL `2.81e-2` over the `2.68e-2`
limit), at `0.84` and `0.70` of its limits at `49f3b1020`.

### `attn_flash.gqa_fold`, `fold_max_splits`, `fold_kv_per_split`

- **`attn_flash.gqa_fold`:** `bool`, default `false`; on for discrete AMD RDNA3
  (`radv-rdna3-flash-gqa-fold` and `amd-proprietary-rdna3-flash-gqa-fold`)
  ([`perf/vulkan-long-context.md`](../perf/vulkan-long-context.md)). Folds a KV
  head's `g = nh/nkv` query heads into a tile's `(token, query head)` rows on
  flash-admitted small-`m` GQA calls (`rows * nkv >= attn_flash.min_head_rows`,
  `rows < 64`, `kv_len >= attn_flash.min_kv_deep`, bound f16 cache at `hd=128`
  with `attn_flash.warp = true`), selecting `attn_flash_own_fold{,_bm32,_bm16}`
  ahead of `sg_rows` and `row_own`, and raising split-K count to refill the
  shrunken grid. Output bits may move where split boundaries change.
- **`attn_flash.fold_max_splits`:** `2..=64`, default `32`. Most split-K
  partials the GQA fold raises to (sizes partials scratch for the resolved
  count).
- **`attn_flash.fold_kv_per_split`:** `1..=u32::MAX`, default `256`. Fewest keys
  a raised GQA-fold split covers (at the 8k-key floor a 4-KV-head model's single
  folded tile still reaches 1 WG/CU on a 96-CU part).

### `attn_flash.warp`, `kv_bda`, `stage`, `dequant`, `fresh_acc`

- **`attn_flash.warp`:** `bool`, default `true`. Takes register-tiled warp
  builds (`attn_flash_warp*` and `own`/`sg`/`fold`) at `hd=128`; off takes
  `attn_flash` or `attn_flash_partial`.
- **`attn_flash.kv_bda`:** `bool`, default `false`. Reads f16 KV cache by 64-bit
  device address (`_bda` builds; staged and dequant builds ignore it). Measured
  slower on RDNA3 RADV (`0.83x` at `pp512@d8192`, `39032c6f`).
- **`attn_flash.stage`:** `bool`, default `false`. Stages f16 KV through shared
  memory (`attn_flash_partial` staged builds, always split-K partial + combine).
- **`attn_flash.dequant`:** `bool`, default `false`. Decodes `Q4_0`/`Q4_1`/
  `Q5_0`/`Q5_1` KV cache inside the flash kernel instead of a `dequant_kv_f16`
  prepass (wins over `attn_flash.stage`).
- **`attn_flash.fresh_acc`:** `bool`, default `false` (no built-in row yet;
  throughput unmeasured). Selects `_fa` fresh-accumulator twins of `hd=128` f16
  flash builds (`attn_flash_sg`, `attn_flash_warp*`, `attn_flash_own*`,
  `attn_flash_own_fold*`), summing each 64-key block's `P·V` into zeroed
  accumulators before f32 addition into `O`. Removes `86%` to `99%` of RDNA4's
  one-signed WMMA accumulate bias (`attn_flash_few_rows_tests` gate;
  [`rdna4-coopmat-accumulate`](../backlog/rdna4-coopmat-accumulate.md)), with
  identical VGPR/occupancy/zero-spill stats on RX 9060 XT RADV.

_(Note: `attn_flash_reg.force_br64` is deliberately not a tuning parameter:
`attn_flash_reg` has no production caller, only recorder GPU tests.)_

## Flash prefill split-K policy

- **`attn_flash.splits`:** `0..=8` (`ATTN_PREFILL_MAX_SPLITS`), default `0`.
  Explicit flash-attention prefill split-K count (`0` = use the policy
  parameters below; partials scratch is sized for up to `8`).
- **`attn_flash.full_wg`:** `0..=u32::MAX`, default `1024`. Policy: no split
  once the plain grid has this many workgroups.
- **`attn_flash.target_wg`:** `0..=u32::MAX`, default `2048`. Policy: split to
  about this many workgroups.
- **`attn_flash.max_splits`:** `2..=8`, default `8`. Policy: most splits.
- **`attn_flash.min_kv`:** `0..=u32::MAX`, default `4096`. Policy: no split
  below this many keys.
- **`attn_flash.kv_per_split`:** `1..=u32::MAX`, default `2048`. Policy: at
  least this many keys per split.

## Non-flash coopmat prefill and P·V split-K policy (`attn_nonfa.*`, `attn_pv.*`)

For prefills of `64+` rows that the flash tier does not take (e.g., head dims
other than 128/256):

- **`attn_nonfa.qk_warp`:** `bool`, default `true`. Takes the 8-warp `BN=256`
  `attn_qk_warp` for `Q·Kᵀ`, else 4-warp `attn_qk`.
- **`attn_nonfa.pv_warp`:** `bool`, default `true`. Takes the 8-warp `BN=128`
  `attn_pv_warp` for `P·V` where `hd % 128 == 0`, else 4-warp `attn_pv`.
- **`attn_pv.splits`:** `0..=8` (`ATTN_PREFILL_MAX_SPLITS`), default `0`.
  Explicit non-flash coopmat `P·V` split-K count (`0` = use policy below).
- **`attn_pv.full_wg`:** `0..=u32::MAX`, default `1024`. Policy: no split once
  plain grid has this many workgroups.
- **`attn_pv.target_wg`:** `0..=u32::MAX`, default `2048`. Policy: split to
  about this many workgroups.
- **`attn_pv.max_splits`:** `2..=8`, default `8`. Policy: most splits.
- **`attn_pv.min_kv`:** `0..=u32::MAX`, default `4096`. Policy: no split below
  this many (padded) keys.
- **`attn_pv.kv_per_split`:** `1..=u32::MAX`, default `2048`. Policy: at least
  this many keys per split.

**Non-flash route selection (`nonfa_route`, not a parameter):** picks the 4-byte
`f32` score tile where it and split-K partials fit one storage binding; else
split-K (`f32` scores) with the smallest of `512` or `1024` keys that fits
(`nonfa_refused_split_chunk`); else the `f16`-score build
(`attn_qk{,_warp}_s16`, `attn_softmax_s16`); else lower tiers (`lower_op` errors
past 2,096,896 keys at 64 rows of 16 heads).

## Non-coopmat flash prefill and canvas attention (`attn_nc_fa.*`, `attn_canvas.*`)

### `attn_nc_fa.enabled`

- **Type / default:** `bool`, default `true` on every device.

Enables the non-coopmat flash attention tier (`attn_nc_fa`) for static attention
on a device without f16 cooperative matrices (and bidirectional masks); `false`
falls through to split-K or the scalar kernel.

### `attn_nc_fa.pv_unroll8`

- **Type / default:** `bool`, default `true` on every device.

Unrolls `PV_UNROLL` keys at a time (groups of four) in `attn_nc_fa`'s `P·V` loop
to avoid register spills on RADV GCN; off takes `-DPV_FULL_UNROLL` (`_pvfull`
twins). Same arithmetic and summation order; flat on the MX550.

### `attn_nc_fa.gqa_heads`

- **Type / default:** `{1, 2, 4}`, default `2` across all Vulkan devices
  (promoted bit-identical cross-tier win across integrated Intel Xe1 ANV,
  integrated AMD RDNA2 AMD Windows, and NVIDIA MX550).

Query heads of one KV group a non-coopmat flash prefill (`attn_nc_fa`) workgroup
takes (`_g2`/`_g4`, bit-identical to `1`; layers where the value does not divide
`nh / nkv` take the largest of `2` and `1` that does).

### `attn_nc_fa.rows`

- **Type / default:** `{32, 64}`, default `32` on every device (no built-in row
  sets `64`).

Query rows per workgroup of `attn_nc_fa` (`_r64` builds, `-DROWS64`,
bit-identical to `32` for finite inputs;
`attention_prefill_nc_fa_masked_nonfinite_v` verifies finite results for masked
non-finite V). `64` requires GQA (`2` or `4` heads after narrowing),
`hd <= 256`, and `maxComputeSharedMemorySize >= 46848`
(`NC_FA_ROWS64_SHARED_BYTES`). Loses at depth on MX550 (`-18%` to `-22%` on
gemma-3-1b `d16384`/`d32768`) and Xe1 RPL-U (`-3%` to `-4%` at `pp4096`/
`pp512@d16384`, `+10%` at `d32768`) on `2d29dc53`.

_(On `attn_nc_fa.comp` staging: `e3157fa9` staged `Qs`/`K`/`V` in `f16vec4` to
fit ~27.5 KB shared memory; remaining `BN=32`/register-blocking ideas are
tracked in [scalar-flash-attention](../plan/scalar-flash-attention.md) N3.)_

### `attn_nc_fa.canvas_tile`

- **Type / default:** `bool`, default `false` on every device;
  `radv-rdna3-canvas-attn-tile` sets `true` on discrete AMD RDNA3 under Mesa
  RADV.

A Canvas-mask (DiffusionGemma) bidirectional `attn_nc_fa` launch over head dim
257..=512 takes the wider row tile (`attn_nc_fa_bidir_hd512_r32`,
`-DBIDIR -DROWS32`, 32 rows instead of the base hd=512 tile's 16, no `Q_ONCE`),
so one staged K/V stream serves twice the canvas rows. The Canvas mask gives
every row the same `[lo, kv_len)` range, so the tile's rows fold at the same
blocks and the output is bit-identical to the base tile (verified over partial
tiles, `lo` offsets and kv 264..4096). Needs a whole tiled tile's rows (32) and
`maxComputeSharedMemorySize >= 23680` (`NC_FA_BIDIR_R32_SHARED_BYTES`, within
the 32 KB every device guarantees); other bidirectional masks and hd <= 256 keep
the base tile, and hd > 512 never enters the bidir tier (`nc_fa_bidir_ok` gates
it at hd <= 512, and `attn_nc_fa_bidir_spv` has no build above it). Measured on
the RX 7900 XTX (RADV 26.3.3, 2026-12-31): DiffusionGemma's 5 hd=512
global-layer calls a step (256 canvas rows) went 325.2/325.5 -> 300.3/302.6 µs a
call at kv 257 (1.63 -> 1.51 ms/step) and 1091 -> 971.5/972.3 µs at kv 1025
(5.45 -> 4.86 ms/step); the isolated kernel bench
(`attention_prefill_nc_fa_bidir_bench`) has bimodal clocks on an idle run and
only resolves the kv 264 cell there (0.591 vs 0.598/0.629 ms one dispatch, GPU
segment time). The hd=256 layers keep their 32-row tile: a 64-row `_r64` build
was measured and declined (DG profile 25 calls a step 155.6 -> 185.8 µs, +0.75
ms/step; the isolated bench had it 15–30% slower at every kv) because its grid
drops to 64 workgroups on the 96-CU card. No kv-length gate was added: unlike
Metal's S4b `q4` tile the doubled-row f16 tile does not regress at short
context.

### `attn_nc_fa.min_head_rows`

- **Type / default:** `0..=usize::MAX`, default `24`; lowered to `16` on
  integrated Intel Xe1 ANV (`intel-xe-lp-anv-integrated-nc-fa-head-rows`) and
  raised to `28` on NVIDIA MX550 (`nvidia-mx550-nc-fa-head-rows`).

Fewest `query rows * KV heads` tiles that take `attn_nc_fa` below 64 query rows
at `attn_flash.min_kv_deep+` keys. Measured on Raphael iGPU (Mesa 26.3.1 RADV,
`gemma-3-1b-it` `Q4_K_M`, `8915c110`, 32 vs 24): `pp16` flat (`112.1`/`112.2`),
`pp24@8k` `137.0` -> `138.6`, `pp28@8k` `151.9` -> `160.8`, `pp28@16k` `126.2`
-> `135.5 t/s`.

### `attn_canvas.chunks`

- **Type / default:** `1..=usize::MAX`, default `3`.

Number of chunks the canvas-mask (DiffusionGemma) split-K attention cuts its
span into.

## Rows-batched split-K attention (`attn_mrows.*`)

Controls `attn_partial_mrows_c256` for small-`m` deep-KV prefills:

- **`attn_mrows.mode`:** `{"auto", "off", "force"}`, default `"auto"`. `auto`
  admits shapes via `min_rows`/`min_kv`; `off` disables; `force` runs wherever
  the kernel serves the shape.
- **`attn_mrows.min_rows`:** `2..=64`, default `12`; lowered to `2` on
  integrated Intel Xe1 ANV (`intel-xe-lp-anv-integrated-attn-depth-short`, after
  `subgroup = 16` lifted `pp2` by `+24.8%` to `+56.5%`), `2` on discrete Intel
  Xe1 ANV (`intel-xe1-discrete-attn-mrows`, Arc A770 Mesa 26.2.4 ANV ABBA
  `#208`, `3b96386`, `Qwen3-1.7B-Q4_K_M`: `+36–42%` on `pp4@d4k–d16k`,
  specifically `pp4@d4096` `+37.1%`, `pp4@d8192` `+42.0%`, `pp4@d16384`
  `+36.3%`, `pp16@d8192` `-0.1%`), `4` on integrated AMD RDNA2 AMD Windows
  (`amd-proprietary-rdna2-integrated-attn-depth-short`), and `2` on NVIDIA MX550
  (`nvidia-mx550-attn-depth-short`). At `hd == 128`, shapes with
  `rows * nkv < attn_flash.min_head_rows` also enter from 8 rows.
  - On RX 7900 XTX RADV (2026-12-20): `2`/`3`/`4` lose at `pp2`/`pp4` at
    `d16384`/`d32768` on Qwen3-0.6B/1.7B, keeping `12` as generic default.
  - On Raphael iGPU RADV (2026-12-20): `2` loses at `pp2` (`0.745x`/`0.807x`)
    and wins at `pp3`/`pp4@d16384`, pointing at `3` (no Raphael RADV row).
  - On RX 9060 XT AMD Windows 26.11.2 (`633b548e`, 2026-12-14): `min_rows = 3`
    with `min_kv = 4096` beats `12`/`8192` on `pp3`/`pp4@d16384`/`d32768` across
    Qwen3-0.6B/1.7B/8B and lifts `pp8`/`pp16`/`pp32@d4096` by `+18%` to `+53%`.
- **`attn_mrows.min_kv`:** `0..=usize::MAX`, default `8192`; lowered to `2048`
  on Intel Xe1 ANV (integrated and discrete) and integrated AMD RDNA2 AMD
  Windows, and `1024` on NVIDIA MX550.
- **`attn_mrows.gqa_heads`:** `{1, 2, 4}`, default `1`; `radv-rdna3-mrows-gqa4`
  sets `4` on discrete AMD RDNA3 under RADV. Query heads of one KV group a
  workgroup takes (`_g2`/`_g4`, bit-identical to `1`; V accumulates with
  explicit `fma` and selects `0.0` for masked keys' V on masked chunks).
  Measured slower on MX550 (`-9.7%` to `-27.3%`) and Xe1 ANV (`-59.0%` to
  `-81.5%` on `pp2`/`pp4@d8192`/`d16384`, 2026-12-15) due to SIMD32 register
  spills.
- **`attn_mrows.subgroup`:** `{16, 32}`, default `32`;
  `intel-xe-lp-anv-integrated-mrows-sg16` and `intel-xe1-discrete-attn-mrows`
  set `16` on integrated and discrete Intel Xe1 under ANV. Subgroup lanes pinned
  via `requiredSubgroupSize`: `16` (`-DSG=16`, `_sg16` builds) gives each lane
  two vec4s of head dim and sums over 16 lanes (**not** bit-identical to `32`,
  held to `Lanes16` + 4-subgroup PV emulation; devices unable to pin 16 or on
  wave64 resolve to `32`). On Intel Xe1 ANV 26.3.1, `INTEL_DEBUG=cs`
  spills/fills on 1-head BDA dropped `66/268` -> `13/89`, lifting
  `pp4@d8192`/`d16384` by `+58.9%` to `+81.9%` and passing the deep shadow gate
  (`gpu_deep_tolerance_qwen3` at `d4096`, `bbf05063`).

## Decode and static split-K attention (`attn_split.*`, `attn_decode.*`)

### `attn_split.target_chunks`, `min_chunk`, `max_chunk` (fixed)

- **`attn_split.target_chunks`:** fixed at `32` (`attn_live.comp`). Chunks per
  head in decode split-K attention.
- **`attn_split.min_chunk`:** fixed at `64`. Fewest keys per chunk in batched
  forward split-K attention (decode rows take `attn_split.decode_min_chunk`).
- **`attn_split.max_chunk`:** fixed at `1024` (`attn_partial.comp` stage bound).
  Most keys per chunk in static split-K attention; decode split-K stays capped
  at `512` in `attn_decode.comp`/`attn_live.comp`.

### `attn_split.decode_min_chunk`

- **Type / default:** `1..=512` (`ATTN_DECODE_MAX_CHUNK`), default `16` on a
  discrete device in the slow class (`!integrated && slow_class()`, i.e.
  wave64-only or neither matrix units nor accelerated int8 dot), else `64`.

Fewest keys per chunk of decode split-K attention and matching MTP verify
batches; changes the last bits of decode attention for every context under 32
times its value. Forcing `16` on RX 7900 XTX RADV (`Vulkan0`, 2026-11-23) passed
`infr tune check` on Qwen3-0.6B `Q4_K_M` (closest bound `0.53` on
`gpu-float-ub32` decode logit deviation; full table in
[`gemv.md`](gemv.md#gemvkq_fma)).

### `attn_split.decode_gqa_heads`

- **Type / default:** `auto`, `1`, `2`, `4`, `8`, or a ladder (`1@0;2@1;4@4`;
  see [`../kernel-tuning.md`](../kernel-tuning.md#ladder-values)). Default `"2"`
  (promoted cross-tier win across discrete AMD RDNA3, integrated AMD RDNA2,
  integrated Intel Xe1, and NVIDIA MX550). Built-in ladder rows: `auto`
  (`1@0;2@1;4@4`) on RX 7900 XTX RADV (`radv-rx7900xtx-decode-gqa-ladder`),
  `"2@0;4@4"` on RX 9060 XT RADV (`radv-rx9060xt-decode-gqa-ladder`), and
  `"1@0;2@1"` on integrated Intel Xe1 ANV
  (`intel-xe-lp-anv-integrated-decode-gqa-ladder`) and NVIDIA MX550
  (`nvidia-mx550-decode-gqa-ladder`).

Query heads of one KV group a decode split-K workgroup (`attn_decode`) takes at
`hd=64` (up to `8`) and `hd=128` (up to `4`) without a sliding window
(`attn_decode_hd64_g2`/`_g4`/`_g8`, `attn_decode_g2`/`_g4`, or
`attn_decode_g4_rowsplit` when `attn_decode.g4_rowsplit` is enabled at `hd=128`,
which raises any grouped `>= 2` step to `4` on 4:1+ `hd=128` layers while
leaving `hd=64` untouched, so forcing 2 heads on a 4:1+ `hd=128` layer requires
`attn_decode.g4_rowsplit=false`; layers where the step does not divide
`nh / nkv` take the largest built count that does). Without
`attn_decode.g4_rowsplit`, each head's arithmetic is that of 1; the row-split
4-head build sums its `P·V` pass in another order, and all builds are held to
the CPU reference within their computed bound. `auto` evaluates `1@0;2@1;4@4`
(`2@0;4@4` at `hd=64`) over
`(kv_len * nkv * hd * element_size * 2) / device.llc_bytes` (settling
`device.llc_bytes` before recording if needed;
[`perf/vulkan-decode.md`](../perf/vulkan-decode.md)). Pays once K/V exceeds LLC
(`+24.3%` on RX 7900 XTX Qwen3-8B `d32768`, `+7.0%` on Raphael Qwen3-1.7B
`d8192`, `+11%`–`+43%` on Xe1 Qwen3-0.6B `d16384`–`d32768`, `+3.5%` on MX550
Qwen3-0.6B `d4096`;
[`perf/vulkan-long-context.md`](../perf/vulkan-long-context.md)).

### `attn_split.combine_fast`

- **Type / default:** `bool`, default `false`; enabled on discrete Intel Xe1
  under Mesa ANV (`intel-xe1-discrete-decode-combine-fast`).

Gives the replayed split-K decode another second pass, `attn_combine_live_fast`
and `attn_combine_live_fast_q8` (the `-DCOMBINE_FAST` builds of
`attn_combine.comp`). The workgroup is one subgroup, so a `subgroupMax` takes
the place of two shared arrays and a barrier (a third of the shared memory is
left), a head whose size is a multiple of 32 gets a workgroup for every 32 dims
(of 64, for every 64 on a device that runs at 64 lanes), and the partials are
laid out by the most chunks a token can count (`attn_chunk::replay_stride`)
instead of by the recorded capacity. The output is bit-identical on the Arc A750
under ANV (Mesa 26.3.3); another driver may fuse a multiply-add in one build and
not in the other, so the test (`attn_combine_live_builds_match_their_emulation`)
holds both to a computed bound instead;
`attn_decode_builds_match_their_emulation` replays every `attn_decode` build
with the parameter off and on. Static decode and prefill keep their combine, and
so does a layer with attention sinks, whose term the packed builds do not have.

On an Arc A750 (Mesa 26.3.3, decode 2026-12-30, prefill 2026-12-28), `Q4_K_M`
files, t/s before and after, default tuning in both, beside llama.cpp `5090ef2`.
The decode cells compare `main` at `026213273` with `3c909d143`, the prefill
cells `main` at `f627af3be` with `fb42c9fc`; both later builds are commits on
the contributor's fork, not in this repo (branches `measured/combine-fast-5` and
`measured/combine-fast-2` there):

| Model         | Shape          | before | after  | llama.cpp | after/before | after/llama.cpp |
| ------------- | -------------- | ------ | ------ | --------- | ------------ | --------------- |
| Qwen3-0.6B    | `tg64@d4096`   | 173.09 | 180.67 | 128.66    | 1.044        | 1.404           |
| gemma-3-1b-it | `tg64@d16384`  | 118.56 | 120.77 | 107.64    | 1.019        | 1.122           |
| Qwen3-0.6B    | `pp512@d16384` | 808.63 | 806.31 | 916.41    | 0.997        | 0.880           |
| Qwen3-0.6B    | `pp512@d32768` | 377.21 | 376.09 | 494.75    | 0.997        | 0.760           |

At depth llama-bench restores its cache before every repetition and infr did not
pause here (#199). On this card removing the restore raised llama.cpp's `pp512`
and `tg64` at depth 16,384 by under 1%
([the restore pause on an Arc A750](../perf/benchmarking.md#the-restore-pause-on-an-arc-a750));
depth 4,096, depth 32,768 and gemma-3 were not measured that way, so don't read
a lead at depth from these cells. Prefill does not run this combine.

On an Arc A770 16 GB (DG2, Linux `6.18.64-Unraid`, Mesa 26.2.4 ANV, `xe` KMD;
`3abe5c0`, a commit on the contributor's fork, not in this repo, branch
`measured/combine-fast-6` there), the same binary with
`intel-xe1-discrete-decode-combine-fast` off and on
(`--set kernels.vulkan.tuning.disable=intel-xe1-discrete-decode-combine-fast`),
mean of the A1/A2 rounds of ABBA for the on arm (<0.1% variance there, none
given for the off arm), `Q4_K_M` files, `tg64` t/s:

| Model          | Shape         | off    | on     | on/off |
| -------------- | ------------- | ------ | ------ | ------ |
| Qwen3-1.7B     | `tg64@d4096`  | 122.35 | 127.37 | 1.041  |
| Qwen3-1.7B     | `tg64@d16384` | 71.42  | 71.66  | 1.003  |
| gemma-4-E2B-it | `tg64@d4096`  | 75.91  | 78.49  | 1.034  |
| gemma-4-E2B-it | `tg64@d16384` | 52.35  | 53.57  | 1.023  |
| gemma-3-1b-it  | `tg64@d4096`  | 136.29 | 135.24 | 0.992  |
| gemma-3-1b-it  | `tg64@d16384` | 118.08 | 117.13 | 0.992  |

gemma-3-1b-it loses 0.8% at both depths on the A770 (its two rounds agreed at
117.13), while it gained 1.9% at depth 16,384 on the A750: that model goes
different ways on the two cards.

An earlier A770 run ([#208](https://github.com/kryptic-sh/infr/issues/208),
`3c909d1`, a commit on the contributor's fork, not in this repo), off and on,
agrees in direction: Qwen3-1.7B gained 2.4% at depth 16,384 and gemma-3-1b-it
lost 1.4% there. No accuracy gate was reported for the A770.

Earlier runs of the two decode cells, before `attn_combine.comp` was ported to
native subgroup widths: `49270596e` against `5af77aff` (branch
`measured/combine-fast-3`) gave 172.57 to 182.05 (1.055) and 119.28 to 122.00
(1.023), `f627af3be` against `fb42c9fc` (the session of the prefill cells) 1.047
and 1.027.

Older cells, timed on the base `fc03887e` (before 0.11.0, so without the one-row
GEMV and the storage-only barriers), 2026-12-27: release build of `700221e2`, a
commit on the contributor's fork, not in this repo, parameter off and on. Its
combine builds predate that port, and its int8 ones also lack the 16-bit
activation sum of `ef535e877`:

| Model         | Shape         | off    | on     | llama.cpp | on/off | on/llama.cpp |
| ------------- | ------------- | ------ | ------ | --------- | ------ | ------------ |
| Qwen3-0.6B    | `tg64`        | 242.74 | 244.06 | 174.12    | 1.005  | 1.40         |
| Qwen3-0.6B    | `tg64@d4096`  | 157.31 | 166.36 | 128.46    | 1.058  | 1.30         |
| Qwen3-0.6B    | `tg64@d16384` | 79.74  | 81.86  | 71.27     | 1.027  | 1.15         |
| Qwen3-0.6B    | `tg64@d32768` | 44.83  | 46.47  | 43.96     | 1.037  | 1.06         |
| Qwen3-1.7B    | `tg64`        | 132.31 | 133.59 | 145.08    | 1.010  | 0.92         |
| Qwen3-1.7B    | `tg64@d4096`  | 103.71 | 107.09 | 112.34    | 1.033  | 0.95         |
| Qwen3-1.7B    | `tg64@d16384` | 62.33  | 63.51  | 66.52     | 1.019  | 0.95         |
| Qwen3-1.7B    | `tg64@d32768` | 39.14  | 40.28  | 43.44     | 1.029  | 0.93         |
| gemma-3-1b-it | `tg64`        | 155.50 | 156.07 | 116.76    | 1.004  | 1.34         |
| gemma-3-1b-it | `tg64@d4096`  | 130.87 | 136.48 | 114.15    | 1.043  | 1.20         |
| gemma-3-1b-it | `tg64@d16384` | 111.88 | 116.00 | 107.54    | 1.037  | 1.08         |
| gemma-3-1b-it | `tg64@d32768` | 105.56 | 110.08 | 96.90     | 1.043  | 1.14         |
| Qwen3-8B      | `tg64@d4096`  | 37.06  | 37.55  | 41.09     | 1.013  | 0.91         |

Each figure is the mean of two runs, in the order off, on, llama.cpp, llama.cpp,
on, off after one discarded run of each. A run has six repetitions (four from
depth 16384), the first of them dropped for both tools; the two runs of an arm
agree within 3%. What the restore does to llama.cpp's figures at depth holds
here too, and on Qwen3-0.6B at depth 32768 it also has slow repetitions (39.1
and 40.7 beside 45.7 to 46.2). These older cells have no other card. Accuracy,
on the A750 at `5af77aff` with the parameter on and off:
`gpu_seam_tolerance_qwen3` and `gpu_seam_tolerance_gemma3` pass (18 and 24 cases
of 32 decoded tokens, each also within its emulated bound), and so does
`gpu_deep_tolerance_qwen3` at 8,192 tokens (4 cases, against the f32 reference
only). Every printed figure is the same on and off.

### `attn_split.rows_x`

- **Type / default:** `bool`, default `false`; enabled on integrated AMD RDNA2
  under RADV (`radv-rdna2-integrated-attn-split-rows-x`) and NVIDIA MX550
  (`nvidia-mx550-attn-split-rows-x`).

Switches static small-`m` (`rows > 1`) split-K pass 1 (`attn_partial.comp`) to
the row-major `-DROWS_X` grid `(rows * group, n_chunks, nkv)` for L2 reuse along
`(kvh, chunk)`; bit-identical (`attn_partial_rows_x_matches_bitwise`).
Single-row decode and `attn_mrows` are untouched. Mixed on RX 7900 XTX RADV
(`+1.8%` to `+6.6%` on Qwen3-8B `d32768`, `-5.7%` on Qwen3-30B-A3B
`pp4@d32768`), wins all measured cells on Raphael RADV (`+4.9%` to `+30.0%`) and
MX550 (`+8.3%` to `+24.3%`), and stays off on Xe1 ANV where `attn_mrows`
(`min_rows = 2`, `subgroup = 16`) beats `attn_partial` + `rows_x` by `+27.7%` to
`+37.0%` on `hd <= 128` `pp2`.

### `attn_split.hd_spec`

- **Type / default:** `bool`, default `true` across all Vulkan devices.

Dispatches split-K attention partials (`attn_partial*`, and `attn_decode` for
`hd != 128`) with head-dim specialization; `false` selects the general-loop
`-DNO_HD_SPEC` builds (`attn_decode` at `hd == 128` is unaffected). Diagnostic
A/B switch (`hd_spec = false` is not bit-identical and lost `4.2%` at `d4096` in
earlier checks).

### `kv.inline_decode`

- **Type / default:** `bool`, default `false` across all Vulkan devices.

Makes Vulkan decode attention read a coupled quantized KV cache (`Q4_0`, `Q4_1`,
`Q5_0`, `Q5_1`, `IQ4_NL`) and decode it inline in the shader (and record
quantized KV decode replay via `quant_kv_*_dyn` and
`attn_partial_dynac_ml_*_bda`) instead of running the `dequant_kv_f16` prepass.
Only applies on single-row decode with `head_dim % 4 == 0`, `head_dim <= 512`, a
span longer than one split-K chunk, and no wrapped ring cache; every other shape
keeps the prepass. Output is bit-identical to the prepass's. Opt-in because it
ties or slightly loses: on an RX 7900 XTX with `Qwen3-8B`, `Q4_0` ran at
`0.98x`, `1.00x`, and `1.00x` of the prepass and `Q5_0` at `0.97x`, `0.97x`, and
`0.95x` at depths `1024`, `4096`, and `8192`.

### `attn_decode.enabled`, `dsw`, `wg`

- **`attn_decode.enabled`:** `bool`, default `true`. Takes decode-only
  `attn_decode` builds in decode split-K pass 1 where supported, else
  `attn_partial`. Both are held to the CPU reference
  (`attn_decode_builds_match_their_emulation`).
- **`attn_decode.dsw`:** fixed at `32` (`attn_decode.comp`). Lanes sharing one
  key's dot product in decode split-K pass 1.
- **`attn_decode.wg`:** fixed at `64` on the standard builds
  (`attn_decode.comp`; the `g4_rowsplit` builds use `128`). Threads per
  workgroup (`P_WG_X`) of decode split-K pass 1.

### `attn_decode.short_pipeline`

- **Type / default:** `{"off", "hd128", "hd256", "all"}`, default `"off"`;
  `intel-xe1-discrete-decode-short-pipeline` turns `"hd128"` on for discrete
  Intel Xe1 under Mesa ANV.

Names the head dims whose decode split-K attention holds half as many keys in
registers in its `Q·K` loop (`attn_decode_*_short` builds: 2 instead of 4 at
`hd=128` with 2 query heads/WG; 1 instead of 2 at `hd=256`). Holds the same
arithmetic and CPU reference bounds
(`attn_decode_builds_match_their_emulation`), bit-identical on Arc A750 ANV
(`attn_decode_short_pipeline_is_bit_identical`).

On Arc A750 (Mesa 26.3.3 ANV, 32 lanes, 128 registers/thread, `8c92028a` on PR
194, `tg64`, 2026-12-26): the full `hd=128` 2-head loop spills `32:156` (55
fills in `Q·K`) and `_short` spills none, whereas `hd=256` spills `4:5`/`4:6`
outside `Q·K` and `_short` adds 8%–13% instructions/key:

| Model                | Head dim | Depth | Full loop t/s | Short loop t/s | short/full | llama.cpp t/s | short/llama.cpp |
| -------------------- | -------- | ----- | ------------- | -------------- | ---------- | ------------- | --------------- |
| Qwen3-0.6B Q4_K_M    | 128      | 0     | 210.08        | 242.69         | 1.155      | 174.85        | 1.388           |
| Qwen3-0.6B Q4_K_M    | 128      | 4096  | 128.59        | 158.05         | 1.229      | 128.69        | 1.228           |
| Qwen3-0.6B Q4_K_M    | 128      | 16384 | 59.26         | 79.53          | 1.342      | 71.12         | 1.118           |
| Qwen3-0.6B Q4_K_M    | 128      | 32768 | 33.33         | 44.90          | 1.347      | 45.48         | 0.987           |
| Qwen3-1.7B Q4_K_M    | 128      | 0     | 120.81        | 132.22         | 1.094      | 144.97        | 0.912           |
| Qwen3-1.7B Q4_K_M    | 128      | 4096  | 88.83         | 103.40         | 1.164      | 111.95        | 0.924           |
| Qwen3-1.7B Q4_K_M    | 128      | 16384 | 48.75         | 62.29          | 1.278      | 66.26         | 0.940           |
| Qwen3-1.7B Q4_K_M    | 128      | 32768 | 30.10         | 39.14          | 1.300      | 43.55         | 0.899           |
| Qwen3-8B Q4_K_M      | 128      | 0     | 44.99         | 47.73          | 1.061      | 49.64         | 0.962           |
| Qwen3-8B Q4_K_M      | 128      | 4096  | 33.13         | 37.09          | 1.120      | 41.00         | 0.905           |
| Qwen3-8B Q4_K_M      | 128      | 16384 | 19.16         | 23.73          | 1.238      | 26.89         | 0.882           |
| gemma-3-1b-it Q4_K_M | 256      | 0     | 155.17        | 148.63         | 0.958      | 116.68        | 1.274           |
| gemma-3-1b-it Q4_K_M | 256      | 4096  | 130.69        | 121.01         | 0.926      | 113.97        | 1.062           |
| gemma-3-1b-it Q4_K_M | 256      | 16384 | 111.85        | 103.79         | 0.928      | 107.47        | 0.966           |
| gemma-3-1b-it Q4_K_M | 256      | 32768 | 105.54        | 98.23          | 0.931      | 96.94         | 1.013           |

Integrated Xe1 (Core i7-1355U, Mesa 26.3.1 ANV, `8de72ce62`, 2026-12-26) was
slower at depth (`0.986` / `1.000` / `0.936` / `0.773` on Qwen3-0.6B at d0 / d4k
/ d16k / d32k, `0.954` / `0.749` on Qwen3-1.7B at d16k / d32k;
[`xe-anv-register-spills`](../backlog/xe-anv-register-spills.md)), so the row
stays discrete-only.

### `attn_decode.g4_rowsplit`

- **Type / default:** `bool`, default `false`; `true` on discrete Intel Xe1
  under Mesa ANV via `intel-xe1-discrete-decode-g4-rowsplit` (leaving
  `attn_split.decode_gqa_heads` at its default `"2"`).

At head dim 128 without a sliding window, raises any grouped
`attn_split.decode_gqa_heads` step (`>= 2`) to 4 query heads per workgroup on
layers whose `nh / nkv` is a multiple of 4, and selects the row-split 4-head
builds (`attn_decode_g4_rowsplit` and `attn_decode_g4_rowsplit_dynac`, compiled
from `attn_decode.comp -DG4_ROWSPLIT`) instead of `attn_decode_g4{,_dynac}`.
Instead of every lane holding all 4 heads' Q·K and P·V registers, the row-split
build runs 128 invocations arranged as 4 pinned 32-lane subgroups, one subgroup
per query head, with each subgroup holding one head's Q·K and P·V registers
across two phases separated by a workgroup barrier that aligns the start of the
P·V phase across the 4 subgroups for L1D V reuse. Compiled by Mesa 26.3.3 ANV
(`INTEL_DEBUG=cs` on an Arc A750, pinned SIMD32), `attn_decode_g4` compiles to
6,113 instructions with 151:545 spills:fills (`attn_decode_g4_dynac`: 6,179
instructions, 147:568 spills:fills), whereas `attn_decode_g4_rowsplit` compiles
to 1,043 instructions with 0:0 spills:fills (`attn_decode_g4_rowsplit_dynac`:
1,072 instructions, 0:0 spills:fills). Shapes outside head dim 128 (including
head dim 64), sliding-window layers, explicit 1-head steps, and 2-head GQA
models (such as Qwen3-0.6B and Qwen3-1.7B, which stay on
`attn_decode_g2_dynac_short`) are unchanged. Setting
`attn_decode.g4_rowsplit=false` alone on discrete Xe1 reverts cleanly to the
2-head short-pipeline build (`attn_decode.short_pipeline = "hd128"` with default
`attn_split.decode_gqa_heads = "2"`). On a device that cannot pin subgroup size
32 or that runs the wave64 path, the parameter resolves back to `false` with the
reason in `infr tune show`.

Decode on an Arc A750 under Mesa 26.3.3 ANV (`tg64`, 2026-12-28, under
`gatr perf`; parent release build at `f627af3be` default tuning running
`attn_decode_g2_dynac_short` against row-split release build at `811c221e7` with
`attn_decode.g4_rowsplit=true,attn_split.decode_gqa_heads=4` running
`attn_decode_g4_rowsplit_dynac`; order `llama.cpp`, before, after, after,
before, `llama.cpp`; discarded warm-up at `d0`; `-r 6` at `d0`, `-r 5` at
`d4096`, `-r 4` from `d16384`, first repetition dropped for both tools; all
halves within 0.00% to 0.76%). `llama.cpp` is `5090ef2882aa` for Qwen3-8B and
ERNIE-4.5-0.3B-PT, and `llama.cpp-bonsai` `30256a29ac56` for Ternary-Bonsai-8B:

| Model                       | GQA | Depth | llama.cpp t/s | Before t/s | After t/s | after/before |
| --------------------------- | --- | ----- | ------------- | ---------- | --------- | ------------ |
| Qwen3-8B Q4_K_M             | 4   | 0     | 49.67         | 50.45      | 51.12     | 1.013        |
| Qwen3-8B Q4_K_M             | 4   | 4096  | 41.04         | 39.06      | 41.57     | 1.064        |
| Qwen3-8B Q4_K_M             | 4   | 16384 | 26.87         | 24.03      | 27.33     | 1.137        |
| ERNIE-4.5-0.3B-PT Q4_K_M    | 8   | 0     | 243.74        | 433.82     | 445.53    | 1.027        |
| ERNIE-4.5-0.3B-PT Q4_K_M    | 8   | 4096  | 190.18        | 272.78     | 288.48    | 1.058        |
| ERNIE-4.5-0.3B-PT Q4_K_M    | 8   | 16384 | 113.49        | 128.36     | 139.50    | 1.087        |
| ERNIE-4.5-0.3B-PT Q4_K_M\*  | 8   | 32768 | 74.85         | 73.96      | 97.77     | 1.322        |
| Ternary-Bonsai-8B Q2_0_g64  | 4   | 0     | 80.79         | 70.22      | 72.04     | 1.026        |
| Ternary-Bonsai-8B Q2_0_g64  | 4   | 4096  | 57.64         | 50.05      | 54.38     | 1.087        |
| Ternary-Bonsai-8B Q2_0_g64  | 4   | 16384 | 32.70         | 27.79      | 32.21     | 1.159        |
| Ternary-Bonsai-8B Q2_0_g64† | 4   | 32768 | 20.77         | 17.79      | 21.66     | 1.218        |

\*Measured on `49270596e` default against `a7b684f38`
(`measured/attn-g4-rowsplit-4`, no `INFR_TUNE`, same protocol); re-confirmed on
`ac4acce21` default against `4529d60fa` (`measured/attn-g4-rowsplit-6`, no
`INFR_TUNE`, `attn_decode.g4_rowsplit = true` alone: `Qwen3-8B` `d16384`
`24.24 -> 27.54`, `1.136x`, halves `0.01%/0.01%`, `llama.cpp` `26.76`; `ERNIE`
`d32768` `73.79 -> 97.44`, `1.320x`, halves `0.11%/0.02%`, `llama.cpp` `75.02`)
and on `4f3889917` default against `48efb3414` (`measured/attn-g4-rowsplit-5`,
no `INFR_TUNE`: `Qwen3-8B` `d16384` `24.14 -> 27.38`, `1.134x`, halves
`0.01%/0.02%`; `ERNIE` `d32768` `74.12 -> 97.77`, `1.319x`, halves
`0.12%/0.09%`). †Measured on `8ffc31cb8` default against `844822807`
(`measured/attn-g4-rowsplit-3`, no `INFR_TUNE`, where `Qwen3-8B` `d16384` was
`1.134x` and `ERNIE` `d32768` was `1.320x`; earlier on `5aa099387` against
`8987eadd4`, `Qwen3-8B` `d0` was `1.015x`, `d16384` `1.136x`, and `ERNIE`
`d32768` `1.315x`). ERNIE's jump from `+8.7%` at `d16384` to `+31.5%/+32.2%` at
`d32768` is not profiled (`submit_cap` is 57 in both arms at 32k vs 0 at 16k).
`tg64@d32768` was not run for `Qwen3-8B` (exceeds 8 GB VRAM). At depth
llama-bench restores its cache before every repetition and infr did not pause
here (#199). On this card removing the restore raised llama.cpp's `pp512` and
`tg64` at depth 16,384 by under 1% (`docs/perf/benchmarking.md`); other depths
and models were not measured that way.

Prefill check (`Qwen3-1.7B` `Q4_K_M`, `pp512`, `-r 4`, drop-1, on `5aa099387`
against `8987eadd4` with `llama.cpp` `5090ef2882aa` beside each cell; same #199
note): `d16384` `679.71 -> 683.45 t/s` (`1.006x`, before halves `685.75/673.67`
`1.78%`, after `685.65/681.26` `0.64%`, `llama.cpp` `805.07` including one slow
rep `719.92`, `after/llama.cpp 0.849x`) and `d32768` `359.06 -> 358.15 t/s`
(`0.997x`, before `360.21/357.91` `0.64%`, after `357.67/358.63` `0.27%`,
`llama.cpp` `461.58`, `after/llama.cpp 0.776x`). Only the Arc A750 has been
timed among discrete Xe1 cards
([`xe1-discrete-rows-untimed`](../backlog/xe1-discrete-rows-untimed.md)).

## Multi-head latent attention (`mla.*`)

- **`mla.route`:** `{"single", "three_step", "flash"}`, default `single`
  everywhere. How `Op::Mla` is lowered:
  - `single`: `mla.comp`, one workgroup a (row, head).
  - `three_step`: absorb and project as batched multi-head `Q8_0` GEMMs
    (`native_gemm_warp -DBATCHED_HEADS`, or `native_gemm_fma_q8_0_bh` without
    16x16x16 matrices), with `mla.comp -DABSORBED` as the core. Needs `Q8_0`
    matrices, otherwise `single`.
  - `flash`: the same, with a flash core at key width 576 and value width 512
    (`attn_flash_own_bm16_hd576_512`, or `attn_nc_fa_hd576_512*` without
    matrices; `_hfold` packs the heads of one token for decode). No key bias;
    causal and without sinks on a card with matrices, causal or sliding-window
    without them. Anything else takes the `three_step` core.

  The loader keeps the two matrices in `Q8_0` when the route reads them so, and
  widens them to f32 otherwise. Parity:
  `crates/infr-vulkan/tests/mla_three_step_parity.rs`. Why it is off, and what
  is left: [latent-attention-prefill](../plan/latent-attention-prefill.md).

- **`mla.sg_width`:** `{4, 8, 16, 32, 64}`, default `64` on wave64-only (GCN)
  devices, `subgroup_max` on narrower-only devices, else `32` (never follows
  `device.sg_pref`). Subgroup width pinned via `params.glsl` (`P_SG`, with
  `P_WARPS = 128 / P_SG`) by the MLA subgroup tier (`mla.comp -DMLA_SG`); must
  be supported by the device's subgroup range (`SubgroupMode`). Widths reduce in
  different subgroup orders, so outputs are not bit-identical.
- **`mla.sg_enabled`:** `bool`, default `true`. Takes the subgroup single-pass
  tier (`mla.comp -DMLA_SG`) on devices with subgroup-size control, else the
  scalar two-pass builds. Not bit-identical (online softmax sums batches and
  marks its two running adds `precise`).

## DeltaNet recurrence (`deltanet.*`, `deltanet_seq.*`)

- **`deltanet.prefill_mode`:** `{"seq", "chunked_split", "chunked", "serial"}`,
  default `"seq"`. Picks the DeltaNet kernels for batched (`rows >= 2`)
  forwards, falling back down the list when a kernel cannot serve the shape:
  - `seq`: token-serial scan with state in registers (`deltanet_seq`, requires
    `head_k == 128` and `head_v % deltanet_seq.ncol == 0`).
  - `chunked_split`: chunked delta rule with split prep pass (requires f16
    cooperative matrices).
  - `chunked`: monolithic chunked kernel.
  - `serial`: one-token recurrence per row (as in decode).
- **`deltanet_seq.ncol`:** fixed at `2` (`deltanet_seq.comp`'s `NCOL`). State
  columns one `deltanet_seq` workgroup owns.

**Discrete Intel Xe1 (Arc A770, Mesa 26.2.4 ANV, `#246`, `8990958`,
`@netkid4ever`):** `seq` is the only mode that holds up there. On
`Qwen3.5-0.8B-Q4_K_M` `pp2048` (`6433.0 t/s`) `deltanet_seq` is `303.8 ms`
(`35.2%`); `chunked_split` drops `pp2048` `-39.4%` (`deltanet_scan` `899.3 ms` +
`deltanet_prep_nc` `41.9 ms`) and `chunked` `-50.1%` (`deltanet_chunked`
`1287.5 ms`).
