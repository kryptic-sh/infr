# Fuse the int8 activation quantize into its producer

2026-12-21 (updated 2026-12-26).

Owner's priority (2026-12-21): ahead of the F16 (ERNIE) gap. Shallow decode on
the XTX was bound by per-dispatch cost: 511 dispatches and 399 barriers per
Qwen3-0.6B token, `quant_q8` alone 112 of them at about 15% of device time
(`docs/perf/vulkan-decode.md`, "Where shallow decode time goes").

- **Landed (Vulkan decode, bit-identity verified on RX 7900 XTX `Vulkan0` and
  Raphael `Vulkan1`):**
  - `rmsnorm_q8` / `rmsnorm_wide_q8` (`39b73ec9`), gated by `rmsnorm.fuse_q8`
    (default `true`) and `rmsnorm.fuse_q8_max_dim` (default `1024`).
  - `silu_mul_q8`, `silu_mul_fused_q8`, and `gelu_mul_fused_q8` (`4d9416aa`).
  - `attn_combine_q8` and `attn_combine_live_q8` (`c227d836`).
  - `rmsnorm_gate_q8`, `hadamard_q8`, and the pre-norm `add_rmsnorm_q8`.
  - Together these lifted Qwen3-0.6B Q4_K_M `tg128@d0` on RX 7900 XTX
    (`Vulkan0`, RADV Mesa `26.3.3`, `5be63609`) to **757.4 t/s** (756.2–758.3,
    `-r 5`, spread 0.3%, beating `llama.cpp`'s 746 t/s; see
    `docs/perf/vulkan-decode.md`).
- **Implemented 2026-12-26, Vulkan0 measured:**
  - Only the `-DWIDE -DQ8` builds (`rmsnorm_wide_q8`, `add_rmsnorm_wide_q8`)
    shard pass 2 across one workgroup per 1024-element shard, so each wave32
    subgroup runs `exact_div` once past `dim = 1024` instead of looping it
    serially in the single decode workgroup; every shard recomputes the
    identical full-row pass 1 for a bit-identical scale. The shader derives
    `split = ceil(dim / 1024)` from `pc.dim`, so the decomposition is exact for
    any 2-D grid padding and keeps the 12-byte push constant layout. The sharded
    launch is sound only when its outputs do not overlap its inputs past
    `dim = 1024` (`res`/`y` disjoint from `a`/`b` for `add_rmsnorm_wide_q8`; `y`
    disjoint from `x` for `rmsnorm_wide_q8`); at `dim <= 1024`, `split == 1`, so
    the wide build stays safe. Aliased inputs past `dim = 1024` and the non-wide
    builds stay single-workgroup.
  - `rmsnorm.fuse_q8_max_dim` remains `1024` until `Vulkan1` (iGPU) parity and
    ABBA are measured. The fusion gates in the adapter refuse a fused Q8 launch
    with aliased inputs at `dim > 1024` and `rows == 1` (rows > 1 always uses
    the unsharded 256-thread kernel), so an in-place `Add{a,b->a}` or
    `RmsNorm{x->x}` decode does not fuse into the slower unsharded
    single-workgroup path.
  - `rmsnorm_q8_parity` and `add_rmsnorm_parity` now cover dims 1024, 1536,
    2048, 4096 and 8192, including in-place `x == y` and aliased residual cases.
    Vulkan0 bit-identity parity passed (`rmsnorm_q8_parity` 3/3,
    `add_rmsnorm_parity` 2/2); a targeted Vulkan0 ABBA run on RADV Mesa 26.3.3
    at base `1a62b739c`
    (`INFR_DEV=Vulkan0 INFR_TUNE=rmsnorm.fuse_q8_max_dim={1024,8192} infr bench <model> -p 0 -n 128 -r 3`,
    `tg128@d0`, 3 reps, ABBA) measured Qwen3-8B Q4_K_M 148.85 -> 149.15 t/s
    (+0.2%, eliminating the earlier -4.1% regression) and Qwen3-30B-A3B Q4_K_M
    217.75 -> 218.00 t/s (+0.1%, eliminating the earlier -3.8% regression).
  - `rmsnorm_add` (`rmsnorm.comp -DADD`) checked: emitting Q8 of the updated
    `dst` is bit-identical to `quant_q8(dst)`, but no graph places a decode
    `Op::Linear` after `Op::RmsNormAdd` (gemma4-E2B's per-layer mix is followed
    by `Scale` or the next layer's `Norm`), so no dead `-DQ8` build is added.
- **Still open:**
  - Run `rmsnorm_q8_parity` and `add_rmsnorm_parity` on `Vulkan1` (iGPU), plus
    the full-model tolerance gates, and ABBA `gatr perf` on `Vulkan1` to decide
    whether to raise `rmsnorm.fuse_q8_max_dim` past 1024.
  - Fuse `-DQ8` into multi-row `m > 1` `Attention`/`Mla` where measured
    beneficial.
  - Optionally fuse `rmsnorm` into the GEMV prologue if warranted, and bring the
    same fusions to Metal.
  - Run full ABBA `gatr perf` verification on Raphael and Qwen3-8B.
- **Must hold:** bit identity of the int8 blocks and scales against `quant_q8`
  (same rounding), so no tolerance row moves; tuning-table exposure if not a
  pure win.
