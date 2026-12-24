# Compute grids that can still exceed `maxComputeWorkGroupCount[0]`

2026-11-12.

The spec guarantees 65,535 workgroups per dimension. The elementwise kernels,
the KV store / quantise / dequantise family, rope, `qk_norm_rope`, `attn_kv`,
`attention`, `native_gemv_bf16_anyk` and the split-K combines now go through
`dispatch_wide`, and their shaders rebuild the flat index from the 2-D grid; a
grid at or below the limit is dispatched exactly as before. A default prefill
already takes the split on every device (`quant_q8` at 512 rows and a 4096-wide
layer is 65,536 groups). `elementwise_ops_split_wide_grids` forces a split for
each converted kernel and compares every byte, with sentinel bytes past each
buffer's end. Still on a flat or tiled grid, each needing real shader rework; a
dispatch of one past the device's limit fails the recording:

| Sites                                                                                                                      | Grid                                                        | Overflows when                                                                          |
| -------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `matmul_proj_at`, native off / cm8 / f16a / f32a, split-K's main GEMM                                                      | tiles: ⌈m/64⌉·(n/64), or n/128 for the warp tiles, × splits | m = 1,024 with n ≥ 262,144 (only if the vocab head ran over every prefill row)          |
| i8cm (three variants)                                                                                                      | ⌈m/128⌉·(n/16)                                              | m = 1,024 with n > 131,070                                                              |
| f8cm (two variants), bf16cm                                                                                                | tiles                                                       | not computed                                                                            |
| `attn_kv_split_impl`, partial pass                                                                                         | nh·n_chunks per row group, shared memory                    | nh·n_chunks > 65,535                                                                    |
| `attn_kv_split_impl`, rows-batched (`attn_mrows`)                                                                          | nh·n_chunks, 256-key chunks, one head per group by default  | 64 heads at about 262k keys                                                             |
| `attn_kv_split_dynac_impl`, replay partial pass                                                                            | (nh/gqa)·live chunks, indirect                              | its bound at the recorded capacity passes 65,535                                        |
| `attention_prefill_nonfa`, QK pass                                                                                         | (mpad/64)·(kv/256)                                          | about 524k keys at 2,048 rows, 1M at 1,024; 262k at 1,024 with `attn_nonfa.qk_warp` off |
| `attn_kv_split_dyn_inner`                                                                                                  | nh·n_chunks, shared memory                                  | nh·n_chunks > 65,535; the adapter's bound on n_chunks was not checked                   |
| `attention_prefill_flash`, `flash_reg` (partial pass), `nc_fa`                                                             | ⌈mpad/bm⌉·nh, shared memory                                 | (mpad/64)·nh > 65,535                                                                   |
| layernorm, softmax, the eager `ops.rs` rmsnorm, `embed_gather`, `dg_eb_sample`, `moe_topk`, `quant_f8_row`, `quant_q8_row` | one workgroup per row                                       | rows > 65,535                                                                           |
| DeltaNet norm and scan passes, `hyper_mix`, `conv1d_silu_at`, `moe_ep_band_remap`                                          | per the dispatcher                                          | not computed                                                                            |

Only the GEMM tiles are near today's shapes.

The replay partial pass is held to the limit at record time, from the capacity
the recording is made for, so it is refused by that capacity and not by the
depth the conversation has reached.
