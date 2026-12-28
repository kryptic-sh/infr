# The specialized subgroup GEMV: GCN, and width 8 on the Xe1

2026-12-22.

**Tag:** vulkan · perf · accuracy · **Blocked on:** a GCN owner, for the first
item

`native_gemv_sg` takes its width by specialization constant
(`docs/kernel-tuning/gemv.md`, "Subgroup width and rows of a `params.glsl`
kernel", which says how "no slower" is shown and what each driver gave). Open:

- **A wave64-only card (GCN).** Native 64 is its default for this kernel and is
  timed on none. Under AMD's Windows driver the RX 9060 XT lost 13 to 15% with
  it on the forced path; `gemv_sg.width=32` runs the emulation to compare with.
- **Width 8 on the Xe1.** `decode_gemv_bw` at the default 2 rows reads 13 to 22%
  more GB/s than width 16 on every shape the default route takes (12288x4096:
  13.23 against 11.56), 32 reads 34 to 58% less, and at 4 or 8 rows 8 wins on
  few shapes. Next: a model-level A/B of `gemv_sg.width=8`, then a row.
- **`decode_gemv_bw` on a small card:** it panics on the VRAM budget on the
  MX550 (each column holds its own 200 MB of weights), and prints whole GB/s,
  which hides several percent there.

By default the route reaches this kernel in routed-expert Q6_K models on the RX
7900 XTX, RX 9060 XT and Raphael (`mmv_mw.moe_float` is on).

A dense Q6_K model runs another decode GEMV, not this kernel. With one,
`infr bench -p 0` reaches it with `INFR_TUNE=mmv_mw.decode_int8@q6_k=false` on
the RX 7900 XTX, RX 9060 XT and Raphael; with
`mmv_mw.decode_int8@q6_k=false,gemv.kq_warp=false,gemv.kq_fma=false` on the
MX550 and Xe1; with `gemv.kq_fma=false` on the RX 580. The kernel-level A/B is
`decode_gemv_bw`'s SG columns (`crates/infr-vulkan/tests/decode_gemv_bw.rs`),
which dispatch the kernel by name whatever the routing.

For the machine-code comparison, the old builds are those of `4a7b1800`, `N` the
rows (2, 4, 8). The new stems are `native_q6k_sg` and `native_q6k_sg_res`; every
pipeline takes 3 buffers (4 with the residual) and a 24-byte push block.

| Device path                   | Old stem                   | Old shape                   | New `sg` |
| ----------------------------- | -------------------------- | --------------------------- | -------- |
| Width 32                      | `native_q6k_sgN[_res]`     | `Pinned(32)`                | 32       |
| Intel, whose default is 16    | the same with `_sg16` last | `Pinned(16)`                | 16       |
| Wave64 path (`wave64 = true`) | the width 32 stem          | `Pinned(32)`, `wave64=true` | 64       |
