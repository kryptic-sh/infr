# The specialized subgroup GEMV: GCN, and width 8 on the Xe1

2026-12-22.

**Tag:** vulkan · perf · accuracy · **Blocked on:** a GCN owner, for the first
item

`native_gemv_sg` takes its width by specialization constant
(`docs/kernel-tuning/gemv.md`, "Subgroup width and rows of a `params.glsl`
kernel", which says how "no slower" is shown and what each driver gave). Open:

- **A wave64-only card (GCN).** It runs this kernel at 64 lanes, the only width
  it has since the wave64 emulation was removed (`026213273`), and that is timed
  on no such card. Under AMD's Windows driver the RX 9060 XT lost 13 to 15% at
  64 against the emulated 32, on the forced path.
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
