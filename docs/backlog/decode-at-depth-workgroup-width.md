# Decode at depth: width by workgroup count is still open

2026-08-02.

**Tag:** measured 2026-08-02 · **Blocked on:** nothing

The largest remaining gap to llama.cpp is decode at depth, not prefill.
Qwen3-30B-A3B Q4_K_M on a 7900 XTX against `llama-bench c629da5` loses at depth
while `pp512` holds parity; the depth rows are in `perf/vulkan-long-context.md`,
"Decode at depth, pre-slice-3a". (Those are the PRE-slice-3a baselines;
`INFR_TUNE=attn_decode.enabled=false` reproduces them.) `attn_partial_bda` is
**59% of decode GPU time** at d32768 and scales exactly linearly with KV.

The two declined designs, and what the oracle does instead: recorded in
`docs/perf/vulkan-decode.md`, "Attention at decode depth".

**Still open — (b) width by workgroup count.** Choose `w` from `nh * n_chunks`
against the device CU count rather than from depth. The sweep behind it is in
`docs/perf/vulkan-decode.md`, "Attention at decode depth"; its per-width table
is in `9df7fbb3^:docs/backlog.md`. Needs shapes the probe never covered — it
only tested `nh=32 nkv=4 hd=128` — and its per-width numbers were measured
against the OLD reference, so the ratios overstate the remaining headroom by the
4–8% slice 3a already took. Treat it as a mid-depth lever: it does NOT close the
headline gap, where the model is still ~0.64× at d32768. Before leaning on that
probe again, spend ten minutes on **the unexplained 9.6e-7 drift at w=32** —
`attn_decode` itself matched `attn_partial` bit for bit when this was looked at,
and neither making every reduction `subgroupClusteredAdd(., 32u)` nor
constant-folding `sqrt(float(pc.hd))` reproduces it. Also note `dsplit_bench`'s
"SHIPPED reference" leg now measures `attn_decode`, so re-run it under
`INFR_TUNE=attn_decode.enabled=false` to compare against the old baseline.

**Still falling back to `attn_partial`** — each would need its own member of the
`attn_decode` family: planar-Q8 and mainline-inline quant KV (**this is what
gemma runs by DEFAULT at full context, so it is the biggest remaining coverage
hole**), the DiffusionGemma canvas mask, `rows > 1` (small-m spec-verify and
prefill), the bound-SSBO (non-BDA) dispatch, `chunk > 512` (only reachable above
~524k keys under `INFR_KV_OVERFLOW`), head dims other than 128/256/512, and a
RING cache on a `window == 0` layer (unreachable today — only SWA layers are
allocated as rings — and the static gate's row bound rejects it rather than
assuming).

Gemma above d16384 was the one place it lost (1.5% at d32768); a 2026-12-20
re-measure found the loss gone (`docs/perf/devices/rx7900xtx-radv.md` at
`f65ba697`).
