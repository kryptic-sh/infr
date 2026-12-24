# The one-head replay build of `attn_decode` is slow at depth on ANV

2026-12-02.

**Kind:** performance lead, located, not fixed. On the Intel Xe1 (Mesa 26.3.1
ANV) the replay's split-K pass 1, `attn_decode_dynac` (`attn_decode.comp` with
`-DUSE_PARAMS -DSELF_CHUNK`), is slower at depth than the static build of the
same source (`attn_decode`), at the same chunk plan and grid. The NVIDIA MX550's
two builds run level (the isolated probe below).

- **End to end.** Qwen3-0.6B Q4_K_M tg64, f16 KV, three alternated rounds under
  `agent-lock perf`: the static split at `c34d1e8c` (before the static path took
  the replay's lowering, `INFR_SEAM_NO_REPLAY=1`) against the replayed default
  at `440c828e`. The Xe1 figures are in `docs/perf/devices/xe1-anv.md` (the
  replay ahead at d4096) and the MX550's in `docs/perf/devices/mx550.md`; end to
  end the replay is ahead on that card.
- **Per op** (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`, both binaries, one run):
  the Xe1 figures are in `docs/perf/devices/xe1-anv.md`. `attn_decode.comp` did
  not change between the two trees, and the chunk is 512 rows for both
  (`attn_chunk::static_chunk` and the shader's self-chunk agree there).
- **Isolated**, one backend and one input, 28 layers' caches at Qwen3-0.6B's
  shape (16 query heads, 8 KV heads, hd 128), the two call paths alternated: the
  Xe1 figures, including the `attn_split.decode_gqa_heads` 2 case where the gap
  is gone, are in `docs/perf/devices/xe1-anv.md`. MX550 d4096 and d8192 level.

The two builds differ only in the `USE_PARAMS` and `SELF_CHUNK` arms. Under
`USE_PARAMS` a params buffer takes binding 3 and the outputs move to 4 to 6.
Under `SELF_CHUNK` the shader reads `kv_len` from that buffer and derives the
chunk and the live chunk count from it, so the divisor of the workgroup's
`(head, chunk)` split comes from a memory read instead of a push constant. The
replay's grid also comes from the prologue's indirect dispatch. Which of these
ANV compiles worse is not known: compare the two builds' ISA (`INTEL_DEBUG=cs`)
at the same shape. It still matters after `attn_split.decode_gqa_heads = 2`
became the global default in `82100dd7` (replacing the former
`intel-xe-lp-anv-integrated-decode-gqa2` row): every layer the grouped builds do
not cover still decodes through a one-head `SELF_CHUNK` build at depth. Head
dims 256 and 512, sliding-window layers and a heads-per-KV ratio no grouped
build divides (1, or an odd ratio; `kernels::attn_gqa_heads`) take
`attn_decode`'s own `_dynac` builds. Other head dims, a quantized KV cache and
the bound-SSBO dispatch take `attn_partial`'s (`attn_partial_dynac_bda`,
`attn_partial_dynac_q8_bda` and the like), not measured for the same gap
([`decode-gqa-left`](decode-gqa-left.md)).
