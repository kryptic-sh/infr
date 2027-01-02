# Shapes that need a new kernel build before they can be tuned

2026-12-06.

**Kind:** performance work, behind the accuracy and perf fixes in
[`work-queue`](work-queue.md); split out of
[`tunable-shape-cells-behind`](tunable-shape-cells-behind.md), where exposing a
shape that has only one build would change nothing.

- **`attn_decode.{dsw, wg}` are `fixed`, not settable** (2026-12-06): every
  `attn_decode.comp` build reduces a key's dot over the whole 32-lane subgroup
  with a plain `subgroupAdd` in a 64-thread workgroup, the arithmetic of
  `attn_partial`, and `attn_decode_builds_match_their_emulation` holds every
  build to the CPU reference. The `attn_partial_dsplit` probe that covered `DSW`
  1..32 × `DWG` 64/128 is a separate, probe-only kernel. Making them settable
  means porting `-DDSW`/`-DDWG` into `attn_decode.comp` for every build (hd
  128/256/512, SWA, GQA, dynac), modelling the clustered reduction's order for
  `DSW < 32` in that test, and choosing the width from the workgroup count (the
  [`decode-at-depth-workgroup-width`](decode-at-depth-workgroup-width.md) "(b)"
  lever); the probe found narrow widths win only at 512–1024 workgroups and lose
  at 2048.
- **`deltanet_seq.ncol` is `fixed` at 2** (2026-12-06; considered for slice 3b
  and declined there: it needs a new kernel, not a shape exposure, so it is its
  own item, not part of slice 3): only the `NCOL = 2` build exists. Making it
  settable means `deltanet_seq` builds at other `NCOL` values (the `DN_SEQ_NCOL`
  doc records 1, 4 and 8 measured slower on Ornith-35B pp512 on the RX 7900
  XTX), a host gate on `head_v % ncol`, and a bit-identity test against the
  `NCOL = 2` build (each column's math is independent of `NCOL`, so they should
  match bit for bit — not yet shown).
- **Four more parameters are reported as `fixed`:** `attn_split.target_chunks`
  (32, hardcoded in `attn_live.comp`), `attn_split.min_chunk` (64, the host's
  prefill chunk floor), `attn_split.max_chunk` (1024, the bound of the
  `attn_partial.comp` stage) and `quant_q8.blocks_per_wg` (8). Nobody has
  measured whether another value would pay on any device
  ([tunable-kernels](../plan/tunable-kernels.md) lists them too).
- **`rmsnorm_add.wide`** — not exposed (2026-12-06): `rmsnorm.comp` builds
  `-DADD` and `-DWIDE` as mutually exclusive variants, so there is no wide
  `rmsnorm_add` build to choose; the plain decode norm's wide build is already
  `rmsnorm.wide` / `rmsnorm.wide_min_dim`. Exposing it means a new `ADD + WIDE`
  build with a parity test against `rmsnorm_add`, and a measurement on the E2B
  per-layer projection tail it serves.
