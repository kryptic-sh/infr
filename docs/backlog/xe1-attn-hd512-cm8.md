# `attn_flash_cm8` stops at head dim 256: Gemma-4's hd=512 attention is 13.6% of its A770 prefill

2027-01-02.

**Tag:** vulkan · perf · Intel

`attn_flash_cm8` (the cooperative-matrix prefill attention) is built only at
`HD_DIM=128` and `HD_DIM=256`, each with its `_g2`/`_g4` variants
(`crates/infr-vulkan/build/shaders/attn.rs`). A `head_dim = 512` layer —
Gemma-4's full-attention layers — therefore runs `attn_nc_fa_hd512_g2` on the
dp4a path.

Issue #246 (`@netkid4ever`, Arc A770 16 GB, Mesa 26.2.4 ANV, `main` `8990958`,
`-r 3`): on `gemma-4-E2B-it-Q4_K_M` `pp2048` (`3048.8 t/s`, GPU `1731.5 ms`)
`attn_nc_fa_hd512_g2` is `235.0 ms` over `42` dispatches, `13.6%` of the
forward.

What it would take:

- An `HD_DIM=512` build of `attn_flash_cm8` (and the `_g2`/`_g4` variants the
  other dims have) plus dispatch selection; the K/V tile per row doubles, so
  check ANV register spills first (`xe-anv-register-spills.md`).
- Accuracy parity against `attn_nc_fa_hd512_g2`.
- The timing cell on the A770 is the reporter's to run.

Evidence: issue #246 table 1.
