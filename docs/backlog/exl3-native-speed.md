# Win back the native EXL3 path's prefill and decode dispatch cost

2026-12-08.

Native stays the default on every Vulkan device even where it is slower
([`kernel-tuning.md`](../kernel-tuning.md), `exl3.native`), so a measured
regression is work here, not a tuning row. What to build, in the order the
evidence points:

- **(c) The native prefill gap.** The Xe1 and RX 7900 XTX figures and the
  profile shares are in `docs/kernel-tuning.md`, `exl3.native`.

  Plan, in this order:

  1. **Fold the rotations into their neighbours**: the forward one into the
     preceding norm's output or the dequant-GEMM's activation load, the inverse
     into the GEMM's epilogue, which removes two dispatches and two activation
     round trips per linear. This touches the GEMM, which on an f16-coopmat
     device must stay on f32 activations (`exl3.prefill_coopmat`, `18d0cdb9`):
     the coopmat GEMM failed the tolerance row on the RX 7900 XTX at position 0.
  2. **Dequantize less**: reuse a weight's `W_hat` across a prompt's chunks
     instead of once per linear per chunk. At most the 7.6% `exl3_dequant_t4`
     share (`docs/kernel-tuning.md`, `exl3.native`); a scratch per weight costs
     the dense weights back (what the format saves), so a cache keyed to the
     room left, or a larger default chunk for a native model, trades the two.

- **Fuse the gate/up and q/k/v linears of the trellis path.** They are separate
  because each has its own `suh` and `svh`; their forward rotations read the
  same input, so one input rotation per distinct `suh` is still needed, but the
  trellis GEMVs of a group can be one dispatch over a concatenated output.
- **Fused trellis GEMM for prefill (S11c).** S11a (`51f3aadfc`: `saddr` BDA,
  `wave64.glsl`, `-DUSE_RES`) and S11b (`-DMROW` `exl3_mmv_mrow_w{1,2,4}` for
  `m = 2..=8`) landed; prefill for larger `m` still runs `exl3_dequant` into the
  `W_hat` scratch followed by a separate F16 GEMM (`(c)` above). Fusing the two
  avoids the dispatch and scratch round trip. For native EXL3 on the CPU (today
  dequantized to dense F16 at load), see
  [`exl3-cpu-dense-copy`](exl3-cpu-dense-copy.md). Rough cross-run figures (not
  a controlled A/B): EXL3 runs at about 0.2 to 0.4 times GGUF Q4_K_M on
  Qwen3-0.6B.
- **The one-row rotation fold** (`exl3_mmv.fuse_had`, measured in
  `docs/kernel-tuning.md`): `EXL3_HAD_CHUNK` is a fixed constant, not tuned, and
  `exl3_mmv.split_k` / `warps` are not tuned per device. One alternative where
  the fold loses: keep a separate forward rotation dispatch when `split_k > 1`
  and fold only the inverse (`exl3_reduce_had`). **The MX550's EXL3 tg128 at
  d2048 failed in every arm; the cause is not diagnosed.** Unmeasured: RX 9060
  XT (RDNA4), Windows drivers, Intel Arc, newer NVIDIA.
