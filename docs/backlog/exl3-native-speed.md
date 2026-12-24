# Win back the native EXL3 path's prefill and decode dispatch cost

2026-12-08.

**Native stays the default on every Vulkan device, and no tuning row may turn
`exl3.native` off, even where a fast card measures it slower** (orchestrator,
2026-12-08): it is about twice as close to the f32 reference as the dense route
([`exl3-vulkan-left`](exl3-vulkan-left.md), tolerance). A measured regression is
this slice, not a row. What to build, in the order the evidence points:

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
- **Cut the dispatches per linear (part done).** When `exl3_mmv.fuse_had` is on,
  the one-row projection is two dispatches: the forward `Hadamard` is folded
  into `exl3_mmv`'s activation read (`exl3_mmv_had_w*`) and the `splitk_reduce`
  and inverse `Hadamard` are one kernel (`exl3_reduce_had`), bit for bit the
  four it replaced (`the_rotated_gemv_is_the_four_dispatches_bit_for_bit`). The
  `splitk_reduce` pass was already skipped at `exl3_mmv.split_k` 1 and the fused
  reduce is the inverse rotation alone there, so that skip is moot on the fused
  path. What is left: the gate/up and q/k/v fusion, in
  [`exl3-vulkan-left`](exl3-vulkan-left.md).
- **Open from the rotation fold.** Each `exl3_mmv_had` workgroup rotates the
  128-blocks of its k range itself, so every workgroup of a split repeats the
  same rotation (the price of no extra dispatch and no intermediate write); a
  range that is not a whole number of 128-blocks rotates the blocks it overlaps
  and reads only its own tiles, so any `exl3_mmv.split_k` stays bit-identical.
  The blocks per shared-memory pass (`EXL3_HAD_CHUNK` in `exl3_mmv.comp`) is a
  fixed constant, not tuned.
- **The fold loses on slow/bandwidth-bound GPUs and wins on RX 7900 XTX; gated
  behind `exl3_mmv.fuse_had` (done 2026-12-10):** recorded in
  `docs/kernel-tuning.md`, `exl3_mmv.fuse_had`. The MX550's EXL3 tg128 at d2048
  failed in every arm; the cause is not diagnosed. Follow-up alternatives to
  investigate later (not blocking): keeping a separate forward rotation dispatch
  when `exl3_mmv.split_k > 1` while folding only the inverse
  (`exl3_reduce_had`), or tuning `exl3_mmv.split_k` / `exl3_mmv.warps` per
  device. Unmeasured: RX 9060 XT (RDNA4), Windows drivers, Intel Arc, newer
  NVIDIA.

- **Fused trellis GEMM for prefill.** Prefill currently runs `exl3_dequant` into
  the `W_hat` scratch buffer followed by a separate F16 GEMM (`(c)` above).
  Fusing trellis dequantization into the prefill GEMM would avoid the separate
  `exl3_dequant` dispatch and `W_hat` scratch round trip. For native EXL3 on the
  CPU (today dequantized to dense F16 at load), see
  [`exl3-cpu-dense-copy`](exl3-cpu-dense-copy.md). Rough cross-run figures (not
  a controlled A/B): EXL3 runs at about 0.2 to 0.4 times GGUF Q4_K_M on
  Qwen3-0.6B.
