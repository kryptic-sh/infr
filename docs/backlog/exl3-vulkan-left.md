# The native EXL3 Vulkan path: what is left after S7d-3

2026-12-08.

The native EXL3 path (`exl3.native`, default on) is described, with why each
limit below stands, in
[`internals/model-formats.md`](../internals/model-formats.md), "On Vulkan". What
is left:

- **The LM head is dense.** A column-chunked head, with a tile-range parameter
  for `exl3_dequant` and a matching `exl3_mmv` window, is the way to put the
  trellis head back. Not built or measured.
- **`exl3_mmv` reads each position's window one word at a time** (`exl3_window`,
  a second load where it straddles two). The decode GEMV parameters
  `exl3_mmv.warps`, `exl3_mmv.split_k` and `exl3_dequant.tiles` are guesses,
  unmeasured.
- **The `W_hat` scratch is allocated at the first compile of a linear past
  `EXL3_MROW_MAX` rows**, not at load, so a failure there comes after the model
  has loaded.
- **No accuracy check runs `exl3_mmv_mrow` on the real EXL3 model:** no prefill
  chunk of the gate's prompts, at either chunk height, has 2 to `EXL3_MROW_MAX`
  rows. It takes a gate prompt or chunk shape that does.
- **Padded widths are refused on the GPU.** Whether to keep refusing them is the
  owner's call.
- **MoE, MLA, DeltaNet and other architectures, and multi-device wrappers**, do
  not take the native path.
- **The dense fallback is not gated.** The gate runs the native path only, so
  the fallback's looser bound (about twice the native path's) is an accuracy gap
  that is not checked by a test of its own.
- **Prefill cost of the fma GEMM on the RX 9060 XT** (the route
  `exl3.prefill_coopmat` off sends the native linear to) is not measured. The
  opt-in coopmat route waits on plan 23 S7's f16-operand tier against the
  emulated reference. The RX 9060 XT under AMD Windows takes the fma route
  pending a confirming run on windows-9060xt.
- **`infr bench -d 4096` on the MX550** is refused by the VRAM guard while
  `infr run` holds 0.92 GiB at a context of 1024; the gap is not investigated.
