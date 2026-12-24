# The native EXL3 Vulkan path: what is left after S7d-3

2026-12-08.

Plan 31 S7d-3 landed the native path (`exl3.native`, default on): the packed
trellis stays in VRAM, `exl3_mmv` serves one row, `exl3_dequant` plus the f16
GEMM serve more, the rotations are graph ops (`seam::exl3::Rotations`), and the
LM head stays a dense F16 weight. The measured dispatch cost, the VRAM fit, the
`exl3.prefill_coopmat` finding and the dense fallback's looser bound are in
`docs/plan/31-model-formats.md` (S7d-3, "Measurements and gaps"). What is left:

- **The LM head is dense.** Its trellis (117 MB for this model) would need a
  `W_hat` scratch as large as the dense head (311 MB) at every multi-row
  dispatch, and chunking by output columns takes `exl3_dequant` a tile-range
  parameter (a trellis tile index is `kt * tn + nt`, so a column chunk is
  strided across tiles); no GEMM writes a dst column slice either. The
  tile-range parameter (a first and a count of tile columns, with the matching
  `exl3_mmv` window) was not built; a column-chunked head with it is the way to
  put the trellis head back. Not measured against a column-chunked head.
- **Open from S7d-2.** `exl3_mmv` still reads each position's window with two
  word loads. `exl3_linear` refuses a trellis past `maxStorageBufferRange`
  rather than chunking it; no trellis of this model comes near it (the largest
  projection's is 1.2 MB). The decode GEMV parameters `exl3_mmv.warps`,
  `exl3_mmv.split_k` and `exl3_dequant.tiles` are guesses, unmeasured.
  `exl3_mmv` takes one activation row with no offset, so there is no row-count
  threshold: more than one row dequantizes, and a row-batched GEMV (spec-verify
  at two to eight rows) is a new kernel.
- **The `W_hat` scratch is allocated at the first compile of a multi-row graph,
  not at load.** `adapter::compile` provisions it
  (`VulkanBackend::provision_exl3_scratch`), and the runner compiles each
  prefill chunk's graph (`pf_plan = be.compile(&pf_g)` in `dispatch` of
  `seam/runner/prefill.rs`, called from the chunk loop), so an allocation
  failure is an error before any recording, but after the model has loaded. The
  fit already prices the scratch, so it is not expected to fail; allocating it
  at load needs a backend hook the runner calls after placement, which does not
  exist. It is freed when the backend drops and never shrinks while the model
  lives.
- **Padded widths on the GPU.** Refused (`seam::exl3::refuse_padded`), though
  the dense path could slice them. The native path needs a zero pad of the
  activations before the left rotation and a slice after the right one. No real
  padded EXL3 model has been run on any backend. Whether to keep refusing them
  on the GPU is the owner's call.
- **Other architectures.** Native mode refuses an EXL3 weight that is not a
  dense transformer's attention or feed-forward projection or the head
  (`refuse_unrotated`), and `check_rotated` refuses a graph that reads a trellis
  outside its rotations; MoE, MLA, DeltaNet and the like run on the dense
  fallback or the CPU.
- **Multi-device wrappers refuse EXL3** (`Exl3Weights::Refused`): sharding a
  trellis or a rotated activation across ranks is untested, and no multi-GPU
  machine is available here.
- **The dense fallback is not gated.** The gate runs the native path only, so
  the fallback's looser bound (about twice the native path's) is an accuracy gap
  that is not checked by a test of its own.
- **Prefill cost of the fma GEMM on the RX 9060 XT** (the route
  `exl3.prefill_coopmat` off sends the native linear to) is not measured here.
  The opt-in coopmat route waits on plan 23 S7's f16-operand tier against the
  emulated reference. The RX 9060 XT under AMD Windows takes the fma route
  pending a confirming run on windows-9060xt.
- **`infr bench -d 4096` on the MX550** is refused by the VRAM guard while
  `infr run` holds 0.92 GiB at a context of 1024; the gap is not investigated.
