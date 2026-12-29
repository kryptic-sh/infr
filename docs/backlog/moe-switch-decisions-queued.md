# Owner's decisions on the MoE switches and accuracy

2026-11-26.

**Kind:** decisions taken, with the work each one queues. The two default flips
are built (both parameters on by default, `docs/internals/int8-activations.md`,
"On by default"); what is below is not.

- **Not run where the two defaults also switch on: Windows, NVIDIA, Intel.** Ask
  the Windows session for the parity tests (`moe_ffn_batched_experts_hi_switch`,
  `moe_decode_float_switch`,
  `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`) and the MoE
  models' `measure_gpu_tolerance` on both its GPUs; NVIDIA and Intel have no box
  here. The decode and prefill cost was not re-timed with the flip: the figures
  are the earlier A/B's (`docs/internals/int8-activations.md`, "Speed"), and the
  pp512 figures predate the PR #111 staging rewrite (item 9 of
  [`pr-audit-findings`](pr-audit-findings.md)); a quiet-window A/B of the
  shipped build against both parameters off is owed.
- **Win back the integrated GPU's decode speed with `mmv_mw.moe_float` on** (a
  faster float GEMV for its decode), without going back to int8.
- **MoE families that now get both defaults and were never measured with them:**
  DiffusionGemma (its denoise canvas runs the batched MoE arm on every step, and
  its denoise loop amplifies numeric noise into different tokens), gemma4moe
  (gemma-4-26B-A4B), Qwen3.6-MoE (`qwen35moe`) and llama4. None has a GGUF in
  the local HF cache. Needed: a Q4_K_M (Q4_K/Q6_K experts, so the outlier build
  is reached) of each, from a source `AGENTS.md` lists, then
  `measure_gpu_tolerance` with `INFR_TOL_ONLY=gpu,gpu-ub32,gpu-moe-switches-off`
  on both GPUs, forced and unforced; for DiffusionGemma also its own
  bit-identity and denoise checks with both parameters off against on.
- **MTP verify on a MoE model with `mmv_mw.moe_float` on (read from code, not
  run):** `quant_linear` (adapter) drops the int8 `mrow` tiers for a verify
  batch of a routed-expert graph
  (`!(graph.mtp_verify && moe_decode_float(..))`), and above 8 rows there is no
  dequantizing `mrow`, so a verify batch of 9 to 16 rows falls to the GEMM tier
  (the int8 `mmq` tile on a device without cooperative matrices) while one-row
  decode runs the float GEMVs (`mrow_int8_dtype_ok`'s doc). Vulkan MoE verify
  now falls back to the float multi-row tier so greedy identity holds with MTP
  enabled (`docs/models/mtp.md`); remaining 9–16 row MoE verify parity on
  non-coopmat devices should still be tested on a real MoE MTP GGUF.
- **No gated tolerance row exercises either default.** The real MoE models have
  no table row, and the synthetic MoE (`synthetic_moe`) has f32 experts and
  takes no batched prefill, so neither the outlier quantizer (Q4_K/Q6_K resident
  experts, batched prefill above `moe.small_m`) nor the float decode switch
  (one-row quantized `Linear`s at int8-GEMV size) is reached by the gate. A row
  needs either a real MoE model in the gate (Int8 and Float rows for
  Qwen3-30B-A3B or ERNIE-4.5-21B-A3B, set from both GPUs' shipped figures in
  `docs/internals/int8-activations.md`, "On by default", and the gate's time:
  about 70 s forced per model on the RX 7900 XTX, 250 s on the integrated GPU),
  or a synthetic MoE with Q4_K experts, a batched prefill and quantized dense
  projections large enough for the int8 decode GEMVs, with a planted bug that
  shows each row can go red.
- **ERNIE-21B's first rows on the integrated GPU are worse with the outlier
  quantizer** (forced worst 1.7e-3 to 2.3e-3; its int8 dense prefill GEMM sets
  them). Not investigated.
- **The remaining routing gap is to be investigated and closed, on CPU and
  GPU.** After both switches roughly 260 expert selections on Qwen3-30B-A3B
  still differ from the reference where an all-float run differs at 13 to 20,
  from int8 rounding of activations; and the CPU production path differs from
  the reference in more selections than the GPU does (1003 to 1135), probably
  from its 256-element activation blocks. The owner wants both made accurate and
  fast, not accepted. Leads so far, none measured for speed: finer activation
  blocks (8 elements simulated at about 40% fewer differing selections on the
  GPU; 32-element blocks cut the CPU's dense-Linear part 3 to 7 times), and
  float activations with a faster kernel.
  `docs/testing/gpu-tolerance/findings.md`, "MoE routing, int8 against float",
  holds the study's detail.
- **A scoring of unforced runs that is not hostage to one tie.** Several prompts
  and chunk heights, reported as a distribution, before the next default is
  judged on it; why a one-run unforced comparison is weak evidence is in
  `docs/internals/int8-activations.md`, "On by default".
