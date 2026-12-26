# DiffusionGemma in the tolerance gate

2026-12-27. Asked for by the owner. Closes
[`diffusion-tolerance-case`](../backlog/diffusion-tolerance-case.md), which says
what stands in the way.

**Goal:** `gpu_tolerance.rs` runs DiffusionGemma (26B-A4B `Q4_K_M`) through the
prompt prefill, the frontier step and the canvas denoise steps, and judges each
against the CPU. Until then only the `gpu_seam_matches_cpu_diffusion_gemma*`
tests compare the two, by cosine and top-5.

## Decisions

- **Computed bounds only** (`GateMode::Emulated`). No row is measured for this
  model: a row fitted to today's result would only say that nothing changed.
- **A phase of its own,** `Phase::Denoise`. Filed under the prefill or the
  decode, its batched kernels would read as a mix of data types there.
- **Both sides get the same canvas ids at every step,** so a sampler's choice
  never parts them. The sampler has its own test, `eb_sample_parity`.
- **From step 1 each side conditions on its own previous logits,** as production
  does; this is what reads Vulkan's `sc_ping` pair. The error of step 1 then
  holds step 0's, carried through the self-conditioning.
- **Two configurations,** `gpu` and `gpu-float`: every one costs several
  emulated CPU runs of a 26B model.

## Slices

1. **The runner:** `Phase::Denoise` for `denoise_forward`, and forced expert
   choices there (`RouteTap` with a `DenoiseReq` is refused today).
2. **The emulated CPU reference of a canvas step.** Vulkan's graph holds the
   canvas norm and the self-conditioning, the CPU computes both on the host
   (`ScMode::Host`), so the graph ids differ. The emulated run builds the graph
   that the GPU ran.
3. **The case:** one without a table row, denoise steps in `forced_run` and in
   the reference cache's `Query`, and a planted fault that shifts
   `AttnMask::Canvas`, which only the canvas path uses. After the split of the
   gate into prepare, run and score, which changes the same files. The scoring
   side is part of it: `OffsetPhase`, `ShadowClass`, `shadow.rs` and
   `without_int8_kernels` know only the prefill and the decode, so a canvas
   phase that mixes data types would pass the shadow gate unjudged, and
   `scripts/score-gate-log.py` refuses its `denoise:` line.

A forced step needs resident experts, since Vulkan's paged MoE path refuses a
supplied selection, so the case must fit the card. The `Q4_K_M` GGUF is
16,806,810,208 bytes and the RX 7900 XTX has 24 GB; whether every expert bank
stays resident beside the KV cache and the activations is not checked.

**Not known yet:** whether the CPU runs every op of the GPU's canvas graph, and
what the reference costs in time and memory. Slice 2 finds out first.

## Done when

The case passes on the RX 7900 XTX on computed bounds, the planted fault fails
it, and `docs/testing/gpu-tolerance.md` says what it costs.
