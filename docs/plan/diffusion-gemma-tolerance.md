# DiffusionGemma in the tolerance gate

**Status:** in progress (2026-12-30) — Slices 1–3 built (`69728a5ae`, synthetic
RX 7900 XTX pass); only the real 26B GGUF run on the RX 7900 XTX and cost note
in `docs/testing/gpu-tolerance.md` remain.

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
- **Both sides read the same logits at every step,** the f32 reference's own, as
  the gate forces its tokens (slice 3). Production conditions each step on the
  previous one's, so from step 1 this still reads Vulkan's `sc_ping` pair, with
  supplied logits written there; a step's error then holds none of the last
  step's.
- **Two configurations,** `gpu` and `gpu-float`: every one costs several
  emulated CPU runs of a 26B model.

## Slices

1. **The runner (built: `69728a5ae`):** `Phase::Denoise` for `denoise_forward`,
   forced expert choices there (`RouteTap` with a `DenoiseReq`), and
   `ScLogits::Supplied` upload into Vulkan's `sc_ping` buffer (verified
   bit-for-bit against kept logits on the RX 7900 XTX).
2. **The emulated CPU reference of a canvas step (built):** the emulated run
   builds the graph that the GPU ran (`GraphShape::canvas_in_graph`); the CPU
   runs every op of it. A card test holds what each of the card's kernels wrote;
   the values inside a fused kernel are not compared, and its model runs no
   F16-operand or float-order kernel in a canvas step.
3. **The case (built: `69728a5ae`; synthetic RX 7900 XTX pass):**
   computed-bounds-only (`GateMode::Emulated`) cases without table rows,
   `DenoiseStep` wired through `forced_run`, `Query`, and `RefCache`
   (`ENTRY_MAGIC` `INFRTRE5`), `OffsetPhase::Denoise`, `ShadowClass`,
   `without_int8_kernels`, and `scripts/score-gate-log.py` extended for
   `denoise:` lines, the DiffusionGemma cases, and `Planted::CanvasMaskShifted`
   shifting `AttnMask::Canvas` (which fails only the denoise bound while leaving
   prefill and frontier decode untouched). Passes on the synthetic model on the
   RX 7900 XTX; remaining is running the real 26B `Q4_K_M` GGUF on the RX 7900
   XTX and recording its cost in `docs/testing/gpu-tolerance.md`.

   **Both sides read the same logits.** Every step of every side conditions on
   the f32 reference's own logits, as the gate forces its tokens. With each on
   its own, the emulated-to-f32 distance of the synthetic model (the worst
   canvas row's KL) goes from 0.015 at the first step to 2.5, 4.9 and 6.3 at the
   next three, so a bound of 2.5 times it would pass almost anything; with the
   same logits it stays at 0.015, 0.012, 0.0092 and 0.0069. The 26B may differ
   in size. It needs a way to write supplied logits into Vulkan's ping pair, and
   a check of its own that a step on the card's kept logits equals, bit for bit,
   a step supplied with those same logits.

A forced step needs resident experts, since Vulkan's paged MoE path refuses a
supplied selection, so the case must fit the card. The `Q4_K_M` GGUF is
16,806,810,208 bytes and the RX 7900 XTX has 24 GB; whether every expert bank
stays resident beside the KV cache and the activations is not checked.

**Not known yet:** what the reference of the real model costs in time and
memory.

## Done when

The case passes on the RX 7900 XTX on computed bounds, the planted fault fails
it, and `docs/testing/gpu-tolerance.md` says what it costs.
