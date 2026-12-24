# The coopmat flash prefill takes about 40% longer under RADV than under AMD Windows on the RX 9060 XT

2026-11-30.

Same kernel source (`attn_flash_warp_bm32`), same card. Figures:
`docs/perf/vulkan-long-context.md`, "Flash prefill per-op profile, Mesa 25.3.5
(2026-11-30)". The prefill GEMMs are within about 6% of each other.

`radv-rdna4-flash-sg-rows` now sends f16 prefill at head dim 128 to
`attn_flash_sg` under RADV, so the gap matters for what still runs the coopmat
tile, and as a sign of what the compiler does.

- **Compare again on Mesa 26.3.1 or later.** The 40% is from 25.3.5.
- **Compiler statistics for the AMD side**, from Radeon GPU Analyzer. RADV's are
  recorded (same doc, "Flash prefill at depth: what limits the kernel"): 256
  VGPRs, no spills, 4 subgroups per SIMD. A difference in registers or occupancy
  names the change to try; equal statistics point at memory access or
  scheduling.
- **Larger changes, not tried:** Q and O in registers and no workgroup barriers
  in the key loop, as llama.cpp's `flash_attn_cm1_flip` does (same doc).
