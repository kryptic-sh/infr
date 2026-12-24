# NVFP4 still decodes per element

2026-12-22.

`native_decode.glsl`'s `FMT_NVFP4` has no `dqblk`, so it loops `dq()`. A run
decode (two group scales from the block's scale word, 16 nibble bytes as one
`NW4`) decodes every byte value exactly as `infr_gguf` does, on both GPUs here,
but moves the expert and dense GEMVs' output on the Raphael iGPU (AMD Windows
26.11.2): by up to 5e-6 absolute on outputs up to 36 (1.5e-4 relative on small
ones), on synthetic banks of 768 by 192. The GEMM and the RX 9060 XT were bit
identical. The likely cause, not shown, is the driver factoring a group's shared
scale out of the accumulation. Decide: accept the shift, with tolerance rows for
an NVFP4 model (none is cached here), or leave the format on the fallback.
